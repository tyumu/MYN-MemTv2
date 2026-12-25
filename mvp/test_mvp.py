"""Unit + concurrency + mock HTTP tests for MYN-MemTv2 MVP (Issues #19 & #20)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from mvp.llama_client import LlamaServerClient
from mvp.memory_store import MemoryStore
from mvp.orchestrator import JobPriority, SessionOrchestrator, SingleSlotScheduler
from mvp.ports import (
    ChatResult,
    LLMGateway,
    MemoryRepository,
    RuntimeFingerprint,
    SlotManifest,
)
from mvp.prompt_formatter import (
    SCOPED_SYS_RULES,
    compute_prompt_hash,
    format_base_system_prompt,
    format_delta_update_message,
)
from mvp.slot_manager import SlotManifestManager
from mvp.smoke_test_rtx3060 import run_smoke_test


def test_protocol_conformance_and_boundary_purity(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "proto.db")
    client = LlamaServerClient("http://127.0.0.1:18080")
    try:
        assert isinstance(store, MemoryRepository)
        assert isinstance(client, LLMGateway)
        # MemoryStore must not own prompt formatting logic
        assert not hasattr(store, "build_base_system_prompt")
        assert not hasattr(store, "build_delta_update_message")
        # System rules must remain persona-free / tone-free
        assert "アシスタント" not in SCOPED_SYS_RULES
        assert "覚えていません" not in SCOPED_SYS_RULES
    finally:
        store.close()


def test_memory_store_lifecycle_and_3layer_separation(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "test.db")
    try:
        # Layer 1: Factual memories
        store.add_fact("Aさんの飲み物は緑茶。", entity="Aさん", attr="drink", value="緑茶", layer="base")
        id2 = store.add_fact("Bさんの飲み物は紅茶。", entity="Bさん", attr="drink", value="紅茶", layer="base")
        assert not store.needs_full_recompile

        # Layer 2: Internal logs (must NEVER leak into factual memory or system prompt)
        store.add_internal_log("秘密の内部独白（未匿名）: ユーザーの本名は山田太郎", kind="thought", anonymized=False)
        store.add_internal_log("匿名化済み思考パターン: 落ち着いた相槌", kind="reflection", anonymized=True)

        # Layer 3: Instinct state
        store.set_instinct("curiosity", "0.75")
        store.set_instinct("curiosity", "0.82")
        st = store.get_instinct("curiosity")
        assert st is not None and st.value == "0.82"

        sys_prompt = format_base_system_prompt(store.list_facts(layer="base", active_only=True))
        assert "<memory_state>" in sys_prompt
        assert sys_prompt.index("Aさんの飲み物") < sys_prompt.index("Bさんの飲み物")
        assert "秘密の内部独白" not in sys_prompt
        assert "匿名化済み思考パターン" not in sys_prompt

        # Distribution export must exclude Layer 1 `memories` and non-anonymized internal_logs
        dist = store.export_distribution_snapshot()
        assert "memories" not in dist
        assert len(dist["internal_logs"]) == 1
        assert "匿名化済み思考パターン" in dist["internal_logs"][0]["content"]
        assert "山田太郎" not in json.dumps(dist, ensure_ascii=False)
        assert dist["instinct_state"] == {"curiosity": "0.82"}

        # Delta + DELETE + Stop-the-World compact
        store.add_fact("Aさんの飲み物は麦茶に変更。", entity="Aさん", attr="drink", value="麦茶", layer="delta")
        delta = format_delta_update_message(store.list_facts(layer="delta", active_only=True), wave_label="w1")
        assert '<memory_update wave="w1">' in delta and "麦茶" in delta

        assert store.delete_fact(id2) is True
        assert store.needs_full_recompile is True

        store.compact()
        assert store.needs_full_recompile is False
        base = store.list_facts(layer="base", active_only=True)
        assert len(base) == 1
        assert base[0].value == "麦茶"
        assert store.list_facts(layer="delta", active_only=True) == []
    finally:
        store.close()


class _FakeLLMGateway:
    """In-memory LLMGateway fake for deterministic SlotManifest & Orchestrator tests."""

    def __init__(self, slot_dir: Path, *, tokens_per_turn: int = 1000) -> None:
        self.slot_dir = slot_dir
        self.tokens_per_turn = tokens_per_turn
        self.chat_calls: list[list[dict[str, str]]] = []
        self.save_calls: list[str] = []
        self.restore_calls: list[str] = []
        self._running_tokens = 0

    def health(self) -> dict[str, Any]:
        return {"status": "ok"}

    def slots(self) -> list[dict[str, Any]]:
        return [{"id": 0, "state": 0}]

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        cache_prompt: bool = True,
        id_slot: int = 0,
        enable_thinking: bool = False,
        steering_axes: Mapping[str, float] | None = None,
        steer_from_message_idx: int | None = None,
        enable_lora: bool = True,
    ) -> ChatResult:
        _ = (steering_axes, steer_from_message_idx, enable_lora)
        self.chat_calls.append(list(messages))
        if not cache_prompt:
            # Summary call
            return ChatResult("直近の会話要約です。", 120, 0, 10.0, 20, 50.0, 60.0, {})
        self._running_tokens += self.tokens_per_turn
        return ChatResult(
            content=f"応答#{len(self.chat_calls)}",
            prompt_n=50,
            cache_n=self._running_tokens - 60,
            prompt_ms=25.0,
            predicted_n=10,
            predicted_ms=80.0,
            wall_ms=105.0,
            raw={},
        )

    def save_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        self.save_calls.append(filename)
        (self.slot_dir / filename).write_bytes(b"FAKE_KV_SLOT")
        return {"id_slot": id_slot, "filename": filename, "n_saved": 3700}, 15.0

    def restore_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        self.restore_calls.append(filename)
        self._running_tokens = 3600
        return {"id_slot": id_slot, "filename": filename, "n_restored": 3700}, 8.0


def test_slot_manifest_validation_and_auto_invalidation(tmp_path: Path) -> None:
    mgr = SlotManifestManager(tmp_path)
    llm = _FakeLLMGateway(tmp_path)
    fp = RuntimeFingerprint(
        llama_build="8660",
        model_sha256="abc123",
        lora_version="v1",
        cvec_hash="cvec_01",
        n_ctx=12288,
        kv_types="q8_0/q8_0",
    )
    m_expected = SlotManifest.from_runtime(fp, prompt_hash=compute_prompt_hash("sys_v1"))

    # Save + valid restore
    mgr.save_with_manifest(llm, "base.bin", m_expected)
    assert mgr.slot_path("base.bin").exists()
    assert mgr.manifest_path("base.bin").exists()
    ok, reason = mgr.restore_if_valid(llm, "base.bin", m_expected)
    assert ok is True and reason == "restored"

    # Mismatch on cvec_hash must auto-delete slot + manifest
    fp_new_cvec = RuntimeFingerprint(
        llama_build="8660",
        model_sha256="abc123",
        lora_version="v1",
        cvec_hash="cvec_02",
        n_ctx=12288,
        kv_types="q8_0/q8_0",
    )
    m_changed = SlotManifest.from_runtime(fp_new_cvec, prompt_hash=m_expected.prompt_hash)
    ok2, reason2 = mgr.restore_if_valid(llm, "base.bin", m_changed)
    assert ok2 is False
    assert "manifest_mismatch:cvec_hash" in reason2
    assert not mgr.slot_path("base.bin").exists()
    assert not mgr.manifest_path("base.bin").exists()


def test_single_slot_scheduler_priority_order() -> None:
    sched = SingleSlotScheduler()
    order: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def blocker() -> None:
        started.set()
        release.wait(timeout=2.0)
        order.append("blocker")

    t_block = threading.Thread(target=lambda: sched.run(JobPriority.BACKGROUND, blocker))
    t_block.start()
    assert started.wait(timeout=1.0)

    threads = [
        threading.Thread(
            target=lambda: sched.run(JobPriority.BACKGROUND, lambda: order.append("background"))
        ),
        threading.Thread(
            target=lambda: sched.run(JobPriority.BASE_REBUILD, lambda: order.append("base_rebuild"))
        ),
        threading.Thread(
            target=lambda: sched.run(JobPriority.USER_CHAT, lambda: order.append("user_chat"))
        ),
    ]
    for t in threads:
        t.start()
        time.sleep(0.02)

    assert sched.has_pending_user_chat is True
    release.set()
    t_block.join(timeout=2.0)
    for t in threads:
        t.join(timeout=2.0)

    assert order == ["blocker", "user_chat", "base_rebuild", "background"]
    assert sched.has_pending_user_chat is False


def test_orchestrator_soft_limit_reseed_and_idle_delete_recompile(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "orch.db")
    try:
        id1 = store.add_fact("Aさんの好物は抹茶。", entity="Aさん", attr="drink", value="抹茶", layer="base")
        store.add_fact("Bさんの趣味は写真。", entity="Bさん", attr="hobby", value="写真", layer="base")
        store.add_internal_log("内部思考: 絶対にプロンプトに出してはいけない文", anonymized=False)

        fp = RuntimeFingerprint(llama_build="8660", model_sha256="sha_gemma4", n_ctx=12288)
        llm = _FakeLLMGateway(tmp_path, tokens_per_turn=5000)
        mgr = SlotManifestManager(tmp_path)
        orch = SessionOrchestrator(store, llm, mgr, fp, soft_token_limit=9500)

        # 1st ensure_base_ready: prefill + save
        assert orch.ensure_base_ready() == "prefilled_and_saved"
        assert len(llm.save_calls) == 1
        # 2nd ensure_base_ready: manifest matches -> restore without re-prefill
        assert orch.ensure_base_ready() == "restored"
        assert len(llm.restore_calls) == 1

        # Turn 1: 5000 + 3600 = 8600 tokens (< 9500) -> no reseed
        orch.chat_turn("こんにちは！")
        assert orch.reseed_count == 0
        # Turn 2: crosses 9500 after turn 2 -> Turn 3 triggers summarize + reseed
        orch.chat_turn("今日の予定は？")
        assert orch.last_total_tokens >= 9500
        orch.chat_turn("続きを話そう")
        assert orch.reseed_count == 1
        assert any("<conversation_summary>" in m["content"] for m in orch.history)

        # Verify internal_logs never leaked into any LLM call
        all_sent = json.dumps(llm.chat_calls, ensure_ascii=False)
        assert "絶対にプロンプトに出してはいけない文" not in all_sent

        # DELETE -> deferred idle recompile updates prompt_hash and saves new manifest
        old_hash = orch.base_prompt_hash
        assert store.delete_fact(id1) is True
        assert orch.run_idle_maintenance() is True
        assert store.needs_full_recompile is False
        assert orch.base_prompt_hash != old_hash
        assert len(llm.save_calls) == 2
        # Background job runs via scheduler
        bg_val = orch.submit_background_job(lambda gw: gw.health()["status"])
        assert bg_val == "ok"
    finally:
        store.close()


class _MockLlamaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json({"status": "ok"})
        elif self.path == "/slots":
            self._send_json([{"id": 0, "state": 0}])
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path.startswith("/slots/0?action=save"):
            self._send_json({"id_slot": 0, "filename": body.get("filename"), "n_saved": 3700})
        elif self.path.startswith("/slots/0?action=restore"):
            self._send_json({"id_slot": 0, "filename": body.get("filename"), "n_restored": 3700})
        elif self.path == "/v1/chat/completions":
            msgs = body.get("messages", [])
            q = msgs[-1]["content"] if msgs else ""
            content = "東京です。" if "首都" in q else "テスト応答: 値000 黒豆茶特選 函館新町 ポポ丸改"
            self._send_json(
                {
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "timings": {
                        "prompt_n": 24,
                        "cache_n": 3650,
                        "prompt_ms": 42.5,
                        "predicted_n": 10,
                        "predicted_ms": 180.0,
                    },
                }
            )
        else:
            self.send_response(404)
            self.end_headers()

    def _send_json(self, obj: object) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_smoke_test_end_to_end_with_mock_llama_server(tmp_path: Path) -> None:
    facts = [
        {
            "idx": i,
            "name": f"人物{i:03d}",
            "attr": "drink",
            "val": "値000",
            "context": f"人物{i:03d}の好きな飲み物は値000です。",
            "query": f"人物{i:03d}の好きな飲み物は？",
        }
        for i in range(110)
    ]
    bench_file = tmp_path / "bench.json"
    out_file = tmp_path / "out.json"
    bench_file.write_text(json.dumps({"facts": facts}, ensure_ascii=False), encoding="utf-8")

    server = HTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        res = run_smoke_test(
            server_url=f"http://127.0.0.1:{port}",
            bench_path=bench_file,
            slot_dir=tmp_path,
            out_json=out_file,
            n_base=100,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert out_file.exists()
    assert res["base_recall_cached"]["rate"] == 1.0
    assert res["casual_over_refusal"]["rate"] == 0.0
    assert res["slot_snapshot_save"]["supported"] is True
    assert res["slot_snapshot_restore"]["supported"] is True
    assert res["slot_snapshot_restore"]["post_restore_hit"] is True
