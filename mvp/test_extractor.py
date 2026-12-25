"""Unit + async background tests for minimal `ADD / DELETE / NONE` MemoryExtractor (Issue #21)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mvp.extractor import MemoryExtractor, parse_extraction_ops
from mvp.memory_store import MemoryStore
from mvp.orchestrator import SessionOrchestrator
from mvp.ports import ChatResult, RuntimeFingerprint
from mvp.slot_manager import SlotManifestManager


class _ScriptedExtractorGateway:
    """Deterministic LLMGateway returning queued responses and recording calls."""

    def __init__(self, slot_dir: Path, responses: list[str]) -> None:
        self.slot_dir = slot_dir
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.restore_calls: list[str] = []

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
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "cache_prompt": cache_prompt,
                "steering_axes": dict(steering_axes) if steering_axes else None,
                "steer_from_message_idx": steer_from_message_idx,
                "enable_lora": enable_lora,
            }
        )
        content = self._responses.pop(0) if self._responses else '{"ops": [{"op": "NONE"}]}'
        return ChatResult(content, 40, 0, 12.0, 20, 40.0, 52.0, {})

    def save_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        (self.slot_dir / filename).write_bytes(b"SLOT")
        return {"id_slot": id_slot, "filename": filename}, 10.0

    def restore_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        self.restore_calls.append(filename)
        return {"id_slot": id_slot, "filename": filename}, 5.0


def test_parse_extraction_ops_handles_fences_and_malformed_json() -> None:
    fenced = '```json\n{"ops": [{"op": "ADD", "entity": "太郎", "attr": "drink", "value": "緑茶", "text": "太郎の好きな飲み物は緑茶。"}]}\n```'
    ops, err = parse_extraction_ops(fenced)
    assert err is None
    assert len(ops) == 1 and ops[0].op == "ADD" and ops[0].value == "緑茶"

    wrapped = '出力結果: {"ops": [{"op": "DELETE", "fact_id": 7}, {"op": "UNKNOWN"}]} 以上'
    ops2, err2 = parse_extraction_ops(wrapped)
    assert err2 is None
    assert len(ops2) == 1 and ops2[0].op == "DELETE" and ops2[0].fact_id == 7

    bad_ops, bad_err = parse_extraction_ops("これはJSONではありません")
    assert bad_ops == [] and bad_err is not None


def test_extractor_add_overwrite_delete_none_and_dedup(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "ext.db")
    try:
        base_id = store.add_fact(
            "ユーザーの好きな飲み物はコーヒー。",
            entity="ユーザー",
            attr="drink",
            value="コーヒー",
            layer="base",
        )
        store.add_internal_log("内部思考: 眠いなあ", anonymized=False)
        store.set_instinct("energy", "0.5")

        gw = _ScriptedExtractorGateway(
            tmp_path,
            [
                # 1. Casual chitchat -> NONE
                '{"ops": [{"op": "NONE"}]}',
                # 2. Duplicate of existing Base fact -> skipped
                '{"ops": [{"op": "ADD", "entity": "ユーザー", "attr": "drink", "value": "コーヒー", "text": "ユーザーの好きな飲み物はコーヒー。"}]}',
                # 3. Overwrite (new value) -> ADD as delta
                '{"ops": [{"op": "ADD", "entity": "ユーザー", "attr": "drink", "value": "ほうじ茶", "text": "ユーザーの好きな飲み物はほうじ茶。"}]}',
                # 4. Explicit retraction -> DELETE base_id + invalid id ignored
                f'{{"ops": [{{"op": "DELETE", "fact_id": {base_id}}}, {{"op": "DELETE", "fact_id": 9999}}]}}',
            ],
        )
        ext = MemoryExtractor(store, gw)

        # 1. NONE
        r1 = ext.extract_and_apply("おはよう！いい天気だね。", "おはよう！")
        assert r1.parse_error is None
        assert r1.added_ids == [] and r1.deleted_ids == []
        assert gw.calls[0]["cache_prompt"] is False
        assert gw.calls[0]["temperature"] == 0.0
        # Verify internal_logs never sent to extractor
        assert "眠いなあ" not in gw.calls[0]["messages"][1]["content"]

        # 2. Duplicate suppression
        r2 = ext.extract_and_apply("やっぱりコーヒー好きだな")
        assert r2.added_ids == []
        assert any(s.startswith("duplicate_add:") for s in r2.skipped)

        # 3. Overwrite ADD -> layer="delta"
        r3 = ext.extract_and_apply("最近コーヒーやめてほうじ茶派になったよ")
        assert len(r3.added_ids) == 1
        deltas = store.list_facts(layer="delta", active_only=True)
        assert len(deltas) == 1 and deltas[0].value == "ほうじ茶"
        assert store.needs_full_recompile is False

        # 4. DELETE -> marks needs_full_recompile, skips unknown id
        r4 = ext.extract_and_apply("コーヒーが好きだった件は忘れて")
        assert r4.deleted_ids == [base_id]
        assert "unknown_delete_id:9999" in r4.skipped
        assert store.needs_full_recompile is True

        # Layer 2 & 3 untouched
        assert len(store.list_internal_logs()) == 1
        assert store.get_instinct("energy").value == "0.5"
    finally:
        store.close()


def test_orchestrator_async_extraction_and_base_slot_restore(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "async.db")
    try:
        store.add_fact("ユーザーは福岡在住。", entity="ユーザー", attr="city", value="福岡", layer="base")
        fp = RuntimeFingerprint(llama_build="8660", model_sha256="sha_test", n_ctx=12288)
        gw = _ScriptedExtractorGateway(
            tmp_path,
            [
                "OK",  # ensure_base_ready warmup
                '{"ops": [{"op": "ADD", "entity": "ユーザー", "attr": "pet", "value": "黒猫", "text": "ユーザーは黒猫を飼っている。"}]}',
            ],
        )
        mgr = SlotManifestManager(tmp_path)
        orch = SessionOrchestrator(store, gw, mgr, fp)
        try:
            assert orch.ensure_base_ready() == "prefilled_and_saved"
            fut = orch.enqueue_extraction("うちで黒猫を飼い始めたんだ！", "かわいいね！")
            report = fut.result(timeout=5.0)
            assert report.parse_error is None
            assert len(report.added_ids) == 1
            # Base slot should be restored after background extraction on -np 1
            assert len(gw.restore_calls) == 1
            deltas = store.list_facts(layer="delta", active_only=True)
            assert len(deltas) == 1 and deltas[0].value == "黒猫"
        finally:
            orch.close()
    finally:
        store.close()
