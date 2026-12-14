"""Unit + local mock HTTP server tests for MYN-MemTv2 3-component MVP."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from mvp.memory_store import MemoryStore
from mvp.smoke_test_rtx3060 import run_smoke_test


def test_memory_store_lifecycle(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "test.db")
    id1 = store.add_fact("Aさんの飲み物は緑茶。", entity="Aさん", attr="drink", value="緑茶", layer="base")
    id2 = store.add_fact("Bさんの飲み物は紅茶。", entity="Bさん", attr="drink", value="紅茶", layer="base")
    assert not store.needs_full_recompile

    sys_prompt = store.build_base_system_prompt()
    assert "<memory_state>" in sys_prompt
    assert sys_prompt.index("Aさんの飲み物") < sys_prompt.index("Bさんの飲み物")

    store.add_fact("Aさんの飲み物は麦茶に変更。", entity="Aさん", attr="drink", value="麦茶", layer="delta")
    delta = store.build_delta_update_message("w1")
    assert '<memory_update wave="w1">' in delta and "麦茶" in delta

    # DELETE must trigger needs_full_recompile (no tombstone append)
    assert store.delete_fact(id2) is True
    assert store.needs_full_recompile is True

    # Stop-the-World compact folds delta into base, drops deleted & superseded rows, clears flag
    store.compact()
    assert store.needs_full_recompile is False
    base = store.list_facts(layer="base", active_only=True)
    assert len(base) == 1
    assert base[0].value == "麦茶"
    assert store.list_facts(layer="delta", active_only=True) == []
    store.close()


class _MockLlamaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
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
