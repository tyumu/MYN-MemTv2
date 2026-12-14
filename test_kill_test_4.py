"""Unit + end-to-end CPU mock dry-run tests for Kill Test 4."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import torch

from colab_kill_test_1_swa_bench import OVERWRITE_POOL
from colab_kill_test_4_prompt_and_swa_eviction import (
    LIVE_CHAT_TURNS,
    SCOPED_FEWSHOT_BLOCK,
    SCOPED_SYS_RULES,
    build_delta_update_message,
    build_memory_system_prompt,
    main,
)


def test_memory_system_prompt_variants() -> None:
    mem = "テスト記憶1\nテスト記憶2"
    p_only = build_memory_system_prompt(mem, include_fewshot=False)
    p_fs = build_memory_system_prompt(mem, include_fewshot=True)

    assert SCOPED_SYS_RULES in p_only
    assert "<memory_state>\nテスト記憶1\nテスト記憶2\n</memory_state>" in p_only
    assert "【応答例】" not in p_only

    assert SCOPED_SYS_RULES in p_fs
    assert SCOPED_FEWSHOT_BLOCK in p_fs
    assert "<memory_state>\nテスト記憶1\nテスト記憶2\n</memory_state>" in p_fs
    assert len(p_fs) > len(p_only)


def test_delta_update_block_format() -> None:
    msg = build_delta_update_message("変更点A", "wave1")
    assert msg == '<memory_update wave="wave1">\n変更点A\n</memory_update>'


def test_live_chat_turns_length_and_no_overwrite_leak() -> None:
    assert len(LIVE_CHAT_TURNS) == 20
    joined = "\n".join(f"{u}\n{a}" for u, a in LIVE_CHAT_TURNS)
    assert len(joined) >= 2500
    for pairs in OVERWRITE_POOL.values():
        for v1, v2 in pairs:
            assert v1 not in joined, f"Unexpected leak of overwrite value {v1}"
            assert v2 not in joined, f"Unexpected leak of overwrite value {v2}"


class _MockLayerCache:
    def __init__(self, k: torch.Tensor, v: torch.Tensor, cumulative_length: int) -> None:
        self.keys = k
        self.values = v
        self.cumulative_length = cumulative_length


class _MockDynamicCache:
    def __init__(self, n_layers: int = 2, head_dim: int = 32) -> None:
        self.layers = [
            _MockLayerCache(
                torch.zeros(1, 1, 0, head_dim, dtype=torch.float32),
                torch.zeros(1, 1, 0, head_dim, dtype=torch.float32),
                0,
            )
            for _ in range(n_layers)
        ]

    def __len__(self) -> int:
        return len(self.layers)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return int(self.layers[layer_idx].cumulative_length)


class _MockTokenizer:
    eos_token_id = 1

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return 2 if tok_str in ("<end_of_turn>", "<turn|>") else -1

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts = ["<bos>"]
        for m in msgs:
            parts.append(f"<|turn>{m['role']}\n{m['content']}<turn|>\n")
        if add_generation_prompt:
            parts.append("<|turn>model\n")
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        # Compact deterministic token count (~1 token per 20 chars, min 2) for fast dry-run
        n = max(2, min(64, len(text) // 20))
        return {"input_ids": torch.full((1, n), 5, dtype=torch.long)}

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "覚えていません。"


class _MockModel:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(
            text_config=types.SimpleNamespace(
                sliding_window=32,
                layer_types=["sliding_attention", "full_attention"],
            )
        )
        self.model = types.SimpleNamespace(
            language_model=types.SimpleNamespace(layers=[object(), object()])
        )

    def eval(self) -> "_MockModel":
        return self

    def parameters(self):
        return []

    def __call__(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = True,
    ) -> Any:
        cache = _MockDynamicCache(n_layers=2, head_dim=32) if past_key_values is None else past_key_values
        seq_add = int(input_ids.shape[1])
        for i, layer in enumerate(cache.layers):
            add_k = torch.randn(1, 1, seq_add, 32, dtype=torch.float32)
            add_v = torch.randn(1, 1, seq_add, 32, dtype=torch.float32)
            k = torch.cat([layer.keys, add_k], dim=2)
            v = torch.cat([layer.values, add_v], dim=2)
            if i == 0 and k.shape[2] > 32:
                k = k[:, :, -32:, :]
                v = v[:, :, -32:, :]
            layer.keys = k
            layer.values = v
            layer.cumulative_length += seq_add
        logits = torch.zeros(1, seq_add, 16, dtype=torch.float32)
        logits[0, -1, 1] = 10.0  # Immediate EOS for ultra-fast generation
        return types.SimpleNamespace(logits=logits, past_key_values=cache)


def test_main_cpu_mock_dry_run(tmp_path: Path, monkeypatch: Any) -> None:
    """Execute main() end-to-end on CPU with a 2-layer mock model to catch wiring/KeyErrors before Colab."""
    attrs = ["drink", "food", "pet", "city", "hobby", "color"]
    facts = [
        {
            "idx": i,
            "name": f"人物{i:03d}",
            "attr": attrs[i % len(attrs)],
            "val": f"値{i:03d}",
            "context": f"人物{i:03d}の情報は値{i:03d}です。",
            "query": f"人物{i:03d}の情報は？",
            "natural_query": f"人物{i:03d}について教えて？",
        }
        for i in range(120)
    ]
    unrel = [
        {"id": f"u{i}", "name": f"人物{i:03d}", "query": f"人物{i:03d}の未登録属性は？"}
        for i in range(20)
    ]
    bench_file = tmp_path / "bench.json"
    out_file = tmp_path / "out.json"
    bench_file.write_text(json.dumps({"facts": facts, "unrelated": unrel}, ensure_ascii=False), encoding="utf-8")

    fake_tf = types.ModuleType("transformers")
    fake_tf.BitsAndBytesConfig = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _MockTokenizer())  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _MockModel())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "colab_kill_test_4_prompt_and_swa_eviction.py",
            "--bench-path",
            str(bench_file),
            "--out-json",
            str(out_file),
            "--chunk-size",
            "16",
            "--max-new",
            "2",
            "--max-new-casual",
            "2",
        ],
    )

    main()

    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert "scoped_prompt_only" in data["part_a_scoped_prompt_calibration"]
    assert "scoped_prompt_plus_fewshot" in data["part_a_scoped_prompt_calibration"]
    conds = data["part_b_live_chat_swa_eviction"]["conditions"]
    assert set(conds.keys()) == {
        "q8_0_before_live_chat",
        "q8_0_after_2k_live_chat",
        "bf16_after_2k_live_chat",
    }
