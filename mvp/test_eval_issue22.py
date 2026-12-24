"""CPU unit tests for Issue #22 ExLlamaV3 steering hook and stress dataset logic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mvp.eval_issue22_exl3_rtx3060 import (
    LONG_EPISODES,
    TWO_HOP_PAIRS,
    SteeringController,
    apply_steering_tensor,
    build_gemma4_prompt,
    build_high_interference_decoy_turns,
    build_stress_base_store,
    clean_gemma4_output,
    compute_exact_agreement,
    summarize_tone_metrics,
)
from mvp.memory_store import MemoryStore
from mvp.prompt_formatter import format_base_system_prompt


class _FakeTensor:
    """Minimal tensor double so steering hook tests run without torch installed."""

    def __init__(self, data: list[list[list[float]]]) -> None:
        self.data = data
        self.shape = (len(data), len(data[0]), len(data[0][0]))
        self.device = "cpu"
        self.dtype = float

    def __add__(self, other: Any) -> _FakeTensor:
        if isinstance(other, _FakeTensor):
            # Broadcast [1, 1, D] onto [1, S, D]
            out = []
            for b in range(self.shape[0]):
                ob = []
                for s in range(self.shape[1]):
                    os_idx = 0 if other.shape[1] == 1 else s
                    ob.append([self.data[b][s][d] + other.data[0][os_idx][d] for d in range(self.shape[2])])
                out.append(ob)
            return _FakeTensor(out)
        raise TypeError(type(other))


def test_steering_hook_modes_without_torch() -> None:
    vec = _FakeTensor([[[1.0, 2.0, 3.0]]])
    hidden_prefill = _FakeTensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    hidden_decode = _FakeTensor([[[0.0, 0.0, 0.0]]])

    # Mode: decode_only skips prefill, injects decode
    ctrl = SteeringController()
    ctrl.configure(mode="decode_only", layer_vecs={24: vec}, base_token_end=100)
    out_p = apply_steering_tensor(hidden_prefill, 24, {"prefill": True}, ctrl, track_layer=24)
    out_d = apply_steering_tensor(hidden_decode, 24, {}, ctrl, track_layer=24)
    assert out_p.data == hidden_prefill.data
    assert out_d.data == [[[1.0, 2.0, 3.0]]]
    assert ctrl.prefill_injected_tokens == 0
    assert ctrl.decode_injected_tokens == 1

    # Mode: all injects both prefill and decode
    ctrl.reset_counters()
    ctrl.configure(mode="all", layer_vecs={24: vec}, base_token_end=100)
    out_p2 = apply_steering_tensor(hidden_prefill, 24, {"prefill": True}, ctrl, track_layer=24)
    assert out_p2.data[0][0] == [1.0, 2.0, 3.0]
    assert out_p2.data[0][2] == [1.0, 2.0, 3.0]
    assert ctrl.prefill_injected_tokens == 3

    # Mode: off injects nothing
    ctrl.reset_counters()
    ctrl.configure(mode="off", layer_vecs={24: vec}, base_token_end=100)
    out_d_off = apply_steering_tensor(hidden_decode, 24, {}, ctrl, track_layer=24)
    assert out_d_off.data == hidden_decode.data
    assert ctrl.decode_injected_tokens == 0


def test_gemma4_prompt_and_cleaning() -> None:
    p = build_gemma4_prompt(
        [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ]
    )
    assert p.startswith("<|turn>system\nSYS<turn|>\n")
    assert "<|turn>model\n<|channel>thought\n<channel|>A1<turn|>\n" in p
    assert p.endswith("<|turn>model\n<|channel>thought\n<channel|>")

    assert clean_gemma4_output("<|channel>thought\n思考<channel|>白桃ティーです。<turn|>") == "白桃ティーです。"


def test_stress_base_store_and_decoys(tmp_path: Path) -> None:
    bench_path = Path(__file__).resolve().parent.parent / "data" / "scaling_bench.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    base_facts = bench["facts"][:100]

    store = MemoryStore(tmp_path / "stress.db")
    try:
        build_stress_base_store(store, base_facts)
        facts = store.list_facts(layer="base", active_only=True)
        prompt = format_base_system_prompt(facts)
        # Verify Head-to-Tail separation of 2-hop pairs
        for pair in TWO_HOP_PAIRS:
            idx1 = prompt.index(pair["hop1"])
            idx2 = prompt.index(pair["hop2"])
            assert idx1 < idx2
            assert (idx2 - idx1) > 2000
        for ep in LONG_EPISODES:
            assert ep["text"] in prompt
    finally:
        store.close()

    decoys = build_high_interference_decoy_turns(base_facts)
    assert len(decoys) == 5
    joined = "\n".join(u + a for u, a in decoys)
    assert "黒烏龍茶" in joined
    assert "喫茶ルノワール" in joined


def test_tone_and_agreement_metrics() -> None:
    a = [{"id": "1", "pred": "……すみません、遅いですよ。"}, {"id": "2", "pred": "はい！頑張ります！"}]
    b = [{"id": "1", "pred": "……すみません、遅いですよ。"}, {"id": "2", "pred": "ええ、やりますよ。"}]
    tm = summarize_tone_metrics(a)
    assert tm["n"] == 2
    assert tm["polite_rate"] == 1.0
    assert tm["ellipsis_rate"] == 0.5
    assert tm["exclam_rate"] == 0.5

    ag = compute_exact_agreement(a, b)
    assert ag["exact_match_rate"] == 0.5
    assert 0.0 < ag["mean_char_jaccard"] < 1.0


def test_suffix_and_decode_boundary_mask_with_torch() -> None:
    try:
        import torch
    except ImportError:
        return
    vec = torch.tensor([[[1.0, 2.0, 3.0]]], dtype=torch.float32)
    hidden = torch.zeros((1, 4, 3), dtype=torch.float32)
    ctrl = SteeringController()
    ctrl.configure(mode="suffix_and_decode", layer_vecs={24: vec}, base_token_end=100)
    # Positions [98, 99, 100, 101]: first 2 tokens inside Base must remain 0, last 2 get +vec
    out = apply_steering_tensor(
        hidden,
        24,
        {"prefill": True, "positions": torch.tensor([98, 99, 100, 101])},
        ctrl,
        track_layer=24,
    )
    assert torch.allclose(out[0, :2], torch.zeros((2, 3)))
    assert torch.allclose(out[0, 2:], torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))
    assert ctrl.prefill_injected_tokens == 2

