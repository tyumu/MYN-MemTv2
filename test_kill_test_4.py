"""Unit tests for Kill Test 4 (Scoped Prompt Calibration & Post-Delta Live-Chat SWA Eviction)."""

from __future__ import annotations

from colab_kill_test_1_swa_bench import OVERWRITE_POOL
from colab_kill_test_4_prompt_and_swa_eviction import (
    LIVE_CHAT_TURNS,
    SCOPED_FEWSHOT_BLOCK,
    SCOPED_SYS_RULES,
    build_delta_update_message,
    build_memory_system_prompt,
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
    # Must be rich enough in Japanese text to easily exceed W=1024 tokens (~2,000+ tokens)
    assert len(joined) >= 2500
    # Ensure zero collision with overwrite pool values
    for pairs in OVERWRITE_POOL.values():
        for v1, v2 in pairs:
            assert v1 not in joined, f"Unexpected leak of overwrite value {v1}"
            assert v2 not in joined, f"Unexpected leak of overwrite value {v2}"
