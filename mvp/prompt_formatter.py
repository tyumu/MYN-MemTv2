"""Application-layer prompt formatting for `<memory_state>` and `<memory_update>`.

Separated from `MemoryStore` (persistence) so storage has zero prompt/LLM coupling.
Strictly persona-free and tone-free: no roleplay instructions or fixed refusal phrases.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from mvp.ports import MemoryRecord

# Defense-in-depth: neutralize structural XML delimiters and Gemma 4 control tags inside
# stored memory text before embedding into system/user prompt blocks (Round 2 Suggestion S-1).
_MEMORY_TEXT_UNSAFE_RE = re.compile(
    r"</?(?:memory_state|memory_update|conversation_summary)\b[^>]*>"
    r"|<\|(?:turn|channel|think\||tool\|?|tool_call|tool_response|\"\|"
    r"|image\|?|audio\|?|video\|?)>"
    r"|<(?:turn|channel|tool|tool_call|tool_response|image|audio|video)\|>"
    r"|<(?:\|?eos|\|?bos|pad|mask|unk)>",
    re.IGNORECASE,
)


def sanitize_memory_block_text(text: str) -> str:
    """Neutralize XML block escape tags and Gemma 4 control tokens inside factual memory lines."""
    if "<" not in text:
        return text
    return _MEMORY_TEXT_UNSAFE_RE.sub(lambda m: "<\u200b" + m.group(0)[1:], text)


# Persona-free / tone-free structural constraint (no roleplay, no fixed refusal phrase).
SCOPED_SYS_RULES = (
    "<memory_state> および <memory_update> には既知の事実が記録されている。"
    "同一の人物・対象・属性について <memory_state> と <memory_update> の内容が異なる場合は、"
    "<memory_update> を最新の事実として優先すること。"
    "記録と矛盾する内容や、記載のない人物・属性を事実として捏造しないこと。"
    "記憶に依存しない話題はその制約を受けない。"
)


def format_base_system_prompt(
    base_facts: Sequence[MemoryRecord], *, extra_rules: str = ""
) -> str:
    """Render deterministic `<memory_state>` system prompt from active Base facts."""
    body = "\n".join(sanitize_memory_block_text(f.text) for f in base_facts)
    rules = SCOPED_SYS_RULES + (f"\n{extra_rules}" if extra_rules else "")
    return f"{rules}\n\n<memory_state>\n{body}\n</memory_state>"


def format_delta_update_message(
    delta_facts: Sequence[MemoryRecord], *, wave_label: str = "live"
) -> str:
    """Render active Delta facts as an appendable `<memory_update>` block."""
    if not delta_facts:
        return ""
    body = "\n".join(sanitize_memory_block_text(f.text) for f in delta_facts)
    return f'<memory_update wave="{wave_label}">\n{body}\n</memory_update>'


def compute_prompt_hash(system_prompt: str) -> str:
    """Compute canonical SHA-256 hex digest of a rendered system prompt."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
