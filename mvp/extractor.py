"""Asynchronous, minimal factual memory extractor (`ADD / DELETE / NONE` JSON only).

Design principles (Issue #21 / Round-3 4-Perspective Review):
  - Completely decoupled from dialogue generation and persona/tone.
  - Neutral curator writing ONLY to Layer 1 (`memories`, `layer="delta"` for ADD,
    `delete_fact()` for DELETE); NEVER reads or writes `internal_logs` or `instinct_state`.
  - Strict JSON-only output (`ADD`, `DELETE`, `NONE`) with defensive parsing and
    duplicate suppression to prevent memory bloat and hallucinated writes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from mvp.ports import LLMGateway, MemoryRecord, MemoryRepository

EXTRACTOR_SYSTEM_PROMPT = (
    "会話から永続化すべき具体的な事実のみを抽出し、JSONのみを返せ。説明文・挨拶は一切出力しないこと。\n"
    "許可される操作は ADD / DELETE / NONE のみ。\n"
    "- 雑談・挨拶・感想・仮定・AI自身の独白は抽出せず NONE とする。\n"
    "- 新しい事実や既存属性の上書き更新は ADD のみを出力し（DELETE は出さない）、entity・attr・value・簡潔な日本語の事実文 text を出力する。\n"
    "- ユーザーが明示的に撤回・削除を求めた既存の事実のみ DELETE とし、既存の fact_id を指定する。\n"
    '出力形式: {"ops": [{"op": "ADD", "entity": "対象", "attr": "属性", "value": "値", "text": "事実文"}]} '
    'または {"ops": [{"op": "DELETE", "fact_id": 1}]} '
    'または {"ops": [{"op": "NONE"}]}'
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ExtractionOp:
    """Single validated memory mutation operation."""

    op: str  # "ADD" | "DELETE" | "NONE"
    entity: str = ""
    attr: str = ""
    value: str = ""
    text: str = ""
    fact_id: int | None = None


@dataclass
class ExtractionReport:
    """Structured outcome of one extraction pass."""

    ops: list[ExtractionOp] = field(default_factory=list)
    added_ids: list[int] = field(default_factory=list)
    deleted_ids: list[int] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    raw_output: str = ""
    parse_error: str | None = None


def _extract_json_object(raw: str) -> dict[str, object]:
    """Parse a JSON object from raw LLM output, tolerating Markdown fences or wrapper text."""
    text = raw.strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No valid JSON object found in extractor output")


def parse_extraction_ops(raw: str) -> tuple[list[ExtractionOp], str | None]:
    """Parse and validate `ADD / DELETE / NONE` operations from raw LLM JSON output."""
    try:
        obj = _extract_json_object(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        return [], str(exc)

    raw_ops = obj.get("ops")
    if raw_ops is None:
        return [], "missing_ops_key"
    if not isinstance(raw_ops, list):
        return [], "ops_not_a_list"

    ops: list[ExtractionOp] = []
    for item in raw_ops:
        if not isinstance(item, dict):
            continue
        op_name = str(item.get("op", "")).strip().upper()
        if op_name == "NONE":
            ops.append(ExtractionOp(op="NONE"))
        elif op_name == "ADD":
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            ops.append(
                ExtractionOp(
                    op="ADD",
                    entity=str(item.get("entity", "")).strip(),
                    attr=str(item.get("attr", "")).strip(),
                    value=str(item.get("value", "")).strip(),
                    text=text,
                )
            )
        elif op_name == "DELETE":
            raw_id = item.get("fact_id")
            if isinstance(raw_id, bool) or raw_id is None:
                continue
            try:
                fid = int(raw_id)
            except (TypeError, ValueError):
                continue
            ops.append(ExtractionOp(op="DELETE", fact_id=fid))
    return ops, None


def format_extractor_user_prompt(
    user_text: str,
    assistant_text: str,
    existing_facts: Sequence[MemoryRecord],
) -> str:
    """Build compact input for the neutral curator (existing active facts + latest turn)."""
    if existing_facts:
        facts_block = "\n".join(f"[{f.id}] {f.text}" for f in existing_facts)
    else:
        facts_block = "(なし)"
    return (
        f"<existing_facts>\n{facts_block}\n</existing_facts>\n\n"
        f"<turn>\nuser: {user_text}\nassistant: {assistant_text}\n</turn>"
    )


class MemoryExtractor:
    """Minimal neutral curator extracting `ADD / DELETE / NONE` into `MemoryRepository`."""

    def __init__(
        self,
        repo: MemoryRepository,
        llm: LLMGateway,
        *,
        id_slot: int = 0,
        max_tokens: int = 256,
    ) -> None:
        self.repo = repo
        self.llm = llm
        self.id_slot = id_slot
        self.max_tokens = max_tokens

    def extract_and_apply(self, user_text: str, assistant_text: str = "") -> ExtractionReport:
        """Run one neutral extraction pass and apply validated ops to Layer 1 (`memories`)."""
        active_facts = self.repo.list_facts(active_only=True)
        messages = [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_extractor_user_prompt(user_text, assistant_text, active_facts),
            },
        ]
        res = self.llm.chat(
            messages,
            max_tokens=self.max_tokens,
            temperature=0.0,
            cache_prompt=False,
            id_slot=self.id_slot,
            enable_thinking=False,
        )
        ops, err = parse_extraction_ops(res.content)
        report = ExtractionReport(ops=ops, raw_output=res.content, parse_error=err)
        if err is not None:
            return report

        active_texts = {f.text.strip() for f in active_facts}
        active_triples = {
            (f.entity.strip(), f.attr.strip(), f.value.strip())
            for f in active_facts
            if f.entity.strip() and f.attr.strip() and f.value.strip()
        }
        active_ids = {f.id for f in active_facts}

        for op in ops:
            if op.op == "NONE":
                continue
            if op.op == "ADD":
                triple = (op.entity, op.attr, op.value)
                is_dup_text = op.text in active_texts
                is_dup_triple = (
                    bool(op.entity and op.attr and op.value) and triple in active_triples
                )
                if is_dup_text or is_dup_triple:
                    report.skipped.append(f"duplicate_add:{op.text}")
                    continue
                new_id = self.repo.add_fact(
                    op.text,
                    entity=op.entity,
                    attr=op.attr,
                    value=op.value,
                    layer="delta",
                )
                report.added_ids.append(new_id)
                active_texts.add(op.text)
                if op.entity and op.attr and op.value:
                    active_triples.add(triple)
                active_ids.add(new_id)
            elif op.op == "DELETE":
                if op.fact_id is None or op.fact_id not in active_ids:
                    report.skipped.append(f"unknown_delete_id:{op.fact_id}")
                    continue
                if self.repo.delete_fact(op.fact_id):
                    report.deleted_ids.append(op.fact_id)
                    active_ids.discard(op.fact_id)

        return report
