"""Asynchronous, minimal factual memory extractor (`ADD / DELETE / NONE` JSON only).

Design principles (Issue #21 + Round-3 Review + Carbon Audit C-1 / W-2):
  - Completely decoupled from dialogue generation and persona/tone.
  - Neutral curator writing ONLY to Layer 1 (`memories`, `layer="delta"` for ADD,
    `delete_fact()` for DELETE); NEVER reads or writes `internal_logs` or `instinct_state`.
  - Candidate fact filtering (`<= 1,024 tok` budget via EmbeddingGemma 2 semantic search +
    entity/recent fallback) so background extraction NEVER evicts active 9k chat Prefix KV.
  - Runs with `steering_axes=None, enable_lora=False, cache_prompt=False` so persona LoRAs
    and steering never contaminate factual JSON extraction.
  - Computes non-text vividness V_e (affective arousal x embedding surprise, physiological axes
    excluded) and persists affective-only afterglow + embedding on each ADD.
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mvp.affect_engine import (
    compute_affective_arousal,
    compute_embedding_surprise,
    compute_vividness,
    filter_affective_axes,
)
from mvp.ports import EmbeddingProvider, LLMGateway, MemoryRecord, MemoryRepository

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
    candidate_fact_count: int = 0
    candidate_chars: int = 0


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
    """Build compact input for the neutral curator (filtered candidate facts + latest turn)."""
    if existing_facts:
        facts_block = "\n".join(f"[{f.id}] {f.text}" for f in existing_facts)
    else:
        facts_block = "(なし)"
    return (
        f"<existing_facts>\n{facts_block}\n</existing_facts>\n\n"
        f"<turn>\nuser: {user_text}\nassistant: {assistant_text}\n</turn>"
    )


def _char_bigrams(text: str) -> set[str]:
    clean = re.sub(r"\s+", "", text.lower())
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _lexical_overlap_score(query: str, rec: MemoryRecord) -> float:
    q_bg = _char_bigrams(query)
    r_bg = _char_bigrams(f"{rec.entity} {rec.value} {rec.text}")
    if not q_bg or not r_bg:
        return 0.0
    score = len(q_bg & r_bg) / len(q_bg | r_bg)
    if rec.entity and rec.entity in query:
        score += 0.5
    if rec.value and rec.value in query:
        score += 0.3
    return score


def _call_llm_neutral(
    llm: LLMGateway,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    id_slot: int,
) -> Any:
    """Invoke `llm.chat` with steering/LoRA disabled when the gateway supports those kwargs."""
    sig = inspect.signature(llm.chat)
    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": False,
        "id_slot": id_slot,
        "enable_thinking": False,
    }
    if "steering_axes" in sig.parameters:
        kwargs["steering_axes"] = None
    if "enable_lora" in sig.parameters:
        kwargs["enable_lora"] = False
    return llm.chat(messages, **kwargs)


class MemoryExtractor:
    """Minimal neutral curator extracting `ADD / DELETE / NONE` into `MemoryRepository`."""

    def __init__(
        self,
        repo: MemoryRepository,
        llm: LLMGateway,
        *,
        embedder: EmbeddingProvider | None = None,
        id_slot: int = 0,
        max_tokens: int = 256,
        max_candidate_facts: int = 12,
        max_existing_chars: int = 1200,
    ) -> None:
        self.repo = repo
        self.llm = llm
        self.embedder = embedder
        self.id_slot = id_slot
        self.max_tokens = max_tokens
        self.max_candidate_facts = max_candidate_facts
        self.max_existing_chars = max_existing_chars

    def _ensure_embeddings_indexed(self, active_facts: Sequence[MemoryRecord]) -> None:
        """Lazily backfill missing embeddings on active facts when an embedder is configured."""
        if self.embedder is None:
            return
        missing = [f for f in active_facts if not f.has_embedding]
        if not missing:
            return
        vecs = self.embedder.encode_documents([(f.entity, f.text) for f in missing])
        for rec, vec in zip(missing, vecs):
            self.repo.update_fact_embedding(rec.id, vec)

    def select_candidate_facts(
        self,
        active_facts: Sequence[MemoryRecord],
        user_text: str,
        assistant_text: str = "",
    ) -> list[MemoryRecord]:
        """Select a compact, high-relevance subset of active facts (`<= max_existing_chars`).

        Prevents Carbon Audit C-1: passing all 200+ Base facts (~5k tok) into the background
        extractor would overflow the ~2.5k free pages and evict active 9k chat Prefix KV.
        """
        if not active_facts:
            return []
        query = f"{user_text}\n{assistant_text}".strip()
        by_id = {f.id: f for f in active_facts}
        ordered_ids: list[int] = []
        seen: set[int] = set()

        def _push(fid: int) -> None:
            if fid in by_id and fid not in seen:
                seen.add(fid)
                ordered_ids.append(fid)

        # 1. Semantic retrieval via EmbeddingGemma 2 (or configured EmbeddingProvider)
        if self.embedder is not None:
            self._ensure_embeddings_indexed(active_facts)
            q_emb = self.embedder.encode_query(query)
            sem_hits = self.repo.search_similar_facts(
                q_emb, top_k=self.max_candidate_facts, min_activation=0.0
            )
            for rec, _sim, _act in sem_hits:
                _push(rec.id)

        # 2. Direct entity/value match & lexical overlap fallback (also catches exact retractions)
        lex_ranked = sorted(
            active_facts,
            key=lambda r: _lexical_overlap_score(query, r),
            reverse=True,
        )
        for rec in lex_ranked[: self.max_candidate_facts]:
            if _lexical_overlap_score(query, rec) > 0.05 or self.embedder is None:
                _push(rec.id)

        # 3. Always include a few most recent Delta facts for immediate overwrite/retraction context
        recent_deltas = [f for f in reversed(active_facts) if f.layer == "delta"][:4]
        for rec in recent_deltas:
            _push(rec.id)

        # Enforce both item count and character budget (`<= ~1,024 tok` total prompt)
        selected: list[MemoryRecord] = []
        total_chars = 0
        for fid in ordered_ids:
            if len(selected) >= self.max_candidate_facts:
                break
            rec = by_id[fid]
            line_len = len(f"[{rec.id}] {rec.text}\n")
            if selected and (total_chars + line_len > self.max_existing_chars):
                continue
            selected.append(rec)
            total_chars += line_len

        selected.sort(key=lambda r: r.id)
        return selected

    def extract_and_apply(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        current_axes: Mapping[str, float] | None = None,
        ema_axes: Mapping[str, float] | None = None,
    ) -> ExtractionReport:
        """Run one neutral extraction pass and apply validated ops to Layer 1 (`memories`)."""
        active_facts = self.repo.list_facts(active_only=True)
        candidates = self.select_candidate_facts(active_facts, user_text, assistant_text)
        user_prompt = format_extractor_user_prompt(user_text, assistant_text, candidates)
        messages = [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        res = _call_llm_neutral(
            self.llm,
            messages,
            max_tokens=self.max_tokens,
            id_slot=self.id_slot,
        )
        ops, err = parse_extraction_ops(res.content)
        report = ExtractionReport(
            ops=ops,
            raw_output=res.content,
            parse_error=err,
            candidate_fact_count=len(candidates),
            candidate_chars=sum(len(f"[{c.id}] {c.text}\n") for c in candidates),
        )
        if err is not None:
            return report

        active_texts = {f.text.strip() for f in active_facts}
        active_triples = {
            (f.entity.strip(), f.attr.strip(), f.value.strip())
            for f in active_facts
            if f.entity.strip() and f.attr.strip() and f.value.strip()
        }
        active_ea_values: dict[tuple[str, str], set[str]] = {}
        for f in active_facts:
            if f.entity.strip() and f.attr.strip():
                active_ea_values.setdefault((f.entity.strip(), f.attr.strip()), set()).add(
                    f.value.strip()
                )
        active_ids = {f.id for f in active_facts}

        # Affective arousal A_e (physiological axes strictly excluded)
        arousal = compute_affective_arousal(current_axes, ema_axes=ema_axes)
        clean_affect = filter_affective_axes(current_axes)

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

                is_contradiction = False
                if op.entity and op.attr:
                    prev_vals = active_ea_values.get((op.entity, op.attr), set())
                    if prev_vals and op.value not in prev_vals:
                        is_contradiction = True

                emb_vec: list[float] | None = None
                max_cos_sim: float | None = None
                if self.embedder is not None:
                    emb_vec = self.embedder.encode_document(op.text, title=op.entity)
                    nn = self.repo.search_similar_facts(emb_vec, top_k=1, min_activation=0.0)
                    if nn:
                        max_cos_sim = nn[0][1]

                surprise = compute_embedding_surprise(
                    max_cos_sim, is_contradiction=is_contradiction
                )
                vividness = compute_vividness(arousal, surprise)

                new_id = self.repo.add_fact(
                    op.text,
                    entity=op.entity,
                    attr=op.attr,
                    value=op.value,
                    layer="delta",
                    vividness=vividness,
                    affect_axes=clean_affect,
                    embedding=emb_vec,
                )
                report.added_ids.append(new_id)
                active_texts.add(op.text)
                if op.entity and op.attr and op.value:
                    active_triples.add(triple)
                    active_ea_values.setdefault((op.entity, op.attr), set()).add(op.value)
                active_ids.add(new_id)
            elif op.op == "DELETE":
                if op.fact_id is None or op.fact_id not in active_ids:
                    report.skipped.append(f"unknown_delete_id:{op.fact_id}")
                    continue
                if self.repo.delete_fact(op.fact_id):
                    report.deleted_ids.append(op.fact_id)
                    active_ids.discard(op.fact_id)

        return report
