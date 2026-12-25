"""Asynchronous, minimal factual memory extractor (`ADD / DELETE / NONE` JSON only).

Design principles (Issue #21 + Round-3 Review + Round 1 Carbon Audit C-2, C-3, W-1, W-4, S-4):
  - Completely decoupled from dialogue generation and persona/tone.
  - Colorless fact rule: `text` must contain ONLY objective facts with ZERO emotion adjectives.
  - Exposes `(entity, attr)` on every candidate fact and supports `overwrites_fact_id` so
    overwrites reuse existing keys and supersede old rows cleanly on `compact()`.
  - Reserved slot allocation in `select_candidate_facts` (recent Deltas + lexical matches +
    semantic hits within `<= 1,024 tok` budget) so retractions never get starved.
  - Runs strictly neutral (`steering_axes=None, enable_lora=False, cache_prompt=False`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mvp.affect_engine import (
    DEFAULT_DOC_SIM_CEIL,
    DEFAULT_DOC_SIM_FLOOR,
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
    "- text には感情形容詞（悲しい・嬉しい・怒った・楽しい等）や主観的評価を含めず、客観的な事実のみを無色で簡潔に記述すること。\n"
    "- 新しい事実や既存属性の上書き更新は ADD のみを出力し（DELETE は出さない）、entity・attr・value・無色の事実文 text を出力する。\n"
    "- <existing_facts> にある既存事実を更新・上書きする場合は、既存の entity と attr をそのまま再利用し、可能なら overwrites_fact_id に元IDを指定すること。\n"
    "- ユーザーが明示的に撤回・削除を求めた既存の事実のみ DELETE とし、既存の fact_id を指定する。\n"
    '出力形式: {"ops": [{"op": "ADD", "entity": "対象", "attr": "属性", "value": "値", "text": "無色の事実文", "overwrites_fact_id": null}]} '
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
    overwrites_fact_id: int | None = None


@dataclass
class ExtractionReport:
    """Structured outcome of one extraction pass."""

    ops: list[ExtractionOp] = field(default_factory=list)
    added_ids: list[int] = field(default_factory=list)
    deleted_ids: list[int] = field(default_factory=list)
    superseded_ids: list[int] = field(default_factory=list)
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


def _parse_optional_int(raw_val: object) -> int | None:
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    try:
        return int(raw_val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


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
                    overwrites_fact_id=_parse_optional_int(item.get("overwrites_fact_id")),
                )
            )
        elif op_name == "DELETE":
            fid = _parse_optional_int(item.get("fact_id"))
            if fid is None:
                continue
            ops.append(ExtractionOp(op="DELETE", fact_id=fid))
    return ops, None


def format_extractor_user_prompt(
    user_text: str,
    assistant_text: str,
    existing_facts: Sequence[MemoryRecord],
) -> str:
    """Build compact curator input exposing `(entity, attr)` on every candidate (Carbon Audit C-3)."""
    if existing_facts:
        facts_block = "\n".join(
            f"[{f.id}] (entity={f.entity or '-'}, attr={f.attr or '-'}) {f.text}"
            for f in existing_facts
        )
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
        recent_delta_quota: int = 3,
        lexical_quota: int = 3,
        inherit_affect_on_overwrite: bool = True,
    ) -> None:
        self.repo = repo
        self.llm = llm
        self.embedder = embedder
        self.id_slot = id_slot
        self.max_tokens = max_tokens
        self.max_candidate_facts = max_candidate_facts
        self.max_existing_chars = max_existing_chars
        self.recent_delta_quota = recent_delta_quota
        self.lexical_quota = lexical_quota
        self.inherit_affect_on_overwrite = bool(inherit_affect_on_overwrite)

    def ensure_embeddings_indexed(
        self, active_facts: Sequence[MemoryRecord] | None = None
    ) -> int:
        """Backfill missing embeddings on CPU (call BEFORE acquiring GPU lock: Carbon Audit W-1)."""
        if self.embedder is None:
            return 0
        self.repo.ensure_embedding_metadata(self.embedder.model_name, self.embedder.dim)
        facts = active_facts if active_facts is not None else self.repo.list_facts(active_only=True)
        missing = [f for f in facts if not f.has_embedding]
        if not missing:
            return 0
        vecs = self.embedder.encode_documents([(f.entity, f.text) for f in missing])
        for rec, vec in zip(missing, vecs):
            self.repo.update_fact_embedding(rec.id, vec)
        return len(missing)

    def select_candidate_facts(
        self,
        active_facts: Sequence[MemoryRecord],
        user_text: str,
        assistant_text: str = "",
        *,
        backfill_embeddings: bool = True,
    ) -> list[MemoryRecord]:
        """Select a compact, high-relevance subset (`<= max_existing_chars`) with reserved quotas.

        Carbon Audit C-1 & W-1 fix:
          1. Reserve up to `recent_delta_quota` slots for newest Delta facts (catches deictic
             retractions like "さっき言った件やっぱり忘れて").
          2. Reserve up to `lexical_quota` slots for exact entity/value/bigram matches.
          3. Fill remaining slots up to `max_candidate_facts` via EmbeddingGemma 2 semantic
             retrieval using `user_text` as primary query (not diluted by long assistant replies).
        """
        if not active_facts:
            return []
        primary_query = user_text.strip() or assistant_text.strip()
        by_id = {f.id: f for f in active_facts}
        ordered_ids: list[int] = []
        seen: set[int] = set()

        def _push(fid: int) -> bool:
            if fid in by_id and fid not in seen:
                seen.add(fid)
                ordered_ids.append(fid)
                return True
            return False

        # 1. Reserved quota: newest active Delta facts (for immediate overwrite/retraction)
        delta_added = 0
        for rec in reversed(active_facts):
            if delta_added >= self.recent_delta_quota:
                break
            if rec.layer == "delta" and _push(rec.id):
                delta_added += 1

        # 2. Reserved quota: direct entity/value & lexical bigram hits
        lex_scored = sorted(
            ((_lexical_overlap_score(primary_query, r), r) for r in active_facts),
            key=lambda item: item[0],
            reverse=True,
        )
        lex_added = 0
        for score, rec in lex_scored:
            if lex_added >= self.lexical_quota:
                break
            if score > 0.05 and _push(rec.id):
                lex_added += 1

        # 3. Remaining quota: EmbeddingGemma 2 semantic retrieval on `user_text`
        if self.embedder is not None:
            if backfill_embeddings:
                self.ensure_embeddings_indexed(active_facts)
            q_emb = self.embedder.encode_query(primary_query)
            sem_hits = self.repo.search_similar_facts(
                q_emb, top_k=self.max_candidate_facts, min_activation=0.0
            )
            for rec, _sim, _act in sem_hits:
                _push(rec.id)

        # 4. Backfill remaining slots with lexical/recency if embedder absent or sparse
        for _score, rec in lex_scored:
            if len(ordered_ids) >= self.max_candidate_facts:
                break
            _push(rec.id)

        # Enforce both item count and character budget (`<= ~1,024 tok` total prompt)
        selected: list[MemoryRecord] = []
        total_chars = 0
        for fid in ordered_ids:
            if len(selected) >= self.max_candidate_facts:
                break
            rec = by_id[fid]
            line_len = len(f"[{rec.id}] (entity={rec.entity or '-'}, attr={rec.attr or '-'}) {rec.text}\n")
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
        pre_indexed: bool = False,
    ) -> ExtractionReport:
        """Run one neutral extraction pass and apply validated ops to Layer 1 (`memories`)."""
        active_facts = self.repo.list_facts(active_only=True)
        candidates = self.select_candidate_facts(
            active_facts,
            user_text,
            assistant_text,
            backfill_embeddings=not pre_indexed,
        )
        user_prompt = format_extractor_user_prompt(user_text, assistant_text, candidates)
        messages = [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        res = self.llm.chat(
            messages,
            max_tokens=self.max_tokens,
            temperature=0.0,
            cache_prompt=False,
            id_slot=self.id_slot,
            enable_thinking=False,
            steering_axes=None,
            steer_from_message_idx=None,
            enable_lora=False,
        )
        ops, err = parse_extraction_ops(res.content)
        report = ExtractionReport(
            ops=ops,
            raw_output=res.content,
            parse_error=err,
            candidate_fact_count=len(candidates),
            candidate_chars=sum(
                len(f"[{c.id}] (entity={c.entity or '-'}, attr={c.attr or '-'}) {c.text}\n")
                for c in candidates
            ),
        )
        if err is not None:
            return report

        by_id = {f.id: f for f in active_facts}
        active_texts = {f.text.strip() for f in active_facts}
        active_triples = {
            (f.entity.strip(), f.attr.strip(), f.value.strip())
            for f in active_facts
            if f.entity.strip() and f.attr.strip() and f.value.strip()
        }
        active_ea_values: dict[tuple[str, str], set[str]] = {}
        active_ea_latest: dict[tuple[str, str], MemoryRecord] = {}
        for f in active_facts:
            if f.entity.strip() and f.attr.strip():
                key_ea = (f.entity.strip(), f.attr.strip())
                active_ea_values.setdefault(key_ea, set()).add(f.value.strip())
                prev_latest = active_ea_latest.get(key_ea)
                if prev_latest is None or f.id > prev_latest.id:
                    active_ea_latest[key_ea] = f
        active_ids = set(by_id.keys())

        arousal = compute_affective_arousal(current_axes, ema_axes=ema_axes)
        clean_affect = filter_affective_axes(current_axes)
        doc_floor = (
            self.embedder.calibration.doc_sim_floor
            if self.embedder is not None
            else DEFAULT_DOC_SIM_FLOOR
        )
        doc_ceil = (
            self.embedder.calibration.doc_sim_ceil
            if self.embedder is not None
            else DEFAULT_DOC_SIM_CEIL
        )

        for op in ops:
            if op.op == "NONE":
                continue
            if op.op == "ADD":
                entity = op.entity.strip()
                attr = op.attr.strip()
                value = op.value.strip()
                text = op.text.strip()

                # Carbon Audit C-3: if overwrites_fact_id is provided, canonicalize (entity, attr)
                # to the superseded record's key so `compact()` never leaves conflicting duplicates.
                overwrite_target = (
                    by_id.get(op.overwrites_fact_id)
                    if op.overwrites_fact_id is not None and op.overwrites_fact_id in active_ids
                    else None
                )
                if overwrite_target is not None:
                    if overwrite_target.entity:
                        entity = overwrite_target.entity
                    if overwrite_target.attr:
                        attr = overwrite_target.attr

                triple = (entity, attr, value)
                is_dup_text = text in active_texts
                is_dup_triple = bool(entity and attr and value) and triple in active_triples
                if is_dup_text or is_dup_triple:
                    report.skipped.append(f"duplicate_add:{text}")
                    continue

                is_contradiction = overwrite_target is not None
                if entity and attr:
                    prev_vals = active_ea_values.get((entity, attr), set())
                    if prev_vals and value not in prev_vals:
                        is_contradiction = True

                emb_vec: list[float] | None = None
                max_cos_sim: float | None = None
                if self.embedder is not None:
                    emb_vec = self.embedder.encode_document(text, title=entity)
                    nn = self.repo.search_similar_facts(emb_vec, top_k=1, min_activation=0.0)
                    if nn:
                        max_cos_sim = nn[0][1]

                surprise = compute_embedding_surprise(
                    max_cos_sim,
                    is_contradiction=is_contradiction,
                    sim_floor=doc_floor,
                    sim_ceil=doc_ceil,
                )
                vividness = compute_vividness(arousal, surprise)

                # Preserve affective afterglow attached to the overwritten fact when the
                # correction turn does not override those axes (prevents losing memory tone
                # on neutral attribute corrections like time/location updates).
                affect_to_store = dict(clean_affect)
                if self.inherit_affect_on_overwrite:
                    affect_source = overwrite_target
                    if affect_source is None and entity and attr:
                        affect_source = active_ea_latest.get((entity, attr))
                    if affect_source is not None and affect_source.affect_axes:
                        merged_aff = affect_source.affect_dict()
                        merged_aff.update(clean_affect)
                        affect_to_store = filter_affective_axes(merged_aff)

                new_id = self.repo.add_fact(
                    text,
                    entity=entity,
                    attr=attr,
                    value=value,
                    layer="delta",
                    vividness=vividness,
                    affect_axes=affect_to_store,
                    embedding=emb_vec,
                )
                report.added_ids.append(new_id)
                if overwrite_target is not None:
                    if self.repo.supersede_fact(overwrite_target.id):
                        report.superseded_ids.append(overwrite_target.id)
                        active_ids.discard(overwrite_target.id)

                active_texts.add(text)
                if entity and attr and value:
                    active_triples.add(triple)
                    active_ea_values.setdefault((entity, attr), set()).add(value)
                    active_ea_latest[(entity, attr)] = MemoryRecord(
                        id=new_id,
                        entity=entity,
                        attr=attr,
                        value=value,
                        text=text,
                        layer="delta",
                        status="active",
                        vividness=vividness,
                        strength=vividness,
                        affect_axes=tuple(sorted(affect_to_store.items())),
                        has_embedding=emb_vec is not None,
                    )
                active_ids.add(new_id)
            elif op.op == "DELETE":
                if op.fact_id is None or op.fact_id not in active_ids:
                    report.skipped.append(f"unknown_delete_id:{op.fact_id}")
                    continue
                if self.repo.delete_fact(op.fact_id):
                    report.deleted_ids.append(op.fact_id)
                    active_ids.discard(op.fact_id)

        return report
