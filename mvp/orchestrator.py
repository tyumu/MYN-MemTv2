"""Session orchestrator: priority locking, fixed-epoch Base, silent afterglow, and non-destructive maintenance.

Carbon Audit Round 1 fixes integrated:
  - C-1: Base `<memory_state>` Prefill runs with `enable_lora=True, steering_axes=None`
         (matching chat weight space so Paged KV is never mixed across LoRA vs base weights).
  - C-2: Default similarity thresholds inherit directly from `embedder.calibration` (or
         real EmbeddingGemma 2 calibrated defaults `0.74 / 0.90 / 0.76`).
  - C-4: Summary excludes `<memory_update>`, `<conversation_summary>`, and pending-deleted
         terms so deleted/overwritten facts never zombie-resurrect. `_reseed_session_locked()`
         also compacts superseded deltas before refreshing Base.
  - W-1: `enqueue_extraction()` backfills missing embeddings on CPU BEFORE acquiring the GPU lock.
  - W-2: Proactive `soft_token_limit` check includes estimated incoming turn + delta + max_tokens,
         caps summary input to `<= 1,600 chars`, and pairs every `<conversation_summary>` /
         `<memory_update>` with a neutral assistant ack so consecutive `user` roles NEVER occur.
  - W-5: Tracks live affective `ema_axes` across turns (`kappa_shift` active) and limits
         rehearsal/reconsolidation to top-2 high-confidence hits weighted by `w_sim`.
  - S-4: Zero `inspect.signature` / `hasattr` reflection hacks — strict Protocol calls only.
"""

from __future__ import annotations

import heapq
import itertools
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from enum import IntEnum
from typing import TypeVar

from mvp.affect_engine import (
    DEFAULT_AFTERGLOW_SIM_CEIL,
    DEFAULT_AFTERGLOW_SIM_FLOOR,
    DEFAULT_FORGET_TAU,
    DEFAULT_REHEARSAL_SIM_THRESHOLD,
    calibrate_similarity,
    compose_turn_steering,
    compute_affective_arousal,
    synthesize_afterglow,
    update_ema_axes,
)
from mvp.extractor import ExtractionReport, MemoryExtractor
from mvp.ports import (
    ChatResult,
    EmbeddingProvider,
    LLMGateway,
    MemoryRecord,
    MemoryRepository,
    RuntimeFingerprint,
    SlotManifest,
)
from mvp.prompt_formatter import (
    compute_prompt_hash,
    format_base_system_prompt,
    format_delta_update_message,
)
from mvp.slot_manager import SlotManifestManager

T = TypeVar("T")

_SUMMARY_SYSTEM_PROMPT = (
    "以下の会話履歴について、進行中の話題の流れだけを3行以内の日本語で簡潔に要約してください。"
    "削除・撤回・訂正された旧事実や具体的な番号・暗証番号などの記憶値は要約に含めないこと。"
)
_NEUTRAL_ACK = "了解しました。"


def _estimate_tokens(text: str) -> int:
    """Conservative upper-bound token estimate for Japanese/English text (~1 tok/char)."""
    return len(text)


class JobPriority(IntEnum):
    """Strict single-GPU slot scheduling order: USER_CHAT > BASE_REBUILD > BACKGROUND."""

    USER_CHAT = 0
    BASE_REBUILD = 1
    BACKGROUND = 2


class SingleSlotScheduler:
    """Thread-safe priority lock for single-GPU inference (`-np 1` or ExLlamaV3 batch=1)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self._seq = itertools.count()
        self._waiters: list[tuple[int, int, threading.Event]] = []
        self._user_chat_pending = 0

    @property
    def has_pending_user_chat(self) -> bool:
        with self._cond:
            return self._user_chat_pending > 0

    def run(self, priority: JobPriority, fn: Callable[[], T]) -> T:
        """Execute `fn` exclusively on the single GPU slot, respecting priority order."""
        with self._cond:
            if priority == JobPriority.USER_CHAT:
                self._user_chat_pending += 1
            if not self._busy and not self._waiters:
                self._busy = True
            else:
                ev = threading.Event()
                entry = (int(priority), next(self._seq), ev)
                heapq.heappush(self._waiters, entry)
                while True:
                    if not self._busy and self._waiters and self._waiters[0][2] is ev:
                        heapq.heappop(self._waiters)
                        self._busy = True
                        break
                    self._cond.wait()

        try:
            return fn()
        finally:
            with self._cond:
                if priority == JobPriority.USER_CHAT:
                    self._user_chat_pending -= 1
                self._busy = False
                self._cond.notify_all()


class SessionOrchestrator:
    """Coordinates MemoryRepository, LLMGateway, optional SlotManifestManager, and EmbeddingProvider."""

    def __init__(
        self,
        repo: MemoryRepository,
        llm: LLMGateway,
        slot_manager: SlotManifestManager | None,
        fingerprint: RuntimeFingerprint,
        *,
        embedder: EmbeddingProvider | None = None,
        slot_filename: str = "base_state.bin",
        id_slot: int = 0,
        soft_token_limit: int = 9500,
        activation_threshold: float = DEFAULT_FORGET_TAU,
        afterglow_sim_floor: float | None = None,
        afterglow_sim_ceil: float | None = None,
        afterglow_gain: float = 0.85,
        rehearsal_sim_threshold: float | None = None,
        max_rehearsal_hits: int = 2,
        max_summary_input_chars: int = 1600,
        ema_alpha: float = 0.30,
        base_max_facts: int | None = 200,
        base_max_chars: int | None = 6000,
    ) -> None:
        if soft_token_limit >= fingerprint.n_ctx:
            raise ValueError("soft_token_limit must be strictly smaller than n_ctx")
        self.repo = repo
        self.llm = llm
        self.slot_manager = slot_manager
        self.fingerprint = fingerprint
        self.embedder = embedder
        self.slot_filename = slot_filename
        self.id_slot = id_slot
        self.soft_token_limit = soft_token_limit
        self.activation_threshold = activation_threshold

        # Carbon Audit C-2: inherit calibrated thresholds from embedder profile by default
        calib = embedder.calibration if embedder is not None else None
        self.afterglow_sim_floor = (
            float(afterglow_sim_floor)
            if afterglow_sim_floor is not None
            else (calib.query_sim_floor if calib else DEFAULT_AFTERGLOW_SIM_FLOOR)
        )
        self.afterglow_sim_ceil = (
            float(afterglow_sim_ceil)
            if afterglow_sim_ceil is not None
            else (calib.query_sim_ceil if calib else DEFAULT_AFTERGLOW_SIM_CEIL)
        )
        self.rehearsal_sim_threshold = (
            float(rehearsal_sim_threshold)
            if rehearsal_sim_threshold is not None
            else (calib.rehearsal_sim_threshold if calib else DEFAULT_REHEARSAL_SIM_THRESHOLD)
        )
        self.afterglow_gain = afterglow_gain
        self.max_rehearsal_hits = max_rehearsal_hits
        self.max_summary_input_chars = max_summary_input_chars
        self.ema_alpha = ema_alpha
        self.base_max_facts = base_max_facts
        self.base_max_chars = base_max_chars

        self.scheduler = SingleSlotScheduler()
        self._bg_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="myn-bg")

        self.history: list[dict[str, str]] = []
        self.last_total_tokens: int = 0
        self._base_token_count: int = 0
        self.base_system_prompt: str = ""
        self.base_prompt_hash: str = ""
        self.reseed_count: int = 0
        self.ema_axes: dict[str, float] = {}
        self._last_turn_prev_ema: dict[str, float] | None = None
        self.last_afterglow_axes: dict[str, float] = {}
        self.last_turn_axes: dict[str, float] = {}
        self.last_recalled_fact_ids: list[int] = []
        self._injected_delta_ids: set[int] = set()

        if self.embedder is not None:
            self.repo.ensure_embedding_metadata(self.embedder.model_name, self.embedder.dim)

    def close(self) -> None:
        """Cleanly shut down the background worker pool."""
        self._bg_executor.shutdown(wait=True)

    def _build_base_prompt_and_manifest(self, *, now: float | None = None) -> tuple[str, SlotManifest]:
        """Compile Base `<memory_state>` for the current epoch (filtering faded R_m < tau & capping budget)."""
        base_facts = self.repo.list_active_epoch_facts(
            layer="base",
            now=now,
            min_activation=self.activation_threshold,
            max_facts=self.base_max_facts,
            max_chars=self.base_max_chars,
        )
        sys_prompt = format_base_system_prompt(base_facts)
        p_hash = compute_prompt_hash(sys_prompt)
        manifest = SlotManifest.from_runtime(self.fingerprint, prompt_hash=p_hash)
        return sys_prompt, manifest

    def _prefill_and_save_base_locked(self, sys_prompt: str, manifest: SlotManifest) -> str:
        """Warm up neutral Base `<memory_state>` KV in the SAME LoRA weight space as chat (C-1)."""
        res = self.llm.chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "準備完了ならOKとだけ答えてください。"},
            ],
            max_tokens=4,
            temperature=0.0,
            cache_prompt=True,
            id_slot=self.id_slot,
            enable_thinking=False,
            steering_axes=None,
            steer_from_message_idx=None,
            enable_lora=True,
        )
        self.base_system_prompt = sys_prompt
        self.base_prompt_hash = manifest.prompt_hash
        self._base_token_count = max(
            res.cache_n + res.prompt_n, _estimate_tokens(sys_prompt)
        )
        if self.slot_manager is not None:
            self.slot_manager.save_with_manifest(
                self.llm, self.slot_filename, manifest, id_slot=self.id_slot
            )
            return "prefilled_and_saved"
        return "prefilled_in_memory"

    def ensure_base_ready(self, *, now: float | None = None) -> str:
        """Restore Base KV slot if manifest matches; otherwise prefill neutral Base."""

        def _work() -> str:
            sys_prompt, manifest = self._build_base_prompt_and_manifest(now=now)
            if self.slot_manager is not None:
                ok, reason = self.slot_manager.restore_if_valid(
                    self.llm, self.slot_filename, manifest, id_slot=self.id_slot
                )
                if ok:
                    self.base_system_prompt = sys_prompt
                    self.base_prompt_hash = manifest.prompt_hash
                    return reason
            elif self.base_prompt_hash == manifest.prompt_hash and self.base_system_prompt:
                return "cached_in_memory"
            return self._prefill_and_save_base_locked(sys_prompt, manifest)

        return self.scheduler.run(JobPriority.BASE_REBUILD, _work)

    def _collect_deleted_exclusion_terms(self) -> list[str]:
        """Collect value/text tokens from pending-deleted facts so summaries never resurrect them (W-2).

        Avoids adding generic subject entities (e.g. `ユーザー`) that would wipe unrelated turns,
        while retaining single-Kanji deleted values (e.g. `卵`, `蟹`, `猫`).
        """
        generic_entities = {"ユーザー", "user", "私", "自分", "あなた"}
        deleted: Sequence[MemoryRecord] = self.repo.list_deleted_facts()
        terms: list[str] = []
        for rec in deleted:
            candidates: list[str] = [rec.value, rec.text]
            if not rec.value.strip():
                ent = rec.entity.strip()
                if ent and ent.lower() not in generic_entities:
                    candidates.append(ent)
            for s in candidates:
                st = s.strip()
                if len(st) >= 2 or (len(st) == 1 and "\u4e00" <= st <= "\u9fff"):
                    terms.append(st)
        return terms

    def _summarize_recent_history_locked(
        self, *, exclude_terms: Sequence[str] = ()
    ) -> str:
        """Summarize recent pure dialogue turns neutrally within `<= 1,600 chars` (C-4 & W-2).

        Filters out `<memory_update>`, prior `<conversation_summary>`, and any turn referencing
        deleted facts so deleted/overwritten values never zombie-resurrect via summaries.
        """
        filtered: list[str] = []
        for m in self.history[-16:]:
            content = m.get("content", "")
            if "<memory_update" in content or "<conversation_summary>" in content:
                continue
            if content.strip() == _NEUTRAL_ACK:
                continue
            if exclude_terms and any(term in content for term in exclude_terms):
                continue
            filtered.append(f"{m['role']}: {content.strip()}")

        if not filtered:
            return ""

        # Enforce character cap (`<= 1,600 chars` ~= <= 1,024 tok) keeping most recent turns
        kept: list[str] = []
        total_chars = 0
        for line in reversed(filtered):
            if kept and total_chars + len(line) + 1 > self.max_summary_input_chars:
                break
            kept.append(line[: self.max_summary_input_chars])
            total_chars += len(kept[-1]) + 1
        kept.reverse()

        summary_req = [
            {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(kept)},
        ]
        summary_res = self.llm.chat(
            summary_req,
            max_tokens=160,
            temperature=0.0,
            cache_prompt=False,
            id_slot=self.id_slot,
            enable_thinking=False,
            steering_axes=None,
            steer_from_message_idx=None,
            enable_lora=False,
        )
        return summary_res.content.strip()

    def _set_summary_history_locked(self, summary_text: str) -> None:
        """Install `<conversation_summary>` as a strict alternating `(user, assistant)` pair (W-2)."""
        if summary_text:
            self.history = [
                {
                    "role": "user",
                    "content": f"<conversation_summary>\n{summary_text}\n</conversation_summary>",
                },
                {"role": "assistant", "content": _NEUTRAL_ACK},
            ]
        else:
            self.history = []

    def _reseed_session_locked(self, *, now: float | None = None) -> str:
        """Compact deltas, summarize clean dialogue, refresh epoch Base KV, and reset history."""
        exclude_terms = self._collect_deleted_exclusion_terms()
        summary_text = self._summarize_recent_history_locked(exclude_terms=exclude_terms)

        # Carbon Audit C-4: fold active/superseded deltas into Base before reseed so stale deltas
        # are never re-injected in bulk after `_injected_delta_ids.clear()`.
        if self.repo.needs_full_recompile or self.repo.has_pending_overwrites or self.repo.list_facts(layer="delta", active_only=True):
            self.repo.compact()
            if self.slot_manager is not None:
                self.slot_manager.invalidate(self.slot_filename)

        sys_prompt, manifest = self._build_base_prompt_and_manifest(now=now)
        restored = False
        if self.slot_manager is not None:
            ok, _ = self.slot_manager.restore_if_valid(
                self.llm, self.slot_filename, manifest, id_slot=self.id_slot
            )
            if ok:
                self.base_system_prompt = sys_prompt
                self.base_prompt_hash = manifest.prompt_hash
                restored = True
        elif self.base_prompt_hash == manifest.prompt_hash and self.base_system_prompt:
            restored = True

        if not restored:
            self._prefill_and_save_base_locked(sys_prompt, manifest)

        self._set_summary_history_locked(summary_text)
        self._injected_delta_ids.clear()
        base_baseline = self._base_token_count or _estimate_tokens(self.base_system_prompt)
        self.last_total_tokens = base_baseline + _estimate_tokens(summary_text)
        self.reseed_count += 1
        return summary_text

    def _compute_recall_and_afterglow(
        self,
        user_text: str,
        *,
        state_axes: Mapping[str, float] | None,
        ema_axes: Mapping[str, float] | None,
        now: float | None = None,
    ) -> dict[str, float]:
        """Run semantic hit detection, high-confidence rehearsal, and silent afterglow synthesis."""
        self.last_afterglow_axes = {}
        self.last_recalled_fact_ids = []
        eff_ema = ema_axes if ema_axes is not None else self.ema_axes

        if self.embedder is None:
            turn_axes = compose_turn_steering(state_axes, None)
            self.last_turn_axes = turn_axes
            return turn_axes

        q_emb = self.embedder.encode_query(user_text)
        hits = self.repo.search_similar_facts(
            q_emb, top_k=5, now=now, min_activation=self.activation_threshold
        )
        afterglow = synthesize_afterglow(
            hits,
            sim_floor=self.afterglow_sim_floor,
            sim_ceil=self.afterglow_sim_ceil,
            gain=self.afterglow_gain,
            top_k=3,
        )
        arousal = compute_affective_arousal(state_axes, ema_axes=eff_ema)
        recalled_ids: list[int] = []
        # Carbon Audit W-5: limit rehearsal & reconsolidation to top-K high-confidence hits
        for rec, sim, _act in hits[: self.max_rehearsal_hits]:
            if sim >= self.rehearsal_sim_threshold:
                w_sim = calibrate_similarity(
                    sim,
                    sim_floor=self.afterglow_sim_floor,
                    sim_ceil=self.afterglow_sim_ceil,
                )
                self.repo.record_rehearsal(
                    rec.id,
                    similarity=sim,
                    similarity_weight=max(0.1, w_sim),
                    now=now,
                    current_affect=state_axes,
                    current_arousal=arousal,
                )
                recalled_ids.append(rec.id)

        self.last_afterglow_axes = afterglow
        self.last_recalled_fact_ids = recalled_ids
        turn_axes = compose_turn_steering(state_axes, afterglow)
        self.last_turn_axes = turn_axes
        return turn_axes

    def chat_turn(
        self,
        user_text: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        state_axes: Mapping[str, float] | None = None,
        ema_axes: Mapping[str, float] | None = None,
        now: float | None = None,
    ) -> ChatResult:
        """Handle a user chat turn at highest (`USER_CHAT`) priority with silent afterglow."""

        def _work() -> ChatResult:
            if not self.base_system_prompt:
                sys_prompt, manifest = self._build_base_prompt_and_manifest(now=now)
                restored = False
                if self.slot_manager is not None:
                    ok, _ = self.slot_manager.restore_if_valid(
                        self.llm, self.slot_filename, manifest, id_slot=self.id_slot
                    )
                    if ok:
                        self.base_system_prompt = sys_prompt
                        self.base_prompt_hash = manifest.prompt_hash
                        restored = True
                if not restored:
                    self._prefill_and_save_base_locked(sys_prompt, manifest)

            # Prepare pending delta block to estimate incoming token footprint proactively (W-2)
            active_deltas = self.repo.list_facts(layer="delta", active_only=True)
            uninjected = [d for d in active_deltas if d.id not in self._injected_delta_ids]
            delta_block = (
                format_delta_update_message(uninjected, wave_label="live") if uninjected else ""
            )

            projected_tokens = (
                self.last_total_tokens
                + _estimate_tokens(delta_block)
                + _estimate_tokens(user_text)
                + max_tokens
            )
            if self.history and (
                self.last_total_tokens >= self.soft_token_limit
                or projected_tokens >= self.soft_token_limit
            ):
                self._reseed_session_locked(now=now)
                # Re-check active deltas after reseed compaction
                active_deltas = self.repo.list_facts(layer="delta", active_only=True)
                uninjected = [d for d in active_deltas if d.id not in self._injected_delta_ids]
                delta_block = (
                    format_delta_update_message(uninjected, wave_label="live") if uninjected else ""
                )

            # Append Delta as a strict alternating `(user, assistant)` pair so consecutive `user`
            # roles NEVER occur and `<memory_update>` stays strictly before `steer_from_idx` (W-2).
            if uninjected and delta_block:
                self.history.append({"role": "user", "content": delta_block})
                self.history.append({"role": "assistant", "content": _NEUTRAL_ACK})
                self._injected_delta_ids.update(d.id for d in uninjected)

            turn_axes = self._compute_recall_and_afterglow(
                user_text, state_axes=state_axes, ema_axes=ema_axes, now=now
            )

            self.history.append({"role": "user", "content": user_text})
            messages = [{"role": "system", "content": self.base_system_prompt}] + self.history
            steer_from_idx = len(messages) - 1

            res = self.llm.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                cache_prompt=True,
                id_slot=self.id_slot,
                enable_thinking=False,
                steering_axes=turn_axes or None,
                steer_from_message_idx=steer_from_idx,
                enable_lora=True,
            )
            self.history.append({"role": "assistant", "content": res.content})
            self.last_total_tokens = res.cache_n + res.prompt_n + res.predicted_n
            # Preserve pre-turn EMA for immediately enqueued extraction so phasic shift isn't attenuated,
            # and always update EMA from `turn_axes` (even when `state_axes` has only physiological axes).
            self._last_turn_prev_ema = dict(self.ema_axes)
            self.ema_axes = update_ema_axes(
                self.ema_axes, turn_axes, alpha=self.ema_alpha
            )
            return res

        return self.scheduler.run(JobPriority.USER_CHAT, _work)

    def run_idle_maintenance(
        self,
        *,
        include_overwrites: bool = True,
        preserve_history: bool = True,
        now: float | None = None,
    ) -> bool:
        """Deferred compaction + Base re-prefill during idle time (non-destructive, zombie-free)."""
        needs_work = self.repo.needs_full_recompile or (
            include_overwrites and self.repo.has_pending_overwrites
        )
        if not needs_work:
            return False
        if self.scheduler.has_pending_user_chat:
            return False

        def _work() -> bool:
            still_needed = self.repo.needs_full_recompile or (
                include_overwrites and self.repo.has_pending_overwrites
            )
            if not still_needed:
                return False

            exclude_terms = self._collect_deleted_exclusion_terms()
            summary_text = ""
            if preserve_history and self.history:
                summary_text = self._summarize_recent_history_locked(exclude_terms=exclude_terms)

            self.repo.compact()
            if self.slot_manager is not None:
                self.slot_manager.invalidate(self.slot_filename)
            sys_prompt, manifest = self._build_base_prompt_and_manifest(now=now)
            self._prefill_and_save_base_locked(sys_prompt, manifest)

            self._set_summary_history_locked(summary_text)
            self._injected_delta_ids.clear()
            base_baseline = self._base_token_count or _estimate_tokens(self.base_system_prompt)
            self.last_total_tokens = base_baseline + _estimate_tokens(summary_text)
            return True

        return self.scheduler.run(JobPriority.BASE_REBUILD, _work)

    def submit_background_job(self, fn: Callable[[LLMGateway], T]) -> T:
        """Execute a background task (e.g. memory extraction / autonomous thought) at lowest priority."""
        return self.scheduler.run(JobPriority.BACKGROUND, lambda: fn(self.llm))

    def enqueue_extraction(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        restore_base_after: bool = True,
        current_axes: Mapping[str, float] | None = None,
        ema_axes: Mapping[str, float] | None = None,
    ) -> Future[ExtractionReport]:
        """Asynchronously extract `ADD / DELETE / NONE` at lowest `BACKGROUND` priority.

        Carbon Audit W-1: backfills any missing embeddings on CPU BEFORE acquiring the GPU lock.
        When `current_axes` is omitted (`None`), snapshots the latest turn's composed steering
        axes (`self.last_turn_axes`) so callers cannot accidentally drop or desync turn affect.
        Pass `current_axes={}` explicitly to force zero-affect extraction.
        """
        eff_current_axes = (
            dict(current_axes) if current_axes is not None else dict(self.last_turn_axes)
        )
        if ema_axes is not None:
            eff_ema = dict(ema_axes)
        elif self._last_turn_prev_ema is not None:
            eff_ema = dict(self._last_turn_prev_ema)
        else:
            eff_ema = dict(self.ema_axes)

        def _bg_task() -> ExtractionReport:
            pre_extractor = MemoryExtractor(
                self.repo, self.llm, embedder=self.embedder, id_slot=self.id_slot
            )
            # CPU-only work outside the GPU single-slot scheduler lock
            pre_extractor.ensure_embeddings_indexed()

            def _locked(gw: LLMGateway) -> ExtractionReport:
                extractor = MemoryExtractor(
                    self.repo, gw, embedder=self.embedder, id_slot=self.id_slot
                )
                report = extractor.extract_and_apply(
                    user_text,
                    assistant_text,
                    current_axes=eff_current_axes,
                    ema_axes=eff_ema,
                    pre_indexed=True,
                )
                if restore_base_after and self.slot_manager is not None and self.base_prompt_hash:
                    manifest = SlotManifest.from_runtime(
                        self.fingerprint, prompt_hash=self.base_prompt_hash
                    )
                    self.slot_manager.restore_if_valid(
                        gw, self.slot_filename, manifest, id_slot=self.id_slot
                    )
                return report

            return self.submit_background_job(_locked)

        return self._bg_executor.submit(_bg_task)
