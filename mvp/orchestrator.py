"""Session orchestrator: priority locking, fixed-epoch Base, silent afterglow, and non-destructive maintenance."""

from __future__ import annotations

import heapq
import inspect
import itertools
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from enum import IntEnum
from typing import Any, TypeVar

from mvp.affect_engine import (
    DEFAULT_FORGET_TAU,
    compose_turn_steering,
    compute_affective_arousal,
    synthesize_afterglow,
)
from mvp.extractor import ExtractionReport, MemoryExtractor
from mvp.ports import (
    ChatResult,
    EmbeddingProvider,
    LLMGateway,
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


def _call_llm_chat(
    llm: LLMGateway,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    cache_prompt: bool,
    id_slot: int,
    steering_axes: Mapping[str, float] | None = None,
    steer_from_message_idx: int | None = None,
    enable_lora: bool = True,
) -> ChatResult:
    """Call `llm.chat`, forwarding steering/LoRA kwargs only when supported by the gateway."""
    sig = inspect.signature(llm.chat)
    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "cache_prompt": cache_prompt,
        "id_slot": id_slot,
    }
    if "steering_axes" in sig.parameters:
        kwargs["steering_axes"] = dict(steering_axes) if steering_axes else None
    if "steer_from_message_idx" in sig.parameters:
        kwargs["steer_from_message_idx"] = steer_from_message_idx
    if "enable_lora" in sig.parameters:
        kwargs["enable_lora"] = enable_lora
    return llm.chat(messages, **kwargs)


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
    """Coordinates MemoryRepository, LLMGateway, optional SlotManifestManager, and EmbeddingProvider.

    Responsibilities:
      - Fixed-epoch Base `<memory_state>` compilation (`R_m(t) >= activation_threshold`) only
        at startup, 9.5k soft-limit reseed, or idle compaction (preserves Prefix KV Cache).
      - Optional `SlotManifestManager` (`None` on resident ExLlamaV3 where Paged Prefix Cache
        eliminates disk binary slot serialization).
      - Enforces `USER_CHAT > BASE_REBUILD > BACKGROUND` priority.
      - Computes silent emotional afterglow (`alpha_affect`) + spacing-effect rehearsal on recall
        hits via `EmbeddingProvider`, injecting ONLY into the latest user message + decode
        (`steer_from_message_idx = len(messages) - 1`) with per-axis safety clamping.
      - Non-destructive `run_idle_maintenance()` for `DELETE` and pending `OVERWRITE` compaction:
        summarizes ongoing conversation history instead of silently wiping it.
      - Never injects `internal_logs` or emotion labels into any prompt.
    """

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
        afterglow_sim_floor: float = 0.62,
        afterglow_sim_ceil: float = 0.88,
        afterglow_gain: float = 0.45,
        rehearsal_sim_threshold: float = 0.68,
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
        self.afterglow_sim_floor = afterglow_sim_floor
        self.afterglow_sim_ceil = afterglow_sim_ceil
        self.afterglow_gain = afterglow_gain
        self.rehearsal_sim_threshold = rehearsal_sim_threshold

        self.scheduler = SingleSlotScheduler()
        self._bg_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="myn-bg")

        self.history: list[dict[str, str]] = []
        self.last_total_tokens: int = 0
        self.base_system_prompt: str = ""
        self.base_prompt_hash: str = ""
        self.reseed_count: int = 0
        self.last_afterglow_axes: dict[str, float] = {}
        self.last_turn_axes: dict[str, float] = {}
        self.last_recalled_fact_ids: list[int] = []
        self._injected_delta_ids: set[int] = set()

    def close(self) -> None:
        """Cleanly shut down the background worker pool."""
        self._bg_executor.shutdown(wait=True)

    def _build_base_prompt_and_manifest(self) -> tuple[str, SlotManifest]:
        """Compile Base `<memory_state>` for the current epoch (filtering faded R_m < tau)."""
        if hasattr(self.repo, "list_active_epoch_facts"):
            base_facts = self.repo.list_active_epoch_facts(
                layer="base", min_activation=self.activation_threshold
            )
        else:
            base_facts = self.repo.list_facts(layer="base", active_only=True)
        sys_prompt = format_base_system_prompt(base_facts)
        p_hash = compute_prompt_hash(sys_prompt)
        manifest = SlotManifest.from_runtime(self.fingerprint, prompt_hash=p_hash)
        return sys_prompt, manifest

    def _prefill_and_save_base_locked(self, sys_prompt: str, manifest: SlotManifest) -> str:
        """Warm up neutral Base `<memory_state>` KV cache (and optionally persist disk slot)."""
        _call_llm_chat(
            self.llm,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "準備完了ならOKとだけ答えてください。"},
            ],
            max_tokens=4,
            temperature=0.0,
            cache_prompt=True,
            id_slot=self.id_slot,
            steering_axes=None,
            enable_lora=False,
        )
        self.base_system_prompt = sys_prompt
        self.base_prompt_hash = manifest.prompt_hash
        if self.slot_manager is not None:
            self.slot_manager.save_with_manifest(
                self.llm, self.slot_filename, manifest, id_slot=self.id_slot
            )
            return "prefilled_and_saved"
        return "prefilled_in_memory"

    def ensure_base_ready(self) -> str:
        """Restore Base KV slot if manifest matches; otherwise prefill neutral Base."""

        def _work() -> str:
            sys_prompt, manifest = self._build_base_prompt_and_manifest()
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

    def _summarize_recent_history_locked(self) -> str:
        """Summarize recent conversation neutrally (no steering, no persona LoRA)."""
        recent_lines = [f"{m['role']}: {m['content']}" for m in self.history[-12:]]
        summary_req = [
            {
                "role": "system",
                "content": "以下の会話履歴の要点を3〜5行の日本語で簡潔に要約してください。",
            },
            {"role": "user", "content": "\n".join(recent_lines)},
        ]
        summary_res = _call_llm_chat(
            self.llm,
            summary_req,
            max_tokens=200,
            temperature=0.0,
            cache_prompt=False,
            id_slot=self.id_slot,
            steering_axes=None,
            enable_lora=False,
        )
        return summary_res.content.strip()

    def _reseed_session_locked(self) -> str:
        """Summarize recent conversation, refresh epoch Base KV, and reset history."""
        summary_text = self._summarize_recent_history_locked()

        sys_prompt, manifest = self._build_base_prompt_and_manifest()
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
            # Resident Paged Prefix Cache retains Base pages automatically
            restored = True

        if not restored:
            self._prefill_and_save_base_locked(sys_prompt, manifest)

        self.history = [
            {
                "role": "user",
                "content": f"<conversation_summary>\n{summary_text}\n</conversation_summary>",
            }
        ]
        self._injected_delta_ids.clear()
        self.last_total_tokens = 0
        self.reseed_count += 1
        return summary_text

    def _compute_recall_and_afterglow(
        self,
        user_text: str,
        *,
        state_axes: Mapping[str, float] | None,
        ema_axes: Mapping[str, float] | None,
    ) -> dict[str, float]:
        """Run semantic hit detection, spacing-effect rehearsal, and silent afterglow synthesis."""
        self.last_afterglow_axes = {}
        self.last_recalled_fact_ids = []
        if self.embedder is None:
            turn_axes = compose_turn_steering(state_axes, None)
            self.last_turn_axes = turn_axes
            return turn_axes

        q_emb = self.embedder.encode_query(user_text)
        hits = self.repo.search_similar_facts(
            q_emb, top_k=5, min_activation=self.activation_threshold
        )
        afterglow = synthesize_afterglow(
            hits,
            sim_floor=self.afterglow_sim_floor,
            sim_ceil=self.afterglow_sim_ceil,
            gain=self.afterglow_gain,
            top_k=3,
        )
        arousal = compute_affective_arousal(state_axes, ema_axes=ema_axes)
        recalled_ids: list[int] = []
        for rec, sim, _act in hits:
            if sim >= self.rehearsal_sim_threshold:
                self.repo.record_rehearsal(
                    rec.id,
                    similarity=sim,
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
    ) -> ChatResult:
        """Handle a user chat turn at highest (`USER_CHAT`) priority with silent afterglow."""

        def _work() -> ChatResult:
            if not self.base_system_prompt:
                sys_prompt, manifest = self._build_base_prompt_and_manifest()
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

            if self.last_total_tokens >= self.soft_token_limit and self.history:
                self._reseed_session_locked()

            # Append any newly added active Delta facts once per epoch (kept neutral before user_text)
            active_deltas = self.repo.list_facts(layer="delta", active_only=True)
            uninjected = [d for d in active_deltas if d.id not in self._injected_delta_ids]
            if uninjected:
                delta_block = format_delta_update_message(uninjected, wave_label="live")
                self.history.append({"role": "user", "content": delta_block})
                self._injected_delta_ids.update(d.id for d in uninjected)

            turn_axes = self._compute_recall_and_afterglow(
                user_text, state_axes=state_axes, ema_axes=ema_axes
            )

            self.history.append({"role": "user", "content": user_text})
            messages = [{"role": "system", "content": self.base_system_prompt}] + self.history
            # Carbon Audit C-2: always steer ONLY from the latest user_text onward so
            # `<memory_state>`, `<memory_update>`, and past history remain neutral in Prefix KV.
            steer_from_idx = len(messages) - 1

            res = _call_llm_chat(
                self.llm,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                cache_prompt=True,
                id_slot=self.id_slot,
                steering_axes=turn_axes or None,
                steer_from_message_idx=steer_from_idx,
                enable_lora=True,
            )
            self.history.append({"role": "assistant", "content": res.content})
            self.last_total_tokens = res.cache_n + res.prompt_n + res.predicted_n
            return res

        return self.scheduler.run(JobPriority.USER_CHAT, _work)

    def run_idle_maintenance(
        self,
        *,
        include_overwrites: bool = True,
        preserve_history: bool = True,
    ) -> bool:
        """Deferred compaction + Base re-prefill during idle time (non-destructive to ongoing chat).

        Carbon Audit C-4 fix: triggers for DELETE (`needs_full_recompile`) AND pending OVERWRITE
        (`has_pending_overwrites`), while summarizing any active `self.history` into a
        `<conversation_summary>` instead of wiping ongoing dialogue.
        """
        needs_work = self.repo.needs_full_recompile or (
            include_overwrites and getattr(self.repo, "has_pending_overwrites", False)
        )
        if not needs_work:
            return False
        if self.scheduler.has_pending_user_chat:
            return False

        def _work() -> bool:
            still_needed = self.repo.needs_full_recompile or (
                include_overwrites and getattr(self.repo, "has_pending_overwrites", False)
            )
            if not still_needed:
                return False

            summary_text = ""
            if preserve_history and self.history:
                summary_text = self._summarize_recent_history_locked()

            self.repo.compact()
            if self.slot_manager is not None:
                self.slot_manager.invalidate(self.slot_filename)
            sys_prompt, manifest = self._build_base_prompt_and_manifest()
            self._prefill_and_save_base_locked(sys_prompt, manifest)

            if summary_text:
                self.history = [
                    {
                        "role": "user",
                        "content": f"<conversation_summary>\n{summary_text}\n</conversation_summary>",
                    }
                ]
            else:
                self.history.clear()
            self._injected_delta_ids.clear()
            self.last_total_tokens = 0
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

        On ExLlamaV3 (`slot_manager is None`), Paged Prefix Cache retains the chat prefix
        automatically as long as extraction stays within the `<= 1,024 tok` candidate budget.
        On legacy `llama-server -np 1` (`slot_manager is not None`), restores Base slot afterward.
        """

        def _bg_task() -> ExtractionReport:
            def _locked(gw: LLMGateway) -> ExtractionReport:
                extractor = MemoryExtractor(
                    self.repo, gw, embedder=self.embedder, id_slot=self.id_slot
                )
                report = extractor.extract_and_apply(
                    user_text,
                    assistant_text,
                    current_axes=current_axes,
                    ema_axes=ema_axes,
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
