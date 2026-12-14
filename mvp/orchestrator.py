"""Session orchestrator: `-np 1` priority locking, idle DELETE recompile, and 9k-10k soft-limit reseed."""

from __future__ import annotations

import heapq
import itertools
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from enum import IntEnum
from typing import TypeVar

from mvp.extractor import ExtractionReport, MemoryExtractor
from mvp.ports import (
    ChatResult,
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


class JobPriority(IntEnum):
    """Strict `-np 1` slot scheduling order: USER_CHAT > BASE_REBUILD > BACKGROUND."""

    USER_CHAT = 0
    BASE_REBUILD = 1
    BACKGROUND = 2


class SingleSlotScheduler:
    """Thread-safe priority lock for a single-slot (`-np 1`) llama-server."""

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
        """Execute `fn` exclusively on the single slot, respecting priority order."""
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
    """Coordinates MemoryRepository, LLMGateway, SlotManifestManager, and `-np 1` scheduling.

    Responsibilities:
      - Restores or pre-warms Base KV slot with strict `SlotManifest` verification.
      - Enforces `USER_CHAT > BASE_REBUILD > BACKGROUND` priority on `-np 1`.
      - Defers `DELETE`-triggered Stop-the-World recompilation to idle time (`run_idle_maintenance`).
      - Triggers summarize + Base slot reseed when token usage reaches `soft_token_limit` (default 9,500)
        to prevent context shift from evicting `<memory_state>` at `n_ctx=12288`.
      - Dispatches asynchronous `MemoryExtractor` (`ADD / DELETE / NONE`) jobs at lowest `BACKGROUND`
        priority without blocking `chat_turn`.
      - Never injects `internal_logs` into any prompt.
    """

    def __init__(
        self,
        repo: MemoryRepository,
        llm: LLMGateway,
        slot_manager: SlotManifestManager,
        fingerprint: RuntimeFingerprint,
        *,
        slot_filename: str = "base_state.bin",
        id_slot: int = 0,
        soft_token_limit: int = 9500,
    ) -> None:
        if soft_token_limit >= fingerprint.n_ctx:
            raise ValueError("soft_token_limit must be strictly smaller than n_ctx")
        self.repo = repo
        self.llm = llm
        self.slot_manager = slot_manager
        self.fingerprint = fingerprint
        self.slot_filename = slot_filename
        self.id_slot = id_slot
        self.soft_token_limit = soft_token_limit
        self.scheduler = SingleSlotScheduler()
        self._bg_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="myn-bg")

        self.history: list[dict[str, str]] = []
        self.last_total_tokens: int = 0
        self.base_system_prompt: str = ""
        self.base_prompt_hash: str = ""
        self.reseed_count: int = 0
        self._injected_delta_ids: set[int] = set()

    def close(self) -> None:
        """Cleanly shut down the background worker pool."""
        self._bg_executor.shutdown(wait=True)

    def _build_base_prompt_and_manifest(self) -> tuple[str, SlotManifest]:
        base_facts = self.repo.list_facts(layer="base", active_only=True)
        sys_prompt = format_base_system_prompt(base_facts)
        p_hash = compute_prompt_hash(sys_prompt)
        manifest = SlotManifest.from_runtime(self.fingerprint, prompt_hash=p_hash)
        return sys_prompt, manifest

    def _prefill_and_save_base_locked(self, sys_prompt: str, manifest: SlotManifest) -> str:
        """Warm up Base `<memory_state>` KV cache and persist slot + sidecar manifest."""
        self.llm.chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "準備完了ならOKとだけ答えてください。"},
            ],
            max_tokens=4,
            temperature=0.0,
            cache_prompt=True,
            id_slot=self.id_slot,
        )
        self.slot_manager.save_with_manifest(
            self.llm, self.slot_filename, manifest, id_slot=self.id_slot
        )
        self.base_system_prompt = sys_prompt
        self.base_prompt_hash = manifest.prompt_hash
        return "prefilled_and_saved"

    def ensure_base_ready(self) -> str:
        """Restore Base KV slot if manifest matches; otherwise re-prefill and save."""

        def _work() -> str:
            sys_prompt, manifest = self._build_base_prompt_and_manifest()
            ok, reason = self.slot_manager.restore_if_valid(
                self.llm, self.slot_filename, manifest, id_slot=self.id_slot
            )
            if ok:
                self.base_system_prompt = sys_prompt
                self.base_prompt_hash = manifest.prompt_hash
                return reason
            return self._prefill_and_save_base_locked(sys_prompt, manifest)

        return self.scheduler.run(JobPriority.BASE_REBUILD, _work)

    def _reseed_session_locked(self) -> str:
        """Summarize recent conversation, restore Base KV slot, and reset history."""
        recent_lines = [f"{m['role']}: {m['content']}" for m in self.history[-12:]]
        summary_req = [
            {
                "role": "system",
                "content": "以下の会話履歴の要点を3〜5行の日本語で簡潔に要約してください。",
            },
            {"role": "user", "content": "\n".join(recent_lines)},
        ]
        summary_res = self.llm.chat(
            summary_req,
            max_tokens=200,
            temperature=0.0,
            cache_prompt=False,
            id_slot=self.id_slot,
        )
        summary_text = summary_res.content.strip()

        sys_prompt, manifest = self._build_base_prompt_and_manifest()
        ok, _ = self.slot_manager.restore_if_valid(
            self.llm, self.slot_filename, manifest, id_slot=self.id_slot
        )
        if not ok:
            self._prefill_and_save_base_locked(sys_prompt, manifest)
        else:
            self.base_system_prompt = sys_prompt
            self.base_prompt_hash = manifest.prompt_hash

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

    def chat_turn(
        self,
        user_text: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> ChatResult:
        """Handle a user chat turn at highest (`USER_CHAT`) priority."""

        def _work() -> ChatResult:
            if not self.base_system_prompt:
                sys_prompt, manifest = self._build_base_prompt_and_manifest()
                ok, _ = self.slot_manager.restore_if_valid(
                    self.llm, self.slot_filename, manifest, id_slot=self.id_slot
                )
                if not ok:
                    self._prefill_and_save_base_locked(sys_prompt, manifest)
                else:
                    self.base_system_prompt = sys_prompt
                    self.base_prompt_hash = manifest.prompt_hash

            if self.last_total_tokens >= self.soft_token_limit and self.history:
                self._reseed_session_locked()

            # Append any newly added active Delta facts once per session
            active_deltas = self.repo.list_facts(layer="delta", active_only=True)
            uninjected = [d for d in active_deltas if d.id not in self._injected_delta_ids]
            if uninjected:
                delta_block = format_delta_update_message(uninjected, wave_label="live")
                self.history.append({"role": "user", "content": delta_block})
                self._injected_delta_ids.update(d.id for d in uninjected)

            self.history.append({"role": "user", "content": user_text})
            messages = [{"role": "system", "content": self.base_system_prompt}] + self.history
            res = self.llm.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                cache_prompt=True,
                id_slot=self.id_slot,
            )
            self.history.append({"role": "assistant", "content": res.content})
            self.last_total_tokens = res.cache_n + res.prompt_n + res.predicted_n
            return res

        return self.scheduler.run(JobPriority.USER_CHAT, _work)

    def run_idle_maintenance(self) -> bool:
        """Deferred Stop-the-World compaction + Base re-prefill after `DELETE` during idle time."""
        if not self.repo.needs_full_recompile:
            return False
        if self.scheduler.has_pending_user_chat:
            return False

        def _work() -> bool:
            if not self.repo.needs_full_recompile:
                return False
            self.repo.compact()
            self.slot_manager.invalidate(self.slot_filename)
            sys_prompt, manifest = self._build_base_prompt_and_manifest()
            self._prefill_and_save_base_locked(sys_prompt, manifest)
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
    ) -> Future[ExtractionReport]:
        """Asynchronously extract `ADD / DELETE / NONE` at lowest `BACKGROUND` priority.

        On `-np 1`, calling `cache_prompt=False` still reuses slot 0's KV buffer, so
        `restore_base_after=True` restores the validated Base slot immediately afterward
        to keep the next user turn's TTFT fast.
        """

        def _bg_task() -> ExtractionReport:
            def _locked(gw: LLMGateway) -> ExtractionReport:
                extractor = MemoryExtractor(self.repo, gw, id_slot=self.id_slot)
                report = extractor.extract_and_apply(user_text, assistant_text)
                if restore_base_after and self.base_prompt_hash:
                    manifest = SlotManifest.from_runtime(
                        self.fingerprint, prompt_hash=self.base_prompt_hash
                    )
                    self.slot_manager.restore_if_valid(
                        gw, self.slot_filename, manifest, id_slot=self.id_slot
                    )
                return report

            return self.submit_background_job(_locked)

        return self._bg_executor.submit(_bg_task)
