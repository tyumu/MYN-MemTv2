"""Domain entities and Clean Architecture abstract ports (Protocol) for MYN-MemTv2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class MemoryRecord:
    """Factual memory record (Layer 1: `memories`). Stripped on persona distribution.

    Non-text internal dynamics (Issue #25 pivot):
      - `vividness` (V_e), `strength` (S_m), `decay_beta` (beta_m), `recall_count`,
        and `last_recalled_at` drive power-law forgetting and spacing-effect rehearsal.
      - `affect_axes` holds the affective-only steering displacement recorded at encoding
        (physiological axes excluded) for silent afterglow injection on recall hit.
    """

    id: int
    entity: str
    attr: str
    value: str
    text: str
    layer: str
    status: str
    vividness: float = 0.30
    strength: float = 0.30
    decay_beta: float = 0.35
    recall_count: int = 0
    last_recalled_at: float = 0.0
    affect_axes: tuple[tuple[str, float], ...] = ()
    has_embedding: bool = False

    def affect_dict(self) -> dict[str, float]:
        return dict(self.affect_axes)


@dataclass(frozen=True)
class InternalLogRecord:
    """Autonomous thought / reflection log (Layer 2: `internal_logs`).

    NEVER injected into `<memory_state>` or chat prompts.
    Only anonymized rows are eligible for Growth LoRA dataset export.
    """

    id: int
    kind: str
    content: str
    anonymized: bool
    created_at: float


@dataclass(frozen=True)
class InstinctState:
    """Hormone / instinct state entry (Layer 3: `instinct_state`)."""

    key: str
    value: str
    updated_at: float


@dataclass
class ChatResult:
    content: str
    prompt_n: int
    cache_n: int
    prompt_ms: float
    predicted_n: int
    predicted_ms: float
    wall_ms: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class RuntimeFingerprint:
    """Immutable runtime parameters that must match a saved llama-server KV slot."""

    llama_build: str
    model_sha256: str
    lora_version: str = ""
    cvec_hash: str = ""
    n_ctx: int = 12288
    kv_types: str = "q8_0/q8_0"


@dataclass(frozen=True)
class SlotManifest:
    """Sidecar manifest guarding against silent binary KV slot corruption."""

    llama_build: str
    model_sha256: str
    lora_version: str
    cvec_hash: str
    n_ctx: int
    kv_types: str
    prompt_hash: str
    saved_at: float = 0.0

    @classmethod
    def from_runtime(
        cls, fp: RuntimeFingerprint, prompt_hash: str, saved_at: float = 0.0
    ) -> SlotManifest:
        return cls(
            llama_build=fp.llama_build,
            model_sha256=fp.model_sha256,
            lora_version=fp.lora_version,
            cvec_hash=fp.cvec_hash,
            n_ctx=fp.n_ctx,
            kv_types=fp.kv_types,
            prompt_hash=prompt_hash,
            saved_at=saved_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlotManifest:
        return cls(
            llama_build=str(data["llama_build"]),
            model_sha256=str(data["model_sha256"]),
            lora_version=str(data.get("lora_version", "")),
            cvec_hash=str(data.get("cvec_hash", "")),
            n_ctx=int(data["n_ctx"]),
            kv_types=str(data["kv_types"]),
            prompt_hash=str(data["prompt_hash"]),
            saved_at=float(data.get("saved_at", 0.0)),
        )

    def mismatch_fields(self, expected: SlotManifest) -> list[str]:
        fields = (
            "llama_build",
            "model_sha256",
            "lora_version",
            "cvec_hash",
            "n_ctx",
            "kv_types",
            "prompt_hash",
        )
        return [f for f in fields if getattr(self, f) != getattr(expected, f)]

    def matches(self, expected: SlotManifest) -> bool:
        return len(self.mismatch_fields(expected)) == 0


@dataclass(frozen=True)
class EmbeddingCalibration:
    """Provider-specific cosine similarity calibration profile (Carbon Audit C-2)."""

    query_sim_floor: float
    query_sim_ceil: float
    rehearsal_sim_threshold: float
    doc_sim_floor: float
    doc_sim_ceil: float


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Abstract semantic embedding port (production: EmbeddingGemma 2 on CPU)."""

    @property
    def model_name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    @property
    def calibration(self) -> EmbeddingCalibration: ...

    def encode_query(self, text: str) -> list[float]: ...

    def encode_document(self, text: str, *, title: str = "") -> list[float]: ...

    def encode_documents(self, items: Sequence[tuple[str, str]]) -> list[list[float]]: ...


@runtime_checkable
class MemoryRepository(Protocol):
    """Abstract repository port for the 3-layer MYN data store."""

    @property
    def needs_full_recompile(self) -> bool: ...

    @property
    def has_pending_overwrites(self) -> bool: ...

    # Layer 1: Factual memories (stripped on distribution)
    def add_fact(
        self,
        text: str,
        *,
        entity: str = "",
        attr: str = "",
        value: str = "",
        layer: str = "delta",
        vividness: float = 0.30,
        affect_axes: Mapping[str, float] | None = None,
        embedding: Sequence[float] | None = None,
        now: float | None = None,
    ) -> int: ...

    def delete_fact(self, fact_id: int) -> bool: ...

    def supersede_fact(self, fact_id: int) -> bool: ...

    def list_facts(
        self, *, layer: str | None = None, active_only: bool = True
    ) -> list[MemoryRecord]: ...

    def list_deleted_facts(self) -> list[MemoryRecord]: ...

    def list_active_epoch_facts(
        self,
        *,
        layer: str | None = None,
        now: float | None = None,
        min_activation: float = 0.10,
        max_facts: int | None = None,
        max_chars: int | None = None,
    ) -> list[MemoryRecord]: ...

    def update_fact_embedding(self, fact_id: int, embedding: Sequence[float]) -> bool: ...

    def ensure_embedding_metadata(self, model_name: str, dim: int) -> tuple[bool, str]: ...

    def search_similar_facts(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 8,
        now: float | None = None,
        min_activation: float = 0.0,
    ) -> list[tuple[MemoryRecord, float, float]]: ...

    def record_rehearsal(
        self,
        fact_id: int,
        *,
        similarity: float,
        similarity_weight: float = 1.0,
        now: float | None = None,
        current_affect: Mapping[str, float] | None = None,
        current_arousal: float = 0.0,
    ) -> MemoryRecord | None: ...

    def compact(self) -> int: ...

    # Layer 2: Internal thought logs (NEVER injected into prompts)
    def add_internal_log(
        self, content: str, *, kind: str = "thought", anonymized: bool = False
    ) -> int: ...

    def list_internal_logs(
        self, *, kind: str | None = None, anonymized_only: bool = False
    ) -> list[InternalLogRecord]: ...

    # Layer 3: Instinct state
    def set_instinct(self, key: str, value: str) -> None: ...

    def get_instinct(self, key: str) -> InstinctState | None: ...

    def list_instincts(self) -> list[InstinctState]: ...

    # Distribution safety: returns ONLY anonymized internal_logs + instinct_state (ZERO memories)
    def export_distribution_snapshot(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class LLMGateway(Protocol):
    """Abstract inference gateway port for ExLlamaV3 / llama-server (or mock backends)."""

    def health(self) -> dict[str, Any]: ...

    def slots(self) -> list[dict[str, Any]]: ...

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        cache_prompt: bool = True,
        id_slot: int = 0,
        enable_thinking: bool = False,
        steering_axes: Mapping[str, float] | None = None,
        steer_from_message_idx: int | None = None,
        enable_lora: bool = True,
    ) -> ChatResult: ...

    def save_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]: ...

    def restore_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]: ...
