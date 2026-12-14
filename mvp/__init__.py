"""MYN-MemTv2 3-component MVP package (Clean Architecture boundaries + runtime safety)."""

from mvp.extractor import (
    EXTRACTOR_SYSTEM_PROMPT,
    ExtractionOp,
    ExtractionReport,
    MemoryExtractor,
    parse_extraction_ops,
)
from mvp.llama_client import LlamaServerClient
from mvp.memory_store import MemoryStore
from mvp.orchestrator import JobPriority, SessionOrchestrator, SingleSlotScheduler
from mvp.ports import (
    ChatResult,
    InstinctState,
    InternalLogRecord,
    LLMGateway,
    MemoryRecord,
    MemoryRepository,
    RuntimeFingerprint,
    SlotManifest,
)
from mvp.prompt_formatter import (
    SCOPED_SYS_RULES,
    compute_prompt_hash,
    format_base_system_prompt,
    format_delta_update_message,
)
from mvp.slot_manager import SlotManifestManager

__all__ = [
    "EXTRACTOR_SYSTEM_PROMPT",
    "SCOPED_SYS_RULES",
    "ChatResult",
    "ExtractionOp",
    "ExtractionReport",
    "InstinctState",
    "InternalLogRecord",
    "JobPriority",
    "LLMGateway",
    "LlamaServerClient",
    "MemoryExtractor",
    "MemoryRecord",
    "MemoryRepository",
    "MemoryStore",
    "RuntimeFingerprint",
    "SessionOrchestrator",
    "SingleSlotScheduler",
    "SlotManifest",
    "SlotManifestManager",
    "compute_prompt_hash",
    "format_base_system_prompt",
    "format_delta_update_message",
    "parse_extraction_ops",
]
