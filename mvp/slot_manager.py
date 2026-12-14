"""Sidecar manifest validation and safe invalidation for llama-server binary KV slots."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from mvp.ports import LLMGateway, SlotManifest


class SlotManifestManager:
    """Manages `<slot_filename>.manifest.json` alongside llama-server slot binaries.

    Prevents silent binary corruption when llama.cpp build, GGUF weights, LoRA,
    Control Vector (`*_cvec.gguf`), `n_ctx`, KV quant types, or Base prompt change.
    """

    def __init__(self, slot_dir: str | Path) -> None:
        self.slot_dir = Path(slot_dir)
        self.slot_dir.mkdir(parents=True, exist_ok=True)

    def slot_path(self, filename: str) -> Path:
        return self.slot_dir / filename

    def manifest_path(self, filename: str) -> Path:
        return self.slot_dir / f"{filename}.manifest.json"

    def invalidate(self, filename: str) -> None:
        """Delete both the binary slot file and its sidecar manifest if present."""
        for p in (self.slot_path(filename), self.manifest_path(filename)):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def read_manifest(self, filename: str) -> SlotManifest | None:
        mp = self.manifest_path(filename)
        if not mp.exists():
            return None
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            return SlotManifest.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def save_with_manifest(
        self,
        llm: LLMGateway,
        filename: str,
        manifest: SlotManifest,
        *,
        id_slot: int = 0,
    ) -> tuple[dict[str, Any], float]:
        """Save llama-server slot and atomically persist its sidecar manifest."""
        resp, wall_ms = llm.save_slot(filename, id_slot=id_slot)
        stamped = SlotManifest(
            llama_build=manifest.llama_build,
            model_sha256=manifest.model_sha256,
            lora_version=manifest.lora_version,
            cvec_hash=manifest.cvec_hash,
            n_ctx=manifest.n_ctx,
            kv_types=manifest.kv_types,
            prompt_hash=manifest.prompt_hash,
            saved_at=manifest.saved_at or time.time(),
        )
        mp = self.manifest_path(filename)
        tmp_mp = mp.with_suffix(".manifest.tmp")
        tmp_mp.write_text(
            json.dumps(stamped.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_mp.replace(mp)
        return resp, wall_ms

    def restore_if_valid(
        self,
        llm: LLMGateway,
        filename: str,
        expected: SlotManifest,
        *,
        id_slot: int = 0,
    ) -> tuple[bool, str]:
        """Validate manifest before restoring slot; auto-invalidate on any mismatch."""
        stored = self.read_manifest(filename)
        if stored is None:
            self.invalidate(filename)
            return False, "manifest_missing_or_corrupt"

        mismatches = stored.mismatch_fields(expected)
        if mismatches:
            self.invalidate(filename)
            return False, f"manifest_mismatch:{','.join(mismatches)}"

        try:
            llm.restore_slot(filename, id_slot=id_slot)
        except (OSError, ValueError, RuntimeError) as exc:
            self.invalidate(filename)
            return False, f"restore_failed:{exc}"

        return True, "restored"
