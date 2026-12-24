"""SQLite single-file 3-layer SSOT implementation of `MemoryRepository`.

3-Layer Data Separation (Round-3 Review + MYN North Star):
  1. `memories`       : Colorless factual memory + non-text internal dynamics
                        (vividness V_e, power-law strength S_m, decay_beta, recall_count,
                        affective-only afterglow axes, and EmbeddingGemma 2 float32 BLOB).
                        COMPLETELY STRIPPED on persona distribution ("○○式ゆかり").
  2. `internal_logs`  : Autonomous thoughts / reflections (NEVER injected into prompts;
                        only anonymized rows eligible for Growth LoRA / distribution).
  3. `instinct_state` : Homeostasis / instinct state key-value store.

Persistence only — prompt formatting lives in `mvp.prompt_formatter`.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mvp.affect_engine import (
    DEFAULT_BETA0,
    DEFAULT_FORGET_TAU,
    DEFAULT_T0_DAYS,
    compute_activation,
    compute_rehearsal_update,
    filter_affective_axes,
    reconsolidate_affect,
)
from mvp.embedding_provider import cosine_similarity, pack_embedding, unpack_embedding
from mvp.ports import InstinctState, InternalLogRecord, MemoryRecord

_SECONDS_PER_DAY = 86400.0

_MEMORIES_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("vividness", "REAL NOT NULL DEFAULT 0.30"),
    ("strength", "REAL NOT NULL DEFAULT 0.30"),
    ("decay_beta", "REAL NOT NULL DEFAULT 0.35"),
    ("recall_count", "INTEGER NOT NULL DEFAULT 0"),
    ("last_recalled_at", "REAL NOT NULL DEFAULT 0.0"),
    ("affect_axes_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("embedding", "BLOB"),
)


def _row_to_memory_record(r: sqlite3.Row) -> MemoryRecord:
    raw_aff = r["affect_axes_json"] if "affect_axes_json" in r.keys() else "{}"
    try:
        aff_dict = json.loads(raw_aff) if raw_aff else {}
        if not isinstance(aff_dict, dict):
            aff_dict = {}
    except (ValueError, TypeError):
        aff_dict = {}
    clean_aff = filter_affective_axes(aff_dict)
    emb_blob = r["embedding"] if "embedding" in r.keys() else None
    last_rec = float(r["last_recalled_at"] or 0.0) if "last_recalled_at" in r.keys() else 0.0
    if last_rec <= 0.0 and "created_at" in r.keys():
        last_rec = float(r["created_at"] or 0.0)
    return MemoryRecord(
        id=int(r["id"]),
        entity=str(r["entity"]),
        attr=str(r["attr"]),
        value=str(r["value"]),
        text=str(r["text"]),
        layer=str(r["layer"]),
        status=str(r["status"]),
        vividness=float(r["vividness"]) if "vividness" in r.keys() else 0.30,
        strength=float(r["strength"]) if "strength" in r.keys() else 0.30,
        decay_beta=float(r["decay_beta"]) if "decay_beta" in r.keys() else DEFAULT_BETA0,
        recall_count=int(r["recall_count"]) if "recall_count" in r.keys() else 0,
        last_recalled_at=last_rec,
        affect_axes=tuple(sorted(clean_aff.items())),
        has_embedding=bool(emb_blob),
    )


class MemoryStore:
    """SQLite 3-layer SSOT implementing `mvp.ports.MemoryRepository`."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity TEXT NOT NULL DEFAULT '',
                attr TEXT NOT NULL DEFAULT '',
                value TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL,
                layer TEXT NOT NULL CHECK(layer IN ('base', 'delta')),
                status TEXT NOT NULL CHECK(status IN ('active', 'deleted')) DEFAULT 'active',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                vividness REAL NOT NULL DEFAULT 0.30,
                strength REAL NOT NULL DEFAULT 0.30,
                decay_beta REAL NOT NULL DEFAULT 0.35,
                recall_count INTEGER NOT NULL DEFAULT 0,
                last_recalled_at REAL NOT NULL DEFAULT 0.0,
                affect_axes_json TEXT NOT NULL DEFAULT '{}',
                embedding BLOB
            );
            CREATE TABLE IF NOT EXISTS internal_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL DEFAULT 'thought',
                content TEXT NOT NULL,
                anonymized INTEGER NOT NULL DEFAULT 0 CHECK(anonymized IN (0, 1)),
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS instinct_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            INSERT OR IGNORE INTO meta (key, value) VALUES ('needs_full_recompile', '0');
            INSERT OR IGNORE INTO meta (key, value) VALUES ('has_pending_overwrites', '0');
            """
        )
        # Safe additive migration for pre-existing MVP databases
        existing_cols = {
            row["name"] for row in self.conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        for col_name, col_def in _MEMORIES_MIGRATIONS:
            if col_name not in existing_cols:
                self.conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _get_meta_flag(self, key: str) -> bool:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return bool(row and row["value"] == "1")

    def _set_meta_flag(self, key: str, value: bool) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, "1" if value else "0"),
        )
        self.conn.commit()

    @property
    def needs_full_recompile(self) -> bool:
        return self._get_meta_flag("needs_full_recompile")

    @property
    def has_pending_overwrites(self) -> bool:
        return self._get_meta_flag("has_pending_overwrites")

    def _set_recompile_flag(self, needed: bool) -> None:
        self._set_meta_flag("needs_full_recompile", needed)

    # --- Layer 1: Factual memories ---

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
    ) -> int:
        if layer not in ("base", "delta"):
            raise ValueError(f"Invalid layer: {layer}")
        ts = float(now) if now is not None else time.time()
        v_clamped = round(max(0.05, min(1.0, float(vividness))), 4)
        # Physiological axes are strictly stripped before storing emotional afterglow
        aff_clean = filter_affective_axes(affect_axes)
        aff_json = json.dumps(aff_clean, ensure_ascii=False, sort_keys=True)
        emb_blob = pack_embedding(embedding) if embedding is not None else None

        # Detect overwrite of an existing active (entity, attr) fact with a different value
        is_overwrite = False
        if entity.strip() and attr.strip():
            prev = self.conn.execute(
                "SELECT id, value FROM memories "
                "WHERE entity = ? AND attr = ? AND status = 'active' ORDER BY id DESC LIMIT 1",
                (entity, attr),
            ).fetchone()
            if prev is not None and str(prev["value"]) != value:
                is_overwrite = True

        cur = self.conn.execute(
            "INSERT INTO memories ("
            "entity, attr, value, text, layer, status, created_at, updated_at, "
            "vividness, strength, decay_beta, recall_count, last_recalled_at, "
            "affect_axes_json, embedding"
            ") VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, 0, ?, ?, ?)",
            (
                entity,
                attr,
                value,
                text,
                layer,
                ts,
                ts,
                v_clamped,
                v_clamped,
                DEFAULT_BETA0,
                ts,
                aff_json,
                emb_blob,
            ),
        )
        if is_overwrite and layer == "delta":
            self.conn.execute(
                "INSERT INTO meta (key, value) VALUES ('has_pending_overwrites', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = '1'"
            )
        self.conn.commit()
        return int(cur.lastrowid)

    def delete_fact(self, fact_id: int) -> bool:
        """Mark a fact deleted and require full Stop-the-World re-prefill (no tombstone append)."""
        now = time.time()
        cur = self.conn.execute(
            "UPDATE memories SET status = 'deleted', updated_at = ? WHERE id = ? AND status = 'active'",
            (now, fact_id),
        )
        if cur.rowcount > 0:
            self._set_recompile_flag(True)
            return True
        return False

    def list_facts(
        self, *, layer: str | None = None, active_only: bool = True
    ) -> list[MemoryRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if layer is not None:
            clauses.append("layer = ?")
            params.append(layer)
        if active_only:
            clauses.append("status = 'active'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT id, entity, attr, value, text, layer, status, created_at, "
            f"vividness, strength, decay_beta, recall_count, last_recalled_at, "
            f"affect_axes_json, embedding FROM memories {where} ORDER BY id ASC",
            params,
        ).fetchall()
        return [_row_to_memory_record(r) for r in rows]

    def list_active_epoch_facts(
        self,
        *,
        layer: str | None = None,
        now: float | None = None,
        min_activation: float = DEFAULT_FORGET_TAU,
    ) -> list[MemoryRecord]:
        """Return active facts whose power-law activation R_m(t) >= min_activation.

        Original rows are permanently retained in SQLite even when R_m(t) < tau
        (forgetting = activation decay below threshold, never destructive erasure).
        Called only at epoch boundaries (startup / reseed / idle compact) to preserve
        Prefix KV Cache stability.
        """
        ts = float(now) if now is not None else time.time()
        facts = self.list_facts(layer=layer, active_only=True)
        out: list[MemoryRecord] = []
        for rec in facts:
            dt_days = max(0.0, (ts - rec.last_recalled_at) / _SECONDS_PER_DAY) if rec.last_recalled_at > 0 else 0.0
            act = compute_activation(
                rec.strength, dt_days, t0_days=DEFAULT_T0_DAYS, beta=rec.decay_beta
            )
            if act >= min_activation:
                out.append(rec)
        return out

    def update_fact_embedding(self, fact_id: int, embedding: Sequence[float]) -> bool:
        blob = pack_embedding(embedding)
        cur = self.conn.execute(
            "UPDATE memories SET embedding = ?, updated_at = ? WHERE id = ?",
            (blob, time.time(), fact_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def search_similar_facts(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 8,
        now: float | None = None,
        min_activation: float = 0.0,
    ) -> list[tuple[MemoryRecord, float, float]]:
        """Cosine-similarity search over active facts with stored embeddings.

        Returns list of `(MemoryRecord, cosine_similarity, activation_Rm)` sorted by
        cosine similarity descending.
        """
        if not query_embedding or top_k <= 0:
            return []
        ts = float(now) if now is not None else time.time()
        rows = self.conn.execute(
            "SELECT id, entity, attr, value, text, layer, status, created_at, "
            "vividness, strength, decay_beta, recall_count, last_recalled_at, "
            "affect_axes_json, embedding FROM memories "
            "WHERE status = 'active' AND embedding IS NOT NULL ORDER BY id ASC"
        ).fetchall()
        scored: list[tuple[MemoryRecord, float, float]] = []
        for r in rows:
            vec = unpack_embedding(r["embedding"])
            if len(vec) != len(query_embedding):
                continue
            rec = _row_to_memory_record(r)
            dt_days = max(0.0, (ts - rec.last_recalled_at) / _SECONDS_PER_DAY) if rec.last_recalled_at > 0 else 0.0
            act = compute_activation(
                rec.strength, dt_days, t0_days=DEFAULT_T0_DAYS, beta=rec.decay_beta
            )
            if act < min_activation:
                continue
            sim = cosine_similarity(query_embedding, vec)
            scored.append((rec, sim, act))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def record_rehearsal(
        self,
        fact_id: int,
        *,
        similarity: float,
        now: float | None = None,
        current_affect: Mapping[str, float] | None = None,
        current_arousal: float = 0.0,
    ) -> MemoryRecord | None:
        """Strengthen a recalled fact via spacing effect and gently reconsolidate affect."""
        row = self.conn.execute(
            "SELECT id, entity, attr, value, text, layer, status, created_at, "
            "vividness, strength, decay_beta, recall_count, last_recalled_at, "
            "affect_axes_json, embedding FROM memories WHERE id = ? AND status = 'active'",
            (fact_id,),
        ).fetchone()
        if row is None:
            return None
        rec = _row_to_memory_record(row)
        ts = float(now) if now is not None else time.time()
        dt_days = max(0.0, (ts - rec.last_recalled_at) / _SECONDS_PER_DAY) if rec.last_recalled_at > 0 else 0.0
        new_s, new_beta, new_cnt = compute_rehearsal_update(
            rec.strength,
            rec.decay_beta,
            rec.recall_count,
            dt_days,
            similarity,
        )
        new_aff = reconsolidate_affect(
            rec.affect_dict(), current_affect, current_arousal
        )
        self.conn.execute(
            "UPDATE memories SET strength = ?, decay_beta = ?, recall_count = ?, "
            "last_recalled_at = ?, affect_axes_json = ?, updated_at = ? WHERE id = ?",
            (
                new_s,
                new_beta,
                new_cnt,
                ts,
                json.dumps(new_aff, ensure_ascii=False, sort_keys=True),
                ts,
                fact_id,
            ),
        )
        self.conn.commit()
        updated = self.conn.execute(
            "SELECT id, entity, attr, value, text, layer, status, created_at, "
            "vividness, strength, decay_beta, recall_count, last_recalled_at, "
            "affect_axes_json, embedding FROM memories WHERE id = ?",
            (fact_id,),
        ).fetchone()
        return _row_to_memory_record(updated) if updated is not None else None

    def compact(self) -> int:
        """Stop-the-World compaction: drop deleted rows and fold active deltas into Base."""
        now = time.time()
        self.conn.execute("DELETE FROM memories WHERE status = 'deleted'")
        # If multiple active rows share the same non-empty (entity, attr), keep only the latest id
        self.conn.execute(
            """
            DELETE FROM memories
            WHERE entity != '' AND attr != ''
              AND id NOT IN (
                  SELECT MAX(id) FROM memories
                  WHERE entity != '' AND attr != '' AND status = 'active'
                  GROUP BY entity, attr
              )
            """
        )
        cur = self.conn.execute(
            "UPDATE memories SET layer = 'base', updated_at = ? WHERE layer = 'delta' AND status = 'active'",
            (now,),
        )
        self._set_meta_flag("needs_full_recompile", False)
        self._set_meta_flag("has_pending_overwrites", False)
        return int(cur.rowcount)

    # --- Layer 2: Internal thought logs (NEVER injected into prompts) ---

    def add_internal_log(
        self, content: str, *, kind: str = "thought", anonymized: bool = False
    ) -> int:
        now = time.time()
        cur = self.conn.execute(
            "INSERT INTO internal_logs (kind, content, anonymized, created_at) VALUES (?, ?, ?, ?)",
            (kind, content, 1 if anonymized else 0, now),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_internal_logs(
        self, *, kind: str | None = None, anonymized_only: bool = False
    ) -> list[InternalLogRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if anonymized_only:
            clauses.append("anonymized = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT id, kind, content, anonymized, created_at FROM internal_logs {where} ORDER BY id ASC",
            params,
        ).fetchall()
        return [
            InternalLogRecord(
                id=int(r["id"]),
                kind=str(r["kind"]),
                content=str(r["content"]),
                anonymized=bool(r["anonymized"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    # --- Layer 3: Instinct state ---

    def set_instinct(self, key: str, value: str) -> None:
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO instinct_state (key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, now),
        )
        self.conn.commit()

    def get_instinct(self, key: str) -> InstinctState | None:
        row = self.conn.execute(
            "SELECT key, value, updated_at FROM instinct_state WHERE key = ?",
            (key,),
        ).fetchone()
        if not row:
            return None
        return InstinctState(
            key=str(row["key"]),
            value=str(row["value"]),
            updated_at=float(row["updated_at"]),
        )

    def list_instincts(self) -> list[InstinctState]:
        rows = self.conn.execute(
            "SELECT key, value, updated_at FROM instinct_state ORDER BY key ASC"
        ).fetchall()
        return [
            InstinctState(
                key=str(r["key"]),
                value=str(r["value"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    # --- Distribution Export (strips Layer 1 `memories`, embeddings, affect_axes, and non-anonymized logs) ---

    def export_distribution_snapshot(self) -> dict[str, Any]:
        """Export persona distribution bundle ("○○式ゆかり") with ZERO personal factual memories."""
        anon_logs = self.list_internal_logs(anonymized_only=True)
        instincts = self.list_instincts()
        return {
            "internal_logs": [
                {"kind": log.kind, "content": log.content, "created_at": log.created_at}
                for log in anon_logs
            ],
            "instinct_state": {st.key: st.value for st in instincts},
        }
