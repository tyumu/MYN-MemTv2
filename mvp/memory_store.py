"""SQLite single-file 3-layer SSOT implementation of `MemoryRepository`.

3-Layer Data Separation (Round-3 Review + MYN North Star + Round 1 Carbon Audit C-3, C-5, S-1, S-2):
  1. `memories`       : Colorless factual memory + non-text internal dynamics
                        (vividness V_e, power-law strength S_m, decay_beta, recall_count,
                        affective-only afterglow axes, and EmbeddingGemma 2 float32 BLOB).
                        COMPLETELY STRIPPED on persona distribution ("○○式ゆかり").
                        Overwritten history is retained non-destructively as `status='superseded'`
                        (explicit privacy retractions via `delete_fact` are purged on `compact()`).
  2. `internal_logs`  : Autonomous thoughts / reflections (NEVER injected into prompts;
                        only anonymized rows eligible for Growth LoRA / distribution).
  3. `instinct_state` : Homeostasis / instinct state key-value store (whitelist + numeric
                        validation enforced on distribution export to block PII leaks).

Thread safety: guarded by `threading.RLock`, `PRAGMA journal_mode=WAL`, and atomic
commit/rollback transactions across all reads/writes.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
import unicodedata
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

logger = logging.getLogger(__name__)

try:
    import numpy as _np
except ImportError:
    _np = None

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

# Whitelisted homeostasis / instinct keys eligible for "○○式ゆかり" distribution export (S-1)
ALLOWED_INSTINCT_KEYS: frozenset[str] = frozenset(
    {
        "hunger",
        "sleepiness",
        "energy",
        "loneliness",
        "curiosity",
        "mood",
        "frustration",
        "appetite",
        "sleep_drive",
        "entertainment",
        "sloth",
        "boredom",
        "fatigue",
    }
)

_PII_PATTERN = re.compile(
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|(?<!\d)0\d{1,4}-\d{1,4}-\d{3,4}(?!\d)"
    r"|(?<!\d)0[5789]0\d{8}(?!\d)"
    r"|(?<!\d)\d{3}-\d{4}(?!\d))"
)
_DASH_TRANSLATION = str.maketrans("−ー―‐–—ｰ", "-------")


def _contains_pii(text: str) -> bool:
    """Normalize NFKC & fullwidth dashes before PII scanning so fullwidth phone/postal strings are caught."""
    norm = unicodedata.normalize("NFKC", text).translate(_DASH_TRANSLATION)
    return bool(_PII_PATTERN.search(norm))


def _is_numeric_str(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _row_to_memory_record(r: sqlite3.Row) -> MemoryRecord:
    keys = r.keys()
    raw_aff = r["affect_axes_json"] if "affect_axes_json" in keys else "{}"
    try:
        aff_dict = json.loads(raw_aff) if raw_aff else {}
        if not isinstance(aff_dict, dict):
            aff_dict = {}
    except (ValueError, TypeError):
        aff_dict = {}
    clean_aff = filter_affective_axes(aff_dict)
    emb_blob = r["embedding"] if "embedding" in keys else None
    last_rec = float(r["last_recalled_at"] or 0.0) if "last_recalled_at" in keys else 0.0
    if last_rec <= 0.0 and "created_at" in keys:
        last_rec = float(r["created_at"] or 0.0)
    return MemoryRecord(
        id=int(r["id"]),
        entity=str(r["entity"]),
        attr=str(r["attr"]),
        value=str(r["value"]),
        text=str(r["text"]),
        layer=str(r["layer"]),
        status=str(r["status"]),
        vividness=float(r["vividness"]) if "vividness" in keys else 0.30,
        strength=float(r["strength"]) if "strength" in keys else 0.30,
        decay_beta=float(r["decay_beta"]) if "decay_beta" in keys else DEFAULT_BETA0,
        recall_count=int(r["recall_count"]) if "recall_count" in keys else 0,
        last_recalled_at=last_rec,
        affect_axes=tuple(sorted(clean_aff.items())),
        has_embedding=bool(emb_blob),
    )


class MemoryStore:
    """Thread-safe WAL SQLite 3-layer SSOT implementing `mvp.ports.MemoryRepository`."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        # Lightweight in-memory embedding matrix cache (invalidated automatically on every write, S-2)
        self._emb_cache_key: int | None = None
        self._emb_cache_rows: list[tuple[int, float, float, float]] = []
        self._emb_cache_mat: Any = None
        self._emb_cache_vecs: list[list[float]] = []
        self._init_schema()

    def _invalidate_emb_cache_locked(self) -> None:
        self._emb_cache_key = None
        self._emb_cache_rows = []
        self._emb_cache_mat = None
        self._emb_cache_vecs = []

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity TEXT NOT NULL DEFAULT '',
                    attr TEXT NOT NULL DEFAULT '',
                    value TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    layer TEXT NOT NULL CHECK(layer IN ('base', 'delta')),
                    status TEXT NOT NULL CHECK(status IN ('active', 'deleted', 'superseded')) DEFAULT 'active',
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
            # 1. Safe additive column migration for pre-existing MVP databases
            existing_cols = {
                row["name"] for row in self.conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            for col_name, col_def in _MEMORIES_MIGRATIONS:
                if col_name not in existing_cols:
                    self.conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")

            # 2. Migrate legacy 2-state CHECK constraint ('active','deleted') to 3-state (+'superseded')
            tbl_row = self.conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories'"
            ).fetchone()
            tbl_sql = str(tbl_row["sql"]) if tbl_row and tbl_row["sql"] else ""
            if "'superseded'" not in tbl_sql:
                self._migrate_memories_status_check_locked()

            self.conn.commit()

    def _migrate_memories_status_check_locked(self) -> None:
        """Rebuild `memories` table atomically to allow non-destructive `status='superseded'`."""
        self.conn.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE memories_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity TEXT NOT NULL DEFAULT '',
                attr TEXT NOT NULL DEFAULT '',
                value TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL,
                layer TEXT NOT NULL CHECK(layer IN ('base', 'delta')),
                status TEXT NOT NULL CHECK(status IN ('active', 'deleted', 'superseded')) DEFAULT 'active',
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
            INSERT INTO memories_new (
                id, entity, attr, value, text, layer, status, created_at, updated_at,
                vividness, strength, decay_beta, recall_count, last_recalled_at,
                affect_axes_json, embedding
            )
            SELECT
                id, entity, attr, value, text, layer, status, created_at, updated_at,
                vividness, strength, decay_beta, recall_count, last_recalled_at,
                affect_axes_json, embedding
            FROM memories;
            DROP TABLE memories;
            ALTER TABLE memories_new RENAME TO memories;
            COMMIT;
            """
        )

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else None

    def _set_meta_locked(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    @property
    def needs_full_recompile(self) -> bool:
        return self._get_meta("needs_full_recompile") == "1"

    @property
    def has_pending_overwrites(self) -> bool:
        return self._get_meta("has_pending_overwrites") == "1"

    def ensure_embedding_metadata(self, model_name: str, dim: int) -> tuple[bool, str]:
        """Record or verify embedding model & MRL dim in `meta` table (Carbon Audit S-2)."""
        with self._lock:
            prev_model = self._get_meta("embedding_model")
            prev_dim = self._get_meta("embedding_dim")
            if prev_model is None and prev_dim is None:
                try:
                    self._set_meta_locked("embedding_model", model_name)
                    self._set_meta_locked("embedding_dim", str(int(dim)))
                    self.conn.commit()
                except Exception:
                    self.conn.rollback()
                    raise
                return True, "initialized"
            if prev_model != model_name or prev_dim != str(int(dim)):
                msg = f"embedding_mismatch:stored=({prev_model},{prev_dim}),current=({model_name},{dim})"
                logger.warning("MemoryStore: %s", msg)
                return False, msg
            return True, "matched"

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
        norm_entity = entity.strip()
        norm_attr = attr.strip()
        norm_value = value.strip()
        norm_text = text.strip()
        ts = float(now) if now is not None else time.time()
        v_clamped = round(max(0.05, min(1.0, float(vividness))), 4)
        aff_clean = filter_affective_axes(affect_axes)
        aff_json = json.dumps(aff_clean, ensure_ascii=False, sort_keys=True)
        emb_blob = pack_embedding(embedding) if embedding is not None else None

        with self._lock:
            try:
                is_overwrite = False
                if norm_entity and norm_attr:
                    prev = self.conn.execute(
                        "SELECT id, value FROM memories "
                        "WHERE entity = ? AND attr = ? AND status = 'active' ORDER BY id DESC LIMIT 1",
                        (norm_entity, norm_attr),
                    ).fetchone()
                    if prev is not None and str(prev["value"]).strip() != norm_value:
                        is_overwrite = True

                cur = self.conn.execute(
                    "INSERT INTO memories ("
                    "entity, attr, value, text, layer, status, created_at, updated_at, "
                    "vividness, strength, decay_beta, recall_count, last_recalled_at, "
                    "affect_axes_json, embedding"
                    ") VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                    (
                        norm_entity,
                        norm_attr,
                        norm_value,
                        norm_text,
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
                    self._set_meta_locked("has_pending_overwrites", "1")
                self._invalidate_emb_cache_locked()
                self.conn.commit()
                return int(cur.lastrowid)
            except Exception:
                self.conn.rollback()
                raise

    def delete_fact(self, fact_id: int) -> bool:
        """Mark a fact deleted (explicit privacy retraction -> Stop-the-World purge on compact)."""
        now = time.time()
        with self._lock:
            try:
                cur = self.conn.execute(
                    "UPDATE memories SET status = 'deleted', updated_at = ? "
                    "WHERE id = ? AND status = 'active'",
                    (now, fact_id),
                )
                changed = cur.rowcount > 0
                if changed:
                    self._set_meta_locked("needs_full_recompile", "1")
                    self._invalidate_emb_cache_locked()
                self.conn.commit()
                return changed
            except Exception:
                self.conn.rollback()
                raise

    def supersede_fact(self, fact_id: int) -> bool:
        """Non-destructively mark an overwritten fact as `superseded` (retained in SQLite history)."""
        now = time.time()
        with self._lock:
            try:
                cur = self.conn.execute(
                    "UPDATE memories SET status = 'superseded', updated_at = ? "
                    "WHERE id = ? AND status = 'active'",
                    (now, fact_id),
                )
                changed = cur.rowcount > 0
                if changed:
                    self._set_meta_locked("has_pending_overwrites", "1")
                    self._invalidate_emb_cache_locked()
                self.conn.commit()
                return changed
            except Exception:
                self.conn.rollback()
                raise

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
        with self._lock:
            rows = self.conn.execute(
                f"SELECT id, entity, attr, value, text, layer, status, created_at, "
                f"vividness, strength, decay_beta, recall_count, last_recalled_at, "
                f"affect_axes_json, embedding FROM memories {where} ORDER BY id ASC",
                params,
            ).fetchall()
        return [_row_to_memory_record(r) for r in rows]

    def list_deleted_facts(self) -> list[MemoryRecord]:
        """Return facts currently pending purge (`status='deleted'`) for summary sanitization."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, entity, attr, value, text, layer, status, created_at, "
                "vividness, strength, decay_beta, recall_count, last_recalled_at, "
                "affect_axes_json, embedding FROM memories WHERE status = 'deleted' ORDER BY id ASC"
            ).fetchall()
        return [_row_to_memory_record(r) for r in rows]

    def list_active_epoch_facts(
        self,
        *,
        layer: str | None = None,
        now: float | None = None,
        min_activation: float = DEFAULT_FORGET_TAU,
        max_facts: int | None = None,
        max_chars: int | None = None,
    ) -> list[MemoryRecord]:
        """Return active facts whose power-law activation R_m(t) >= min_activation.

        When `max_facts` or `max_chars` is set, selects the highest-activation facts
        within budget, then returns them sorted deterministically by `id ASC` so Base
        `<memory_state>` prompt hashes and Prefix KV caches stay stable.
        Original rows remain permanently in SQLite even when R_m(t) < tau or capped out.
        """
        if max_facts is not None and max_facts <= 0:
            return []
        if max_chars is not None and max_chars <= 0:
            return []
        ts = float(now) if now is not None else time.time()
        facts = self.list_facts(layer=layer, active_only=True)
        scored: list[tuple[float, MemoryRecord]] = []
        for rec in facts:
            dt_days = (
                max(0.0, (ts - rec.last_recalled_at) / _SECONDS_PER_DAY)
                if rec.last_recalled_at > 0
                else 0.0
            )
            act = compute_activation(
                rec.strength, dt_days, t0_days=DEFAULT_T0_DAYS, beta=rec.decay_beta
            )
            if act >= min_activation:
                scored.append((act, rec))
        if max_facts is None and max_chars is None:
            return [rec for _, rec in scored]

        scored.sort(key=lambda item: (item[0], item[1].id), reverse=True)
        selected: list[MemoryRecord] = []
        used_chars = 0
        for _act, rec in scored:
            if max_facts is not None and len(selected) >= max_facts:
                break
            line_len = len(rec.text) + 1
            if max_chars is not None and used_chars + line_len > max_chars:
                continue
            selected.append(rec)
            used_chars += line_len
        selected.sort(key=lambda rec: rec.id)
        return selected

    def update_fact_embedding(self, fact_id: int, embedding: Sequence[float]) -> bool:
        blob = pack_embedding(embedding)
        with self._lock:
            try:
                cur = self.conn.execute(
                    "UPDATE memories SET embedding = ?, updated_at = ? WHERE id = ?",
                    (blob, time.time(), fact_id),
                )
                self._invalidate_emb_cache_locked()
                self.conn.commit()
                return cur.rowcount > 0
            except Exception:
                self.conn.rollback()
                raise

    def _ensure_emb_cache_locked(self, q_dim: int) -> None:
        """Build normalized in-memory matrix of active fact embeddings for sub-10ms 5k search (S-2)."""
        if self._emb_cache_key == q_dim:
            return
        expected_bytes = q_dim * 4
        rows = self.conn.execute(
            "SELECT id, strength, decay_beta, last_recalled_at, created_at, embedding "
            "FROM memories WHERE status = 'active' AND embedding IS NOT NULL ORDER BY id ASC"
        ).fetchall()
        meta_rows: list[tuple[int, float, float, float]] = []
        raw_blobs: list[bytes] = []
        dim_mismatch = 0
        for r in rows:
            raw_b = bytes(r["embedding"])
            if len(raw_b) != expected_bytes:
                dim_mismatch += 1
                continue
            last_rec = float(r["last_recalled_at"] or 0.0) or float(r["created_at"] or 0.0)
            meta_rows.append(
                (int(r["id"]), float(r["strength"]), float(r["decay_beta"]), last_rec)
            )
            raw_blobs.append(raw_b)
        if dim_mismatch > 0:
            logger.warning(
                "MemoryStore.search_similar_facts: skipped %d rows with mismatched embedding dim (expected %d)",
                dim_mismatch,
                q_dim,
            )
        self._emb_cache_rows = meta_rows
        if not meta_rows:
            self._emb_cache_mat = None
            self._emb_cache_vecs = []
        elif _np is not None:
            mat = _np.frombuffer(b"".join(raw_blobs), dtype="<f4").reshape(len(meta_rows), q_dim).copy()
            norms = _np.linalg.norm(mat, axis=1, keepdims=True)
            safe_norms = _np.where(norms > 1e-12, norms, 1.0)
            mat /= safe_norms
            mat = _np.where(norms > 1e-12, mat, 0.0)
            self._emb_cache_mat = mat
            self._emb_cache_vecs = []
        else:
            self._emb_cache_mat = None
            self._emb_cache_vecs = [unpack_embedding(b) for b in raw_blobs]
        self._emb_cache_key = q_dim

    def search_similar_facts(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 8,
        now: float | None = None,
        min_activation: float = 0.0,
    ) -> list[tuple[MemoryRecord, float, float]]:
        """Sub-10ms vectorized cosine search over active facts; hydrates only top-K rows (S-2)."""
        if not query_embedding or top_k <= 0:
            return []
        ts = float(now) if now is not None else time.time()
        q_dim = len(query_embedding)

        with self._lock:
            self._ensure_emb_cache_locked(q_dim)
            if not self._emb_cache_rows:
                return []

            if _np is not None and self._emb_cache_mat is not None:
                q_arr = _np.asarray(query_embedding, dtype=_np.float32)
                q_norm = float(_np.linalg.norm(q_arr))
                if q_norm <= 1e-12:
                    return []
                sims_arr = self._emb_cache_mat @ (q_arr / q_norm)
                sims_list = sims_arr.tolist()
            else:
                sims_list = [cosine_similarity(query_embedding, v) for v in self._emb_cache_vecs]

            candidates: list[tuple[float, int, float]] = []
            for idx, (fid, strength, beta, last_rec) in enumerate(self._emb_cache_rows):
                dt_days = max(0.0, (ts - last_rec) / _SECONDS_PER_DAY) if last_rec > 0 else 0.0
                act = compute_activation(strength, dt_days, t0_days=DEFAULT_T0_DAYS, beta=beta)
                if act < min_activation:
                    continue
                candidates.append((float(sims_list[idx]), fid, act))

            if not candidates:
                return []
            candidates.sort(key=lambda item: item[0], reverse=True)
            top_items = candidates[:top_k]
            top_ids = [fid for _, fid, _ in top_items]
            placeholders = ",".join("?" for _ in top_ids)
            rows = self.conn.execute(
                f"SELECT id, entity, attr, value, text, layer, status, created_at, "
                f"vividness, strength, decay_beta, recall_count, last_recalled_at, "
                f"affect_axes_json, embedding FROM memories WHERE id IN ({placeholders})",
                top_ids,
            ).fetchall()
            rec_map = {int(r["id"]): _row_to_memory_record(r) for r in rows}

        return [
            (rec_map[fid], sim, act)
            for sim, fid, act in top_items
            if fid in rec_map
        ]

    def record_rehearsal(
        self,
        fact_id: int,
        *,
        similarity: float,
        similarity_weight: float = 1.0,
        now: float | None = None,
        current_affect: Mapping[str, float] | None = None,
        current_arousal: float = 0.0,
    ) -> MemoryRecord | None:
        """Strengthen a recalled fact via spacing effect and gently reconsolidate affect."""
        with self._lock:
            try:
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
                dt_days = (
                    max(0.0, (ts - rec.last_recalled_at) / _SECONDS_PER_DAY)
                    if rec.last_recalled_at > 0
                    else 0.0
                )
                new_s, new_beta, new_cnt, spaced_hit = compute_rehearsal_update(
                    rec.strength,
                    rec.decay_beta,
                    rec.recall_count,
                    dt_days,
                    similarity,
                )
                # Carbon Audit W-5: do not reset forgetting timer on immediate repetition
                new_last_rec = ts if spaced_hit else rec.last_recalled_at
                new_aff = reconsolidate_affect(
                    rec.affect_dict(),
                    current_affect,
                    current_arousal,
                    similarity_weight=similarity_weight,
                )
                self.conn.execute(
                    "UPDATE memories SET strength = ?, decay_beta = ?, recall_count = ?, "
                    "last_recalled_at = ?, affect_axes_json = ?, updated_at = ? WHERE id = ?",
                    (
                        new_s,
                        new_beta,
                        new_cnt,
                        new_last_rec,
                        json.dumps(new_aff, ensure_ascii=False, sort_keys=True),
                        ts,
                        fact_id,
                    ),
                )
                self._invalidate_emb_cache_locked()
                self.conn.commit()
                updated = self.conn.execute(
                    "SELECT id, entity, attr, value, text, layer, status, created_at, "
                    "vividness, strength, decay_beta, recall_count, last_recalled_at, "
                    "affect_axes_json, embedding FROM memories WHERE id = ?",
                    (fact_id,),
                ).fetchone()
                return _row_to_memory_record(updated) if updated is not None else None
            except Exception:
                self.conn.rollback()
                raise

    def compact(self) -> int:
        """Atomic Stop-the-World compaction:
        - Explicitly deleted facts (`status='deleted'`) are purged (user privacy retraction).
        - Overwritten older versions of `(entity, attr)` are marked `status='superseded'`
          (non-destructively preserved in SQLite history, excluded from `<memory_state>`).
        - Active deltas are promoted into `layer='base'`.
        """
        now = time.time()
        with self._lock:
            try:
                self.conn.execute("DELETE FROM memories WHERE status = 'deleted'")
                self.conn.execute(
                    """
                    UPDATE memories
                    SET status = 'superseded', updated_at = ?
                    WHERE status = 'active'
                      AND entity != '' AND attr != ''
                      AND id NOT IN (
                          SELECT MAX(id) FROM memories
                          WHERE entity != '' AND attr != '' AND status = 'active'
                          GROUP BY entity, attr
                      )
                    """,
                    (now,),
                )
                cur = self.conn.execute(
                    "UPDATE memories SET layer = 'base', updated_at = ? "
                    "WHERE layer = 'delta' AND status = 'active'",
                    (now,),
                )
                self._set_meta_locked("needs_full_recompile", "0")
                self._set_meta_locked("has_pending_overwrites", "0")
                self._invalidate_emb_cache_locked()
                self.conn.commit()
                return int(cur.rowcount)
            except Exception:
                self.conn.rollback()
                raise

    # --- Layer 2: Internal thought logs (NEVER injected into prompts) ---

    def add_internal_log(
        self, content: str, *, kind: str = "thought", anonymized: bool = False
    ) -> int:
        if anonymized and _contains_pii(content):
            raise ValueError("Refusing to mark internal_log with PII-like pattern as anonymized=True")
        now = time.time()
        with self._lock:
            try:
                cur = self.conn.execute(
                    "INSERT INTO internal_logs (kind, content, anonymized, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (kind, content, 1 if anonymized else 0, now),
                )
                self.conn.commit()
                return int(cur.lastrowid)
            except Exception:
                self.conn.rollback()
                raise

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
        with self._lock:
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
        with self._lock:
            try:
                self.conn.execute(
                    """
                    INSERT INTO instinct_state (key, value, updated_at) VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (key.strip(), str(value).strip(), now),
                )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

    def get_instinct(self, key: str) -> InstinctState | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT key, value, updated_at FROM instinct_state WHERE key = ?",
                (key.strip(),),
            ).fetchone()
        if not row:
            return None
        return InstinctState(
            key=str(row["key"]),
            value=str(row["value"]),
            updated_at=float(row["updated_at"]),
        )

    def list_instincts(self) -> list[InstinctState]:
        with self._lock:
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

    # --- Distribution Export ("○○式ゆかり"): strips Layer 1 + non-anon logs + non-whitelisted/non-numeric instincts ---

    def export_distribution_snapshot(self) -> dict[str, Any]:
        """Export persona distribution bundle with ZERO personal factual memories or format PII.

        Note: `_PII_PATTERN` only enforces format-level screening (email / phone / postal code)
        and does NOT detect free-form names or street addresses. Full "○○式ゆかり" distribution
        requires an upstream Layer 2 LLM anonymization + verification pipeline.
        """
        anon_logs = [
            log
            for log in self.list_internal_logs(anonymized_only=True)
            if not _contains_pii(log.content)
        ]
        safe_instincts = {
            st.key: st.value
            for st in self.list_instincts()
            if st.key in ALLOWED_INSTINCT_KEYS and _is_numeric_str(st.value)
        }
        return {
            "internal_logs": [
                {"kind": log.kind, "content": log.content, "created_at": log.created_at}
                for log in anon_logs
            ],
            "instinct_state": safe_instincts,
        }
