"""SQLite single-file 3-layer SSOT implementation of `MemoryRepository`.

3-Layer Data Separation (Round-3 Review):
  1. `memories`       : Factual memory only (neutral curator writes; stripped on persona distribution).
  2. `internal_logs`  : Autonomous thoughts / reflections (NEVER injected into prompts; anonymized rows for Growth LoRA).
  3. `instinct_state` : Hormone / instinct state key-value store.

Persistence only — prompt formatting lives in `mvp.prompt_formatter`.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from mvp.ports import InstinctState, InternalLogRecord, MemoryRecord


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
                updated_at REAL NOT NULL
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
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @property
    def needs_full_recompile(self) -> bool:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = 'needs_full_recompile'"
        ).fetchone()
        return bool(row and row["value"] == "1")

    def _set_recompile_flag(self, needed: bool) -> None:
        self.conn.execute(
            "UPDATE meta SET value = ? WHERE key = 'needs_full_recompile'",
            ("1" if needed else "0",),
        )
        self.conn.commit()

    # --- Layer 1: Factual memories ---

    def add_fact(
        self,
        text: str,
        *,
        entity: str = "",
        attr: str = "",
        value: str = "",
        layer: str = "delta",
    ) -> int:
        if layer not in ("base", "delta"):
            raise ValueError(f"Invalid layer: {layer}")
        now = time.time()
        cur = self.conn.execute(
            "INSERT INTO memories (entity, attr, value, text, layer, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 'active', ?, ?)",
            (entity, attr, value, text, layer, now, now),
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
        params: list[str] = []
        if layer is not None:
            clauses.append("layer = ?")
            params.append(layer)
        if active_only:
            clauses.append("status = 'active'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT id, entity, attr, value, text, layer, status FROM memories {where} ORDER BY id ASC",
            params,
        ).fetchall()
        return [MemoryRecord(**dict(r)) for r in rows]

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
        self._set_recompile_flag(False)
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

    # --- Distribution Export (strips Layer 1 `memories` and non-anonymized logs) ---

    def export_distribution_snapshot(self) -> dict[str, Any]:
        """Export persona distribution bundle with ZERO personal factual memories."""
        anon_logs = self.list_internal_logs(anonymized_only=True)
        instincts = self.list_instincts()
        return {
            "internal_logs": [
                {"kind": log.kind, "content": log.content, "created_at": log.created_at}
                for log in anon_logs
            ],
            "instinct_state": {st.key: st.value for st in instincts},
        }
