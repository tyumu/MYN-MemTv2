"""SQLite single-file SSOT memory store for MYN-MemTv2 3-component MVP.

Design rules (validated by Kill Tests 1-4):
  - Single `<memory_state>` system block (no fake user/assistant turns).
  - Scoped 3-line instruction (`scoped_prompt_only`) separating personal memory from casual/general chat.
  - Deterministic Base ordering (`id ASC`) for 100% prefix KV cache hits in `llama-server`.
  - Append-only Delta (`<memory_update>`) for fast daytime additions/overwrites.
  - `DELETE` sets `needs_full_recompile = True` (never tombstone-append, avoiding white-bear leaks).
  - Stop-the-World `compact()` merges active deltas into Base during idle/night.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

# Persona-free / tone-free structural constraint (no roleplay, no fixed refusal phrase).
SCOPED_SYS_RULES = (
    "<memory_state> および <memory_update> には既知の事実が記録されている。"
    "記録と矛盾する内容や、記載のない人物・属性を事実として捏造しないこと。"
    "記憶に依存しない話題はその制約を受けない。"
)


@dataclass
class MemoryRecord:
    id: int
    entity: str
    attr: str
    value: str
    text: str
    layer: str
    status: str


class MemoryStore:
    """Single-file SQLite SSOT backing Base + Delta Prefix KV caching."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path))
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

    def list_facts(self, *, layer: str | None = None, active_only: bool = True) -> list[MemoryRecord]:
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

    def build_base_system_prompt(self, extra_rules: str = "") -> str:
        """Build deterministic `<memory_state>` system prompt from active Base facts."""
        base_facts = self.list_facts(layer="base", active_only=True)
        body = "\n".join(f.text for f in base_facts)
        rules = SCOPED_SYS_RULES + (f"\n{extra_rules}" if extra_rules else "")
        return f"{rules}\n\n<memory_state>\n{body}\n</memory_state>"

    def build_delta_update_message(self, wave_label: str = "live") -> str:
        """Render active Delta facts as an appendable `<memory_update>` block."""
        delta_facts = self.list_facts(layer="delta", active_only=True)
        if not delta_facts:
            return ""
        body = "\n".join(f.text for f in delta_facts)
        return f'<memory_update wave="{wave_label}">\n{body}\n</memory_update>'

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
