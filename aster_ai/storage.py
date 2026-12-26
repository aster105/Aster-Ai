"""SQLite persistent storage for conversations, settings, memories, and tool audit logs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import DB_PATH, AppConfig, ensure_directories, estimate_tokens


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ConversationRecord:
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass
class MessageRecord:
    id: int
    conversation_id: str
    role: str  # "user" | "assistant" | "system" | "tool"
    content: str
    model_id: str = ""
    routing_role: str = ""
    routing_reason: str = ""
    duration_ms: int = 0
    approx_tokens: int = 0
    created_at: str = ""
    meta_json: str = "{}"


@dataclass
class AuditRecord:
    id: int
    conversation_id: str
    tool_name: str
    arguments_json: str
    approved: bool
    status: str
    result_preview: str
    created_at: str


class Storage:
    """Thread-safe SQLite database layer for ASTER AI."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._init_schema()

    def _configure(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model_id TEXT NOT NULL DEFAULT '',
                    routing_role TEXT NOT NULL DEFAULT '',
                    routing_reason TEXT NOT NULL DEFAULT '',
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    approx_tokens INTEGER NOT NULL DEFAULT 0,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv
                    ON messages(conversation_id, id);

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'conversation',
                    source_conversation_id TEXT DEFAULT '',
                    source_message_id INTEGER DEFAULT NULL,
                    embedding_model TEXT NOT NULL,
                    dims INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memories_model
                    ON memories(embedding_model);

                CREATE TABLE IF NOT EXISTS tool_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    result_preview TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ── Settings ─────────────────────────────────────────────────────────────

    def load_config(self) -> AppConfig:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM settings WHERE key = 'app_config'"
            ).fetchone()
        if not row:
            return AppConfig()
        try:
            return AppConfig.from_dict(json.loads(row["value"]))
        except (ValueError, TypeError):
            return AppConfig()

    def save_config(self, config: AppConfig) -> None:
        payload = json.dumps(config.to_dict(), indent=2)
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES ('app_config', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (payload, now),
            )
            self._conn.commit()

    # ── Conversations ────────────────────────────────────────────────────────

    def create_conversation(self, title: str = "New Session") -> ConversationRecord:
        conv_id = uuid.uuid4().hex[:12]
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conv_id, title.strip() or "New Session", now, now),
            )
            self._conn.commit()
        return ConversationRecord(conv_id, title, now, now, 0)

    def list_conversations(self, search: str = "") -> List[ConversationRecord]:
        like = f"%{search.strip()}%"
        with self._lock:
            if search.strip():
                rows = self._conn.execute(
                    """
                    SELECT c.id, c.title, c.created_at, c.updated_at,
                           COUNT(m.id) AS message_count
                    FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    WHERE c.title LIKE ? OR EXISTS (
                        SELECT 1 FROM messages m2
                        WHERE m2.conversation_id = c.id AND m2.content LIKE ?
                    )
                    GROUP BY c.id
                    ORDER BY c.updated_at DESC
                    """,
                    (like, like),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT c.id, c.title, c.created_at, c.updated_at,
                           COUNT(m.id) AS message_count
                    FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    GROUP BY c.id
                    ORDER BY c.updated_at DESC
                    """
                ).fetchall()
        return [
            ConversationRecord(
                id=r["id"],
                title=r["title"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                message_count=int(r["message_count"]),
            )
            for r in rows
        ]

    def get_conversation(self, conv_id: str) -> Optional[ConversationRecord]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (conv_id,),
            ).fetchone()
        if not row:
            return None
        return ConversationRecord(
            id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["message_count"]),
        )

    def rename_conversation(self, conv_id: str, title: str) -> None:
        clean = title.strip()[:80] or "Untitled Session"
        with self._lock:
            self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean, utc_now_iso(), conv_id),
            )
            self._conn.commit()

    def delete_conversation(self, conv_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            self._conn.commit()

    # ── Messages ─────────────────────────────────────────────────────────────

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        model_id: str = "",
        routing_role: str = "",
        routing_reason: str = "",
        duration_ms: int = 0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> MessageRecord:
        now = utc_now_iso()
        tokens = estimate_tokens(content)
        meta_json = json.dumps(meta or {})
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, role, content, model_id, routing_role,
                    routing_reason, duration_ms, approx_tokens, meta_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    model_id,
                    routing_role,
                    routing_reason,
                    int(duration_ms),
                    tokens,
                    meta_json,
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            self._conn.commit()
            msg_id = int(cur.lastrowid)
        return MessageRecord(
            id=msg_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            model_id=model_id,
            routing_role=routing_role,
            routing_reason=routing_reason,
            duration_ms=int(duration_ms),
            approx_tokens=tokens,
            created_at=now,
            meta_json=meta_json,
        )

    def get_messages(self, conversation_id: str) -> List[MessageRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, conversation_id, role, content, model_id, routing_role,
                       routing_reason, duration_ms, approx_tokens, meta_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [
            MessageRecord(
                id=int(r["id"]),
                conversation_id=r["conversation_id"],
                role=r["role"],
                content=r["content"],
                model_id=r["model_id"],
                routing_role=r["routing_role"],
                routing_reason=r["routing_reason"],
                duration_ms=int(r["duration_ms"]),
                approx_tokens=int(r["approx_tokens"]),
                created_at=r["created_at"],
                meta_json=r["meta_json"],
            )
            for r in rows
        ]

    def build_shared_context(
        self,
        conversation_id: str,
        system_prompt: str,
        context_limit: int = 4096,
        response_reserve: int = 768,
        memory_snippets: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, str]], int]:
        """Build a token-budgeted OpenAI-style messages array shared across all models.

        When routing switches between Gemma 4 E2B, Phi-4 Mini Reasoning, and Qwen 2.5 Coder 3B,
        this ensures the newly loaded model receives consistent history plus semantic memories,
        trimmed cleanly to fit within the configured context window (default 4096 tokens).
        """
        sys_parts = [system_prompt.strip()]
        if memory_snippets:
            mem_block = "\n".join(f"- {s.strip()}" for s in memory_snippets if s.strip())
            if mem_block:
                sys_parts.append(
                    "Relevant semantic memories from earlier sessions:\n" + mem_block
                )
        full_system = "\n\n".join(p for p in sys_parts if p)

        budget = max(512, context_limit - response_reserve)
        used = estimate_tokens(full_system) + 16

        history = self.get_messages(conversation_id)
        selected: List[Dict[str, str]] = []

        # Walk newest -> oldest so the latest context is always preserved.
        for msg in reversed(history):
            if msg.role not in ("user", "assistant", "tool"):
                continue
            role = "user" if msg.role == "tool" else msg.role
            content = msg.content
            if msg.role == "tool":
                content = f"[Tool result]\n{content}"
            elif msg.role == "assistant" and msg.model_id:
                # Subtle attribution lets other models follow multi-model handoffs cleanly.
                content = msg.content
            cost = estimate_tokens(content) + 8
            if used + cost > budget and selected:
                break
            selected.append({"role": role, "content": content})
            used += cost

        selected.reverse()
        payload = [{"role": "system", "content": full_system}] + selected
        return payload, used

    # ── Audit Log ────────────────────────────────────────────────────────────

    def log_tool_action(
        self,
        conversation_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        approved: bool,
        status: str,
        result_preview: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tool_audit (
                    conversation_id, tool_name, arguments_json,
                    approved, status, result_preview, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    tool_name,
                    json.dumps(arguments, ensure_ascii=False),
                    1 if approved else 0,
                    status,
                    result_preview[:1000],
                    utc_now_iso(),
                ),
            )
            self._conn.commit()

    def list_tool_audit(self, limit: int = 30) -> List[AuditRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, conversation_id, tool_name, arguments_json,
                       approved, status, result_preview, created_at
                FROM tool_audit
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            AuditRecord(
                id=int(r["id"]),
                conversation_id=r["conversation_id"],
                tool_name=r["tool_name"],
                arguments_json=r["arguments_json"],
                approved=bool(r["approved"]),
                status=r["status"],
                result_preview=r["result_preview"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ── Vector Memory Table Helpers ──────────────────────────────────────────

    def insert_memory(
        self,
        text: str,
        embedding_model: str,
        dims: int,
        vector_bytes: bytes,
        kind: str = "conversation",
        source_conversation_id: str = "",
        source_message_id: Optional[int] = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO memories (
                    text, kind, source_conversation_id, source_message_id,
                    embedding_model, dims, vector, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    text,
                    kind,
                    source_conversation_id,
                    source_message_id,
                    embedding_model,
                    int(dims),
                    vector_bytes,
                    utc_now_iso(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def fetch_memories(self, embedding_model: Optional[str] = None) -> List[sqlite3.Row]:
        with self._lock:
            if embedding_model:
                return self._conn.execute(
                    """
                    SELECT id, text, kind, source_conversation_id, source_message_id,
                           embedding_model, dims, vector, created_at
                    FROM memories
                    WHERE embedding_model = ?
                    ORDER BY id DESC
                    """,
                    (embedding_model,),
                ).fetchall()
            return self._conn.execute(
                """
                SELECT id, text, kind, source_conversation_id, source_message_id,
                       embedding_model, dims, vector, created_at
                FROM memories
                ORDER BY id DESC
                """
            ).fetchall()

    def delete_memory(self, memory_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM memories WHERE id = ?", (int(memory_id),))
            self._conn.commit()

    def clear_memories(self, embedding_model: Optional[str] = None) -> None:
        with self._lock:
            if embedding_model:
                self._conn.execute(
                    "DELETE FROM memories WHERE embedding_model = ?",
                    (embedding_model,),
                )
            else:
                self._conn.execute("DELETE FROM memories")
            self._conn.commit()

    def count_memories(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()
        return int(row["n"]) if row else 0
