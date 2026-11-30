"""
chat_database.py — Async SQLite persistence for conversations and messages.
Uses a shared connection pool with tuned WAL PRAGMAs and safe migrations.
"""

import asyncio
import uuid
import weakref
from datetime import datetime, timezone
from typing import Optional

import aiosqlite

from backend import config as _config
from backend.config import logger

# Keep DB_PATH alias for compatibility with tests that patch db_mod.DB_PATH
DB_PATH = _config.DB_PATH

# ── Connection Pool ────────────────────────────────────────────────

_loop_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]" = weakref.WeakKeyDictionary()
_connection: Optional[aiosqlite.Connection] = None
_connection_loop: Optional[asyncio.AbstractEventLoop] = None
_connection_path: Optional[str] = None


def _get_locks() -> tuple[asyncio.Lock, asyncio.Lock]:
    loop = asyncio.get_running_loop()
    locks = _loop_locks.get(loop)
    if locks is None:
        locks = {"pool": asyncio.Lock(), "write": asyncio.Lock()}
        _loop_locks[loop] = locks
    return locks["pool"], locks["write"]


async def _configure_connection(conn: aiosqlite.Connection) -> None:
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA synchronous=NORMAL")
    await conn.execute("PRAGMA foreign_keys=ON")
    await conn.execute("PRAGMA busy_timeout=5000")
    await conn.execute("PRAGMA temp_store=MEMORY")
    await conn.execute("PRAGMA cache_size=-16000")


async def get_db() -> aiosqlite.Connection:
    """Get the shared database connection, creating or recovering it if needed."""
    global _connection, _connection_loop, _connection_path
    loop = asyncio.get_running_loop()
    pool_lock, _ = _get_locks()
    async with pool_lock:
        if _connection is not None:
            same_loop = _connection_loop is loop and not loop.is_closed()
            same_path = _connection_path == DB_PATH
            if same_loop and same_path:
                try:
                    await _connection.execute("SELECT 1")
                    return _connection
                except Exception:
                    try:
                        await _connection.close()
                    except Exception:
                        pass
                    _connection = None
            elif same_loop:
                try:
                    await _connection.close()
                except Exception:
                    pass
                _connection = None
            else:
                _connection = None

        _connection = await aiosqlite.connect(DB_PATH)
        _connection_loop = loop
        _connection_path = DB_PATH
        await _configure_connection(_connection)
        return _connection


async def close_db() -> None:
    """Close the shared database connection. Call on shutdown."""
    global _connection, _connection_loop, _connection_path
    loop = asyncio.get_running_loop()
    pool_lock, _ = _get_locks()
    async with pool_lock:
        if _connection is not None:
            if _connection_loop is loop and not loop.is_closed():
                try:
                    await _connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except Exception:
                    pass
                try:
                    await _connection.close()
                except Exception:
                    pass
            _connection = None
            _connection_loop = None
            _connection_path = None


async def init_db() -> None:
    """Initialize database tables and run idempotent column migrations."""
    _, write_lock = _get_locks()
    async with write_lock:
        db = await get_db()
        await db.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New Chat',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                model_path TEXT NOT NULL DEFAULT '',
                temperature REAL DEFAULT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, created_at);
        """)

        # Idempotent migrations for existing databases created prior to v2
        cursor = await db.execute("PRAGMA table_info(conversations)")
        cols = {row["name"] for row in await cursor.fetchall()}
        if "model_path" not in cols:
            await db.execute("ALTER TABLE conversations ADD COLUMN model_path TEXT NOT NULL DEFAULT ''")
            logger.info("Migrated conversations table: added model_path")
        if "temperature" not in cols:
            await db.execute("ALTER TABLE conversations ADD COLUMN temperature REAL DEFAULT NULL")
            logger.info("Migrated conversations table: added temperature")

        await db.commit()


# ── Conversation CRUD ──────────────────────────────────────────────


async def create_conversation(
    title: str = "New Chat",
    model_path: str = "",
    temperature: Optional[float] = None,
) -> dict:
    """Create a new conversation and return it."""
    _, write_lock = _get_locks()
    async with write_lock:
        db = await get_db()
        conv_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        await db.execute(
            """
            INSERT INTO conversations (id, title, created_at, updated_at, model_path, temperature)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conv_id, title, now, now, model_path or "", temperature),
        )
        await db.commit()
    return {
        "id": conv_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
        "model_path": model_path or "",
        "temperature": temperature,
    }


async def list_conversations(limit: Optional[int] = None, offset: int = 0) -> list[dict]:
    """List conversations, newest first."""
    db = await get_db()
    if limit is not None:
        cursor = await db.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
    else:
        cursor = await db.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC"
        )
    rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def get_conversation(conv_id: str) -> Optional[dict]:
    """Get a single conversation by ID."""
    db = await get_db()
    cursor = await db.execute(
        "SELECT * FROM conversations WHERE id = ?", (conv_id,)
    )
    row = await cursor.fetchone()
    return dict(row) if row else None


async def update_conversation_title(conv_id: str, title: str) -> bool:
    """Update a conversation's title. Returns True if conversation existed."""
    _, write_lock = _get_locks()
    async with write_lock:
        db = await get_db()
        now = datetime.now(timezone.utc).isoformat()
        cursor = await db.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title, now, conv_id),
        )
        await db.commit()
        return cursor.rowcount > 0


async def update_conversation_settings(
    conv_id: str,
    model_path: Optional[str] = None,
    temperature: Optional[float] = None,
) -> bool:
    """Update optional per-conversation model_path and temperature."""
    updates = []
    params: list = []
    if model_path is not None:
        updates.append("model_path = ?")
        params.append(model_path)
    if temperature is not None:
        updates.append("temperature = ?")
        params.append(temperature)
    if not updates:
        return True

    updates.append("updated_at = ?")
    params.append(datetime.now(timezone.utc).isoformat())
    params.append(conv_id)

    _, write_lock = _get_locks()
    async with write_lock:
        db = await get_db()
        cursor = await db.execute(
            f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
            tuple(params),
        )
        await db.commit()
        return cursor.rowcount > 0


async def delete_conversation(conv_id: str) -> bool:
    """Delete a conversation and all its messages (CASCADE). Returns True if deleted."""
    _, write_lock = _get_locks()
    async with write_lock:
        db = await get_db()
        cursor = await db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        await db.commit()
        return cursor.rowcount > 0


async def search_conversations(query: str) -> list[dict]:
    """Search conversations matching title or message content (newest first)."""
    q = (query or "").strip()
    if not q:
        return await list_conversations()
    escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped}%"
    db = await get_db()
    cursor = await db.execute(
        """
        SELECT DISTINCT c.*
        FROM conversations c
        LEFT JOIN messages m ON m.conversation_id = c.id
        WHERE c.title LIKE ? ESCAPE '\\'
           OR m.content LIKE ? ESCAPE '\\'
        ORDER BY c.updated_at DESC
        """,
        (pattern, pattern),
    )
    rows = await cursor.fetchall()
    return [dict(row) for row in rows]


# ── Message CRUD ───────────────────────────────────────────────────


async def add_message(conv_id: str, role: str, content: str) -> dict:
    """Add a message to a conversation."""
    _, write_lock = _get_locks()
    async with write_lock:
        db = await get_db()
        msg_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        await db.execute(
            "INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (msg_id, conv_id, role, content, now),
        )
        await db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id)
        )
        await db.commit()
    return {
        "id": msg_id,
        "conversation_id": conv_id,
        "role": role,
        "content": content,
        "created_at": now,
    }


async def get_messages(
    conv_id: str,
    limit: Optional[int] = None,
    offset: int = 0,
) -> list[dict]:
    """Get messages for a conversation in deterministic insertion order."""
    db = await get_db()
    if limit is not None:
        cursor = await db.execute(
            """
            SELECT * FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
            LIMIT ? OFFSET ?
            """,
            (conv_id, limit, offset),
        )
    else:
        cursor = await db.execute(
            """
            SELECT * FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (conv_id,),
        )
    rows = await cursor.fetchall()
    return [dict(row) for row in rows]
