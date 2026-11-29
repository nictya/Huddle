"""Long-term memory per user, stored in SQLite.

Rules:
- A memory with a `key` (like "diet") replaces any older memory with the same key,
  so a user who switches from "vegetarian" to "eats everything" does not carry both.
- Each user keeps at most `max_items` memories. Oldest unkeyed ones go first.
- `relevant()` ranks memories against the current ask so only useful ones reach the prompt.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime

import numpy as np

from .models import MemoryItem
from .retrieval import Embedder, HashingEmbedder


class MemoryStore:
    def __init__(self, path: str = ":memory:", max_items: int = 50, embedder: Embedder | None = None):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.max_items = max_items
        self.embedder = embedder or HashingEmbedder()
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                text TEXT NOT NULL,
                category TEXT NOT NULL,
                key TEXT,
                created_at TEXT NOT NULL
            )"""
        )

    def add(self, item: MemoryItem) -> None:
        if item.key:
            self.db.execute("DELETE FROM memories WHERE user_id = ? AND key = ?", (item.user_id, item.key))
        self.db.execute(
            "INSERT INTO memories (user_id, text, category, key, created_at) VALUES (?, ?, ?, ?, ?)",
            (item.user_id, item.text, item.category, item.key, item.created_at.isoformat()),
        )
        self._trim(item.user_id)
        self.db.commit()

    def _trim(self, user_id: str) -> None:
        (count,) = self.db.execute("SELECT COUNT(*) FROM memories WHERE user_id = ?", (user_id,)).fetchone()
        extra = count - self.max_items
        if extra <= 0:
            return
        self.db.execute(
            """DELETE FROM memories WHERE id IN (
                SELECT id FROM memories WHERE user_id = ?
                ORDER BY key IS NOT NULL, created_at ASC LIMIT ?
            )""",
            (user_id, extra),
        )

    def clear(self, user_id: str) -> None:
        self.db.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
        self.db.commit()

    def all(self, user_id: str) -> list[MemoryItem]:
        rows = self.db.execute(
            "SELECT user_id, text, category, key, created_at FROM memories WHERE user_id = ? ORDER BY created_at",
            (user_id,),
        ).fetchall()
        return [
            MemoryItem(user_id=u, text=t, category=c, key=k, created_at=datetime.fromisoformat(ts))
            for u, t, c, k, ts in rows
        ]

    def relevant(self, user_id: str, query: str, limit: int = 5) -> list[MemoryItem]:
        items = self.all(user_id)
        if len(items) <= limit:
            return items
        vecs = self.embedder.embed([m.text for m in items])
        scores = vecs @ self.embedder.embed([query])[0]
        # Food and budget limits matter for almost every plan, so they always get a small boost.
        boost = np.array([0.3 if m.category in ("food", "budget") else 0.0 for m in items])
        order = np.argsort(-(scores + boost))[:limit]
        return [items[i] for i in sorted(order)]
