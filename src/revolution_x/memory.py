"""Explicit, local user notes; neither online retrieval nor automatic weight updates."""
import re
import sqlite3
import unicodedata
from pathlib import Path


def _tokens(text: str) -> set[str]:
    text = unicodedata.normalize('NFKC', text).casefold()
    text = ''.join(ch for ch in text if not unicodedata.combining(ch) and ch != 'ـ')
    text = text.translate(str.maketrans({'أ':'ا', 'إ':'ا', 'آ':'ا', 'ک':'ك', 'ی':'ي'}))
    return set(re.findall(r"[\w\u0600-\u06ff]{2,}", text, flags=re.UNICODE))


class MemoryStore:
    def __init__(self, path: str | Path = "runtime/memory.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, note TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)")

    def _connect(self):
        return sqlite3.connect(self.path)

    def remember(self, note: str) -> int:
        note = note.strip()
        if not (1 <= len(note) <= 2000):
            raise ValueError("Note must have 1 to 2000 characters")
        with self._connect() as db:
            return db.execute("INSERT INTO notes(note) VALUES(?)", (note,)).lastrowid

    def recall(self, query: str, limit: int = 3) -> list[tuple[int, str]]:
        keys = _tokens(query)
        if not keys:
            return []
        with self._connect() as db:
            rows = db.execute("SELECT id, note FROM notes ORDER BY id DESC LIMIT 500").fetchall()
        scored = []
        for identifier, note in rows:
            terms = _tokens(note)
            overlap = len(terms & keys)
            if overlap:
                scored.append((overlap / max(1, len(keys)), identifier, note))
        scored.sort(key=lambda row: (-row[0], -row[1]))
        return [(identifier, note) for _, identifier, note in scored[:max(0, min(limit, 10))]]

    def forget(self, identifier: int) -> bool:
        with self._connect() as db:
            return bool(db.execute("DELETE FROM notes WHERE id=?", (identifier,)).rowcount)
