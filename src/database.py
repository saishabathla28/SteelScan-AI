"""Local SQLite history. Each operation uses its own connection."""
from contextlib import contextmanager
from datetime import datetime, timezone
import sqlite3

from config import DATABASE


@contextmanager
def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    inspected_at TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    processing_ms REAL NOT NULL
                )
            """)
            yield connection
    finally:
        connection.close()


def add_many(items, path=DATABASE):
    records = []
    with connect(path) as connection:
        for filename, result in items:
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            cursor = connection.execute("""
                INSERT INTO inspections
                (filename, inspected_at, prediction, status, confidence, processing_ms)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (filename, stamp, result["prediction"], result["status"],
                  result["confidence"], result["processing_ms"]))
            records.append({"id": cursor.lastrowid, "filename": filename,
                            "inspected_at": stamp, **result})
    return records


def history(path=DATABASE):
    with connect(path) as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM inspections ORDER BY id DESC")]


def delete(ids, path=DATABASE):
    with connect(path) as connection:
        connection.executemany("DELETE FROM inspections WHERE id = ?", ((item,) for item in ids))
