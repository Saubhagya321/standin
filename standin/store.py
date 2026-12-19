"""Storage. SQLite on one computer, Postgres when several servers share the work. Same SQL for both."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings(id TEXT PRIMARY KEY, title TEXT, created REAL, brief TEXT DEFAULT '',
  mom TEXT, mom_state TEXT DEFAULT 'none', tokens INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, meeting TEXT, name TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY, meeting TEXT, ts REAL, speaker TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS bots(meeting TEXT PRIMARY KEY, bot TEXT DEFAULT '', ticket TEXT, mode TEXT, since REAL, started REAL,
  ended INTEGER DEFAULT 0, why TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS timings(id INTEGER PRIMARY KEY, meeting TEXT, ts REAL, data TEXT);
"""


class Store:
    def __init__(self, path: Path | str = ""):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def _run(self, sql: str, *args) -> list[dict]:
        with self.lock, self.db:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def ok(self) -> bool:
        try:
            self._run("SELECT 1 AS one")
            return True
        except Exception:
            return False

    def create(self, title: str) -> str:
        mid = uuid.uuid4().hex[:12]
        self._run("INSERT INTO meetings(id,title,created) VALUES(?,?,?)", mid, title, time.time())
        return mid

    def meetings(self) -> list[dict]:
        return self._run("SELECT id,title,created,mom_state,tokens FROM meetings ORDER BY created DESC LIMIT 50")

    def get(self, mid: str) -> dict | None:
        rows = self._run("SELECT * FROM meetings WHERE id=?", mid)
        if not rows:
            return None
        m = rows[0]
        m["mom"] = json.loads(m["mom"]) if m["mom"] else None
        m["docs"] = self._run("SELECT id,name,length(text) AS chars FROM docs WHERE meeting=?", mid)
        m["turns"] = self.turns(mid)
        return m

    def add_doc(self, mid: str, name: str, text: str) -> None:
        self._run("INSERT INTO docs VALUES(?,?,?,?)", uuid.uuid4().hex[:12], mid, name, text)

    def docs(self, mid: str) -> list[tuple[str, str]]:
        return [(r["name"], r["text"]) for r in self._run("SELECT name,text FROM docs WHERE meeting=?", mid)]

    def add_turn(self, mid: str, speaker: str, text: str, ts: float | None = None) -> None:
        self._run("INSERT INTO turns(meeting,ts,speaker,text) VALUES(?,?,?,?)", mid, ts or time.time(), speaker, text)

    def turns(self, mid: str, since: float = 0) -> list[dict]:
        return self._run("SELECT ts,speaker,text FROM turns WHERE meeting=? AND ts>=? ORDER BY id", mid, since)

    def send_bot(self, mid: str, ticket: str, mode: str) -> None:
        """Sent again after a drop, it is still the same meeting, so `since` keeps its first value."""
        now = time.time()
        self._run("INSERT INTO bots(meeting,ticket,mode,since,started) VALUES(?,?,?,?,?) ON CONFLICT(meeting) DO UPDATE SET "
                  "bot='', why='', ended=0, ticket=excluded.ticket, mode=excluded.mode, started=excluded.started", mid, ticket, mode, now, now)

    def name_bot(self, mid: str, bot: str) -> None:
        self._run("UPDATE bots SET bot=? WHERE meeting=?", bot, mid)

    def end_bot(self, mid: str, why: str) -> None:
        self._run("UPDATE bots SET ended=1, why=? WHERE meeting=?", why, mid)

    def forget_bot(self, mid: str) -> None:
        self._run("DELETE FROM bots WHERE meeting=?", mid)

    def bot(self, mid: str) -> dict | None:
        return next(iter(self._run("SELECT * FROM bots WHERE meeting=?", mid)), None)

    def bot_for(self, ticket: str) -> dict | None:
        return next(iter(self._run("SELECT * FROM bots WHERE ticket=? AND ended=0", ticket)), None)

    def set_brief(self, mid: str, brief: str) -> None:
        self._run("UPDATE meetings SET brief=? WHERE id=?", brief, mid)

    def set_mom(self, mid: str, mom: dict, state: str) -> None:
        self._run("UPDATE meetings SET mom=?, mom_state=? WHERE id=?", json.dumps(mom, ensure_ascii=False), state, mid)

    def add_tokens(self, mid: str, n: int) -> None:
        self._run("UPDATE meetings SET tokens=tokens+? WHERE id=?", n, mid)

    def add_timing(self, mid: str, data: dict) -> None:
        self._run("INSERT INTO timings(meeting,ts,data) VALUES(?,?,?)", mid, time.time(), json.dumps(data))

    def timings(self, limit: int = 500) -> list[dict]:
        return [json.loads(r["data"]) for r in self._run("SELECT data FROM timings ORDER BY id DESC LIMIT ?", limit)]

    def older_than(self, days: int) -> list[str]:
        return [r["id"] for r in self._run("SELECT id FROM meetings WHERE created < ?", time.time() - days * 86400)]

    def delete(self, mid: str) -> None:
        for t in ("docs", "turns", "timings", "bots"):
            self._run(f"DELETE FROM {t} WHERE meeting=?", mid)
        self._run("DELETE FROM meetings WHERE id=?", mid)


class PostgresStore(Store):
    def __init__(self, url: str):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self.pool = ConnectionPool(url, min_size=1, max_size=5, timeout=3, open=True, check=ConnectionPool.check_connection,
                                   kwargs={"row_factory": dict_row, "connect_timeout": 3})
        self.pool.wait(60)
        with self.pool.connection() as c:
            c.execute("SELECT pg_advisory_xact_lock(7421)")  # servers start together; only one may create tables at a time
            c.execute(SCHEMA.replace("INTEGER PRIMARY KEY", "BIGSERIAL PRIMARY KEY").replace("REAL", "DOUBLE PRECISION"))

    def _run(self, sql: str, *args) -> list[dict]:
        with self.pool.connection() as c:
            cur = c.execute(sql.replace("?", "%s"), args)
            return cur.fetchall() if cur.description else []
