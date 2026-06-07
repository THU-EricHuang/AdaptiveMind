"""SQLite-backed storage.

Three logical stores, one per access path:
* ``memories``   -- the unit table (facts, procedural steps, episodes, emotional).
* ``skills``     -- compiled procedures that fire without retrieval.
* an episodic log is just ``memories`` filtered/ordered by time.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Optional

from .schema import AccessMode, Memory, MemoryType, Skill


class Store:
    def __init__(self, db_path: Path | str) -> None:
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        c = self.conn.cursor()
        c.execute(
            """CREATE TABLE IF NOT EXISTS memories(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                mtype TEXT NOT NULL,
                access TEXT NOT NULL,
                created_at REAL NOT NULL,
                use_count INTEGER DEFAULT 0,
                procedure_key TEXT,
                step_index INTEGER,
                emotional_intensity REAL DEFAULT 0,
                domain TEXT
            )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS skills(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                procedure_key TEXT NOT NULL,
                intent TEXT NOT NULL,
                steps TEXT NOT NULL,
                source_memory_ids TEXT NOT NULL,
                created_at REAL NOT NULL,
                fire_count INTEGER DEFAULT 0,
                active INTEGER DEFAULT 1
            )"""
        )
        self.conn.commit()

    # ---- memories -----------------------------------------------------------
    def add_memory(self, m: Memory) -> Memory:
        c = self.conn.cursor()
        c.execute(
            """INSERT INTO memories(content,mtype,access,created_at,use_count,
                 procedure_key,step_index,emotional_intensity,domain)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (m.content, m.mtype.value, m.access.value, m.created_at, m.use_count,
             m.procedure_key, m.step_index, m.emotional_intensity, m.domain),
        )
        self.conn.commit()
        m.id = c.lastrowid
        return m

    def all_memories(self) -> List[Memory]:
        rows = self.conn.execute("SELECT * FROM memories ORDER BY id").fetchall()
        return [self._row_to_memory(r) for r in rows]

    def memories_by_type(self, mtype: MemoryType) -> List[Memory]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE mtype=? ORDER BY id", (mtype.value,)
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memory(self, mid: int) -> Optional[Memory]:
        r = self.conn.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
        return self._row_to_memory(r) if r else None

    def bump_use(self, mid: int) -> None:
        self.conn.execute(
            "UPDATE memories SET use_count=use_count+1 WHERE id=?", (mid,))
        self.conn.commit()

    def set_access(self, mid: int, access: AccessMode) -> None:
        self.conn.execute(
            "UPDATE memories SET access=? WHERE id=?", (access.value, mid))
        self.conn.commit()

    # ---- skills -------------------------------------------------------------
    def add_skill(self, s: Skill) -> Skill:
        c = self.conn.cursor()
        c.execute(
            """INSERT INTO skills(procedure_key,intent,steps,source_memory_ids,
                 created_at,fire_count,active) VALUES(?,?,?,?,?,?,?)""",
            (s.procedure_key, s.intent, json.dumps(s.steps),
             json.dumps(s.source_memory_ids), s.created_at, s.fire_count,
             1 if s.active else 0),
        )
        self.conn.commit()
        s.id = c.lastrowid
        return s

    def skill_for(self, procedure_key: str) -> Optional[Skill]:
        r = self.conn.execute(
            "SELECT * FROM skills WHERE procedure_key=? AND active=1", (procedure_key,)
        ).fetchone()
        return self._row_to_skill(r) if r else None

    def all_skills(self, include_inactive: bool = True) -> List[Skill]:
        q = "SELECT * FROM skills ORDER BY id" if include_inactive else \
            "SELECT * FROM skills WHERE active=1 ORDER BY id"
        return [self._row_to_skill(r) for r in self.conn.execute(q).fetchall()]

    def get_skill(self, sid: int) -> Optional[Skill]:
        r = self.conn.execute("SELECT * FROM skills WHERE id=?", (sid,)).fetchone()
        return self._row_to_skill(r) if r else None

    def bump_skill_fire(self, sid: int) -> None:
        self.conn.execute(
            "UPDATE skills SET fire_count=fire_count+1 WHERE id=?", (sid,))
        self.conn.commit()

    def set_skill_active(self, sid: int, active: bool) -> None:
        self.conn.execute(
            "UPDATE skills SET active=? WHERE id=?", (1 if active else 0, sid))
        self.conn.commit()

    # ---- helpers ------------------------------------------------------------
    @staticmethod
    def _row_to_memory(r: sqlite3.Row) -> Memory:
        return Memory(
            id=r["id"], content=r["content"], mtype=MemoryType(r["mtype"]),
            access=AccessMode(r["access"]), created_at=r["created_at"],
            use_count=r["use_count"], procedure_key=r["procedure_key"],
            step_index=r["step_index"], emotional_intensity=r["emotional_intensity"],
            domain=r["domain"],
        )

    @staticmethod
    def _row_to_skill(r: sqlite3.Row) -> Skill:
        return Skill(
            id=r["id"], procedure_key=r["procedure_key"], intent=r["intent"],
            steps=json.loads(r["steps"]),
            source_memory_ids=json.loads(r["source_memory_ids"]),
            created_at=r["created_at"], fire_count=r["fire_count"],
            active=bool(r["active"]),
        )

    def close(self) -> None:
        self.conn.close()
