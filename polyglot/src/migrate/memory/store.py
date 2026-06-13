from __future__ import annotations

import json
import sqlite3
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS learnings(
  id INTEGER PRIMARY KEY, lang_pair TEXT, error_sig TEXT, fix TEXT, unit TEXT);
CREATE TABLE IF NOT EXISTS decisions(
  key TEXT PRIMARY KEY, source_pattern TEXT, target_idiom TEXT, rationale TEXT, approved INT);
CREATE TABLE IF NOT EXISTS style(lang TEXT PRIMARY KEY, profile TEXT);
CREATE TABLE IF NOT EXISTS skills(
  name TEXT PRIMARY KEY, lang_pair TEXT, trigger TEXT, recipe TEXT, example TEXT,
  uses INTEGER DEFAULT 0);
"""


class Memory:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(_SCHEMA)
        self.db.commit()

    def add_learning(self, lang_pair: str, error_sig: str, fix: str, unit: str) -> None:
        self.db.execute("INSERT INTO learnings(lang_pair,error_sig,fix,unit) VALUES(?,?,?,?)",
                        (lang_pair, error_sig[:300], fix[:1500], unit))
        self.db.commit()

    def similar_learnings(self, lang_pair: str, error: str, limit: int = 3) -> list[dict]:
        tokens = [t for t in error.lower().split() if len(t) > 4][:6]
        rows = self.db.execute(
            "SELECT error_sig,fix,unit FROM learnings WHERE lang_pair=?", (lang_pair,)).fetchall()
        scored = []
        for sig, fix, unit in rows:
            score = sum(t in sig.lower() for t in tokens)
            if score:
                scored.append((score, {"error_sig": sig, "fix": fix, "unit": unit}))
        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[:limit]]

    def save_decisions(self, decisions: list[dict]) -> None:
        for d in decisions:
            self.db.execute(
                "INSERT OR REPLACE INTO decisions VALUES(?,?,?,?,?)",
                (d["key"], d.get("source_pattern", ""), d.get("target_idiom", ""),
                 d.get("rationale", ""), int(d.get("approved", False))))
        self.db.commit()

    def load_decisions(self) -> list[dict]:
        rows = self.db.execute("SELECT key,source_pattern,target_idiom,rationale,approved "
                               "FROM decisions").fetchall()
        return [{"key": k, "source_pattern": sp, "target_idiom": ti, "rationale": r,
                 "approved": bool(a)} for k, sp, ti, r, a in rows]

    def save_style(self, lang: str, profile: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO style VALUES(?,?)", (lang, json.dumps(profile)))
        self.db.commit()

    def load_style(self, lang: str) -> dict | None:
        row = self.db.execute("SELECT profile FROM style WHERE lang=?", (lang,)).fetchone()
        return json.loads(row[0]) if row else None

    def add_skill(self, name, lang_pair, trigger, recipe, example) -> None:
        self.db.execute("INSERT OR REPLACE INTO skills(name,lang_pair,trigger,recipe,example,uses)"
                        " VALUES(?,?,?,?,?,COALESCE((SELECT uses FROM skills WHERE name=?),0))",
                        (name, lang_pair, trigger, recipe, example, name))
        self.db.commit()

    def match_skills(self, lang_pair: str, query: str, limit: int = 2) -> list[dict]:
        rows = self.db.execute(
            "SELECT name,trigger,recipe,example FROM skills WHERE lang_pair=?",
            (lang_pair,)).fetchall()
        tokens = [t for t in query.lower().split() if len(t) > 3]
        scored = []
        for name, trig, recipe, ex in rows:
            blob = f"{name} {trig}".lower()
            score = sum(t in blob for t in tokens)
            if score:
                scored.append((score, {"name": name, "trigger": trig,
                                       "recipe": recipe, "example": ex}))
        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[:limit]]

    def list_skills(self) -> list[dict]:
        rows = self.db.execute("SELECT name,lang_pair,trigger,uses FROM skills").fetchall()
        return [{"name": n, "lang_pair": lp, "trigger": t, "uses": u} for n, lp, t, u in rows]

    def bump_skill(self, name: str) -> None:
        self.db.execute("UPDATE skills SET uses=uses+1 WHERE name=?", (name,))
        self.db.commit()
