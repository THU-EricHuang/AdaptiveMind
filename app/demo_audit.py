"""Demonstrates the super-human property: auditable, reversible proceduralization.

A compiled skill keeps a link to the memories that formed it, so we can ask "why
did you do that?", trace it back, and roll it back. Human procedural memory
(muscle memory / habits) allows none of this.

Run:  python demo_audit.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adaptivemind.skills import SkillCompiler          # noqa: E402
from adaptivemind.system import AdaptiveMemory          # noqa: E402


def line(c="-"):
    print(c * 68)


def main():
    db = Path(tempfile.gettempdir()) / "adaptivemind_demo.db"
    if db.exists():
        db.unlink()
    mem = AdaptiveMemory(db_path=db, domain="general")

    line("=")
    print("1. Teach a procedure")
    line("=")
    r = mem.write("To rotate the production secrets: generate a new secret in the "
                  "vault; update the secret reference; trigger a rolling restart; "
                  "revoke the previous secret version")
    print("   type:", r["classification"]["type"],
          "| native access:", r["classification"]["access_mode"])
    print("   stored", len(r["stored"]), "ordered steps (each starts as SEARCH)")

    line("=")
    print("2. Use it repeatedly -> it compiles into a pinned skill")
    line("=")
    for i in range(1, 3):
        res = mem.recall("how do i rotate the production secrets?")
        print(f"   call {i}: access={res['access']:7s} "
              f"cost={res['trace']['token_cost']:3d}tok "
              f"ops={res['trace']['compare_ops']:3d}  | {res['trace']['note']}")
    res = mem.recall("how do i rotate the production secrets?")
    print(f"   call 3: access={res['access']:7s} "
          f"cost={res['trace']['token_cost']:3d}tok "
          f"ops={res['trace']['compare_ops']:3d}  | {res['trace']['note']}")

    skills = mem.store.all_skills()
    sk = skills[0]

    line("=")
    print("3. AUDIT — 'why does this skill fire like this?'")
    line("=")
    audit = SkillCompiler(mem.store).audit(sk.id)
    for p in audit["provenance"]:
        print(f"   source #{p['id']} (used {p['use_count']}x): {p['content']}")

    line("=")
    print("4. ROLL BACK — demote the skill, send steps back to review")
    line("=")
    res = SkillCompiler(mem.store).rollback(sk.id)
    print("   rolled back skill:", res["rolled_back"],
          "| demoted memories:", res["demoted_memories"])
    mem._dirty = True
    after = mem.recall("how do i rotate the production secrets?")
    print(f"   next call now uses access={after['access']} again "
          f"(skill no longer fires)")
    print()
    print("Human muscle memory cannot be audited, edited, or rolled back. This can.")


if __name__ == "__main__":
    main()
