"""Skill compilation, provenance, audit and rollback.

This module is where "better than the human brain" lives. When a procedure has
been *used* enough times, its steps are compiled into a Skill that fires without
retrieval. Crucially the Skill keeps a link back to the source memories
(provenance), so it can be audited ("why did you do that?"), corrected, and
rolled back -- none of which human procedural memory allows.
"""
from __future__ import annotations

import time
from typing import List, Optional

from .schema import AccessMode, Memory, Skill
from .store import Store


class SkillCompiler:
    def __init__(self, store: Store, compile_threshold: int = 2) -> None:
        self.store = store
        self.threshold = compile_threshold

    def maybe_compile(self, procedure_key: str, intent: str) -> Optional[Skill]:
        """Compile a procedure into a skill once it has been used enough.

        Returns the (new or existing) Skill, or None if not yet eligible.
        """
        existing = self.store.skill_for(procedure_key)
        if existing:
            return existing

        steps_mem = _ordered_steps(self.store, procedure_key)
        if not steps_mem:
            return None

        # "use" is observed at the procedure level: max use_count across its steps.
        uses = max((m.use_count for m in steps_mem), default=0)
        if uses < self.threshold:
            return None

        skill = Skill(
            id=None,
            procedure_key=procedure_key,
            intent=intent or procedure_key,
            steps=[m.content for m in steps_mem],
            source_memory_ids=[m.id for m in steps_mem if m.id is not None],
            created_at=time.time(),
        )
        skill = self.store.add_skill(skill)
        # promote the underlying step memories up the automation gradient.
        for m in steps_mem:
            if m.id is not None:
                self.store.set_access(m.id, AccessMode.PINNED)
        return skill

    # ---- auditability (the super-human part) --------------------------------
    def audit(self, skill_id: int) -> dict:
        """Explain a skill by tracing back to the memories that formed it."""
        skill = self.store.get_skill(skill_id)
        if not skill:
            return {"error": "no such skill"}
        sources = [self.store.get_memory(mid) for mid in skill.source_memory_ids]
        return {
            "skill": skill.to_public(),
            "provenance": [
                {"id": m.id, "content": m.content, "use_count": m.use_count}
                for m in sources if m is not None
            ],
        }

    def rollback(self, skill_id: int) -> dict:
        """Deactivate a skill and demote its steps back to SEARCH for review."""
        skill = self.store.get_skill(skill_id)
        if not skill:
            return {"error": "no such skill"}
        self.store.set_skill_active(skill_id, False)
        for mid in skill.source_memory_ids:
            self.store.set_access(mid, AccessMode.SEARCH)
        return {"rolled_back": skill_id, "demoted_memories": skill.source_memory_ids}


def _ordered_steps(store: Store, procedure_key: str) -> List[Memory]:
    steps = [m for m in store.all_memories()
             if m.procedure_key == procedure_key and m.step_index is not None]
    steps.sort(key=lambda m: m.step_index)
    return steps
