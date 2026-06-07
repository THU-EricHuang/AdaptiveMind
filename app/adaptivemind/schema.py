"""Data model for AdaptiveMind.

The two enums below encode the whole thesis:

* ``MemoryType`` -- what kind of memory this is (recognized at write time).
* ``AccessMode`` -- *how* it influences present behavior, i.e. where it sits on
  the automation gradient. This is the variable the system actually optimizes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class MemoryType(str, Enum):
    FACTUAL = "factual"        # objective facts, preferences, world knowledge
    PROCEDURAL = "procedural"  # how to do something: ordered steps
    EPISODIC = "episodic"      # an event with a time/place stamp
    EMOTIONAL = "emotional"    # affect-laden content (domain-gated)


class AccessMode(str, Enum):
    """Position on the automation gradient (manual/expensive -> automatic/free)."""
    SEARCH = "search"      # retrieved on demand; pays cost every query
    TIMELINE = "timeline"  # reconstructed by time/event
    GATED = "gated"        # activated only inside configured domains
    PINNED = "pinned"      # always-on skill; fires without retrieval
    COMPILED = "compiled"  # internalized into behavior (deepest skills)


# Where each access mode sits on the gradient, 0.0 = fully manual, 1.0 = fully automatic.
GRADIENT_POSITION = {
    AccessMode.SEARCH: 0.0,
    AccessMode.TIMELINE: 0.3,
    AccessMode.GATED: 0.5,
    AccessMode.PINNED: 0.8,
    AccessMode.COMPILED: 1.0,
}

# Default native access mode for each memory type at write time.
NATIVE_ACCESS = {
    MemoryType.FACTUAL: AccessMode.SEARCH,
    MemoryType.PROCEDURAL: AccessMode.SEARCH,   # starts manual, gets promoted to PINNED on repeat use
    MemoryType.EPISODIC: AccessMode.TIMELINE,
    MemoryType.EMOTIONAL: AccessMode.GATED,
}


@dataclass
class Memory:
    id: Optional[int]
    content: str
    mtype: MemoryType
    access: AccessMode
    created_at: float = field(default_factory=time.time)
    # how often this memory has actually been *used* (observed by the system,
    # because the system is the retrieval gateway).
    use_count: int = 0
    # for procedural steps: which procedure they belong to + their order.
    procedure_key: Optional[str] = None
    step_index: Optional[int] = None
    emotional_intensity: float = 0.0
    domain: Optional[str] = None

    def to_row(self) -> dict:
        d = asdict(self)
        d["mtype"] = self.mtype.value
        d["access"] = self.access.value
        return d


@dataclass
class Skill:
    """A compiled procedure that fires without retrieval, keeping provenance."""
    id: Optional[int]
    procedure_key: str
    intent: str                 # the trigger, e.g. "deploy the service"
    steps: list                 # ordered list of step strings
    source_memory_ids: list     # provenance: episodes/steps it was compiled from
    created_at: float = field(default_factory=time.time)
    fire_count: int = 0
    active: bool = True

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "procedure_key": self.procedure_key,
            "intent": self.intent,
            "steps": self.steps,
            "source_memory_ids": self.source_memory_ids,
            "fire_count": self.fire_count,
            "active": self.active,
            "created_at": self.created_at,
        }
