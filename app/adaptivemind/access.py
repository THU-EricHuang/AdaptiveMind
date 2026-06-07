"""Access accounting: cost / latency model for each access mode.

The whole point of the system is that different access modes cost different
amounts. We make that explicit and measurable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

# A token is ~4 chars; good enough as a cost proxy.
def est_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


_STOP = {
    "the", "a", "an", "to", "of", "for", "do", "i", "how", "can", "you", "me",
    "my", "is", "it", "and", "in", "on", "with", "this", "that", "please",
    "怎么", "如何", "我", "的", "了", "吗",
}


def intent_key(text: str) -> str:
    """Normalize an intent/goal phrase into a stable procedure key."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    content = [w for w in words if w not in _STOP]
    return "_".join(sorted(set(content)))[:80] if content else "_".join(words)[:80]


@dataclass
class AccessTrace:
    mode: str
    retrieved: List[str] = field(default_factory=list)
    token_cost: int = 0          # context tokens "paid" for this access
    compare_ops: int = 0         # vector comparisons performed (latency proxy)
    fired_skill_id: int | None = None
    note: str = ""

    def public(self) -> dict:
        return {
            "mode": self.mode,
            "retrieved": self.retrieved,
            "token_cost": self.token_cost,
            "compare_ops": self.compare_ops,
            "fired_skill_id": self.fired_skill_id,
            "note": self.note,
        }
