"""Write-time type recognition.

This is the cheap, obvious step the user insisted on: a fact is a fact, a
how-to is a procedure. We classify the *type* (not "predict future usage"), then
the system assigns each type its native access mode.

The LLM (OpenRouter) is used when available; otherwise a transparent rule-based
classifier takes over so the system always runs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import llm
from .schema import MemoryType

_SYSTEM = (
    "You classify a single user message into one memory type for an AI agent's "
    "memory system. Types:\n"
    "- factual: an objective fact, preference, or piece of world knowledge.\n"
    "- procedural: how to do something; a sequence of steps / a method.\n"
    "- episodic: a specific past event with a time or place.\n"
    "- emotional: content dominated by the user's feelings/affect.\n"
    'Respond ONLY as JSON: {"type": <one type>, '
    '"emotional_intensity": <0..1>, "intent": <short imperative if procedural else "">, '
    '"reason": <short>}'
)

_PROCEDURAL_CUES = [
    "how do i", "how to", "how can i", "steps to", "step by step", "first,",
    "then ", "finally", "procedure", "process for", "guide to", "set up",
    "怎么", "如何", "步骤", "流程", "先", "然后", "最后",
]
_EPISODIC_CUES = [
    "yesterday", "last week", "last time", "this morning", "earlier", "ago",
    "remember when", "we talked", "on monday", "on tuesday", "今天", "昨天",
    "上次", "记得", "刚才", "之前",
]
_EMOTIONAL_CUES = [
    "i feel", "i'm sad", "i am sad", "frustrated", "anxious", "happy", "excited",
    "i'm worried", "stressed", "i hate", "i love", "lonely", "难过", "开心",
    "焦虑", "压力", "害怕", "喜欢", "讨厌", "沮丧",
]


@dataclass
class Classification:
    mtype: MemoryType
    emotional_intensity: float
    intent: str
    reason: str
    source: str  # "llm" or "rules"


def _rule_based(text: str) -> Classification:
    low = text.lower()

    def has(cues):
        return any(c in low for c in cues)

    emo_intensity = 0.8 if has(_EMOTIONAL_CUES) else 0.0
    if has(_EMOTIONAL_CUES) and not has(_PROCEDURAL_CUES):
        return Classification(MemoryType.EMOTIONAL, emo_intensity, "",
                              "matched emotional cue", "rules")
    if has(_PROCEDURAL_CUES):
        intent = _guess_intent(text)
        return Classification(MemoryType.PROCEDURAL, emo_intensity, intent,
                              "matched procedural cue", "rules")
    if has(_EPISODIC_CUES):
        return Classification(MemoryType.EPISODIC, emo_intensity, "",
                              "matched episodic cue", "rules")
    return Classification(MemoryType.FACTUAL, emo_intensity, "",
                          "default: factual", "rules")


def _guess_intent(text: str) -> str:
    m = re.search(r"how (?:do i|to|can i)\s+(.*?)[\?\.\n]", text.lower())
    if m:
        return m.group(1).strip()
    return text.strip().rstrip("?.")[:60]


def classify(text: str) -> Classification:
    data = llm.chat_json(_SYSTEM, text)
    if data and "type" in data:
        try:
            mtype = MemoryType(str(data["type"]).strip().lower())
            emo = float(data.get("emotional_intensity", 0.0) or 0.0)
            intent = str(data.get("intent", "") or "")
            if mtype == MemoryType.PROCEDURAL and not intent:
                intent = _guess_intent(text)
            return Classification(mtype, max(0.0, min(1.0, emo)), intent,
                                  str(data.get("reason", "")), "llm")
        except (ValueError, TypeError):
            pass
    return _rule_based(text)
