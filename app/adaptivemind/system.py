"""AdaptiveMemory: the live orchestrator used by the dashboard/server.

write(text)  -> classify type, place on native access path (split procedures into
                ordered steps).
recall(query)-> route by access mode:
                  * procedural + compiled skill  -> fire skill, NO retrieval
                  * else                          -> TF-IDF search, pay token cost
                Recurring procedures get compiled into skills automatically.
"""
from __future__ import annotations

import re
from typing import List, Optional

from . import config
from .access import AccessTrace, est_tokens, intent_key
from .classifier import classify
from .embeddings import get_embedder, cosine_topk
from .schema import AccessMode, GRADIENT_POSITION, Memory, MemoryType, NATIVE_ACCESS
from .skills import SkillCompiler
from .store import Store


class AdaptiveMemory:
    def __init__(self, db_path=None, domain: str = "general",
                 search_k: int = 5) -> None:
        self.store = Store(db_path or config.DB_PATH)
        self.compiler = SkillCompiler(self.store, config.SKILL_COMPILE_THRESHOLD)
        self.domain = domain
        self.search_k = search_k
        self._embedder = None
        self._index_ids: List[int] = []
        self._matrix = None
        self._dirty = True

    # ---- write --------------------------------------------------------------
    def write(self, text: str, domain: Optional[str] = None) -> dict:
        cls = classify(text)
        domain = domain or self.domain
        created: List[Memory] = []

        if cls.mtype == MemoryType.PROCEDURAL:
            steps = _split_steps(text)
            pkey = intent_key(cls.intent or text)
            for i, step in enumerate(steps):
                m = Memory(id=None, content=step, mtype=MemoryType.PROCEDURAL,
                           access=NATIVE_ACCESS[MemoryType.PROCEDURAL],
                           procedure_key=pkey, step_index=i, domain=domain)
                created.append(self.store.add_memory(m))
        else:
            access = NATIVE_ACCESS[cls.mtype]
            # emotional memory is only kept "active" inside configured domains
            gated = (cls.mtype == MemoryType.EMOTIONAL and
                     domain not in config.EMOTION_ACTIVE_DOMAINS)
            m = Memory(id=None, content=text, mtype=cls.mtype, access=access,
                       emotional_intensity=cls.emotional_intensity, domain=domain)
            created.append(self.store.add_memory(m))
            if gated:
                created[-1] = self.store.get_memory(created[-1].id)

        self._dirty = True
        return {
            "classification": {
                "type": cls.mtype.value,
                "access_mode": NATIVE_ACCESS[cls.mtype].value,
                "gradient_position": GRADIENT_POSITION[NATIVE_ACCESS[cls.mtype]],
                "emotional_intensity": cls.emotional_intensity,
                "intent": cls.intent,
                "reason": cls.reason,
                "source": cls.source,
            },
            "stored": [
                {"id": m.id, "content": m.content, "access": m.access.value}
                for m in created
            ],
        }

    # ---- recall -------------------------------------------------------------
    def recall(self, query: str, domain: Optional[str] = None) -> dict:
        cls = classify(query)
        domain = domain or self.domain

        if cls.mtype == MemoryType.PROCEDURAL:
            return self._recall_procedural(query, cls.intent or query)
        return self._recall_search(query, cls.mtype)

    def _recall_procedural(self, query: str, intent: str) -> dict:
        pkey = intent_key(intent)
        skill = self.store.skill_for(pkey)
        if skill and skill.active:
            # PINNED: the skill fires; no retrieval, complete + ordered steps.
            self.store.bump_skill_fire(skill.id)
            trace = AccessTrace(
                mode=AccessMode.PINNED.value, retrieved=skill.steps,
                token_cost=est_tokens(skill.intent), compare_ops=1,
                fired_skill_id=skill.id,
                note="skill fired without retrieval (complete procedure)",
            )
            return _recall_result(query, skill.steps, trace,
                                  access=AccessMode.PINNED.value)

        # not compiled yet: SEARCH the steps, count the use, then maybe compile.
        steps = [m for m in self.store.all_memories()
                 if m.procedure_key == pkey and m.step_index is not None]
        steps.sort(key=lambda m: m.step_index)
        for m in steps:
            if m.id is not None:
                self.store.bump_use(m.id)
        contents = [m.content for m in steps]
        compiled = self.compiler.maybe_compile(pkey, intent)
        trace = AccessTrace(
            mode=AccessMode.SEARCH.value, retrieved=contents,
            token_cost=sum(est_tokens(c) for c in contents),
            compare_ops=len(self.store.all_memories()),
            note=("searched procedure steps; "
                  + ("COMPILED into skill #%d" % compiled.id if compiled
                     else "not enough uses to compile yet")),
        )
        self._dirty = True
        return _recall_result(query, contents, trace, access=AccessMode.SEARCH.value)

    def _recall_search(self, query: str, mtype: MemoryType) -> dict:
        self._ensure_index()
        if self._matrix is None or self._matrix.shape[0] == 0:
            trace = AccessTrace(mode=AccessMode.SEARCH.value, note="empty store")
            return _recall_result(query, [], trace, access=AccessMode.SEARCH.value)
        qv = self._embedder.transform([query])[0]
        hits = cosine_topk(qv, self._matrix, self.search_k)
        contents, ids = [], []
        for row, _score in hits:
            mid = self._index_ids[row]
            m = self.store.get_memory(mid)
            if m:
                contents.append(m.content)
                ids.append(mid)
                self.store.bump_use(mid)
        trace = AccessTrace(
            mode=AccessMode.SEARCH.value, retrieved=contents,
            token_cost=sum(est_tokens(c) for c in contents),
            compare_ops=self._matrix.shape[0],
            note="semantic retrieval over searchable memories",
        )
        return _recall_result(query, contents, trace, access=AccessMode.SEARCH.value)

    # ---- index --------------------------------------------------------------
    def _ensure_index(self) -> None:
        if not self._dirty and self._matrix is not None:
            return
        searchable = [m for m in self.store.all_memories()
                      if m.access in (AccessMode.SEARCH, AccessMode.TIMELINE)]
        self._index_ids = [m.id for m in searchable]
        corpus = [m.content for m in searchable]
        if corpus:
            self._embedder = get_embedder()
            self._matrix = self._embedder.fit_transform(corpus)
        else:
            self._embedder, self._matrix = None, None
        self._dirty = False

    # ---- views --------------------------------------------------------------
    def snapshot(self) -> dict:
        mems = self.store.all_memories()
        skills = self.store.all_skills()
        return {
            "memories": [
                {
                    "id": m.id, "content": m.content, "type": m.mtype.value,
                    "access": m.access.value,
                    "gradient": GRADIENT_POSITION[m.access],
                    "use_count": m.use_count,
                    "procedure_key": m.procedure_key, "step_index": m.step_index,
                    "emotional_intensity": m.emotional_intensity,
                }
                for m in mems
            ],
            "skills": [s.to_public() for s in skills],
            "stats": _stats(mems, skills),
        }


def _recall_result(query, contents, trace: AccessTrace, access: str) -> dict:
    return {"query": query, "access": access, "answer": contents,
            "trace": trace.public()}


def _split_steps(text: str) -> List[str]:
    # strip a leading "To do X:" / "How to X:" header, keeping the steps after it.
    m = re.match(r"^\s*(?:to|how to|how do i|steps to)\b[^:]*:\s*", text, flags=re.I)
    if m:
        text = text[m.end():]
    # split on line breaks, semicolons, numbered markers, and connective words.
    parts = re.split(
        r"[\n;]|\s\d+[\).]\s*|,?\s+(?:then|next|after that|finally)\s+",
        text, flags=re.I)
    steps = []
    for p in parts:
        p = re.sub(r"^\d+[\).]\s*", "", p).strip(" -*\t,.:;")
        if p:
            steps.append(p)
    return steps or [text.strip()]


def _stats(mems, skills) -> dict:
    by_type: dict[str, int] = {}
    by_access: dict[str, int] = {}
    for m in mems:
        by_type[m.mtype.value] = by_type.get(m.mtype.value, 0) + 1
        by_access[m.access.value] = by_access.get(m.access.value, 0) + 1
    return {
        "total_memories": len(mems),
        "total_skills": len(skills),
        "by_type": by_type,
        "by_access": by_access,
    }
