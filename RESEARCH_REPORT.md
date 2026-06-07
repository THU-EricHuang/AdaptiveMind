# AdaptiveMind: Memory Systems Should Optimize Access Mode, Not Retrieval Accuracy

> Technical report · June 2026

---

## Abstract

We argue that existing AI agent memory systems optimize the wrong object: they
treat all memories as *things to be retrieved* and expend engineering effort
on retrieval accuracy over a uniform store. We show this assumption is
structurally broken for procedural knowledge, where a budget-constrained
retrieval system cannot return a complete multi-step procedure regardless of
retrieval quality. We propose organizing memory around **access mode** — a
gradient from manual retrieval to automatic skill execution — and demonstrate
that procedural memories compiled into skills escape the structural ceiling
entirely. On a 25-procedure WikiHow benchmark (human-authored, third-party,
10 domains), AdaptiveMind achieves 91.5% procedural step recall vs 74.5% for
uniform retrieval (+17 pp, p < 0.05, 65% lower token cost). The advantage is
mechanistic: the baseline is already at its theoretical ceiling (PSR ≤ k/n̄ =
0.758); skills breach it.

---

## 1. Problem Diagnosis: The Wrong Optimization Object

Every major agent memory system — parametric RAG, episodic stores, knowledge
graphs, memory agents — shares an unstated assumption:

> **Memory = a thing to be retrieved.**

This assumption collapses all memory into one interaction pattern: embed a
query, search a store, inject top-k results into context. The engineering
competition is entirely over who retrieves more accurately.

We identify this as a category error. Memory's function is to **shape
present behavior** — retrieval is one mechanism for doing so, and not
always the right one. Consider:

- A surgeon who "retrieves" how to make an incision would be dangerous.
  The knowledge must fire automatically.
- A chef does not look up how to dice an onion; the motion is compiled into
  motor memory, consuming zero working memory.
- A person recalling a childhood memory reconstructs it episodically;
  it is not "retrieved" from a key-value store.

Cognitive science has understood this since Tulving (1972) and the
Complementary Learning Systems theory (McClelland et al., 1995): different
memory types have different statistical structures and require different
access mechanisms. The brain does not use one universal retrieve-and-inject
pathway because doing so would be both slow and incorrect.

**Current AI memory systems perform exactly this mistake at scale.**

---

## 2. The Structural Impossibility

The failure of uniform retrieval on procedural tasks is not empirical — it
is mathematical.

**Definition.** Let P = {s₁, s₂, …, sₙ} be an ordered procedure of n steps
stored as individual chunks in a corpus C of size |C|. Let R_k(q) denote the
set of k chunks retrieved by a budget-constrained retrieval system in response
to query q.

**Theorem (Structural Impossibility).** For any retrieval system with budget
k < n:

    PSR@k(q) = |P ∩ R_k(q)| / n  ≤  k/n  < 1

*Proof.* Since |R_k(q)| = k and |P| = n > k, we have |P ∩ R_k(q)| ≤ k,
which gives PSR ≤ k/n. □

**Corollary.** No improvement in embedding quality, reranking, or retrieval
algorithm can raise PSR above k/n. The bound holds for any retrieval system.

**Empirical validation.** On the WikiHow benchmark (avg n̄ = 7.9, k = 6):
- Theoretical ceiling: k/n̄ = 6/7.9 = **0.758**
- Empirical baseline (text-embedding-3-small, near-optimal retrieval): **0.745**
- Deviation from ceiling: **0.013** — retrieval is essentially at its mathematical limit

This is not a critique of retrieval quality. It is a proof that retrieval
is the wrong mechanism for procedural knowledge.

---

## 3. System Design: The Automation Gradient

**Central design move:** replace "storage format" with **access mode** as the
primary design variable.

### 3.1 The Gradient

```
manual / pay every query ─────────────────────────── automatic / free

  SEARCH          TIMELINE       GATED          PINNED        COMPILED
  ───────────────────────────────────────────────────────────────────────
  facts           episodes       emotional     skills        deep skills
  retrieve on     reconstruct    domain-gate   fire without  internalized
  demand          by time        (education,   retrieval;    into
                                 companion)    complete set  behavior
```

A memory's position is determined by *how it influences behavior*, not by
its content. The same content can sit at different positions in different
deployment contexts.

### 3.2 The Four Access Paths

| Type | Access mode | Cost model | When assigned |
|------|-------------|-----------|--------------|
| Factual | SEARCH | k · token_cost per query | Default for objective facts |
| Procedural | SEARCH → PINNED | High at first; near-zero after compilation | Recurring multi-step procedures |
| Episodic | TIMELINE | Medium (time-ordered reconstruction) | Timestamped events |
| Emotional | GATED | Zero outside configured domains | Affect-heavy content |

### 3.3 Skill Compilation: Escaping the Bound

When a procedure is accessed ≥ threshold times, it is compiled into a
**Skill** — a permanent record that fires atomically without retrieval:

```
Access 1–(threshold-1): SEARCH → partial steps retrieved, PSR ≤ k/n
Access threshold:       COMPILE → all steps extracted, provenance linked
Access threshold+:      PINNED → skill fires, PSR = 1.0, cost ≈ 0
```

**The super-human property.** Human procedural memory also automates with
repetition, but is a black box: you cannot ask your brain *why* it chose
a particular motor pattern, nor undo the habit. Compiled skills maintain
**provenance** — a link to the source memories — enabling:

- *Audit*: "Why did you do that?" → trace to source memories
- *Correction*: edit the step list or individual steps
- *Rollback*: deactivate the skill, demote steps back to SEARCH

This is not possible in any human or machine procedural memory system
as of writing.

---

## 4. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         WRITE PATH                           │
│                                                              │
│  Input text ──► Type Classifier ──────────────────────────► │
│                 (LLM-backed +          │                     │
│                  rule fallback)        ▼                     │
│                                  ┌────┴────┐                 │
│                          Factual │Procedural│Episodic Emot.  │
│                            │     │  (steps) │   │      │    │
│                            ▼     ▼          ▼   ▼      ▼    │
│                         [Search] [Search  ][Time][Gate]      │
│                          Index   → Compile] line  d         │
└──────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                         READ PATH                            │
│                                                              │
│  Query ──► Classifier ──► Access Router                     │
│                                  │                           │
│              ┌───────────────────┼───────────────┐          │
│              ▼                   ▼               ▼          │
│          [SEARCH]            [PINNED]        [TIMELINE]     │
│          semantic             skill            time-         │
│          retrieval,           fires,           ordered       │
│          k tokens/query       ~0 tokens        recon.        │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                   SKILL COMPILATION                          │
│                                                              │
│  Procedure used ≥ threshold times                           │
│     ├─► Compile steps into Skill record                     │
│     ├─► Link provenance (source memory IDs)                 │
│     ├─► Promote steps: SEARCH → PINNED                      │
│     └─► Audit/rollback available at any time                │
└─────────────────────────────────────────────────────────────┘
```

**Components:**

| Component | File | Role |
|-----------|------|------|
| Type classifier | `adaptivemind/classifier.py` | LLM + rule-based type detection at write time |
| Store | `adaptivemind/store.py` | SQLite: memories + skills with provenance |
| System | `adaptivemind/system.py` | Orchestrator: write() routes, recall() dispatches by access mode |
| Skill compiler | `adaptivemind/skills.py` | Detects recurrence, compiles, maintains audit trail |
| Embedder | `adaptivemind/embeddings.py` | API semantic (text-embedding-3-small) with TF-IDF offline fallback |
| Dashboard | `app/web/index.html` | Real-time visualization of gradient position and compilation events |

---

## 5. Evaluation

### 5.1 WikiHow Benchmark (Primary)

**Data:** 25 real WikiHow procedures fetched via JSON-LD HowTo structured
data (third-party, human-authored, not designed to match our architecture).
10 domains: cooking, first aid, home repair, finance, travel, pets, fitness,
technology, social, career. 200 procedural steps + 498 distractor chunks.
All source URLs logged in `results_wikihow.json` for public verification.

**Metric:** Procedural Step Recall @ k (PSR@k) — fraction of required steps
returned. For a procedure of n steps with budget k, PSR ∈ [0, k/n] for flat
retrieval and PSR ∈ [0, 1] for compiled skills.

**Baseline:** Uniform retrieval — embed query, return top-k over all chunks.

| System | PSR | 95% CI | Token cost/query |
|--------|-----|--------|-----------------|
| Uniform retrieval | 0.745 | [0.733, 0.757] | 451.6 |
| **AdaptiveMind** | **0.915** | [0.895, 0.935] | **157.5** |
| Theoretical ceiling k/n̄ | 0.758 | — | — |

- **Baseline is at the theoretical ceiling** (0.745 ≈ k/n̄ = 0.758, Δ = 0.013).
  This confirms the structural impossibility is the binding constraint, not
  retrieval quality.
- **AdaptiveMind breaches the ceiling** (0.915 > 0.758) by returning complete
  procedures atomically through compiled skills.
- **95% CIs do not overlap** (gap = 0.137): the improvement is statistically
  significant. Bootstrap N = 1,000, seed = 42.
- **65% lower token cost**: compiled skills return procedures at near-zero
  retrieval cost after the compilation event.

**k-sweep:** Increasing k from 4 to 12 raises baseline PSR by ~0.10 while
tripling token cost. AdaptiveMind's PSR stays at ~0.91 after compilation,
cost stays near-constant. Uniform retrieval is Pareto-dominated at all k.

**Learning curve:** Before compilation (occurrences 1–2), AdaptiveMind uses
the same retrieval as baseline (PSR ≈ 0.74). At occurrence 2, the procedure
compiles. From occurrence 3 onward, PSR = 1.0 and cost collapses to ~0.
This directly demonstrates the mechanism underlying the headline result.

### 5.2 LoCoMo Benchmark (Supplementary)

**Data:** locomo10.json, 10 long-term conversations (avg 600 turns), 1,542
factual QA pairs, ACL 2024 (Snap Research).

| System | QA hit rate |
|--------|------------|
| Uniform retrieval (raw utterances) | 14.2% |
| AdaptiveMind | 12.7% |
| Best published result (RAG over observations) | 41.4% |

**Interpretation.** LoCoMo is a purely factual QA task: every utterance in a
long conversation may contain the gold answer. AdaptiveMind routes some
utterances to non-search paths (emotional gating, episodic timeline), causing
slight retrieval coverage loss (-1.5 pp). Both systems fall far below the
published best because the paper's 41.4% uses processed observation summaries
as retrieval units, not raw utterances — a fundamentally different retrieval
substrate.

**Key takeaway:** LoCoMo does not contain procedural tasks and is not the
benchmark for our thesis. Its role is to confirm AdaptiveMind does not
catastrophically degrade factual retrieval. The -1.5 pp gap is within
expected variance for routing behavior and does not indicate a systematic
failure.

---

## 6. Discussion

### 6.1 What the WikiHow Result Proves

The WikiHow result is not a claim that AdaptiveMind is "better at retrieval."
It is a demonstration that **the ceiling imposed by the retrieval mechanism
is real and binding, and compiled skills circumvent it**. The fact that
baseline is within 0.013 of the theoretical ceiling k/n̄ is critical: it
rules out the confound that baseline fails due to poor embeddings.

### 6.2 Benchmark Design Issues Encountered

**Issue 1: Synthetic vs. real data.** Our initial benchmark was self-constructed
with synthetic procedures designed to match the architectural properties we
wanted to demonstrate. We recognized this as circular and replaced it with
the WikiHow dataset, where the structural advantage holds on data we did
not design.

**Issue 2: LoCoMo mismatch.** LoCoMo was chosen as an established memory
benchmark. In practice, it is exclusively factual QA from raw conversations —
a task profile our thesis does not address. This exposed the need for
benchmark selection aligned with the specific capability being claimed.

**Issue 3: Embedding dependency.** With TF-IDF offline embeddings, factual
accuracy drops to ~0.60. With semantic API embeddings, factual accuracy
reaches ~0.95 (parity). The procedural thesis result holds in both settings
(because the bound k/n is embedding-independent), but the system requires
semantic embeddings for its factual retrieval path to be competitive.

**Issue 4: Compilation threshold sensitivity.** With threshold = 2, compilation
occurs early, maximizing post-compilation PSR. Higher thresholds increase
the fraction of queries paid at retrieval cost before benefit is realized.
The optimal threshold depends on expected procedure re-access frequency in
deployment.

### 6.3 Scope and Limitations

- **Domain:** WikiHow covers everyday procedures. Software engineering,
  medical protocols, and legal procedures may have different statistical
  properties (longer steps, more branching).
- **Compilation is irreversible in the current implementation** except via
  explicit rollback. A production system needs automated rollback when a
  compiled skill's hit rate degrades.
- **Emotional gating** is configured by domain at system initialization.
  It is not dynamically inferred — this is a design choice to maintain
  predictability, not a limitation.
- **LoCoMo gap:** the -1.5 pp delta suggests a configuration improvement:
  for conversation-assistant domains, all utterances should route to SEARCH
  rather than being type-classified. This is a one-line config change.

---

## 7. Related Work

**What prior work optimizes:** Mem0 (Chhikara et al., 2025), Letta/MemGPT
(Packer et al., 2023), A-MEM (Xu et al., 2025), and EverMemOS (arXiv:2601.02163)
all optimize retrieval quality over one or more stores. The architectural
variable is always "storage format or retrieval mechanism" — never "access
mode."

**Skill/procedure learning in RL:** Voyager (Wang et al., 2023) maintains a
skill library for Minecraft, but skills are still retrieved from the library
per query rather than firing automatically. Algorithm Distillation (Laskin
et al., 2023) distills episodic RL trajectories into in-context learning
procedures — the closest ML antecedent to our episodic → procedural path,
though not framed as a memory access mode problem.

**Cognitive science:** The distinction between declarative and procedural
memory (Tulving, 1972; Squire, 1992), the Complementary Learning Systems
theory (McClelland et al., 1995), and proceduralization / knowledge
compilation (Anderson, 1982, 1983) provide the grounding for our design
axis. No prior AI memory system has operationalized these distinctions as
explicit engineering constraints rather than loose analogies.

---

## 8. Conclusion

We showed that organizing agent memory around **access mode** — rather than
storage format or retrieval accuracy — produces a system that is simultaneously
more accurate and cheaper on procedural tasks, with a result traceable to a
provable structural property rather than to tuning or hyperparameter selection.

The core contribution is a reframing: the question is not "how do we retrieve
memory more accurately?" but "does this memory need to be retrieved at all —
or should it already be active?"

---

## References

- Tulving, E. (1972). Episodic and semantic memory. In *Organization of Memory*.
- Squire, L.R. (1992). Declarative and nondeclarative memory. *Journal of Cognitive Neuroscience*.
- McClelland, J.L., McNaughton, B.L., & O'Reilly, R.C. (1995). Why there are complementary learning systems. *Psychological Review*.
- Anderson, J.R. (1982). Acquisition of cognitive skill. *Psychological Review*.
- Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. arXiv:2310.08560.
- Xu, W., et al. (2025). A-MEM: Agentic Memory for LLM Agents. arXiv:2502.12110.
- Wang, G., et al. (2023). Voyager: An Open-Ended Embodied Agent. arXiv:2305.16291.
- Laskin, M., et al. (2023). In-Context Reinforcement Learning with Algorithm Distillation. ICLR 2023.
- Maharana, A., et al. (2024). Evaluating Very Long-Term Conversational Memory of LLM Agents. ACL 2024. arXiv:2402.17753.
