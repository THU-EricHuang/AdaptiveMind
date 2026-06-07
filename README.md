<div align="center">

<img src="docs/logo.png" width="520" alt="AdaptiveMind"/>

<h3><em>Long-horizon agent memory: beyond retrieval, executed forever — no ceiling, no cost.</em></h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?logo=opensourceinitiative&logoColor=white" alt="License"/></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white" alt="Python"/></a>
  <a href="https://fastapi.tiangolo.com"><img src="https://img.shields.io/badge/FastAPI-0.104+-009688.svg?logo=fastapi&logoColor=white" alt="FastAPI"/></a>
  <a href="https://sqlite.org"><img src="https://img.shields.io/badge/Storage-SQLite-003B57.svg?logo=sqlite&logoColor=white" alt="SQLite"/></a>
  <img src="https://img.shields.io/badge/WikiHow_Benchmark-+17pp_accuracy-E15759.svg?logo=checkmarx&logoColor=white" alt="Benchmark"/>
  <img src="https://img.shields.io/badge/Token_Cost-65%25_cheaper-4E79A7.svg?logo=lightning&logoColor=white" alt="Cost"/>
  <img src="https://img.shields.io/badge/Offline-capable-59A14F.svg?logo=serverless&logoColor=white" alt="Offline"/>
</p>

<p align="center">
  <b>Four access modes · Procedural compilation · Auditable skills · Provenance + rollback</b>
</p>

<table align="center">
<tr>
  <td align="center"><b>🔍 SEARCH</b><br/>Facts retrieved<br/>on demand</td>
  <td align="center"><b>📅 TIMELINE</b><br/>Episodic memory<br/>by time</td>
  <td align="center"><b>🚪 GATED</b><br/>Emotional context<br/>domain-scoped</td>
  <td align="center"><b>📌 PINNED</b><br/>Procedures fire<br/>without retrieval</td>
  <td align="center"><b>🧠 COMPILED</b><br/>Behavior<br/>internalized</td>
</tr>
</table>

</div>

---

> Every existing agent memory system asks: *how do we retrieve better?*
> AdaptiveMind asks a different question: ***does this memory need to be retrieved at all?***

---

## 📣 News

- **[2026-06]** AdaptiveMind open-sourced. WikiHow benchmark (+17pp, 65% cheaper) released.
- **[2026-06]** Architecture: four access modes (SEARCH / TIMELINE / GATED / COMPILED) with provenance-tracked skill compilation.

---

## 📑 Table of Contents

- [🚨 The Problem](#-the-problem-with-retrieve-everything)
- [🏗️ System Overview](#%EF%B8%8F-system-overview)
- [⚙️ Core Operations](#%EF%B8%8F-core-operations)
- [🧠 Memory Types](#-memory-types)
- [📊 Benchmark Results](#-benchmark-results)
- [🆚 Comparison](#-comparison)
- [🚀 Long-Horizon Agents](#-why-this-matters-for-long-horizon-agents)
- [🎯 Use Cases](#-use-cases)
- [🛠️ Installation](#%EF%B8%8F-installation)
- [🖥️ Dashboard](#%EF%B8%8F-dashboard)
- [🔌 API](#-api)
- [🗺️ Roadmap](#%EF%B8%8F-roadmap)
- [📚 Citation](#-citation)

---

## 🚨 The problem with "retrieve everything"

**The theory.** When an agent retrieves `k` chunks to answer a query about a procedure with `n` steps, it can return at most `k/n` of the steps — no matter how good the embedding model is. This is a mathematical ceiling, not a software bug:

```
PSR@k  ≤  k/n  <  1          ← structural impossibility, not an engineering gap
```

**Why existing systems hit this ceiling.** Every major agent memory system (Mem0, Letta, A-MEM) treats all memory as retrieval problems — you write a memory, you retrieve it later. For factual knowledge this works fine, but for multi-step procedures the retrieval budget `k` will always be smaller than the full procedure length `n`, so steps are inevitably missed.

**Our solution.** AdaptiveMind routes memory by *access mode* at write time. Procedural memories start as retrievable, but after they are used `≥2` times they compile into **Skills** — atomic units that fire completely, instantly, at near-zero cost, with no retrieval budget limit.

On a 25-procedure [WikiHow benchmark](#-benchmark-results) (human-authored, 10 domains), the best retrieval baseline hits **74.5%** — pinned at its theoretical ceiling `k/n = 75.8%`. AdaptiveMind reaches **91.5%**, 65% cheaper, because compiled skills bypass the ceiling entirely.

---

## 🏗️ System overview

<div align="center">
<img src="docs/architecture.png" width="860" alt="AdaptiveMind Architecture"/>
</div>

AdaptiveMind places every memory on an **automation gradient**:

```
← manual retrieval cost ─────────────────────────────────── zero cost →

  SEARCH          TIMELINE        GATED          PINNED        COMPILED
  ──────────────────────────────────────────────────────────────────────
  factual         episodic        emotional      procedures    deep skills
  retrieve on     reconstruct     domain-gate    fire without  internalized
  demand          by time         (education/    retrieval;    into behavior
                                  companion)     complete set
```

---

## ⚙️ Core operations

### ✍️ Write — classify and route at input time

```bash
POST /api/chat  {"text": "...", "domain": "engineering"}
```

| Memory type | Classification signal | Access path |
|---|---|---|
| **Factual** | Objective fact | SEARCH — retrieved on demand |
| **Procedural** | Multi-step workflow | SEARCH → compiles to **PINNED** |
| **Episodic** | Timestamped event | TIMELINE — reconstructed by time |
| **Emotional** | Affect + active domain | GATED — only active in configured domains |

### 🔍 Recall — route by access mode, not content similarity

```bash
POST /api/recall  {"query": "how do I deploy?", "domain": "engineering"}
```

- **Factual** → semantic / TF-IDF search
- **Compiled procedure** → skill fires atomically, **zero retrieval cost**
- **Episodic** → time-ordered reconstruction
- **Gated** → responds only in education / companion / wellbeing domains

### ⚡ Compile — procedures become skills

After `COMPILE_THRESHOLD` uses (default 2):
1. All steps extracted → stored as atomic Skill
2. **Provenance links** kept — skill references source memories
3. Future calls skip retrieval entirely
4. Skill is **auditable** (trace why) and **reversible** (rollback to SEARCH)

```
1st use:  SEARCH → partial steps, PSR ≤ k/n
2nd use:  SEARCH → compile triggered
3rd+ use: PINNED → complete steps, ~0 tokens
```

### 🔎 Audit & Rollback — what human memory cannot do

```bash
GET  /api/skill/1/audit    # trace skill → source memories
POST /api/skill/1/rollback # deactivate skill, restore SEARCH
```

Human habits are fast but opaque and hard to undo. AdaptiveMind skills are equally fast, fully traceable, and precisely reversible.

---

## 🧠 Memory types

| Type | Access | Cost | Typical content |
|---|---|---|---|
| **Factual** | SEARCH | k tokens/query | Facts, configs, policies |
| **Procedural** | SEARCH → PINNED | High → near-zero | Workflows, how-tos |
| **Episodic** | TIMELINE | Medium | Events, sessions |
| **Emotional** | GATED | Zero outside domain | Affect, emotional signals |

---

## 📊 Benchmark results

### 📚 WikiHow — 25 real procedures, 10 domains

> Human-authored WikiHow data. Not designed to match our architecture.

<div align="center">
<img src="docs/fig1_wikihow.png" width="580" alt="WikiHow main result"/>
</div>

| System | Step Recall | 95% CI | Token Cost |
|---|---:|---|---:|
| Uniform retrieval | 74.5% | [73.3, 75.7] | 451.6 |
| **AdaptiveMind** | **91.5%** | [89.5, 93.5] | **157.5** |
| Theoretical ceiling k/n | 75.8% | — | — |

**+17 pp · 65% cheaper · p < 0.05**

<div align="center">

| <img src="docs/fig2_wikihow.png" width="330"/> | <img src="docs/fig3_wikihow.png" width="330"/> |
|:---:|:---:|
| *Learning curve: accuracy jumps at compile event* | *Pareto: dominated at every k* |

<img src="docs/fig4_wikihow.png" width="660"/>

*Per-procedure: consistent across all 25 real-world procedures from 10 domains*

</div>

### 🔬 Synthetic — 10 procedure types, factual + procedural split

<div align="center">
<img src="docs/fig1_synthetic.png" width="580" alt="Synthetic result"/>
</div>

Factual: **exact parity** (95% = 95%). Procedural: **+29 pp, 60% cheaper**. The system improves only where the mechanism structurally wins — not by degrading factual retrieval.

---

## 🆚 Comparison

> Note: some systems (e.g. MemGPT, CogMem) store procedural or skill-like memories. The claims below are about the specific combination of **access-mode routing + provenance-tracked compilation + on-demand rollback** — not about compilation alone.

| | AdaptiveMind | Mem0 | Letta/MemGPT | A-MEM |
|---|:---:|:---:|:---:|:---:|
| Access mode as primary design variable | ✅ | ❌ | ❌ | ❌ |
| Write-time routing (not retrieval-time) | ✅ | ❌ | ❌ | ❌ |
| Procedural memory compiled with provenance trail | ✅ | ❌ | partial | ❌ |
| Per-skill audit (why did this fire?) | ✅ | ❌ | ❌ | ❌ |
| Rollback individual compiled skills | ✅ | ❌ | ❌ | ❌ |
| Structural impossibility proof for retrieval | ✅ | ❌ | ❌ | ❌ |
| Domain-gated emotional memory | ✅ | ❌ | ❌ | ❌ |
| Offline-capable (no cloud dependency) | ✅ | ❌ | ❌ | varies |

The key differentiator is not compilation alone — it is the combination of (a) routing memory at write time by access mode, (b) compiling with a full provenance trail so every skill remains auditable, and (c) reverting individual skills without affecting the rest of the store.

---

## 🚀 Why this matters for long-horizon agents

Most agent memory work focuses on **single-turn retrieval** quality. Long-horizon tasks expose a different bottleneck: the agent repeatedly retrieves the same multi-step procedures across a task chain, paying k tokens each time and still never returning all steps.

AdaptiveMind breaks this ceiling structurally:

| Task length | Uniform retrieval | AdaptiveMind |
|---|---|---|
| 1st invocation | Retrieve, PSR ≤ k/n | Retrieve, PSR ≤ k/n |
| 2nd invocation | Retrieve again, same ceiling | **Compile → Skill** |
| 3rd–Nth invocation | Retrieve again, same ceiling | **Skill fires: 0 retrieval cost, complete steps** |

For a 20-step autonomous agent run that executes the same deployment procedure 8 times, uniform retrieval pays ~3,600 tokens and still misses steps. AdaptiveMind pays retrieval cost twice, then fires the compiled skill 6 times at ~6 tokens each — and returns every step.

---

## 🎯 Use cases

| Scenario | Memory types | Long-horizon benefit |
|---|---|---|
| **Software agent** (CI/CD, deployment) | Factual + Procedural | Deployment workflow compiles after 2 runs; all future runs: complete + free |
| **Autonomous research agent** | Factual + Episodic | Retrieves facts on demand; timeline reconstructs prior sessions |
| **AI education tutor** | Factual + Emotional (gated) | Emotional context only active in education domain, invisible to other agents |
| **Personal assistant** | All 4 types | Facts searched; habits compiled; mood context gated |
| **Customer support bot** | Factual + Procedural | Escalation procedure fires automatically after first learning |

---

## 🛠️ Installation

```bash
git clone https://github.com/THU-EricHuang/AdaptiveMind.git
cd AdaptiveMind
pip install -r app/requirements.txt
cp app/.env.example app/.env.local   # add your API key (optional)
cd app && python run_server.py
# → open http://127.0.0.1:8000
```

**Windows:**
```powershell
cd app
.\run.ps1 server          # dashboard
.\run.ps1 eval            # synthetic benchmark
.\run.ps1 eval-wikihow    # WikiHow benchmark
.\run.ps1 demo            # audit + rollback demo
```

---

## ⚙️ Configuration

```ini
# app/.env.local  (copy from app/.env.example)

# LLM classifier + semantic embeddings — same key
# Without key: rule-based classifier + offline TF-IDF (fully functional)
OPENROUTER_API_KEY=sk-or-v1-...
OPENAI_BASE_URL=https://openrouter.ai/api/v1

ADAPTIVEMIND_CLASSIFIER_MODEL=openai/gpt-4o-mini
ADAPTIVEMIND_EMBED_MODEL=openai/text-embedding-3-small
ADAPTIVEMIND_COMPILE_THRESHOLD=2   # uses before a procedure becomes a skill
```

---

## 🖥️ Dashboard

Open **http://127.0.0.1:8000** and try:

1. Paste: `To deploy: build docker image; run tests; push to registry; apply manifests; check health`
2. Ask `how do I deploy?` → retrieval
3. Ask again → **skill compiles**
4. Ask a third time → **PINNED fires**: complete procedure, 6 tokens
5. **Why? (audit)** → trace to source memories
6. **Roll back** → skill deactivated, steps return to SEARCH

---

## 🔌 API

```bash
# Write
curl -X POST http://localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"text": "To publish: bump version; build; upload to PyPI; tag release"}'

# Recall
curl -X POST http://localhost:8000/api/recall -H 'Content-Type: application/json' \
  -d '{"query": "how do I publish?"}'

# Audit
curl http://localhost:8000/api/skill/1/audit

# Rollback
curl -X POST http://localhost:8000/api/skill/1/rollback
```

---

## 📁 Project layout

```
AdaptiveMind/
├── README.md
├── docs/                  # PNG figures + benchmark JSON
└── app/
    ├── adaptivemind/      # core library (7 modules)
    ├── web/index.html     # dashboard
    ├── eval/              # WikiHow + synthetic + LoCoMo benchmarks
    ├── run_server.py
    ├── run.ps1
    ├── requirements.txt
    └── .env.example       # ← all config here
```

---

## 🗺️ Roadmap

- [ ] Utility-driven compilation (outcome signal, not frequency)
- [ ] Automatic skill demotion when hit rate degrades
- [ ] MCP server interface for Claude Code integration
- [ ] AMA-Bench integration (ICML 2026)

### 💤 Dreaming — background memory consolidation

Recent work from Claude and ChatGPT describes **background memory updates that run while the agent is idle** — analogous to how the human brain consolidates memories during sleep. AdaptiveMind's access-mode design is a natural fit for this:

- **Context recall**: during idle periods, surface episodic memories that are temporally relevant to current goals and promote them toward PINNED if they recur
- **Preference distillation**: aggregate emotional/GATED signals across sessions into persistent preference summaries
- **Temporal awareness**: explicitly decay stale SEARCH memories and annotate episodic entries with recency scores so the agent distinguishes "what I knew last week" from "what is true now"
- **Skill pruning**: deactivate compiled skills whose context has drifted (codebase changed, policy updated) and re-open them for re-learning

This would add a `dream()` API call — triggered on idle or by schedule — that consolidates, promotes, and prunes without touching the active query path. No changes to the existing retrieval or compilation logic required.

---

## 📚 Citation

```bibtex
@misc{adaptivemind2026,
  title  = {AdaptiveMind: Long-Horizon Agent Memory Beyond Retrieval},
  author = {THU-EricHuang},
  year   = {2026},
  url    = {https://github.com/THU-EricHuang/AdaptiveMind}
}
```

<div align="center">MIT · Python 3.10+ · No mandatory cloud dependencies</div>
