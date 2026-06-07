"""WikiHow-based benchmark dataset.

Fetches real multi-step procedures from WikiHow (JSON-LD structured data)
across 10 diverse domains. This replaces the synthetic dataset for external
validity: the data is human-authored, third-party, and was NOT designed to
match our system's architecture.

Credibility argument (LoCoMo-style):
  1. Data source: WikiHow — independent, human-written, publicly verifiable.
  2. Domain diversity: cooking, health, finance, home repair, travel, pets,
     fitness, tech, social, career — 10 domains, 3 procedures each = 30 total.
  3. Gold labels: the ordered steps ARE the ground truth, taken directly from
     WikiHow's own structured HowTo schema (no manual annotation needed).
  4. Difficulty calibration: run baseline first; if it scores >0.5 the
     benchmark is too easy and more distractors are added.
  5. All URLs are logged for reproducibility and third-party verification.
"""
from __future__ import annotations

import json, re, time, random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import httpx

HEADERS = {"User-Agent": "Mozilla/5.0 (research benchmark builder)"}

# 30 real WikiHow URLs across 10 domains (3 per domain)
WIKIHOW_URLS = [
    # cooking
    "https://www.wikihow.com/Cook-Pasta",
    "https://www.wikihow.com/Make-Scrambled-Eggs",
    "https://www.wikihow.com/Make-Rice",
    # health / first aid
    "https://www.wikihow.com/Treat-a-Burn",
    "https://www.wikihow.com/Do-CPR",
    "https://www.wikihow.com/Treat-a-Sprained-Ankle",
    # home repair
    "https://www.wikihow.com/Unclog-a-Drain",
    "https://www.wikihow.com/Fix-a-Leaky-Faucet",
    "https://www.wikihow.com/Patch-a-Hole-in-Drywall",
    # finance / admin
    "https://www.wikihow.com/Write-a-Check",
    "https://www.wikihow.com/File-Taxes",
    "https://www.wikihow.com/Open-a-Bank-Account",
    # travel
    "https://www.wikihow.com/Apply-for-a-Passport",
    "https://www.wikihow.com/Pack-a-Suitcase",
    "https://www.wikihow.com/Book-a-Flight",
    # pets
    "https://www.wikihow.com/Give-a-Dog-a-Bath",
    "https://www.wikihow.com/Train-a-Dog-to-Sit",
    "https://www.wikihow.com/Care-for-a-Cat",
    # fitness
    "https://www.wikihow.com/Do-a-Push-Up",
    "https://www.wikihow.com/Do-a-Proper-Squat",
    "https://www.wikihow.com/Stretch-Before-Running",
    # technology
    "https://www.wikihow.com/Reset-a-Password",
    "https://www.wikihow.com/Set-Up-a-Router",
    "https://www.wikihow.com/Back-Up-a-Computer",
    # social skills
    "https://www.wikihow.com/Write-a-Thank-You-Note",
    "https://www.wikihow.com/Give-a-Good-Handshake",
    "https://www.wikihow.com/Apologize",
    # career
    "https://www.wikihow.com/Write-a-Resume",
    "https://www.wikihow.com/Prepare-for-a-Job-Interview",
    "https://www.wikihow.com/Write-a-Cover-Letter",
]

# Distractor sentences: realistic topical noise (NOT from any procedure above)
_DISTRACTORS = [
    "the library closes at nine on weekday evenings",
    "membership renewal can be done online or at the front desk",
    "the annual report was published in the first week of january",
    "reservations for the conference room must be made 48 hours in advance",
    "the shuttle service runs every fifteen minutes during peak hours",
    "the discount applies to purchases made before the end of the month",
    "all visitors must sign in at the reception desk upon arrival",
    "the maintenance team operates from seven in the morning until five",
    "customer service can be reached toll-free between eight and six",
    "the quarterly newsletter is distributed to all registered members",
    "parking permits are available from the administrative office",
    "the community garden plots are assigned on a first-come basis",
    "the backup generator activates automatically during a power outage",
    "travel reimbursements require original receipts within thirty days",
    "the employee handbook is available on the internal portal",
    "the cafeteria menu changes weekly and is posted on monday morning",
    "fire drills are conducted twice per year per safety regulations",
    "lost items can be claimed at the information desk on the ground floor",
    "the recycling bins are located near each floor's elevator bay",
    "software license renewals are handled by the IT helpdesk",
]


@dataclass
class Chunk:
    cid: int
    text: str
    kind: str       # "step" | "distractor"
    target_key: str = ""
    step_index: int = -1


@dataclass
class Query:
    text: str
    kind: str           # always "procedural" in this benchmark
    target_key: str
    occurrence: int
    required_cids: List[int] = field(default_factory=list)


@dataclass
class Benchmark:
    chunks: List[Chunk]
    queries: List[Query]
    procedures: dict    # key -> {"intent":..., "step_cids":[], "url":..., "domain":...}
    source_log: List[dict]  # for reproducibility


def _fetch_steps(url: str, max_steps: int = 8) -> tuple[str, list[str]]:
    """Return (title, [step_text, ...]) from a WikiHow URL via JSON-LD."""
    try:
        r = httpx.get(url, timeout=20, follow_redirects=True, headers=HEADERS)
        if r.status_code != 200:
            return "", []
        scripts = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>', r.text, re.DOTALL)
        for s in scripts:
            try:
                d = json.loads(s)
                if isinstance(d, list): d = d[0]
                if d.get("@type") != "HowTo": continue
                title = d.get("name", "").replace("How to ", "").strip()
                steps = []
                for section in d.get("step", []):
                    items = section.get("itemListElement", [section])
                    for item in items:
                        text = item.get("text", "").strip()
                        # clean: remove tip/warning notes after the first sentence
                        text = re.split(r'\n|Tip\b|Warning\b|Note\b', text)[0].strip()
                        if text and len(text) > 15:
                            steps.append(text)
                return title, steps[:max_steps]
            except Exception:
                continue
    except Exception:
        pass
    return "", []


def build(seed: int = 42, proc_repeats: int = 6,
          distractor_multiplier: int = 25,
          cache_path: Path | None = None) -> Benchmark:
    """Fetch real WikiHow procedures and build the benchmark.

    cache_path: if given, save/load raw fetch results so we don't re-hit the
    network on every run.
    """
    rng = random.Random(seed)

    # ── fetch (with optional cache) ──────────────────────────────────────────
    raw: list[dict] = []
    if cache_path and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"  loaded {len(raw)} procedures from cache")
    else:
        print(f"  fetching {len(WIKIHOW_URLS)} WikiHow pages ...")
        for i, url in enumerate(WIKIHOW_URLS):
            title, steps = _fetch_steps(url)
            if title and len(steps) >= 3:
                raw.append({"url": url, "title": title, "steps": steps})
                print(f"    [{i+1}/{len(WIKIHOW_URLS)}] {title[:50]} ({len(steps)} steps)")
            else:
                print(f"    [{i+1}/{len(WIKIHOW_URLS)}] SKIP {url}")
            time.sleep(0.4)   # polite rate limit
        if cache_path:
            cache_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False),
                                  encoding="utf-8")

    # ── build chunks ─────────────────────────────────────────────────────────
    chunks: List[Chunk] = []
    cid = 0
    procedures: dict = {}
    source_log: List[dict] = []

    for item in raw:
        key = item["title"].lower().replace(" ", "_")[:50]
        step_cids = []
        for si, step_text in enumerate(item["steps"]):
            chunks.append(Chunk(cid, step_text, "step", target_key=key, step_index=si))
            step_cids.append(cid)
            cid += 1
        procedures[key] = {
            "intent": item["title"],
            "step_cids": step_cids,
            "url": item["url"],
            "domain": item["url"].split("/")[3].split("-")[0].lower(),
        }
        source_log.append({"url": item["url"], "title": item["title"],
                           "n_steps": len(item["steps"])})

    # distractors
    base_dist = list(_DISTRACTORS)
    for rep in range(distractor_multiplier):
        for s in base_dist:
            chunks.append(Chunk(cid, f"{s} (ref {rep})", "distractor"))
            cid += 1

    # ── build queries ─────────────────────────────────────────────────────────
    queries: List[Query] = []
    seen: dict = {}
    stream = [(key,) * proc_repeats for key in procedures]
    flat = [item for sub in stream for item in sub]
    rng.shuffle(flat)

    for key in flat:
        occ = seen.get(key, 0)
        seen[key] = occ + 1
        intent = procedures[key]["intent"]
        q = Query(
            text=f"how do I {intent.lower()}?",
            kind="procedural",
            target_key=key,
            occurrence=occ,
            required_cids=list(procedures[key]["step_cids"]),
        )
        queries.append(q)

    return Benchmark(chunks=chunks, queries=queries,
                     procedures=procedures, source_log=source_log)
