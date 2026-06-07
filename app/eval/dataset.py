"""Self-contained benchmark: a coding-assistant memory workload.

The knowledge base mixes three things:
  * facts        -- single-chunk objective statements.
  * procedures   -- multi-step methods (each step is its own chunk).
  * distractors  -- unrelated chunks that crowd retrieval (realistic).

A query stream asks for facts and procedures repeatedly. Procedural queries need
ALL of a procedure's steps; under a fixed retrieval budget k < steps, flat
retrieval *structurally* cannot return the whole procedure -- which is exactly
the failure the access-mode design fixes.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List


@dataclass
class Chunk:
    cid: int
    text: str
    kind: str                  # "fact" | "step" | "distractor"
    target_key: str = ""       # fact subject or procedure key
    step_index: int = -1


@dataclass
class Query:
    text: str
    kind: str                  # "factual" | "procedural"
    target_key: str
    occurrence: int            # 0-based count of how many times this target seen
    required_cids: List[int] = field(default_factory=list)


@dataclass
class Benchmark:
    chunks: List[Chunk]
    queries: List[Query]
    procedures: dict           # key -> {"intent":..., "step_cids":[...]}
    facts: dict                # key -> cid


_PROC_DEFS = [
    ("deploy the web service", [
        "build the docker image from the project Dockerfile",
        "run the unit and integration test suite",
        "push the image to the container registry",
        "apply the kubernetes manifests to the cluster",
        "run database schema migrations",
        "verify the health endpoint returns ok",
    ]),
    ("rotate the production secrets", [
        "generate a new secret in the vault",
        "update the secret reference in the config map",
        "trigger a rolling restart of the pods",
        "confirm old sessions are invalidated",
        "revoke the previous secret version",
    ]),
    ("onboard a new engineer", [
        "create the company email and sso account",
        "grant repository read and write access",
        "install the standard development toolchain",
        "assign a starter ticket from the backlog",
        "schedule the first pairing session",
        "add them to the team standup invite",
    ]),
    ("debug a failing nightly build", [
        "open the continuous integration logs for the failed run",
        "reproduce the failure locally with the same commit",
        "bisect recent commits to find the breaking change",
        "write a regression test that captures the bug",
        "patch the root cause and rerun the pipeline",
    ]),
    ("publish a python package", [
        "bump the version number in the project metadata",
        "build the source and wheel distributions",
        "validate the artifacts with the twine checker",
        "upload the distributions to the package index",
        "tag the release commit in version control",
        "draft the release notes for the changelog",
    ]),
    ("set up monitoring for a new service", [
        "expose prometheus metrics from the application",
        "create a scrape configuration for the target",
        "define alerting rules for error rate and latency",
        "build a dashboard panel for the key indicators",
        "route alerts to the on call notification channel",
    ]),
    ("recover from an accidental data deletion", [
        "freeze writes to the affected table",
        "locate the most recent valid backup snapshot",
        "restore the snapshot into a staging database",
        "diff the staging data against production",
        "replay the safe transactions back into production",
        "document the incident timeline for review",
    ]),
    ("migrate a repository to a monorepo", [
        "audit the dependencies of the standalone repository",
        "import the history with subtree preserving commits",
        "relocate the build configuration into the workspace",
        "wire the shared lint and format tooling",
        "update the continuous integration pipeline paths",
    ]),
    ("harden an api endpoint", [
        "add input validation for every request field",
        "enforce authentication and authorization checks",
        "apply rate limiting per client identity",
        "sanitize and structure the error responses",
        "add an audit log entry for sensitive actions",
    ]),
    ("optimize a slow database query", [
        "capture the query execution plan",
        "identify the missing or unused indexes",
        "add a composite index for the filter columns",
        "rewrite the query to avoid the full table scan",
        "measure the latency improvement under load",
    ]),
]

_FACT_DEFS = [
    ("preferred language", "the team's preferred programming language is python"),
    ("primary cloud", "the primary cloud provider for the project is aws"),
    ("ci system", "the continuous integration system in use is github actions"),
    ("code style", "the enforced code style for python is the black formatter"),
    ("database", "the main transactional database is postgresql"),
    ("container orchestrator", "the container orchestrator is kubernetes"),
    ("review policy", "every pull request requires two approving reviews"),
    ("release cadence", "the team ships a production release every two weeks"),
    ("secret store", "secrets are stored in hashicorp vault"),
    ("monitoring stack", "the monitoring stack is prometheus and grafana"),
    ("default branch", "the default git branch for all repositories is main"),
    ("api format", "all public apis return json over https"),
    ("test framework", "the python test framework used is pytest"),
    ("doc tool", "internal documentation lives in a shared notion workspace"),
    ("oncall tool", "on call scheduling is managed in pagerduty"),
    ("package index", "internal packages are hosted on a private pypi index"),
    ("frontend framework", "the frontend is built with next js and react"),
    ("infra as code", "infrastructure is defined with terraform"),
    ("log platform", "application logs are aggregated in elasticsearch"),
    ("auth provider", "single sign on is provided through okta"),
]

_DISTRACTOR_SENTENCES = [
    "the cafeteria serves lunch between eleven and two on weekdays",
    "the quarterly all hands meeting is held in the main auditorium",
    "the office wifi network name was changed last spring",
    "annual performance reviews happen in the final week of the year",
    "the parking garage closes at midnight on holidays",
    "the design team prefers figma for collaborative mockups",
    "the marketing campaign launches alongside the next conference",
    "the company picnic was rescheduled due to the weather forecast",
    "the new logo uses a deeper shade of blue than before",
    "the recruiting pipeline tracks candidates in a dedicated tool",
    "the legal team reviews vendor contracts on a monthly basis",
    "the sales region was expanded to three additional countries",
    "the customer support queue is busiest on monday mornings",
    "the travel policy reimburses economy fares within the continent",
    "the gym membership benefit was added to the wellness program",
    "the keynote speaker for the summit has not been announced",
    "the warehouse inventory is counted at the end of each quarter",
    "the shuttle bus runs every twenty minutes during rush hour",
    "the holiday schedule includes two additional floating days",
    "the newsletter goes out to subscribers every friday afternoon",
]


def build(seed: int = 7, distractor_multiplier: int = 7,
          fact_repeats: int = 2, proc_repeats: int = 6) -> Benchmark:
    rng = random.Random(seed)
    chunks: List[Chunk] = []
    cid = 0

    facts: dict = {}
    for key, text in _FACT_DEFS:
        chunks.append(Chunk(cid, text, "fact", target_key=key))
        facts[key] = cid
        cid += 1

    procedures: dict = {}
    for intent, steps in _PROC_DEFS:
        step_cids = []
        for i, s in enumerate(steps):
            # each step lightly references the goal, then its specific action.
            chunks.append(Chunk(cid, s, "step", target_key=intent, step_index=i))
            step_cids.append(cid)
            cid += 1
        procedures[intent] = {"intent": intent, "step_cids": step_cids}

    # distractors: replicate + lightly vary to crowd the retrieval space.
    base = list(_DISTRACTOR_SENTENCES)
    for r in range(distractor_multiplier):
        for s in base:
            chunks.append(Chunk(cid, f"{s} (note {r})", "distractor"))
            cid += 1

    # build query stream
    queries: List[Query] = []
    seen: dict = {}
    stream_items = []
    for key in facts:
        for _ in range(fact_repeats):
            stream_items.append(("factual", key))
    for intent in procedures:
        for _ in range(proc_repeats):
            stream_items.append(("procedural", intent))
    rng.shuffle(stream_items)

    for kind, key in stream_items:
        occ = seen.get(key, 0)
        seen[key] = occ + 1
        if kind == "factual":
            q = Query(text=f"what is the {key}?", kind=kind, target_key=key,
                      occurrence=occ, required_cids=[facts[key]])
        else:
            q = Query(text=f"how do i {key}?", kind=kind, target_key=key,
                      occurrence=occ, required_cids=list(procedures[key]["step_cids"]))
        queries.append(q)

    return Benchmark(chunks=chunks, queries=queries,
                     procedures=procedures, facts=facts)
