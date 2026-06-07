"""FastAPI backend + dashboard server for AdaptiveMind."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import config
from .skills import SkillCompiler
from .system import AdaptiveMemory

app = FastAPI(title="AdaptiveMind", version="0.1.0")
_mem = AdaptiveMemory(domain="general")


class ChatIn(BaseModel):
    text: str
    domain: str | None = None


class RecallIn(BaseModel):
    query: str
    domain: str | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html = (config.WEB_DIR / "index.html").read_text(encoding="utf-8")
    return html


@app.post("/api/chat")
def chat(inp: ChatIn) -> JSONResponse:
    return JSONResponse(_mem.write(inp.text, inp.domain))


@app.post("/api/recall")
def recall(inp: RecallIn) -> JSONResponse:
    return JSONResponse(_mem.recall(inp.query, inp.domain))


@app.get("/api/snapshot")
def snapshot() -> JSONResponse:
    return JSONResponse(_mem.snapshot())


@app.get("/api/skill/{sid}/audit")
def audit(sid: int) -> JSONResponse:
    return JSONResponse(SkillCompiler(_mem.store).audit(sid))


@app.post("/api/skill/{sid}/rollback")
def rollback(sid: int) -> JSONResponse:
    res = SkillCompiler(_mem.store).rollback(sid)
    _mem._dirty = True
    return JSONResponse(res)


@app.post("/api/seed")
def seed() -> JSONResponse:
    """Populate a small demo so the dashboard isn't empty."""
    samples = [
        ("the team's preferred programming language is python", None),
        ("the primary cloud provider is aws", None),
        ("To deploy the web service: build the docker image; "
         "run the test suite; push the image to the registry; "
         "apply the kubernetes manifests; verify the health endpoint", None),
        ("i feel really anxious about the upcoming launch", "companion"),
        ("yesterday we agreed to ship the release on friday", None),
    ]
    out = [_mem.write(t, d) for t, d in samples]
    return JSONResponse({"seeded": len(out), "results": out})


@app.get("/api/eval")
def eval_results() -> JSONResponse:
    p = config.EVAL_OUT_DIR / "results.json"
    if not p.exists():
        return JSONResponse({"error": "run the eval first: python -m eval.run_eval"})
    import json
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))
