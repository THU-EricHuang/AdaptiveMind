"""Configuration + lightweight .env loading (no python-dotenv dependency)."""
from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent      # .../AdaptiveMind/app
PROJECT_DIR = APP_DIR.parent                           # .../AdaptiveMind
DATA_DIR = APP_DIR / "data"
WEB_DIR = APP_DIR / "web"
EVAL_OUT_DIR = APP_DIR / "eval" / "out"

DATA_DIR.mkdir(exist_ok=True)
EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "adaptivemind.db"


def _load_env_file(path: Path) -> None:
    """Minimal KEY=VALUE parser; does not override already-set env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


# Load local secrets (gitignored) then example, so a developer-provided value wins.
_load_env_file(APP_DIR / ".env.local")


def openrouter_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")


def openrouter_base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")


# Cheap, fast model for the write-time classifier.
CLASSIFIER_MODEL = os.environ.get("ADAPTIVEMIND_CLASSIFIER_MODEL", "openai/gpt-4o-mini")

# Embedding model for semantic retrieval.
EMBED_MODEL = os.environ.get("ADAPTIVEMIND_EMBED_MODEL", "openai/text-embedding-3-small")

# Domains in which emotional memory is actually useful (otherwise it is ignored).
EMOTION_ACTIVE_DOMAINS = {"education", "companion", "wellbeing"}

# How many times a procedure must be *used* before it is compiled into a skill.
SKILL_COMPILE_THRESHOLD = int(os.environ.get("ADAPTIVEMIND_COMPILE_THRESHOLD", "2"))
