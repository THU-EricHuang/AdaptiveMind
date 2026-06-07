"""Launch the AdaptiveMind dashboard.

    python run_server.py        # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run("adaptivemind.server:app", host="127.0.0.1", port=8000, reload=False)
