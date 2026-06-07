"""Thin OpenRouter chat wrapper using the openai SDK.

Everything degrades gracefully: if there is no key or the network is unavailable,
``chat_json`` returns None and callers fall back to deterministic rules.
"""
from __future__ import annotations

import json
from typing import Optional

from . import config

_client = None
_client_tried = False


def _get_client():
    global _client, _client_tried
    if _client_tried:
        return _client
    _client_tried = True
    key = config.openrouter_key()
    if not key:
        return None
    try:
        from openai import OpenAI
        _client = OpenAI(api_key=key, base_url=config.openrouter_base_url())
    except Exception:
        _client = None
    return _client


def available() -> bool:
    return _get_client() is not None


def chat_json(system: str, user: str, model: Optional[str] = None,
              max_tokens: int = 300) -> Optional[dict]:
    """Call the LLM and parse a JSON object from the reply. None on any failure."""
    client = _get_client()
    if client is None:
        return None
    try:
        resp = client.chat.completions.create(
            model=model or config.CLASSIFIER_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        text = resp.choices[0].message.content or ""
        return _extract_json(text)
    except Exception:
        return None


def _extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None
