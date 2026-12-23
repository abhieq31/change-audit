"""Optional plain-English note generator (OFF by default).

Turns an already-decided violation's evidence dict into a single-line summary via an
OpenAI-compatible endpoint using Python stdlib only. It never decides whether a change
is a violation.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-4o-mini"


def generate_llm_note(
    evidence: dict[str, Any],
    api_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 15.0,
) -> str | None:
    """Summarize already-flagged ``evidence`` into one plain-English line.

    Returns ``None`` cleanly when no API key is configured.
    """
    key = api_key if api_key is not None else os.environ.get("CHANGE_AUDIT_LLM_API_KEY", "")
    if not key:
        return None
    url = api_url or os.environ.get("CHANGE_AUDIT_LLM_URL", DEFAULT_API_URL)
    model_name = model or os.environ.get("CHANGE_AUDIT_LLM_MODEL", DEFAULT_MODEL)

    prompt = (
        "Summarize this already-flagged manufacturing audit violation in ONE concise "
        "plain-English sentence. Do not decide whether it is a violation; only explain "
        f"the recorded evidence.\nEvidence JSON: {json.dumps(evidence, default=str)}"
    )
    payload = json.dumps(
        {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 80,
            "temperature": 0.0,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = str(body["choices"][0]["message"]["content"])
    except (urllib.error.URLError, KeyError, IndexError, ValueError, OSError):
        return None

    one_line = " ".join(content.split())
    return one_line or None


def attach_llm_notes(
    items: list[Any],
    enabled: bool = False,
    max_notes: int = 15,
    api_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> int:
    """Attach optional ``llm_note`` strings to already-decided evidence objects.

    Strictly a no-op when ``enabled=False`` (zero network calls).
    """
    if not enabled:
        return 0
    attached = 0
    for item in items[:max_notes]:
        evidence = item.to_dict() if hasattr(item, "to_dict") else dict(item)
        note = generate_llm_note(
            evidence,
            api_url=api_url,
            api_key=api_key,
            model=model,
        )
        if note:
            item.llm_note = note
            attached += 1
    return attached
