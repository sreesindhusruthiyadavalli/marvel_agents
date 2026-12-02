"""Append-only feedback capture for the MVP demo."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def feedback_path() -> Path:
    return Path(os.getenv("FEEDBACK_LOG_PATH", "feedback/feedback.jsonl"))


def record_feedback(
    *,
    mode: str,
    question: str,
    answer: str,
    rating: str,
    comment: str = "",
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Write one feedback entry as JSONL.

    Returns False when the filesystem is read-only (for example on some hosted
    deployments). The UI still records the submission in session state.
    """
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "question": question,
        "answer": answer,
        "rating": rating,
        "comment": comment.strip(),
        "metadata": metadata or {},
    }
    path = feedback_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False
