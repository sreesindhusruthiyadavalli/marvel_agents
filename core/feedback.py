"""Feedback capture with pluggable, optionally persistent storage.

Storage is selected by ``FEEDBACK_BACKEND``:

- ``supabase``     -> insert a row through the Supabase REST API
- ``google_sheet`` -> POST to a Google Apps Script web-app webhook
- ``jsonl``        -> append to a local JSONL file (default path
  ``feedback/feedback.jsonl``)
- ``session``      -> deliberately do not persist; the UI records the
  submission in Streamlit session state only
- ``auto``         -> Supabase if configured, then Google Sheet, then JSONL

When the selected backend is unavailable (missing configuration, network
error, or a read-only filesystem) the write is attempted against the local
JSONL log next, and finally reported as session-only. Callers get a
:class:`FeedbackResult` describing what actually happened so the UI can label
where feedback went instead of guessing.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

PERSISTENT_BACKENDS = frozenset({"supabase", "google_sheet", "jsonl"})
VALID_BACKENDS = PERSISTENT_BACKENDS | {"session", "auto"}

BACKEND_LABELS = {
    "supabase": "Supabase",
    "google_sheet": "Google Sheet",
    "jsonl": "the local feedback log",
    "session": "this browser session only",
}


@dataclass
class FeedbackResult:
    """Outcome of one feedback write.

    ``saved`` is true only when the entry reached some form of storage.
    ``persistent`` is true when that storage survives the session.
    """

    saved: bool
    backend: str
    persistent: bool
    detail: str = ""

    @property
    def label(self) -> str:
        return BACKEND_LABELS.get(self.backend, self.backend)

    def __bool__(self) -> bool:  # keep `if record_feedback(...)` callers working
        return self.saved


@dataclass
class FeedbackDestination:
    """Where feedback will be written, for display before submission."""

    backend: str
    persistent: bool
    reason: str = ""

    @property
    def label(self) -> str:
        return BACKEND_LABELS.get(self.backend, self.backend)

    @property
    def session_only(self) -> bool:
        return not self.persistent


def feedback_path() -> Path:
    return Path(os.getenv("FEEDBACK_LOG_PATH", "feedback/feedback.jsonl"))


def _setting(name: str) -> str:
    return (os.getenv(name) or "").strip()


_PLACEHOLDER_MARKERS = (
    "replace-with",
    "your-project",
    "your-cluster",
    "your-deployment-id",
)


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def _supabase_config() -> dict[str, str] | None:
    url = _setting("SUPABASE_URL").rstrip("/")
    key = (
        _setting("SUPABASE_KEY")
        or _setting("SUPABASE_SERVICE_ROLE_KEY")
        or _setting("SUPABASE_ANON_KEY")
    )
    if not url or not key or _is_placeholder(url) or _is_placeholder(key):
        return None
    return {
        "url": url,
        "key": key,
        "table": _setting("SUPABASE_FEEDBACK_TABLE") or "feedback",
    }


def _google_sheet_config() -> dict[str, str] | None:
    url = _setting("GOOGLE_SHEET_WEBHOOK_URL")
    if not url or _is_placeholder(url):
        return None
    return {"url": url, "token": _setting("GOOGLE_SHEET_WEBHOOK_TOKEN")}


def resolve_backend() -> str:
    """Return the backend that should be attempted for a write."""
    requested = (_setting("FEEDBACK_BACKEND") or "auto").lower()
    if requested not in VALID_BACKENDS:
        LOGGER.warning(
            "Unknown FEEDBACK_BACKEND=%s; falling back to auto.", requested
        )
        requested = "auto"

    if requested == "auto":
        if _supabase_config():
            return "supabase"
        if _google_sheet_config():
            return "google_sheet"
        return "jsonl"

    if requested == "supabase" and not _supabase_config():
        LOGGER.warning(
            "FEEDBACK_BACKEND=supabase but SUPABASE_URL/SUPABASE_KEY are unset; "
            "falling back to the local feedback log."
        )
        return "jsonl"
    if requested == "google_sheet" and not _google_sheet_config():
        LOGGER.warning(
            "FEEDBACK_BACKEND=google_sheet but GOOGLE_SHEET_WEBHOOK_URL is "
            "unset; falling back to the local feedback log."
        )
        return "jsonl"
    return requested


def feedback_destination() -> FeedbackDestination:
    """Describe the effective feedback destination without writing anything."""
    requested = (_setting("FEEDBACK_BACKEND") or "auto").lower()
    backend = resolve_backend()
    if backend == "session":
        return FeedbackDestination(
            backend="session",
            persistent=False,
            reason="FEEDBACK_BACKEND=session",
        )
    if backend == "jsonl":
        reason = "Local JSONL log; read-only filesystems fall back to session-only."
        return FeedbackDestination(backend="jsonl", persistent=True, reason=reason)
    reason = (
        "Configured through environment variables or Streamlit secrets."
        if requested != "auto"
        else "Selected automatically from the configured persistent backends."
    )
    return FeedbackDestination(backend=backend, persistent=True, reason=reason)


def _timeout_seconds() -> float:
    try:
        return float(os.getenv("FEEDBACK_TIMEOUT_SECONDS", "10"))
    except ValueError:
        return 10.0


class _PreservePostRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects without downgrading POST to GET.

    Google Apps Script web apps answer with a 302 to a googleusercontent URL;
    the default urllib handler would replay the request as GET and drop the
    payload, so the row would never be appended.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if req.get_method() == "POST" and req.data is not None:
            return urllib.request.Request(
                newurl,
                data=req.data,
                headers=dict(req.header_items()),
                origin_req_host=req.origin_req_host,
                unverifiable=True,
                method="POST",
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_PreservePostRedirect())


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any] | None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with _OPENER.open(request, timeout=_timeout_seconds()) as response:
        status = getattr(response, "status", None)
        if status is None:
            status = response.getcode()
        if status and int(status) >= 300:
            raise urllib.error.HTTPError(
                url, int(status), "unexpected status", response.headers, None
            )
        raw = response.read()
    if not raw:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(parsed, dict):
        if parsed.get("ok") is False or parsed.get("success") is False:
            raise RuntimeError(f"backend rejected the entry: {parsed.get('error', parsed)}")
    return parsed if isinstance(parsed, dict) else None


def _entry(
    *,
    mode: str,
    question: str,
    answer: str,
    rating: str,
    comment: str,
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "question": question,
        "answer": answer,
        "rating": rating,
        "comment": comment.strip(),
        "metadata": metadata or {},
    }


def _write_jsonl(entry: dict[str, Any]) -> None:
    path = feedback_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _write_supabase(entry: dict[str, Any]) -> None:
    config = _supabase_config()
    if not config:
        raise RuntimeError("Supabase is not configured")
    _post_json(
        f"{config['url']}/rest/v1/{config['table']}",
        entry,
        {
            "apikey": config["key"],
            "Authorization": f"Bearer {config['key']}",
            "Prefer": "return=minimal",
        },
    )


def _write_google_sheet(entry: dict[str, Any]) -> None:
    config = _google_sheet_config()
    if not config:
        raise RuntimeError("Google Sheet webhook is not configured")
    payload = dict(entry)
    if config["token"]:
        payload["token"] = config["token"]
    headers = {}
    if config["token"]:
        headers["X-Feedback-Token"] = config["token"]
    _post_json(config["url"], payload, headers)


_WRITERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "supabase": _write_supabase,
    "google_sheet": _write_google_sheet,
    "jsonl": _write_jsonl,
}


def record_feedback(
    *,
    mode: str,
    question: str,
    answer: str,
    rating: str,
    comment: str = "",
    metadata: dict[str, Any] | None = None,
) -> FeedbackResult:
    """Persist one feedback entry and report where it actually landed.

    Persistent backends fall back to the local JSONL log, then to session-only,
    so a deployment misconfiguration never blocks the form. The return value is
    truthy only when the entry was stored somewhere.
    """
    entry = _entry(
        mode=mode,
        question=question,
        answer=answer,
        rating=rating,
        comment=comment,
        metadata=metadata,
    )

    backend = resolve_backend()
    if backend == "session":
        return FeedbackResult(
            saved=False,
            backend="session",
            persistent=False,
            detail="Feedback is session-only by configuration.",
        )

    errors: list[str] = []
    try:
        _WRITERS[backend](entry)
        return FeedbackResult(
            saved=True,
            backend=backend,
            persistent=True,
            detail="" if backend != "jsonl" else f"Wrote to {feedback_path()}.",
        )
    except Exception as exc:  # noqa: BLE001 - any backend failure should fall back
        LOGGER.warning("Feedback backend %s failed: %s", backend, exc)
        errors.append(f"{backend}: {type(exc).__name__}: {exc}")

    if backend != "jsonl":
        try:
            _write_jsonl(entry)
            return FeedbackResult(
                saved=True,
                backend="jsonl",
                persistent=True,
                detail=(
                    f"{BACKEND_LABELS.get(backend, backend)} was unavailable "
                    f"({errors[0]}), so the entry was written to {feedback_path()}."
                ),
            )
        except OSError as exc:
            errors.append(f"jsonl: {type(exc).__name__}: {exc}")

    return FeedbackResult(
        saved=False,
        backend="session",
        persistent=False,
        detail="; ".join(errors) or "No feedback backend is available.",
    )
