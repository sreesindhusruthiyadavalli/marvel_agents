"""Runtime guardrails for the hosted demo: caching, rate limits, and timeouts."""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import date
from typing import Any, Callable


class CallTimeout(RuntimeError):
    """Raised when a model or retrieval call exceeds its budget."""


def run_with_timeout(
    fn: Callable[..., Any],
    timeout_seconds: float,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run a callable with a wall-clock timeout.

    The worker thread cannot be force-killed, but the caller returns promptly so
    the UI can show a friendly fallback instead of hanging indefinitely.
    """
    if timeout_seconds <= 0:
        return fn(*args, **kwargs)

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise CallTimeout(
            f"Operation timed out after {timeout_seconds:.0f} seconds"
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


class TTLCache:
    """Small thread-safe in-memory cache with a TTL and a bounded size."""

    def __init__(self, max_entries: int = 128, ttl_seconds: int = 3600):
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = max(0, int(ttl_seconds))
        self._store: OrderedDict[Any, tuple[Any, float]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any | None:
        if self.ttl_seconds <= 0:
            return None
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            value, expires_at = item
            if expires_at <= time.monotonic():
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: Any, value: Any) -> None:
        if self.ttl_seconds <= 0:
            return
        with self._lock:
            self._store[key] = (value, time.monotonic() + self.ttl_seconds)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


class RateLimiter:
    """Per-session and per-process daily query budget.

    The daily counter is intentionally process-local. It is enough for a single
    Streamlit deployment; a multi-replica deployment should move it to Redis or a
    hosted key-value store.
    """

    def __init__(
        self,
        per_session_limit: int | None = None,
        daily_limit: int | None = None,
    ):
        self.per_session_limit = int(
            per_session_limit
            if per_session_limit is not None
            else os.getenv("QUERY_LIMIT_PER_SESSION", "20")
        )
        self.daily_limit = int(
            daily_limit
            if daily_limit is not None
            else os.getenv("DAILY_QUERY_LIMIT", "200")
        )
        self._daily_date = date.today().isoformat()
        self._daily_count = 0
        self._lock = threading.Lock()

    def _reset_daily_if_needed(self) -> None:
        today = date.today().isoformat()
        if today != self._daily_date:
            self._daily_date = today
            self._daily_count = 0

    def remaining_session(self, session_state: Any) -> int:
        used = int(session_state.get("query_count", 0))
        return max(0, self.per_session_limit - used)

    def remaining_daily(self) -> int:
        with self._lock:
            self._reset_daily_if_needed()
            return max(0, self.daily_limit - self._daily_count)

    def has_budget(self, session_state: Any) -> bool:
        return self.remaining_session(session_state) > 0 and self.remaining_daily() > 0

    def check_and_consume(self, session_state: Any) -> tuple[bool, str]:
        if self.remaining_session(session_state) <= 0:
            return (
                False,
                f"This session has reached its limit of {self.per_session_limit} questions. "
                "Refresh the page to start a new session.",
            )
        with self._lock:
            self._reset_daily_if_needed()
            if self._daily_count >= self.daily_limit:
                return (
                    False,
                    "The demo has reached its daily question limit. Please try again tomorrow.",
                )
            self._daily_count += 1
        session_state["query_count"] = int(session_state.get("query_count", 0)) + 1
        return True, ""
