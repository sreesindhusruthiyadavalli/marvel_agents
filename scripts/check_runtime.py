"""Model-free checks for caching, rate limits, timeouts, and feedback logging."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.agents import AnswerAgent, MarvelQAOrchestrator
from core.feedback import record_feedback
from core.runtime import CallTimeout, RateLimiter, TTLCache, run_with_timeout


def check_cache() -> None:
    cache = TTLCache(max_entries=2, ttl_seconds=60)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    assert cache.get("a") is None, "cache should evict the oldest entry"
    assert cache.get("c") == 3
    assert len(cache) == 2

    expired = TTLCache(max_entries=2, ttl_seconds=1)
    expired.set("x", "value")
    time.sleep(1.05)
    assert expired.get("x") is None, "cache should expire entries"


def check_limiter() -> None:
    session: dict = {}
    limiter = RateLimiter(per_session_limit=2, daily_limit=10)
    assert limiter.check_and_consume(session) == (True, "")
    assert limiter.check_and_consume(session) == (True, "")
    allowed, message = limiter.check_and_consume(session)
    assert not allowed and "limit" in message.lower()

    daily = RateLimiter(per_session_limit=10, daily_limit=1)
    assert daily.check_and_consume({}) == (True, "")
    allowed, message = daily.check_and_consume({})
    assert not allowed and "daily" in message.lower()


def check_timeout() -> None:
    try:
        run_with_timeout(lambda: time.sleep(1.0), 0.1)
    except CallTimeout:
        pass
    else:
        raise AssertionError("expected a CallTimeout")
    assert run_with_timeout(lambda value: value + 1, 1.0, 1) == 2


def check_feedback() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["FEEDBACK_LOG_PATH"] = str(Path(tmp) / "feedback.jsonl")
        saved = record_feedback(
            mode="check",
            question="Who is Storm?",
            answer="A Marvel character.",
            rating="Helpful",
            comment="ok",
            metadata={"backend": "test"},
        )
        assert saved, "feedback should be written"
        assert Path(os.environ["FEEDBACK_LOG_PATH"]).stat().st_size > 0


class StubLLM:
    def __init__(self, response: str):
        self.response = response

    def generate(self, *args, **kwargs) -> str:
        return self.response


EVIDENCE = [{
    "citation": "S1",
    "text": "Storm is Ororo Munroe.",
    "universe": "comics",
    "continuity": "earth-616",
    "era": "1970s",
    "source_title": "Storm profile",
    "source_path": "characters/storm_1970s.json",
}]


def check_answer_contract() -> None:
    supported = AnswerAgent(StubLLM("COVERAGE: SUPPORTED\nStorm is Ororo Munroe [S1]."))
    assert supported.run("Who is Storm?", EVIDENCE)["status"] == "answered"

    invented = AnswerAgent(StubLLM("COVERAGE: SUPPORTED\nStorm is Ororo Munroe [S9]."))
    assert invented.run("Who is Storm?", EVIDENCE)["status"] == "not_covered"

    missing_line = AnswerAgent(StubLLM("Storm is Ororo Munroe [S1]."))
    assert missing_line.run("Who is Storm?", EVIDENCE)["status"] == "not_covered"

    not_covered = AnswerAgent(StubLLM("COVERAGE: NOT_COVERED\nThe corpus is missing this."))
    result = not_covered.run("Who is Storm in 2024?", EVIDENCE)
    assert result["status"] == "not_covered"
    assert "missing" in result["answer"].lower()


def check_year_coverage() -> None:
    old_record = [{"source_type": "character", "era_start": 2000, "era_end": 2009}]
    assert not MarvelQAOrchestrator._year_is_covered({2024}, old_record)
    assert MarvelQAOrchestrator._year_is_covered({2005}, old_record)
    assert MarvelQAOrchestrator._year_is_covered(set(), old_record)
    era_only = [{"source_type": "era", "era_start": 2020, "era_end": 2026}]
    assert not MarvelQAOrchestrator._year_is_covered({2024}, era_only)
    assert MarvelQAOrchestrator._requested_years("What happens in 2027?") == {2027}


class StubRouter:
    def is_marvel_related(self, question: str) -> bool:
        return True


class StubEvidenceRetriever:
    def search(self, *args, **kwargs):
        return [{
            "id": "char_xmen_2000s",
            "text": "The X-Men roster in the 2000s included several members.",
            "metadata": {
                "source_title": "X-Men profile",
                "source_type": "character",
                "source_path": "characters/xmen_2000s.json",
                "universe": "comics",
                "continuity": "earth-616",
                "era": "2000-2009",
                "era_start": 2000,
                "era_end": 2009,
            },
        }]


def check_orchestrator_year_guard() -> None:
    orchestrator = MarvelQAOrchestrator(
        StubRouter(),
        StubEvidenceRetriever(),
        StubLLM("COVERAGE: SUPPORTED\nThe roster is described in [S1]."),
    )
    blocked = orchestrator.ask("What is the full roster of the 2024 X-Men team?")
    assert blocked["status"] == "not_covered"
    assert "2024" in blocked["answer"]

    allowed = orchestrator.ask("Who was on the 2005 X-Men team?")
    assert allowed["status"] == "answered"


def main() -> int:
    check_cache()
    check_limiter()
    check_timeout()
    check_feedback()
    check_answer_contract()
    check_year_coverage()
    check_orchestrator_year_guard()
    print("Runtime checks passed.")
    print("  - TTL cache eviction and expiry")
    print("  - per-session and daily limits")
    print("  - timeout wrapper and pass-through")
    print("  - JSONL feedback logging")
    print("  - grounded answer citation contract")
    print("  - year coverage guard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
