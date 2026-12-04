"""Model-free checks for the comics-vs-MCU comparison workflow.

Run from the repository root:

    python scripts/check_comparison.py

This does not call Ollama or build a vector index. It checks the separate
retrieval paths, partial-coverage handling, citation contract, year guard,
follow-up suggestions, and the structure of the comparison eval set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.agents import MarvelQAOrchestrator

COMPARISON_SET = ROOT / "extraction/evals/comparison_set.json"
VALID_STATUSES = {"answered", "partial", "not_covered", "out_of_scope"}
REQUIRED_FIELDS = (
    "id",
    "question",
    "expected_status",
    "expected_comics_citations",
    "expected_mcu_citations",
    "quality_criteria",
    "review",
)


class StubRouter:
    def is_marvel_related(self, question: str) -> bool:
        return True


class StubRetriever:
    pass


class StubLLM:
    def __init__(self, response: str = ""):
        self.response = response
        self.calls = 0

    def generate(self, *args, **kwargs) -> str:
        self.calls += 1
        return self.response


class StubEvidenceAgent:
    name = "Evidence Agent"

    def __init__(self, comics, mcu):
        self.comics = comics
        self.mcu = mcu
        self.calls = []

    def run(self, question, universe=None, continuity=None):
        self.calls.append(universe)
        if universe == "comics":
            return (
                [dict(item) for item in self.comics],
                {"universe": "comics", "continuity": continuity},
            )
        if universe == "mcu":
            return (
                [dict(item) for item in self.mcu],
                {"universe": "mcu", "continuity": continuity},
            )
        return [], {}


def make_evidence(
    prefix: str,
    universe: str,
    count: int = 1,
    subject: str = "Pepper Potts",
    era: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> list[dict]:
    if era is None:
        era = "1960-1969" if universe == "comics" else "2010-2019"
    if start is None:
        start = 1960 if universe == "comics" else 2010
    if end is None:
        end = 1969 if universe == "comics" else 2019
    continuity = "earth-616" if universe == "comics" else "mcu-sacred-timeline"
    return [
        {
            "citation": f"S{index}",
            "text": f"{universe} record {index} about {subject}",
            "distance": 0.1,
            "entity": subject,
            "source_title": f"{universe} source {index}",
            "source_type": "character",
            "source_path": f"{universe}/{index}.json",
            "universe": universe,
            "continuity": continuity,
            "era": era,
            "era_start": start,
            "era_end": end,
        }
        for index in range(1, count + 1)
    ]


def build_orchestrator(comics, mcu, response: str = "") -> MarvelQAOrchestrator:
    orchestrator = MarvelQAOrchestrator(
        StubRouter(), StubRetriever(), StubLLM(response)
    )
    orchestrator.evidence_agent = StubEvidenceAgent(comics, mcu)
    return orchestrator


def check_both_sides() -> list[str]:
    failures = []
    response = (
        "COVERAGE: SUPPORTED\n"
        "### Comics\nComics detail [C1].\n"
        "### MCU\nMCU detail [M1].\n"
        "### Key differences\nDifferent [C1][M1]."
    )
    orchestrator = build_orchestrator(
        make_evidence("C", "comics"), make_evidence("M", "mcu"), response
    )
    result = orchestrator.compare("How is Pepper Potts different?")
    if result["status"] != "answered":
        failures.append(f"both sides: expected answered, got {result['status']}")
    if [item["citation"] for item in result["comics_evidence"]] != ["C1"]:
        failures.append("both sides: comics evidence was not labeled C1")
    if [item["citation"] for item in result["mcu_evidence"]] != ["M1"]:
        failures.append("both sides: MCU evidence was not labeled M1")
    if orchestrator.evidence_agent.calls != ["comics", "mcu"]:
        failures.append(
            f"both sides: retrieval calls were {orchestrator.evidence_agent.calls}"
        )
    return failures


def check_partial_side() -> list[str]:
    failures = []
    orchestrator = build_orchestrator(make_evidence("C", "comics"), [])
    result = orchestrator.compare("How is Pepper Potts different?")
    if result["status"] != "partial":
        failures.append(f"partial comics: expected partial, got {result['status']}")
    if "no MCU evidence" not in result["answer"]:
        failures.append("partial comics: answer did not name the missing MCU side")
    if orchestrator.comparison_agent.llm.calls != 0:
        failures.append("partial comics: comparison model should not be called")
    if result["mcu_evidence"]:
        failures.append("partial comics: MCU evidence should be empty")
    return failures


def check_unrelated_side() -> list[str]:
    """A side with only unrelated neighbours must not become evidence."""
    failures = []
    orchestrator = build_orchestrator(
        make_evidence("C", "comics"),
        make_evidence("M", "mcu", subject="Wanda Maximoff"),
    )
    result = orchestrator.compare("How is Pepper Potts different?")
    if result["status"] != "partial":
        failures.append(
            f"unrelated side: expected partial, got {result['status']}"
        )
    if result["mcu_evidence"]:
        failures.append("unrelated side: unrelated MCU records should be dropped")
    if orchestrator.comparison_agent.llm.calls != 0:
        failures.append("unrelated side: comparison model should not be called")
    return failures


def check_no_evidence() -> list[str]:
    failures = []
    orchestrator = build_orchestrator([], [])
    result = orchestrator.compare("How is Pepper Potts different?")
    if result["status"] != "not_covered":
        failures.append(f"no evidence: expected not_covered, got {result['status']}")
    if not result.get("suggestions"):
        failures.append("no evidence: expected follow-up suggestions")
    return failures


def check_citation_contract() -> list[str]:
    failures = []

    orchestrator = build_orchestrator(
        make_evidence("C", "comics"),
        make_evidence("M", "mcu"),
        (
            "COVERAGE: SUPPORTED\n"
            "### Comics\nComics detail [C1].\n"
            "### MCU\nMCU detail without a citation."
        ),
    )
    result = orchestrator.compare("How is Pepper Potts different?")
    if result["status"] != "not_covered":
        failures.append(
            "citation contract: one-sided citations should be withheld, "
            f"got {result['status']}"
        )

    orchestrator = build_orchestrator(
        make_evidence("C", "comics"),
        make_evidence("M", "mcu"),
        (
            "COVERAGE: SUPPORTED\n"
            "### Comics\nComics detail [C9].\n"
            "### MCU\nMCU detail [M1]."
        ),
    )
    result = orchestrator.compare("How is Pepper Potts different?")
    if result["status"] != "not_covered":
        failures.append(
            "citation contract: invalid citations should be withheld, "
            f"got {result['status']}"
        )
    return failures


def check_year_guard_both_sides() -> list[str]:
    """A year-specific comparison needs coverage on both sides."""
    failures = []
    orchestrator = build_orchestrator(
        make_evidence(
            "C", "comics", era="1965-1969", start=1965, end=1969
        ),
        make_evidence("M", "mcu"),
    )
    result = orchestrator.compare(
        "How is Pepper Potts different in the comics and the MCU in 1965?"
    )
    if result["status"] != "not_covered":
        failures.append(
            "year guard: a one-sided year should be not_covered, "
            f"got {result['status']}"
        )
    return failures


def check_suggestions_from_evidence() -> list[str]:
    failures = []
    evidence = make_evidence("C", "comics")
    suggestions = MarvelQAOrchestrator._suggest_followups("Unknown topic", evidence)
    if not any("Pepper Potts" in suggestion for suggestion in suggestions):
        failures.append(
            f"suggestions: expected an evidence-derived question, got {suggestions}"
        )
    return failures


def check_comparison_set() -> list[str]:
    """Validate the live comparison eval set without calling a model."""
    failures: list[str] = []
    if not COMPARISON_SET.exists():
        return [f"comparison set missing: {COMPARISON_SET}"]
    try:
        cases = json.loads(COMPARISON_SET.read_text())
    except json.JSONDecodeError as exc:
        return [f"comparison set is not valid JSON: {exc}"]

    if not isinstance(cases, list) or len(cases) < 8:
        failures.append(
            f"comparison set: expected a list with at least 8 cases, got {len(cases)}"
        )
    ids = set()
    questions = set()
    for index, case in enumerate(cases):
        case_id = case.get("id", f"index-{index}")
        for field in REQUIRED_FIELDS:
            if field not in case:
                failures.append(f"{case_id}: missing required field {field!r}")
        if case_id in ids:
            failures.append(f"{case_id}: duplicate id")
        ids.add(case_id)
        question = (case.get("question") or "").strip().lower()
        if question in questions:
            failures.append(f"{case_id}: duplicate question")
        questions.add(question)
        status = case.get("expected_status")
        if status not in VALID_STATUSES:
            failures.append(f"{case_id}: invalid expected_status {status!r}")
        comics = case.get("expected_comics_citations")
        mcu = case.get("expected_mcu_citations")
        if not isinstance(comics, bool) or not isinstance(mcu, bool):
            failures.append(
                f"{case_id}: expected_comics_citations and "
                "expected_mcu_citations must be booleans"
            )
        elif status == "answered" and not (comics and mcu):
            failures.append(f"{case_id}: answered cases need both sides cited")
        elif status == "partial" and comics == mcu:
            failures.append(f"{case_id}: partial cases need exactly one side cited")
        elif status == "out_of_scope" and (comics or mcu):
            failures.append(f"{case_id}: out-of-scope cases should not cite records")
        if not case.get("quality_criteria"):
            failures.append(f"{case_id}: quality_criteria must not be empty")
        review = case.get("review")
        if not isinstance(review, dict) or "reviewed_by" not in review:
            failures.append(f"{case_id}: review must include reviewed_by")
    return failures


def main() -> int:
    failures = (
        check_both_sides()
        + check_partial_side()
        + check_unrelated_side()
        + check_no_evidence()
        + check_citation_contract()
        + check_year_guard_both_sides()
        + check_suggestions_from_evidence()
        + check_comparison_set()
    )
    if failures:
        print("Comparison checks failed:\n")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Comparison checks passed.")
    print("  - separate comics and MCU retrieval")
    print("  - partial-coverage handling without model calls")
    print("  - unrelated neighbours are not treated as evidence")
    print("  - citation contract for both universes")
    print("  - year-specific comparisons require both sides")
    print("  - follow-up suggestions for coverage gaps")
    print("  - comparison eval set structure")
    return 0


if __name__ == "__main__":
    sys.exit(main())
