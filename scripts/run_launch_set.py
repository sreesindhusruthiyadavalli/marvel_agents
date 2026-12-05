"""Run the 20-question MVP launch set against the shipped workflows.

Examples:

    python scripts/run_launch_set.py --dry-run
    python scripts/run_launch_set.py --limit 5
    python scripts/run_launch_set.py --ids launch-015 launch-016
    python scripts/run_launch_set.py --output extraction/evals/reports/launch.json
    python scripts/run_launch_set.py --secrets .streamlit/secrets.toml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.agents import MarvelQAOrchestrator
from core.llm import create_llm
from core.reasoner import CounterfactualReasoner
from core.retriever import TemporalRetriever
from core.router import Router
from core.runtime import CallTimeout, run_with_timeout
from core.secrets import add_secrets_arguments, load_secrets_from_args

DEFAULT_SECRETS_PATH = ROOT / ".streamlit" / "secrets.toml"

def _read_toml(path: Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        try:
            import tomli as tomllib
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Reading a secrets file on Python < 3.11 requires tomli. "
                "Run `pip install -r requirements.txt`, or pass settings as "
                "environment variables instead."
            ) from exc
    with path.open("rb") as handle:
        return tomllib.load(handle)

LAUNCH_SET = ROOT / "extraction/evals/launch_set.json"
REQUIRED_FIELDS = (
    "id",
    "category",
    "workflow",
    "question",
    "expected_status",
    "expected_citations",
    "quality_criteria",
    "review",
)
VALID_STATUSES = {"answered", "not_covered", "out_of_scope"}
VALID_WORKFLOWS = {"grounded_general", "counterfactual"}
EXPECTED_CATEGORIES = {
    "supported_comics": 5,
    "supported_mcu": 3,
    "supported_female_hero": 4,
    "supported_supporting": 2,
    "unsupported_in_scope": 3,
    "out_of_scope": 3,
}


def load_cases() -> list[dict[str, Any]]:
    return json.loads(LAUNCH_SET.read_text())


def validate_cases(
    cases: list[dict[str, Any]], require_review: bool = False
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    if len(cases) != 20:
        errors.append(f"expected 20 launch cases, found {len(cases)}")
    ids = set()
    unreviewed: list[str] = []
    for index, case in enumerate(cases):
        for field in REQUIRED_FIELDS:
            if field not in case:
                errors.append(f"case {index}: missing required field {field!r}")
        case_id = case.get("id", f"index-{index}")
        if case_id in ids:
            errors.append(f"{case_id}: duplicate id")
        ids.add(case_id)
        if case.get("workflow") not in VALID_WORKFLOWS:
            errors.append(f"{case_id}: invalid workflow {case.get('workflow')!r}")
        if case.get("expected_status") not in VALID_STATUSES:
            errors.append(f"{case_id}: invalid expected_status {case.get('expected_status')!r}")
        if not case.get("quality_criteria"):
            errors.append(f"{case_id}: quality_criteria must not be empty")
        review = case.get("review")
        reviewed_by = review.get("reviewed_by") if isinstance(review, dict) else None
        if not isinstance(review, dict) or "reviewed_by" not in review:
            errors.append(f"{case_id}: review must include reviewed_by")
        elif not isinstance(reviewed_by, str) or not reviewed_by.strip():
            unreviewed.append(case_id)

    counts = Counter(case.get("category") for case in cases)
    for category, expected in EXPECTED_CATEGORIES.items():
        if counts.get(category, 0) != expected:
            errors.append(
                f"category {category}: expected {expected}, found {counts.get(category, 0)}"
            )

    if unreviewed:
        message = (
            f"human review pending for {len(unreviewed)}/{len(cases)} cases "
            f"({', '.join(unreviewed)})"
        )
        if require_review:
            errors.append(message)
        else:
            warnings.append(message)
    return errors, warnings


def run_case(
    case: dict[str, Any],
    router: Router,
    reasoner: CounterfactualReasoner,
    orchestrator: MarvelQAOrchestrator,
) -> dict[str, Any]:
    started = time.perf_counter()
    error = ""
    answer = ""
    citation_count = 0
    actual_status = "not_covered"
    try:
        if case["workflow"] == "counterfactual":
            if not router.is_marvel_related(case["question"]):
                actual_status = "out_of_scope"
                answer = "Out of scope."
            else:
                parsed = router.parse(case["question"])
                result = reasoner.reason(parsed)
                answer = result.get("answer", "")
                citation_count = len(result.get("context_used", []))
                actual_status = "answered" if answer.strip() else "not_covered"
        else:
            result = orchestrator.ask(
                case["question"],
                universe=case.get("universe"),
                continuity=case.get("continuity"),
            )
            actual_status = result["status"]
            answer = result.get("answer", "")
            citation_count = len(result.get("evidence", [])) if actual_status == "answered" else 0
    except Exception as exc:  # pragma: no cover - depends on external services
        error = f"{type(exc).__name__}: {exc}"
        actual_status = "error"

    latency = time.perf_counter() - started
    status_pass = actual_status == case["expected_status"]
    citation_pass = (
        citation_count > 0 if case["expected_citations"] else citation_count == 0
    )
    return {
        "id": case["id"],
        "category": case["category"],
        "workflow": case["workflow"],
        "question": case["question"],
        "expected_status": case["expected_status"],
        "actual_status": actual_status,
        "status_pass": status_pass,
        "expected_citations": case["expected_citations"],
        "citation_count": citation_count,
        "citation_pass": citation_pass,
        "latency_seconds": round(latency, 3),
        "answer_preview": answer[:500],
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate the launch set only.")
    parser.add_argument("--limit", type=int, help="Run only the first N cases.")
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Run only the cases with these ids (for example: --ids launch-015 launch-016).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-case wall-clock timeout in seconds (default: 180).",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    parser.add_argument(
        "--min-interval",
        type=float,
        help=(
            "Minimum seconds between Gemini generation calls (default: 4.5 for "
            "Gemini, 0 for local models). Set 0 to disable pacing."
        ),
    )
    parser.add_argument(
        "--strict-review",
        action="store_true",
        help="Fail when any case has no human review sign-off.",
    )
    add_secrets_arguments(parser)
    args = parser.parse_args()

    cases = load_cases()
    errors, warnings = validate_cases(cases, require_review=args.strict_review)
    if errors:
        print("Launch set validation failed:\n")
        for error in errors:
            print(f"- {error}")
        return 1

    counts = Counter(case["category"] for case in cases)
    print("Launch set validation passed.")
    print(f"  cases: {len(cases)}")
    for category, count in sorted(counts.items()):
        print(f"  {category}: {count}")
    for warning in warnings:
        print(f"  warning: {warning}")

    if args.dry_run:
        return 0

    if args.limit:
        cases = cases[: args.limit]

    if args.ids:
        wanted = set(args.ids)
        cases = [case for case in cases if case["id"] in wanted]
        if not cases:
            print(f"No launch cases matched: {', '.join(sorted(wanted))}")
            return 1

    load_secrets_from_args(args)

    if args.min_interval is not None:
        os.environ["GEMINI_MIN_INTERVAL_SECONDS"] = str(args.min_interval)
    elif os.getenv("LLM_PROVIDER", "").lower() == "gemini":
        # The free tier allows 15 generation requests per minute; pace calls so a
        # full launch run does not trip the quota.
        os.environ.setdefault("GEMINI_MIN_INTERVAL_SECONDS", "4.5")

    llm = create_llm()
    retriever = TemporalRetriever(data_dir=str(ROOT / "data"), llm=llm)
    router = Router(llm)
    reasoner = CounterfactualReasoner(llm, retriever)
    orchestrator = MarvelQAOrchestrator(router, retriever, llm)

    results = []
    for case in cases:
        try:
            results.append(
                run_with_timeout(
                    run_case,
                    args.timeout,
                    case,
                    router,
                    reasoner,
                    orchestrator,
                )
            )
        except CallTimeout:
            results.append({
                "id": case["id"],
                "category": case["category"],
                "workflow": case["workflow"],
                "question": case["question"],
                "expected_status": case["expected_status"],
                "actual_status": "timeout",
                "status_pass": False,
                "expected_citations": case["expected_citations"],
                "citation_count": 0,
                "citation_pass": not case["expected_citations"],
                "latency_seconds": args.timeout,
                "answer_preview": "",
                "error": f"timed out after {args.timeout:.0f}s",
            })
    passed = sum(item["status_pass"] and item["citation_pass"] for item in results)
    status_passes = sum(item["status_pass"] for item in results)
    citation_passes = sum(item["citation_pass"] for item in results)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": getattr(llm, "model", "unknown"),
        "backend": retriever.backend,
        "case_count": len(results),
        "passed": passed,
        "status_passes": status_passes,
        "citation_passes": citation_passes,
        "cases": results,
    }
    output_path = args.output
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = ROOT / "extraction/evals/reports" / f"launch-{stamp}.json"
    elif not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print(f"\nLaunch report: {output_path}")
    print(f"Passed: {passed}/{len(results)}")
    print(f"Status checks: {status_passes}/{len(results)}")
    print(f"Citation checks: {citation_passes}/{len(results)}")
    for item in results:
        marker = "PASS" if item["status_pass"] and item["citation_pass"] else "FAIL"
        print(
            f"  {marker} {item['id']} | expected={item['expected_status']} "
            f"actual={item['actual_status']} | citations={item['citation_count']} "
            f"| {item['latency_seconds']:.1f}s"
        )
        if item["error"]:
            print(f"       error: {item['error']}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
