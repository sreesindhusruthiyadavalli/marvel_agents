"""Run the comics-vs-MCU comparison eval set against the shipped workflow.

Examples:

    python scripts/run_comparison_set.py --dry-run
    python scripts/run_comparison_set.py --limit 4
    python scripts/run_comparison_set.py --ids comparison-005 comparison-006
    python scripts/run_comparison_set.py --output extraction/evals/reports/comparison.json
    python scripts/run_comparison_set.py --secrets .streamlit/secrets.toml

The set is intentionally separate from the 20-question launch set so the
launch-set category counts stay stable.
"""
from __future__ import annotations

import argparse
import json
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
from core.retriever import TemporalRetriever
from core.router import Router
from core.runtime import CallTimeout, run_with_timeout
from core.secrets import add_secrets_arguments, load_secrets_from_args

COMPARISON_SET = ROOT / "extraction/evals/comparison_set.json"
REQUIRED_FIELDS = (
    "id",
    "question",
    "expected_status",
    "expected_comics_citations",
    "expected_mcu_citations",
    "quality_criteria",
    "review",
)
VALID_STATUSES = {"answered", "partial", "not_covered", "out_of_scope"}


def load_cases() -> list[dict[str, Any]]:
    return json.loads(COMPARISON_SET.read_text())


def validate_cases(
    cases: list[dict[str, Any]], require_review: bool = False
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(cases, list) or len(cases) < 8:
        errors.append(
            f"expected a list with at least 8 comparison cases, found {len(cases)}"
        )

    ids: set[str] = set()
    questions: set[str] = set()
    unreviewed: list[str] = []
    for index, case in enumerate(cases):
        case_id = case.get("id", f"index-{index}")
        for field in REQUIRED_FIELDS:
            if field not in case:
                errors.append(f"{case_id}: missing required field {field!r}")
        if case_id in ids:
            errors.append(f"{case_id}: duplicate id")
        ids.add(case_id)

        question = (case.get("question") or "").strip().lower()
        if question in questions:
            errors.append(f"{case_id}: duplicate question")
        questions.add(question)

        status = case.get("expected_status")
        if status not in VALID_STATUSES:
            errors.append(f"{case_id}: invalid expected_status {status!r}")

        comics = case.get("expected_comics_citations")
        mcu = case.get("expected_mcu_citations")
        if not isinstance(comics, bool) or not isinstance(mcu, bool):
            errors.append(
                f"{case_id}: expected_comics_citations and "
                "expected_mcu_citations must be booleans"
            )
        elif status == "answered" and not (comics and mcu):
            errors.append(f"{case_id}: answered cases need both sides cited")
        elif status == "partial" and comics == mcu:
            errors.append(f"{case_id}: partial cases need exactly one side cited")
        elif status == "out_of_scope" and (comics or mcu):
            errors.append(f"{case_id}: out-of-scope cases should not cite records")

        if not case.get("quality_criteria"):
            errors.append(f"{case_id}: quality_criteria must not be empty")

        review = case.get("review")
        reviewed_by = review.get("reviewed_by") if isinstance(review, dict) else None
        if not isinstance(review, dict) or "reviewed_by" not in review:
            errors.append(f"{case_id}: review must include reviewed_by")
        elif not isinstance(reviewed_by, str) or not reviewed_by.strip():
            unreviewed.append(case_id)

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
    case: dict[str, Any], orchestrator: MarvelQAOrchestrator
) -> dict[str, Any]:
    started = time.perf_counter()
    error = ""
    answer = ""
    actual_status = "not_covered"
    comics_citations = 0
    mcu_citations = 0
    try:
        result = orchestrator.compare(case["question"])
        actual_status = result["status"]
        answer = result.get("answer", "")
        comics_citations = len(result.get("comics_evidence", []))
        mcu_citations = len(result.get("mcu_evidence", []))
    except Exception as exc:  # pragma: no cover - depends on external services
        error = f"{type(exc).__name__}: {exc}"
        actual_status = "error"

    latency = time.perf_counter() - started
    status_pass = actual_status == case["expected_status"]

    if case["expected_status"] in {"answered", "partial"}:
        expected_comics = case["expected_comics_citations"]
        expected_mcu = case["expected_mcu_citations"]
        citation_pass = (
            (comics_citations > 0) == expected_comics
            and (mcu_citations > 0) == expected_mcu
        )
    else:
        citation_pass = True

    return {
        "id": case["id"],
        "question": case["question"],
        "expected_status": case["expected_status"],
        "actual_status": actual_status,
        "status_pass": status_pass,
        "expected_comics_citations": case["expected_comics_citations"],
        "expected_mcu_citations": case["expected_mcu_citations"],
        "comics_citations": comics_citations,
        "mcu_citations": mcu_citations,
        "citation_pass": citation_pass,
        "passed": status_pass and citation_pass,
        "latency_seconds": round(latency, 3),
        "answer_preview": answer[:500],
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate the comparison set only."
    )
    parser.add_argument("--limit", type=int, help="Run only the first N cases.")
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Run only these case ids (for example: --ids comparison-005).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-case wall-clock timeout in seconds (default: 180).",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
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
        print("Comparison set validation failed:\n")
        for error in errors:
            print(f"- {error}")
        return 1

    counts = Counter(case["expected_status"] for case in cases)
    print("Comparison set validation passed.")
    print(f"  cases: {len(cases)}")
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")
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
            print(f"No comparison cases matched: {', '.join(sorted(wanted))}")
            return 1

    load_secrets_from_args(args)

    llm = create_llm()
    retriever = TemporalRetriever(data_dir=str(ROOT / "data"), llm=llm)
    router = Router(llm)
    orchestrator = MarvelQAOrchestrator(router, retriever, llm)

    results = []
    for case in cases:
        try:
            results.append(
                run_with_timeout(run_case, args.timeout, case, orchestrator)
            )
        except CallTimeout:
            results.append({
                "id": case["id"],
                "question": case["question"],
                "expected_status": case["expected_status"],
                "actual_status": "timeout",
                "status_pass": False,
                "expected_comics_citations": case["expected_comics_citations"],
                "expected_mcu_citations": case["expected_mcu_citations"],
                "comics_citations": 0,
                "mcu_citations": 0,
                "citation_pass": False,
                "passed": False,
                "latency_seconds": args.timeout,
                "answer_preview": "",
                "error": f"timed out after {args.timeout:.0f}s",
            })

    passed = sum(item["passed"] for item in results)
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
        "review_pending": len(
            [case for case in cases if not (case.get("review") or {}).get("reviewed_by")]
        ),
        "cases": results,
    }
    output_path = args.output
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = (
            ROOT / "extraction/evals/reports" / f"comparison-{stamp}.json"
        )
    elif not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print(f"\nComparison report: {output_path}")
    print(f"Passed: {passed}/{len(results)}")
    print(f"Status checks: {status_passes}/{len(results)}")
    print(f"Citation checks: {citation_passes}/{len(results)}")
    for item in results:
        marker = "PASS" if item["passed"] else "FAIL"
        print(
            f"  {marker} {item['id']} | expected={item['expected_status']} "
            f"actual={item['actual_status']} | C={item['comics_citations']} "
            f"M={item['mcu_citations']} | {item['latency_seconds']:.1f}s"
        )
        if item["error"]:
            print(f"       error: {item['error']}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
