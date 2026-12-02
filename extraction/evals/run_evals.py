"""Run the current routing and answer-quality evaluation suites with Ollama."""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.agents import MarvelQAOrchestrator
from core.llm import LocalLLM
from core.prompts import ANSWER_QUALITY_JUDGE_PROMPT, GENERAL_MARVEL_SYSTEM_PROMPT
from core.reasoner import CounterfactualReasoner
from core.retriever import TemporalRetriever
from core.router import Router

EVAL_DIR = Path(__file__).resolve().parent


def load_cases(filename: str) -> list[dict[str, Any]]:
    return json.loads((EVAL_DIR / filename).read_text())


def run_routing_cases(router: Router) -> dict[str, Any]:
    results = []
    scope_passes = 0
    route_checks = 0
    route_passes = 0

    for case in load_cases("routing_cases.json"):
        expected_scope = case["expected_in_scope"]
        actual_scope = router.is_marvel_related(case["question"])
        scope_pass = actual_scope == expected_scope
        scope_passes += int(scope_pass)

        result: dict[str, Any] = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_in_scope": expected_scope,
            "actual_in_scope": actual_scope,
            "scope_pass": scope_pass,
        }

        expected_route = case.get("expected_route")
        if expected_scope and expected_route:
            route_checks += 1
            parsed = router.parse(case["question"])
            actual_route = {
                "era": parsed["era"],
                "characters": parsed["characters"],
            }
            route_pass = (
                actual_route["era"] == expected_route["era"]
                and actual_route["characters"] == expected_route["characters"]
            )
            route_passes += int(route_pass)
            result.update({
                "expected_route": expected_route,
                "actual_route": actual_route,
                "route_pass": route_pass,
            })
        results.append(result)

    return {
        "case_count": len(results),
        "scope_accuracy": scope_passes / len(results) if results else 0.0,
        "scope_passes": scope_passes,
        "route_case_count": route_checks,
        "route_accuracy": route_passes / route_checks if route_checks else None,
        "route_passes": route_passes,
        "cases": results,
    }


def parse_judge_json(raw: str) -> dict[str, Any]:
    """Parse a judge response, tolerating a surrounding Markdown code fence."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge did not return JSON: {raw[:300]}")
        return json.loads(match.group(0))


def judge_answer(llm: LocalLLM, case: dict[str, Any], answer: str) -> dict[str, Any]:
    evaluation_input = {
        "question": case["question"],
        "workflow": case["workflow"],
        "quality_criteria": case["quality_criteria"],
        "critical_errors": case["critical_errors"],
        "answer_to_evaluate": answer,
    }
    raw = llm.generate(
        prompt=json.dumps(evaluation_input, ensure_ascii=False, indent=2),
        system=ANSWER_QUALITY_JUDGE_PROMPT,
        temperature=0.0,
    )
    judgment = parse_judge_json(raw)
    judgment["score"] = int(judgment["score"])
    judgment["passed"] = judgment.get("passed") is True and judgment["score"] >= 4
    return judgment


def score_with_rubric(case: dict[str, Any], answer: str) -> dict[str, Any]:
    """Score explicit phrase checks without making a judge-model call."""
    normalized = answer.casefold()
    required_checks = []
    for group in case["rubric"].get("required_groups", []):
        matches = [term for term in group if term.casefold() in normalized]
        required_checks.append({
            "terms": group,
            "matched": matches,
            "passed": bool(matches),
        })

    forbidden_terms = case["rubric"].get("forbidden_terms", [])
    forbidden_matches = [term for term in forbidden_terms if term.casefold() in normalized]
    required_passes = sum(item["passed"] for item in required_checks)
    coverage = required_passes / len(required_checks) if required_checks else 1.0
    passed = bool(answer.strip()) and coverage == 1.0 and not forbidden_matches
    score = round(coverage * 5)
    if forbidden_matches:
        score = min(score, 2)

    return {
        "score": score,
        "passed": passed,
        "criteria_coverage": coverage,
        "required_checks": required_checks,
        "forbidden_matches": forbidden_matches,
        "reason": (
            "All required phrase groups were present and no forbidden phrase matched."
            if passed else
            "One or more required phrase groups were missing, a forbidden phrase matched, or no answer was generated."
        ),
    }


def run_answer_cases(
    llm: LocalLLM,
    router: Router,
    retriever: TemporalRetriever,
    judge_mode: str,
) -> dict[str, Any]:
    reasoner = CounterfactualReasoner(llm, retriever)
    orchestrator = MarvelQAOrchestrator(router, retriever, llm)
    results = []

    for case in load_cases("answer_quality_cases.json"):
        in_scope = router.is_marvel_related(case["question"])
        route_result = None
        if case["workflow"] == "general_marvel":
            if in_scope:
                answer = llm.generate(
                    prompt=case["question"],
                    system=GENERAL_MARVEL_SYSTEM_PROMPT,
                    temperature=0.3,
                )
            else:
                answer = ""
        elif case["workflow"] == "grounded_general":
            if in_scope:
                result = orchestrator.ask(case["question"])
                answer = result["answer"] if result["status"] == "answered" else ""
            else:
                answer = ""
        elif case["workflow"] == "counterfactual":
            parsed = router.parse(case["question"])
            route_result = {
                "era": parsed["era"],
                "characters": parsed["characters"],
            }
            answer = reasoner.reason(parsed)["answer"] if in_scope else ""
        else:
            raise ValueError(f"Unknown workflow in case {case['id']}: {case['workflow']}")

        judgments = {}
        if judge_mode in ("rubric", "both"):
            judgments["rubric"] = score_with_rubric(case, answer)
        if judge_mode in ("llm", "both"):
            try:
                judgments["llm_judge"] = judge_answer(llm, case, answer) if answer else {
                    "score": 1,
                    "passed": False,
                    "reason": "The workflow returned no answer (out of scope or not covered by the corpus).",
                    "critical_errors": ["Expected an in-scope, covered case to reach answer generation."],
                }
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                judgments["llm_judge"] = {
                    "score": 1,
                    "passed": False,
                    "reason": f"Could not parse judge result: {exc}",
                    "critical_errors": ["Invalid judge output."],
                }

        route_pass = True
        expected_route = case.get("expected_route")
        if expected_route and route_result:
            route_pass = (
                route_result["era"] == expected_route["era"]
                and route_result["characters"] == expected_route["characters"]
            )

        selected_passes = [judgment["passed"] for judgment in judgments.values()]
        answer_pass = bool(selected_passes) and all(selected_passes)
        results.append({
            "id": case["id"],
            "workflow": case["workflow"],
            "question": case["question"],
            "in_scope": in_scope,
            "route": route_result,
            "route_pass": route_pass,
            "answer": answer,
            "judgments": judgments,
            "answer_pass": answer_pass,
        })

    passes = sum(item["answer_pass"] and item["route_pass"] for item in results)
    judge_names = sorted({name for item in results for name in item["judgments"]})
    judge_summary = {}
    for name in judge_names:
        judge_passes = sum(
            bool(item["judgments"].get(name, {}).get("passed")) and item["route_pass"]
            for item in results
        )
        judge_summary[name] = {
            "passes": judge_passes,
            "pass_rate": judge_passes / len(results) if results else 0.0,
        }
    return {
        "case_count": len(results),
        "answer_quality_passes": passes,
        "answer_quality_pass_rate": passes / len(results) if results else 0.0,
        "judge_summary": judge_summary,
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("routing", "answers", "all"),
        default="all",
        help="Run scope/field routing, answer quality, or both suites.",
    )
    parser.add_argument(
        "--judge",
        choices=("rubric", "llm", "both"),
        default="rubric",
        help="Use deterministic phrase rubrics, an LLM judge, or both for answer quality.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional report path. By default, write a timestamped report under evals/reports/.",
    )
    args = parser.parse_args()

    llm = LocalLLM(model="qwen3:8b")
    router = Router(llm)
    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": llm.model,
        "suite": args.suite,
        "judge_mode": args.judge,
    }

    if args.suite in ("routing", "all"):
        report["routing"] = run_routing_cases(router)

    if args.suite in ("answers", "all"):
        retriever = TemporalRetriever(data_dir=str(ROOT / "data"), llm=llm)
        report["answer_quality"] = run_answer_cases(llm, router, retriever, args.judge)

    output_path = args.output
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = EVAL_DIR / "reports" / f"eval-{stamp}.json"
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print(f"Evaluation report: {output_path}")
    if "routing" in report:
        result = report["routing"]
        print(
            f"Routing: scope {result['scope_passes']}/{result['case_count']} "
            f"({result['scope_accuracy']:.0%}); field extraction "
            f"{result['route_passes']}/{result['route_case_count']} "
            f"({result['route_accuracy']:.0%})"
        )
    if "answer_quality" in report:
        result = report["answer_quality"]
        print(f"Answer quality ({args.judge}): {result['answer_quality_passes']}/{result['case_count']} "
              f"({result['answer_quality_pass_rate']:.0%})")
        for judge_name, summary in result["judge_summary"].items():
            print(f"  {judge_name}: {summary['passes']}/{result['case_count']} "
                  f"({summary['pass_rate']:.0%})")


if __name__ == "__main__":
    main()
