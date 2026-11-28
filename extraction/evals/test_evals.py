"""Run evals with pytest + DeepEval. All local, no API costs."""
import pytest
import json
from pathlib import Path
from core.llm import LocalLLM
from core.retriever import TemporalRetriever
from core.router import Router
from core.reasoner import CounterfactualReasoner
from core.evaluator import MultiverseEvaluator

# Setup (runs once)
@pytest.fixture(scope="session")
def pipeline():
    llm = LocalLLM(model="qwen3:8b")
    retriever = TemporalRetriever(data_dir="data")
    router = Router(llm)
    reasoner = CounterfactualReasoner(llm, retriever)
    return {"llm": llm, "retriever": retriever, "router": router, "reasoner": reasoner}

@pytest.fixture(scope="session")
def evaluator():
    llm = LocalLLM(model="qwen3:8b")
    return MultiverseEvaluator(llm)

@pytest.fixture(scope="session")
def golden_set():
    return json.loads(Path("evals/golden_set.json").read_text())

def test_counterfactual_quality(pipeline, evaluator, golden_set):
    """Run all golden cases and check eval scores."""
    results = []
    for case in golden_set:
        # Route
        parsed = pipeline["router"].parse(case["question"])
        
        # Reason
        result = pipeline["reasoner"].reason(parsed)
        
        # Evaluate
        scores = evaluator.evaluate(
            question=case["question"],
            actual_output=result["answer"],
            expected_output=case["expected_output"]
        )
        
        results.append({
            "id": case["id"],
            "scores": scores,
            "all_passed": all(s["passed"] for s in scores.values())
        })
        
        print(f"\nCase {case['id']}:")
        for metric_name, score in scores.items():
            status = "✅" if score["passed"] else "❌"
            print(f"  {status} {metric_name}: {score['score']:.2f} — {score['reason'][:80]}")
    
    # Assert: at least 80% of all metric checks pass
    total_checks = sum(len(r["scores"]) for r in results)
    passed_checks = sum(
        sum(1 for s in r["scores"].values() if s["passed"])
        for r in results
    )
    pass_rate = passed_checks / total_checks
    print(f"\nOverall pass rate: {pass_rate:.1%} ({passed_checks}/{total_checks})")
    
    assert pass_rate >= 0.8, f"Pass rate {pass_rate:.1%} below 80% threshold"

