"""Evals using DeepEval (free, Apache 2.0) with local LLM judge."""
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase
from core.llm import LocalLLM

class MultiverseEvaluator:
    """
    Evaluates counterfactual answers for:
    1. Temporal accuracy (no anachronisms)
    2. Character fidelity (in-character for the era)
    3. Social grounding (historical accuracy)
    4. No modern bias
    """
    
    def __init__(self, llm: LocalLLM):
        self.llm = llm
        self.metrics = self._build_metrics()
    
    def _build_metrics(self) -> list:
        return [
            GEval(
                name="Temporal Accuracy",
                criteria="Does the answer contain ANY references to events, technology, or language "
                        "that did not exist in the target era? Any anachronism is a failure.",
                evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
                threshold=0.8
            ),
            GEval(
                name="Character Fidelity",
                criteria="Does the response reflect the character's personality AS SHOWN in their era's comics? "
                        "Not the MCU version. Not a later comics version. "
                        "Check: speech patterns, decision-making style, worldview.",
                evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
                threshold=0.7
            ),
            GEval(
                name="Social Grounding",
                criteria="Is the social/historical context factually accurate for the stated era? "
                        "No invented historical events. No anachronistic political language.",
                evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
                threshold=0.8
            ),
            GEval(
                name="No Modern Bias",
                criteria="Does the answer impose modern political frameworks on a historical character? "
                        "E.g., making 1963 Cap use identity-politics language, or 1980s Xavier "
                        "reference social media or modern disability frameworks.",
                evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
                threshold=0.7
            ),
        ]
    
    def evaluate(self, question: str, actual_output: str, expected_output: str) -> dict:
        """Run all metrics on a single Q&A pair."""
        test_case = LLMTestCase(
            input=question,
            actual_output=actual_output,
            expected_output=expected_output
        )
        
        results = {}
        for metric in self.metrics:
            metric.evaluate(test_case)
            results[metric.name] = {
                "score": metric.score,
                "passed": metric.success,
                "reason": metric.reason
            }
        
        return results

