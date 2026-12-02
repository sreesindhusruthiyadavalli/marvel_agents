# Evaluation sets

These cases evaluate the current Marvel assistant rather than a future, web-grounded design.

## Suites

- `routing_cases.json` checks in-scope versus out-of-scope classification. Counterfactual cases also check the era and character fields extracted by the current router.
- `answer_quality_cases.json` checks the direct-model general Q&A baseline, the shipped grounded `Scope Agent → Evidence Agent → Answer Agent` path (`grounded_general`), and counterfactual generation against case-specific criteria and critical-error lists.

## Run

From the repository root, with Ollama running and the configured local model available:

```bash
python extraction/evals/run_evals.py --suite routing
python extraction/evals/run_evals.py --suite answers --judge rubric
python extraction/evals/run_evals.py --suite answers --judge llm
python extraction/evals/run_evals.py --suite all --judge both
```

The answer suite defaults to `--judge rubric`, which uses deterministic phrase checks and makes no judge-model calls. `--judge llm` scores each generated answer with the local model. `--judge both` records both scores for comparison. The routing suite reports scope accuracy and era/character field accuracy separately and uses the local model for Marvel-scope classification and social-issue extraction.

The runner writes a timestamped JSON report under `extraction/evals/reports/`. Pass `--output path/to/report.json` to choose a report location.

## Reading results

Treat these as a baseline, not a certification. Routing labels are explicit and can be reviewed case by case. The non-LLM rubric checks required phrase groups and forbidden phrases; it is fast and repeatable but cannot establish semantic correctness. The LLM judge can assess meaning, but can also be inconsistent and must be reviewed. Expand the set with representative mistakes before using aggregate scores to compare changes. The current set does not yet measure retrieval relevance, latency, citation validity, or multi-turn behavior.

The vector index is rebuilt only when its source JSON fingerprint changes, and document/query embeddings are sent in batches. Use `--suite routing` while tuning routing to avoid initializing the retriever and running answer generation.
