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

## Launch set

`launch_set.json` is the 20-question MVP acceptance set. It covers supported comics, MCU, female-hero, and supporting-character questions, plus in-scope-but-unsupported and out-of-scope cases. Validate it in CI or run it against a live model:

```bash
python scripts/run_launch_set.py --dry-run
python scripts/run_launch_set.py --output extraction/evals/reports/launch.json
```

The runner checks expected status and citation presence, records latency, and leaves a `review` slot for human sign-off. It is not a semantic judge; use the answer-quality suite or a human review for wording and factual accuracy.

Gemini free-tier keys allow about 15 generation requests per minute. The launch runner therefore paces Gemini generation calls (default 4.5s between calls) and retries transient 429/5xx responses using the delay the provider suggests. Use `--min-interval 0` for a paid tier, or `--min-interval 2` to run faster while still throttling. The same behavior can be configured through `GEMINI_MAX_ATTEMPTS`, `GEMINI_RETRY_BASE_SECONDS`, `GEMINI_RETRY_MAX_SECONDS`, and `GEMINI_MIN_INTERVAL_SECONDS` in `.streamlit/secrets.toml` or the environment.

Both live runners (`run_launch_set.py` and `run_comparison_set.py`) accept `--secrets PATH` (defaulting to `.streamlit/secrets.toml` when present) and `--no-secrets`. Environment variables take precedence, so a local run can target the same Gemini + Qdrant configuration as the deployed app without exporting every value manually.

To run against local Ollama + Chroma instead, disable the secrets file and select the local backend:

```bash
LLM_PROVIDER=ollama VECTOR_BACKEND=chroma python scripts/run_launch_set.py --no-secrets
```

## Comparison set

`comparison_set.json` is a separate 10-case set for the comics-vs-MCU workflow. It covers both-sided comparisons, one-sided `partial` cases, an out-of-scope question, and year/coverage gaps. Validate it in CI or run it against a live model:

```bash
python scripts/run_comparison_set.py --dry-run
python scripts/run_comparison_set.py --output extraction/evals/reports/comparison.json
```

The runner checks the expected status and whether the expected `[C#]`/`[M#]` evidence side is present, records latency, and leaves a `review` slot for human sign-off. It is kept separate from the launch set so the 20-case launch category counts stay stable.

## Reading results

Treat these as a baseline, not a certification. Routing labels are explicit and can be reviewed case by case. The non-LLM rubric checks required phrase groups and forbidden phrases; it is fast and repeatable but cannot establish semantic correctness. The LLM judge can assess meaning, but can also be inconsistent and must be reviewed. Expand the set with representative mistakes before using aggregate scores to compare changes. The launch set adds status and citation-presence checks, but the current sets do not yet measure retrieval relevance, citation correctness, or multi-turn behavior.

The launch and comparison sets still need human review sign-off. Use `--strict-review` on either runner when you want missing sign-off to fail the command.

The vector index is rebuilt only when its source JSON fingerprint changes, and document/query embeddings are sent in batches. Use `--suite routing` while tuning routing to avoid initializing the retriever and running answer generation.
