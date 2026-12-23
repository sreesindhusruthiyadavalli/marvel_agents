# 🌌 Multiverse Mind Map

Marvel Comics and MCU Q&A, plus era-grounded counterfactual analysis. The app combines a grounded Q&A workflow, a side-by-side comics-vs-MCU comparison mode, a timeline that shows the characters active in each era, and on-demand character profiles with character-specific questions. When a question falls outside the corpus, the app suggests related questions and offers a coverage-gap form instead of leaving a dead end.

> **Unofficial fan project.** Not affiliated with or endorsed by Marvel or Disney. The corpus contains original summaries and profiles, not reproduced comic pages. Generated answers may be incomplete; verify important details.

## Quick start

```bash
./setup.sh
```

Run the command-line interface:

```bash
python main.py
```

Run the Streamlit UI:

```bash
python -m streamlit run app.py
```

## What this is not

- Not a complete Marvel encyclopedia. The corpus is deliberately small and curated.
- Not an official Marvel or Disney product.
- Not a source of canon for new releases, rumors, or material outside the indexed records.
- Not a replacement for reading the comics or watching the films; it is a research and exploration demo.

When the corpus cannot support an answer, the app is designed to say so rather than fill the gap from model memory.

## What is in the corpus

| Path | Contents |
| --- | --- |
| `data/characters/*.json` | Era-anchored character profiles, including heroes and supporting characters |
| `data/eras/*.json` | Social and historical context by decade |
| `data/arcs/*.json` | Comic story arcs and social parallels |
| `data/links.json` | Explicit comic-to-social-issue connections |

Character records now carry:

- `universe`: `comics` or `mcu`
- `continuity`: `earth-616` or `mcu-sacred-timeline`
- `role`: `hero`, `villain`, or `supporting`
- `gender`: `female`, `male`, or `mixed` for team records
- `supports`: the heroes a supporting character works with
- `tags`: retrieval-friendly descriptors

Current coverage: **56 character records**, including **39 heroes (20 female)**, **15 supporting roles**, and **2 villains**, plus 7 era files, 9 arcs, and 14 comic-to-social-issue links.

The expansion adds female heroes across the 1960s-2020s, high-demand comics characters, MCU counterparts, and supporting characters who made male heroes' visible work possible:

- **High-demand comics characters:** Thor, Spider-Man, Wolverine, Black Panther, Doctor Strange, Loki, Magneto
- **High-demand MCU characters:** Thor, Spider-Man, Black Panther, Doctor Strange, Loki, Wolverine (the Deadpool & Wolverine variant)

- **Comics heroes:** Wasp, Invisible Woman, Jean Grey, Scarlet Witch, Black Widow, Storm, Carol Danvers, Valkyrie, She-Hulk, Kitty Pryde, Rogue, Monica Rambeau
- **MCU heroes:** Black Widow, Scarlet Witch, Captain Marvel, Okoye, Shuri, Hope van Dyne, Kamala Khan, Monica Rambeau
- **Comics supporting:** Pepper Potts, Peggy Carter, Jane Foster, Mary Jane Watson, Gwen Stacy, Betty Ross
- **MCU supporting:** Pepper Potts, Peggy Carter, Jane Foster, Darcy Lewis, MJ, Nakia, Happy Hogan, Wong

Magneto has no MCU film appearance in this corpus, so MCU-filtered Magneto questions return `not_covered` for Q&A and `partial` for comparisons. Wolverine's MCU entry is the `Deadpool & Wolverine` variant, not the main Fox X-Men timeline.

After changing the JSON corpus, run `python scripts/build_index.py`, or let the **Rebuild vector index** GitHub Action update Qdrant on push.

## Architecture

The counterfactual workflow routes a question into an era, character list, and social issue, retrieves era-filtered context from ChromaDB, and asks the reasoner to produce an answer with grounding and inference markers. The general Marvel Q&A workflow uses a separate continuity-aware prompt and a `Scope Agent → Evidence Agent → Answer Agent` sequence with citation checks.

The comparison workflow runs the scope and evidence agents for each universe separately, labels the results `[C#]` and `[M#]`, and asks the comparison agent for a comics section, an MCU section, and a key-differences summary. If only one side has evidence, it returns `partial` and shows that side without filling the missing side from model memory.

Curated knowledge is stored as JSON. The retriever attaches metadata to each record so it can filter by universe, continuity, and era before vector ranking.

## Evaluation

Run the routing and fast, non-LLM answer-quality rubric from the repository root:

```bash
python extraction/evals/run_evals.py --suite all --judge rubric
```

Use `--judge llm` for LLM-as-judge scoring or `--judge both` to compare both versions. The suite includes a `grounded_general` workflow that exercises the shipped `Scope Agent → Evidence Agent → Answer Agent` path, alongside the direct-model baseline. See [the evaluation guide](extraction/evals/README.md) for case coverage, scoring details, and report options.

Validate the corpus before indexing or deploying:

```bash
python scripts/validate_corpus.py
```

The validator checks required fields, era formats, duplicate records, and prints coverage counts. It has no model or database dependency, so it can run in CI. The GitHub Actions workflow in `.github/workflows/ci.yml` runs the validator, model-free routing/profile, comparison, and runtime checks, launch-set and comparison-set validation, and `py_compile` on every push and pull request.

Run the model-free checks locally with:

```bash
python scripts/check_routing.py
python scripts/check_comparison.py
python scripts/check_runtime.py
```

### Comparison set

`extraction/evals/comparison_set.json` is a separate 10-case set for the comics-vs-MCU workflow: both-sided comparisons, one-sided `partial` cases, an out-of-scope question, and year/coverage gaps. Validate its structure in CI or run it against a live model:

```bash
python scripts/run_comparison_set.py --dry-run
python scripts/run_comparison_set.py --output extraction/evals/reports/comparison.json
```

Use `--limit`, `--ids`, and `--timeout` to run a subset. The set is separate from the 20-question launch set so the launch category counts stay stable. Each case has a `review` block; `--strict-review` makes missing human sign-off a failure.

### Launch set

`extraction/evals/launch_set.json` contains the 20-question MVP launch set: supported comics, MCU, female-hero, and supporting-character questions, plus in-scope-but-unsupported and out-of-scope cases. Validate it in CI or run it against a live model:

```bash
python scripts/run_launch_set.py --dry-run
python scripts/run_launch_set.py --output extraction/evals/reports/launch.json
```

Run it against the hosted configuration by setting the same environment variables used by the app:

```bash
LLM_PROVIDER=gemini VECTOR_BACKEND=qdrant python scripts/run_launch_set.py
```

Use `--limit N`, `--ids launch-015 launch-016`, or `--timeout SECONDS` to run a subset or bound slow provider calls. The runner paces Gemini calls (default 4.5s, roughly the free tier's 15 requests/minute) and retries transient 429/5xx errors using the provider's suggested delay; use `--min-interval 0` on a paid tier or override the retry settings with `GEMINI_MAX_ATTEMPTS`, `GEMINI_RETRY_BASE_SECONDS`, `GEMINI_RETRY_MAX_SECONDS`, and `GEMINI_MIN_INTERVAL_SECONDS`.

Each case records expected status, whether citations are required, quality criteria, and a review slot for a human sign-off. Use `--strict-review` to require a non-empty `reviewed_by` value for every case; the dry run prints a warning while reviews are still pending.

## Launch hardening

The app applies guardrails around every model-backed request:

- **Per-session and daily limits:** `QUERY_LIMIT_PER_SESSION` (default `20`) and `DAILY_QUERY_LIMIT` (default `200`).
- **Answer cache:** repeated questions are served from an in-memory TTL cache (`CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES`) keyed by mode, question, filters, and corpus fingerprint.
- **Timeouts and fallbacks:** `QUERY_TIMEOUT_SECONDS` and `LLM_TIMEOUT_SECONDS` bound model calls; failures show a friendly message and leave the timeline usable.
- **Feedback:** both Q&A modes have a thumbs up/down and "what was missing?" form. The storage backend is chosen with `FEEDBACK_BACKEND`: `supabase`, `google_sheet`, `jsonl` (append to `FEEDBACK_LOG_PATH`, default `feedback/feedback.jsonl`), `session` (explicitly session-only), or `auto` (default: Supabase if configured, then Google Sheet, then JSONL). A write that cannot reach its backend falls back to the local log, then to session-only, and the form labels where the entry actually went. Summarize the local log with `python scripts/summarize_feedback.py` to see ratings by mode, top not-helpful questions, topic requests, and recent comments.
- **Observability:** each request logs mode, status, cache hit, evidence count, latency, and applied filters. Questions and answers are not logged.
- **Coverage guard:** a question that names a specific year must be covered by a character or arc record; otherwise the app returns `not_covered` instead of borrowing a nearby era.
- **Prebuilt index:** `python scripts/build_index.py` incrementally refreshes the vector index ahead of a deployment. It loads `.streamlit/secrets.toml` when present, so a local run targets the same Gemini/Qdrant configuration as the deployed app; explicit environment variables take precedence. Unchanged records reuse their vectors, and the new index is swapped in only after it is complete. Use `--force` (or `--full`) to re-embed everything.

All of these settings can also be provided as Streamlit secrets.

### Feedback storage

`core/feedback.py` supports three persistent destinations, so feedback is not lost when a hosted filesystem is read-only:

| `FEEDBACK_BACKEND` | Configuration | Behavior |
| --- | --- | --- |
| `supabase` | `SUPABASE_URL`, `SUPABASE_KEY` (or `SUPABASE_SERVICE_ROLE_KEY` / `SUPABASE_ANON_KEY`), `SUPABASE_FEEDBACK_TABLE` (default `feedback`) | Inserts one row through the Supabase REST API. |
| `google_sheet` | `GOOGLE_SHEET_WEBHOOK_URL`, optional `GOOGLE_SHEET_WEBHOOK_TOKEN` | POSTs the entry as JSON to a Google Apps Script web app that appends a row. |
| `jsonl` | `FEEDBACK_LOG_PATH` | Appends to a local JSONL file (the default for local development). |
| `session` | none | Deliberately session-only; the UI says so before submission. |
| `auto` (default) | — | Picks Supabase, then Google Sheet, then JSONL. |

A failing backend falls back to the local JSONL log, then to session-only, and the form tells the user which one was used. `FEEDBACK_TIMEOUT_SECONDS` (default `10`) bounds the HTTP write.

For Supabase, run [`scripts/supabase_feedback.sql`](scripts/supabase_feedback.sql) to create the `feedback` table, then allow inserts for the configured key. For Google Sheets, deploy [`scripts/google_sheet_feedback.gs`](scripts/google_sheet_feedback.gs) as a web app that appends the JSON body (and checks `token` when configured); the client preserves the POST body across the Apps Script 302 redirect and treats a JSON `{"ok": false}` response as a failed write.

## Hosted deployment

The Streamlit UI can use hosted Gemini inference and embeddings with Qdrant Cloud vector storage. The CLI remains local and continues to use Ollama and ChromaDB.

1. Create a Gemini API key and a Qdrant Cloud cluster, then copy the Qdrant cluster URL and API key.
2. In Streamlit Community Cloud, deploy this repository with `app.py` as the entry point. `runtime.txt` pins Python 3.11 to match CI.
3. In the app's **Settings → Secrets**, add the values shown in [`.streamlit/secrets.example.toml`](.streamlit/secrets.example.toml), replacing the example credentials. Never commit the real `secrets.toml`.
4. The first hosted app start builds the vector index in Qdrant from `data/` if the collection is empty or stale. Later starts compare per-record hashes and the embedding configuration and reuse the existing index when it matches. To update ahead of users, run `python scripts/build_index.py` locally (it reads `.streamlit/secrets.toml`) or trigger the **Rebuild vector index** GitHub Action.

The Qdrant collection and Gemini embedding model must use matching vector dimensions. This configuration uses 768 dimensions. If you change the embedding model or dimensions, the index fingerprint changes and the app re-embeds the corpus. The rebuilt index is written to a new collection and swapped in only after verification, so the previous index stays available until the new one is ready.

### How index updates work

Qdrant updates are incremental and safe:

- Each point stores a content hash and the embedding configuration that produced it.
- `scripts/build_index.py` compares the corpus with the stored hashes. Unchanged records reuse their existing vectors; only new or edited records are embedded.
- The result is written to a staging collection, verified, then swapped in through a Qdrant alias. The live collection is never modified in place.
- A changed embedding model or dimensions (or `--force`) re-embeds every record, because old vectors are no longer comparable.
- The first safe rebuild converts the configured collection name into an alias. Later rebuilds switch that alias atomically, so the app keeps serving the previous index until the new one is complete.
- If the swap fails, it retries three times. If it still fails, the verified staging collection is retained, and the next app start or build run promotes it without re-embedding anything.

### Automatic index rebuilds

[`.github/workflows/rebuild-index.yml`](.github/workflows/rebuild-index.yml) updates the shared Qdrant collection when `data/**`, the retrieval/embedding code, or the build script changes on `main`. It runs incrementally by default; trigger it manually with **full** enabled to re-embed everything. Pull requests do not touch the collection. Add these repository secrets under **Settings → Secrets and variables → Actions**:

- `GEMINI_API_KEY`
- `QDRANT_URL`
- `QDRANT_API_KEY`
- `QDRANT_COLLECTION`

`QDRANT_COLLECTION` must match the value in the Streamlit app secrets, otherwise the action updates a different collection. Optionally set `GEMINI_EMBEDDING_MODEL` and `GEMINI_EMBEDDING_DIMENSIONS`; their defaults match `.streamlit/secrets.example.toml`. The action validates the corpus before rebuilding, so invalid JSON cannot wipe the live collection.

If any of the four secrets are missing, the workflow logs a warning and skips the rebuild instead of failing. Use the local build until the secrets are configured; the app also reconciles the index on its next start.

For local development with hosted providers, copy the example file to `.streamlit/secrets.toml` and fill in real credentials. The local CLI and default configuration remain Ollama + ChromaDB; use environment variables to select other providers outside Streamlit:

```bash
LLM_PROVIDER=gemini VECTOR_BACKEND=qdrant python -m streamlit run app.py
```

## MVP path

See [MVP_PLAN.md](MVP_PLAN.md) for the launch scope, current status, gaps, metrics, and risks. For a walkthrough of the shipped flows, use [DEMO.md](DEMO.md). The short version:

1. Keep the grounded Q&A path as the core product; make "not covered" a first-class answer.
2. Ship a deployed demo with server-side secrets, caching, rate limits, and a disclaimer.
3. Grow the corpus where users actually ask, starting with the female heroes and supporting cast added here.
4. Gate releases on corpus validation, routing/refusal tests, citation checks, and a small human review set.
5. Add feedback capture and basic observability before adding new modes.

## Next steps

1. Run the app, test 10-15 questions, and fix prompt issues.
2. Add more 1970s character profiles (Captain America, Stark, X-Men).
3. Add 10 more golden eval cases, including female heroes and supporting characters.
4. Add a debate mode where two characters argue the same issue.
5. Add a D3.js timeline visualization.
6. Add LangGraph for multi-step reasoning (character → research → answer).
7. Add a year slider that narrows the timeline to a specific year.

## Sample questions

- How is Pepper Potts different in the comics and the MCU?
- How is Captain Marvel different in the comics and the MCU?
- Which character did Natalie Portman play in the MCU?
- Who is Jane Foster?
- How did Iron Man die in *Endgame*, and how did Doctor Doom return?
- Who are all the villains in the MCU so far?
- How are those villains related to the Infinity Stones?
- Were Galactus and the Void present in earlier Marvel stories?
- How did the snap bring everyone back after five years?
- What happened in the Avengers' lives after *Endgame*?
- Does Wanda really have two children?
- How did the Fantastic Four end up on Earth-828?
- What are the different Earths, and how does the TVA fit in?
- Did Captain America return the stones to their timelines?
- If Captain America ages naturally, how is he back in the 2023 timeline?
