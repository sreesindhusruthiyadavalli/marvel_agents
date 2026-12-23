# Demo script (5 minutes)

Use this for a live demo, a recorded walkthrough, or a launch-day dry run. The goal is to show the product promise: **grounded, cited, honest about gaps.**

## Before the demo

```bash
./setup.sh
LLM_PROVIDER=ollama VECTOR_BACKEND=chroma python scripts/build_index.py
LLM_PROVIDER=ollama VECTOR_BACKEND=chroma python -m streamlit run app.py
```

Have the hosted URL open in a second tab if you are demoing the deployed version. Keep a local Ollama fallback ready in case the hosted provider is slow.

## 1. Frame the product (30 seconds)

> "This is an unofficial Marvel research demo. It answers from a small curated corpus, cites the records it used, and says when the corpus does not cover a question. It keeps comics and MCU continuity separate."

Point at the disclaimer.

## 2. Show a supported answer (90 seconds)

Ask:

> **Who is Storm in Marvel comics?**

Expected:
- A short answer that identifies Ororo Munroe.
- At least one `[S#]` citation.
- The evidence panel shows the source records and universe.
- The workflow panel shows `Scope Agent → Evidence Agent → Answer Agent`.

Then ask:

> **What is Pepper Potts' role in the MCU?**

Expected:
- MCU-tagged evidence only.
- Pepper as assistant, later CEO, and Rescue.
- No comics history mixed in.

## 3. Show the honesty behavior (60 seconds)

Ask:

> **What is the full roster of the 2024 X-Men team?**

Expected: a `not_covered` response that explains the corpus gap instead of inventing a roster. Point out the suggested follow-up questions and the **Request this topic** form, which turn the gap into a next step.

Then ask something unrelated:

> **Who is Batman?**

Expected: a refusal that redirects to Marvel Comics or the MCU.

## 4. Show a comparison (60 seconds)

Open **⚖️ Comics vs. MCU** and ask:

> **How is Pepper Potts different in the comics and the MCU?**

Expected:
- A comics section, an MCU section, and a key-differences summary.
- `[C#]` citations for comics records and `[M#]` citations for MCU records.
- Separate **Comics evidence** and **MCU evidence** columns beneath the answer.

Then try a comparison that only the corpus covers on one side, such as a supporting character with no MCU record. Expected: a `partial` warning that shows the available side and explicitly declines to fill the missing side from model memory.

## 5. Show the timeline (45 seconds)

Open the **Explore** tab:
- Pick an era and show its social context and the characters active at the time.
- Choose a character, such as Storm in the 1970s, to show the compact profile.
- Ask a question about that character from the spotlight to show character-level Q&A.

## 6. Show a counterfactual (45 seconds)

Open **Counterfactuals** and ask:

> **How would 1970s Storm respond to apartheid in South Africa?**

Expected:
- Era and character routing shown above the answer.
- A hypothetical answer grounded in Storm's 1970s profile.
- Grounding and inference markers in the expander.

## 7. Close with the limits (30 seconds)

> "This is deliberately small. It is strongest on the curated 1960s-2020s records, it can say 'not covered,' and it collects feedback so the next corpus additions come from real gaps. It is not a complete Marvel encyclopedia."

## Feedback prompt

Ask the viewer to use the **Was this helpful?** form on one answer. Explain that feedback goes to the configured backend (`FEEDBACK_BACKEND`: Supabase, Google Sheet, or local `feedback/feedback.jsonl`); when none is configured, or the hosted filesystem is read-only, the form labels the entry session-only. Summarize local entries with `python scripts/summarize_feedback.py`.

## Launch-day checks

- [ ] `python scripts/validate_corpus.py`
- [ ] `python scripts/check_routing.py`
- [ ] `python scripts/check_comparison.py`
- [ ] `python scripts/check_runtime.py`
- [ ] `python scripts/run_launch_set.py --dry-run`
- [ ] `python scripts/run_comparison_set.py --dry-run`
- [ ] `python scripts/run_launch_set.py --output extraction/evals/reports/launch.json`
- [ ] `python scripts/run_comparison_set.py --output extraction/evals/reports/comparison.json`
- [ ] Human review sign-off recorded in both sets, then `--strict-review` passes.
- [ ] `python scripts/summarize_feedback.py` runs and reports the current backlog.
- [ ] One supported, one comparison, one unsupported, and one out-of-scope question on the deployed URL.
- [ ] Feedback form saves to the configured backend or clearly reports the session-only fallback.
