# 🌌 Multiverse Mind Map

Marvel Comics and MCU Q&A, plus era-grounded counterfactual analysis. The app provides a mind map of comic-to-social-issue links, character profiles, and a timeline.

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
streamlit run app.py
```

## Evaluation

Run the routing and fast, non-LLM answer-quality rubric from the repository root:

```bash
python extraction/evals/run_evals.py --suite all --judge rubric
```

Use `--judge llm` for LLM-as-judge scoring or `--judge both` to compare both versions. See [the evaluation guide](extraction/evals/README.md) for case coverage, scoring details, and report options.

## Architecture

The counterfactual workflow routes a question into an era, character list, and social issue, retrieves era-filtered context from ChromaDB, and asks the reasoner to produce an answer with grounding and inference markers. The general Marvel Q&A workflow uses a separate continuity-aware prompt.

Curated knowledge is stored as JSON:

| Path | Contents |
| --- | --- |
| `data/characters/*.json` | Era-anchored character profiles |
| `data/eras/*.json` | Social and historical context by decade |
| `data/arcs/*.json` | Comic story arcs and social parallels |
| `data/links.json` | Explicit comic-to-social-issue connections |

Use **Rebuild Index** in the UI after changing the JSON corpus.


## Next steps:

1	Run it, test 5-10 questions, fix prompt issues	2 hrs
2	Add 1970s character profiles (Cap, Stark, X-Men)	3 hrs
3	Add 10 more golden eval cases	2 hrs
4	Add a debate mode (2 characters argue the same issue)	3 hrs
5	Add the D3.js mind map visualization (replace Streamlit tabs)	4 hrs
6	Add LangGraph for multi-step reasoning (character → research → answer)	4 hrs
7	Add a "timeline slider" in the UI — drag to an era, see all active characters	3 hrs
