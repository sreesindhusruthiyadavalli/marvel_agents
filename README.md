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

## Hosted deployment

The Streamlit UI can use hosted Gemini inference and embeddings with Qdrant Cloud
vector storage. The CLI remains local and continues to use Ollama and ChromaDB.

1. Create a Gemini API key and a Qdrant Cloud cluster, then copy the Qdrant
   cluster URL and API key.
2. In Streamlit Community Cloud, deploy this repository with `app.py` as the
   entry point.
3. In the app's **Settings → Secrets**, add the values shown in
   [`.streamlit/secrets.example.toml`](.streamlit/secrets.example.toml), replacing
   the example credentials. Never commit the real `secrets.toml`.
4. The first hosted app start builds the vector index in Qdrant from `data/`.
   Later starts compare the source and embedding configuration fingerprint and
   reuse the existing index when it matches. Use **Rebuild Index** after changing
   the corpus or to rebuild it manually.

The Qdrant collection and Gemini embedding model must use matching vector
dimensions. This configuration uses 768 dimensions. If you change the embedding
model or dimensions, the index fingerprint changes and the app rebuilds the
collection. The rebuild replaces the collection's current contents.

For local development with hosted providers, copy the example file to
`.streamlit/secrets.toml` and fill in real credentials. The local CLI and default
configuration remain Ollama + ChromaDB; use environment variables to select
other providers outside Streamlit:

```bash
LLM_PROVIDER=gemini VECTOR_BACKEND=qdrant streamlit run app.py
```


## Next steps:

1	Run it, test 5-10 questions, fix prompt issues	2 hrs
2	Add 1970s character profiles (Cap, Stark, X-Men)	3 hrs
3	Add 10 more golden eval cases	2 hrs
4	Add a debate mode (2 characters argue the same issue)	3 hrs
5	Add the D3.js mind map visualization (replace Streamlit tabs)	4 hrs
6	Add LangGraph for multi-step reasoning (character → research → answer)	4 hrs
7	Add a "timeline slider" in the UI — drag to an era, see all active characters	3 hrs

## Generic marvel questions:

which character did natalie portman played in mcu
who is Jane foster - thor's sister
how did iron man died in end game returned as dr doom
who are all the villans in the mcu so far 
how are these villans related to infinity stones - are all the villans are about infinity stones stuff
galactus, void were there earlier in any of the marvel stories
how did in end game when bruce snaped fingers, every one came back after 5 yrs
I mean how did snapping bring all of them back to this timeline , also why did tony warned bring every one to this, don't change anything - what can be done with that stones like apart from snapping - do people who have it have to think of a wish and snap fingers and it will be done
after end game what are the events that happened in respective avengers lives
does wanda really have two kids
how did fanastic four ended up in earth 828, they had their own story right
what are these different earths - like bcoz of TVA all these variants happened
did cap retunred the stones to respective timelines, if that;s the case how come earth 828 and 621 have formed
when cap is back, he ages - how can some one can live so long if he ages naturally and be back to the 2023 timeline
