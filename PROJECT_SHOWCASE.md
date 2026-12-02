# Multiverse Mind Map: Marvel Comics + MCU Assistant

## Project overview

Multiverse Mind Map is a local-first Marvel question-answering app with two answer paths: a grounded Marvel Comics and MCU Q&A workflow that retrieves evidence and cites corpus records, and era-grounded counterfactual questions about how Marvel characters might have responded to real-world issues in their time. A third view presents curated comic-to-social-issue links, character profiles, and a timeline.

The project is a compact example of applying **routing, retrieval, prompt design, and application harness engineering** to a domain-specific assistant. It uses a locally hosted language model through Ollama, ChromaDB for vector search, JSON files as the curated knowledge source, and Streamlit for the interface. It can also run against hosted Gemini and Qdrant when configured through Streamlit secrets.

## The user problem

Marvel questions can refer to different continuities, decades, and versions of a character. A broad language-model answer can blur those boundaries or introduce details from a later era. The counterfactual workflow addresses this by collecting the question's key fields and retrieving era-bounded context before generation. A separate Q&A path handles broader comic and MCU questions.

## How a question moves through the system

```mermaid
flowchart TD
    A[User asks a question] --> B{Choose a workflow}
    B --> C[Marvel Comics + MCU Q&A]
    B --> D[Counterfactual]
    C --> E[Scope Agent: Marvel check]
    E -->|In scope| F[Evidence Agent: retrieve + filter corpus]
    F --> G[Answer Agent: cite records or say not covered]
    E -->|Out of scope| H[Show a domain-specific redirect]
    D --> I[Marvel scope classifier]
    I -->|In scope| J[Router extracts era, characters, issue]
    I -->|Out of scope| H
    J --> K[Temporal retrieval from ChromaDB]
    K --> L[Build prompt with profile and era context]
    L --> M[Local model generates answer]
    G --> N[Show answer, citations, and evidence]
    M --> N
```

## Engineering demonstrated

### Routing and agent-style orchestration

The app decomposes a request into explicit stages instead of asking one prompt to do everything. `Router.is_marvel_related` performs a topic check. For counterfactual requests, the router then detects an era, identifies character mentions with patterns, and uses the model to extract the social issue. The UI selects the broad Q&A path or the counterfactual path.

This demonstrates **agent-style workflow orchestration**: several focused model and code steps are coordinated to complete one task. It is intentionally described as a routed, single-model workflow, not as an autonomous multi-agent system. It has no agent team, tool-planning loop, or independent agents negotiating a result.

The scope check is a useful control point, but it is still an LLM classification step. It can make mistakes. For a higher-reliability version, I would add a labeled set of in-scope and out-of-scope questions, measure false accepts and false rejections, and provide a safe fallback when classification is uncertain or the model service is unavailable.

### Context engineering and retrieval

The counterfactual answer uses a curated corpus under `data/`: character profiles, decade-level social context, story arcs, and explicit comic-to-social links. The retriever converts these JSON records into text and stores them in a persistent ChromaDB collection with metadata such as document type and era boundaries.

At question time, it embeds a query, applies era-overlap filters before vector ranking, and returns a small set of matching records. The reasoner then places the question, extracted fields, character profile, retrieved comic context, and social context into distinct sections of the prompt.

This shows several useful context-engineering practices:

- Curate a domain-specific source corpus instead of relying only on model memory.
- Attach metadata to retrieval records so the system can enforce constraints such as era overlap.
- Retrieve only a bounded amount of context for a particular task.
- Keep the user's question, retrieved evidence, and generation instructions visibly separate.
- Rebuild the index when source JSON changes so the search representation stays aligned with the corpus.

The distinction between the two answer paths is deliberate. General Marvel Q&A retrieves from the same curated corpus but uses a different contract: it filters by universe and continuity, answers only from retrieved records, cites them as `[S1]`, `[S2]`, and returns `not_covered` when the records do not support the question. The counterfactual workflow retrieves era-bounded context and asks the model to reason about a historical hypothetical while labeling grounded claims and inferences. Neither path uses web search or live comic-release data.

### Prompt engineering

The counterfactual reasoner has a system prompt that defines its role and constraints: preserve the target era's worldview, use supplied comic and historical context, acknowledge uncertainty, and label grounded claims and inferences. A separate task prompt supplies the specific question, era, characters, issue, and retrieved context.

The general Q&A prompt has different goals. It requires the answer agent to use only the retrieved corpus records, start with a `COVERAGE: SUPPORTED` or `COVERAGE: NOT_COVERED` line, keep comics and MCU records distinct, cite record labels exactly as supplied, and refuse to upgrade what a record says (for example, “joined” is not “founded”). The answer agent also validates that every citation in the response exists in the retrieved evidence; otherwise it withholds the answer. Keeping these prompts separate prevents one workflow's requirements—for example, strict decade grounding—from distorting the other.

Grounding markers such as `[GROUNDED: source]` and `[INFERRED]` are requested and counted for the counterfactual UI. They are **not independently verified citations**. The grounded Q&A path is stricter: citations are checked against the retrieved record IDs before the answer is shown.

### Harness and application engineering

The harness is the code surrounding the model calls: input handling, routing, retrieval, prompt assembly, response rendering, history, and index management. In this project it includes:

- A Streamlit UI with grounded Q&A, counterfactual, mind-map, and history tabs, plus a character directory with role, gender, and universe filters.
- A shared, cached pipeline so the LLM, retriever, router, and reasoner are initialized as app resources.
- A persisted ChromaDB collection and a rebuild control for changed source data.
- A source fingerprint to skip index rebuilds when JSON inputs have not changed, plus batched document and query embeddings.
- Session-scoped question history, including which workflow produced each response.
- Explicit out-of-scope feedback before the app attempts a full answer.
- Runtime guardrails: per-session and daily query caps, a TTL answer cache, and timeout wrappers with friendly fallbacks.
- Thumbs-up/down feedback with an optional comment, written to JSONL when the filesystem is writable.
- Structured request logs with mode, status, cache hit, evidence count, latency, and filters, but no question or answer text.
- A deterministic year-coverage guard that blocks year-specific questions when no character or arc record covers the named year, instead of borrowing a nearby era.
- Schema-tolerant indexing for team profiles that store themes and members instead of an individual personality object.
- Model-free CI checks for corpus validation, routing/profile aliases, runtime guardrails, launch-set structure, and `py_compile`.

The debugging work also illustrates harness reliability: startup exposed a ChromaDB API requirement for filtered deletion, and indexing exposed variation in the JSON profile schema. Fixing these integration boundaries made the application run, even though neither problem was a prompt-quality issue.

### Evaluation design

The evaluation set separates routing from answer quality. Thirty labeled routing cases cover in-scope and out-of-scope requests; counterfactual examples also check expected era and character extraction. Thirteen answer cases cover the direct-model baseline, the shipped grounded `Scope Agent → Evidence Agent → Answer Agent` path, and counterfactual generation with case-specific quality criteria and critical errors.

Answer evaluation has two modes. The deterministic rubric checks required phrase groups and forbidden phrases without another model call; it is repeatable but does not prove semantic correctness. The optional LLM judge uses the same local model to assess meaning and continuity, but its scores can vary. The runner supports `--judge rubric`, `--judge llm`, and `--judge both` so the two methods can be compared. A separate 20-question launch set checks expected status and citation presence across supported, unsupported, and out-of-scope cases, and leaves a human review slot. These are a starter set, not a measured claim of accuracy.

## What this project demonstrates in a portfolio

This project can support a discussion of how to:

1. Turn a broad natural-language request into a structured workflow.
2. Combine deterministic parsing with LLM extraction where language is ambiguous.
3. Use metadata-aware RAG to enforce a domain constraint, rather than treating vector similarity as sufficient.
4. Design different prompts and coverage contracts for different product modes.
5. Validate citations against retrieved evidence before showing an answer.
6. Put scope controls, rate limits, timeouts, feedback, and user-visible uncertainty around model calls.
7. Debug application behavior across the model client, vector database, source schemas, and UI.
8. State system limitations accurately, including where knowledge is retrieved and where it is generated from model memory.

## Demo flow

1. Open **Marvel Comics + MCU Q&A** and ask: “Who is Storm in Marvel comics?”
2. Show the cited answer, the evidence panel, and the `Scope Agent → Evidence Agent → Answer Agent` trace.
3. Ask an in-scope question the corpus cannot support and show the `not_covered` response.
4. Ask an unrelated question and show that the app redirects the user to Marvel topics.
5. Open **Counterfactuals** and ask: “How would 1970s Storm respond to apartheid in South Africa?”
6. Show the extracted era and characters, then open **Grounding & Sources** to inspect the context records and generated grounding markers.
7. Open **Mind Map**, filter the character directory by role and gender, and show the comic-to-social-issue links.
8. Show **Rebuild Index** and explain that it reindexes the repository's JSON corpus; it does not download new Marvel information or update model knowledge.
9. Submit feedback and explain where it is stored.

A longer walkthrough is in [DEMO.md](DEMO.md).

## Résumé-ready description

**Multiverse Mind Map — Marvel Comics + MCU Assistant**  
Built a Streamlit assistant with a grounded, citation-checked Q&A workflow and era-grounded counterfactual analysis. Implemented LLM-based topic routing, structured era and character extraction, and metadata-filtered ChromaDB retrieval over a 43-record curated JSON corpus. Designed task-specific prompts, a Scope → Evidence → Answer workflow, citation validation, coverage-aware refusals, per-session rate limits, caching, timeouts, feedback capture, and model-free CI checks; debugged database API and heterogeneous source-schema issues.

### Short résumé bullets

- Built a routed LLM application that grounds Marvel Q&A in retrieved corpus records and separates it from era-grounded counterfactual reasoning.
- Implemented temporal RAG with ChromaDB metadata filters to constrain retrieved comic and historical context by era, universe, and continuity.
- Designed a Scope → Evidence → Answer workflow with citation validation and explicit `not_covered` responses instead of model-memory answers.
- Integrated local Ollama and hosted Gemini providers with a Streamlit harness, persistent vector index, rate limits, caching, feedback, and CI checks.

## Interview explanation

“I built a Marvel assistant to explore the parts of an LLM product that sit around generation. It has two distinct workflows. The grounded Q&A path runs Scope → Evidence → Answer agents: it checks that the question is Marvel-related, retrieves records filtered by universe and continuity, and only shows an answer whose citations match the retrieved evidence. If the corpus cannot support the question, it says `not_covered` instead of guessing. The counterfactual path routes a question into an era, character list, and social issue, then retrieves era-bounded context and asks the model to reason about a historical hypothetical. The app also has rate limits, caching, timeouts, feedback, session history, and an index rebuild control. One lesson was that good prompts are only one part of reliability: database API behavior, inconsistent source schemas, and citation validation caused real failures, so I had to make the harness robust too.”

## Current limitations and next steps

- The indexed corpus is curated and small (43 character records plus era, arc, and link records); coverage depends on the JSON data present in the repository.
- Grounded Q&A returns `not_covered` outside that corpus; it is not a complete Marvel encyclopedia and does not track new releases.
- Topic classification and issue extraction rely on model output and can be wrong.
- The regex-based character and era parser has limited coverage and uses defaults when details are absent.
- Counterfactual grounding labels are generated by the model and are not independently verified; grounded Q&A citations are checked against retrieved IDs but not against the underlying comics.
- Session history is temporary and does not provide persistent user memory.
- Rate limits are process-local, so a multi-replica deployment would need a shared store.
- The routing, answer-quality, and launch sets are a small baseline; they do not yet measure retrieval relevance, semantic citation correctness, or multi-turn behavior.

Good next additions would be more corpus coverage, a human-reviewed accuracy score, shared rate limiting for multi-replica deployments, and richer entity resolution.
