# Multiverse Mind Map: Marvel Comics + MCU Assistant

## Project overview

Multiverse Mind Map is a local-first Marvel question-answering app with three answer paths: a grounded Marvel Comics and MCU Q&A workflow that retrieves evidence and cites corpus records, a side-by-side comics-vs-MCU comparison that retrieves each universe separately, and era-grounded counterfactual questions about how Marvel characters might have responded to real-world issues in their time. A fourth view presents a timeline of eras with the characters active in each, plus on-demand character profiles and character-specific questions. When a question falls outside the corpus, the app offers suggested follow-ups and a coverage-gap form.

The project is a compact example of applying **routing, retrieval, prompt design, and application harness engineering** to a domain-specific assistant. It uses a locally hosted language model through Ollama, ChromaDB for vector search, JSON files as the curated knowledge source, and Streamlit for the interface. It can also run against hosted Gemini and Qdrant when configured through Streamlit secrets.

## The user problem

Marvel questions can refer to different continuities, decades, and versions of a character. A broad language-model answer can blur those boundaries or introduce details from a later era. The counterfactual workflow addresses this by collecting the question's key fields and retrieving era-bounded context before generation. A separate Q&A path handles broader comic and MCU questions.

## How a question moves through the system

```mermaid
flowchart TD
    A[User asks a question] --> B{Choose a workflow}
    B --> C[Marvel Comics + MCU Q&A]
    B --> P[Comics vs. MCU comparison]
    B --> D[Counterfactual]
    C --> E[Scope Agent: Marvel check]
    E -->|In scope| F[Evidence Agent: retrieve + filter corpus]
    F --> G[Answer Agent: cite records or say not covered]
    E -->|Out of scope| H[Show a domain-specific redirect]
    P --> Q[Scope Agent: Marvel check]
    Q -->|In scope| R[Evidence Agent: comics retrieval]
    R --> S[Evidence Agent: MCU retrieval]
    S --> T[Comparison Agent: [C#] vs [M#] with key differences]
    Q -->|Out of scope| H
    D --> I[Marvel scope classifier]
    I -->|In scope| J[Router extracts era, characters, issue]
    I -->|Out of scope| H
    J --> K[Temporal retrieval from ChromaDB]
    K --> L[Build prompt with profile and era context]
    L --> M[Local model generates answer]
    G --> N[Show answer, citations, and evidence]
    T --> N
    M --> N
    N --> O[Suggest follow-ups or offer a coverage-gap form]
```

## Engineering demonstrated

### Routing and agent-style orchestration

The app decomposes a request into explicit stages instead of asking one prompt to do everything. `Router.is_marvel_related` performs a topic check. For counterfactual requests, the router then detects an era, identifies character mentions with patterns, and uses the model to extract the social issue. The UI selects the grounded Q&A path, the comparison path, or the counterfactual path. The comparison path reuses the scope and evidence agents but runs retrieval once for comics and once for the MCU, then hands both labeled evidence sets to a dedicated comparison agent.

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

The distinction between the answer paths is deliberate. General Marvel Q&A retrieves from the same curated corpus but uses a different contract: it filters by universe and continuity, answers only from retrieved records, cites them as `[S1]`, `[S2]`, and returns `not_covered` when the records do not support the question. The comparison workflow retrieves comics and MCU records independently, ranks them against the question's subject terms to drop unrelated neighbours, labels them `[C1]`/`[M1]`, and requires at least one citation from each side before it shows a synthesized answer. If only one side has evidence, it returns `partial` and shows that side rather than filling the gap from model memory. The counterfactual workflow retrieves era-bounded context and asks the model to reason about a historical hypothetical while labeling grounded claims and inferences. None of the paths uses web search or live comic-release data.

### Prompt engineering

The counterfactual reasoner has a system prompt that defines its role and constraints: preserve the target era's worldview, use supplied comic and historical context, acknowledge uncertainty, and label grounded claims and inferences. A separate task prompt supplies the specific question, era, characters, issue, and retrieved context.

The general Q&A prompt has different goals. It requires the answer agent to use only the retrieved corpus records, start with a `COVERAGE: SUPPORTED` or `COVERAGE: NOT_COVERED` line, keep comics and MCU records distinct, cite record labels exactly as supplied, and refuse to upgrade what a record says (for example, “joined” is not “founded”). The answer agent also validates that every citation in the response exists in the retrieved evidence; otherwise it withholds the answer. The comparison prompt adds a three-section structure—comics, MCU, key differences—and the comparison agent withholds the result unless the answer cites at least one `[C#]` and one `[M#]` record. Keeping these prompts separate prevents one workflow's requirements—for example, strict decade grounding—from distorting the others.

Grounding markers such as `[GROUNDED: source]` and `[INFERRED]` are requested and counted for the counterfactual UI. They are **not independently verified citations**. The grounded Q&A path is stricter: citations are checked against the retrieved record IDs before the answer is shown.

### Harness and application engineering

The harness is the code surrounding the model calls: input handling, routing, retrieval, prompt assembly, response rendering, history, and index management. In this project it includes:

- A Streamlit UI with grounded Q&A, comics-vs-MCU comparison, counterfactual, timeline, and history tabs. The timeline shows the characters active in each era and opens a compact character spotlight on demand.
- Suggested follow-up questions and a coverage-gap form when an answer is out of scope or not covered, so a gap becomes the next query or a corpus request.
- A shared, cached pipeline so the LLM, retriever, router, and reasoner are initialized as app resources.
- A persisted ChromaDB collection and a rebuild control for changed source data.
- A source fingerprint to skip index rebuilds when JSON inputs have not changed, plus batched document and query embeddings.
- Session-scoped question history, including which workflow produced each response.
- Explicit out-of-scope feedback before the app attempts a full answer.
- Runtime guardrails: per-session and daily query caps, a TTL answer cache, and timeout wrappers with friendly fallbacks.
- Thumbs-up/down feedback with an optional comment, stored in Supabase, a Google Sheet, or a local JSONL log (with an explicit session-only label when no backend is available), plus a summary script that turns the local log into a ratings-by-mode and top-gaps report.
- Structured request logs with mode, status, cache hit, evidence count, latency, and filters, but no question or answer text.
- A deterministic year-coverage guard that blocks year-specific questions when no character or arc record covers the named year, instead of borrowing a nearby era.
- Schema-tolerant indexing for team profiles that store themes and members instead of an individual personality object.
- Model-free CI checks for corpus validation, routing/profile aliases, comparison retrieval/citation contracts, runtime guardrails, launch-set and comparison-set structure, and `py_compile`.

The debugging work also illustrates harness reliability: startup exposed a ChromaDB API requirement for filtered deletion, and indexing exposed variation in the JSON profile schema. Fixing these integration boundaries made the application run, even though neither problem was a prompt-quality issue.

### Evaluation design

The evaluation set separates routing from answer quality. Thirty labeled routing cases cover in-scope and out-of-scope requests; counterfactual examples also check expected era and character extraction. Thirteen answer cases cover the direct-model baseline, the shipped grounded `Scope Agent → Evidence Agent → Answer Agent` path, and counterfactual generation with case-specific quality criteria and critical errors.

Answer evaluation has two modes. The deterministic rubric checks required phrase groups and forbidden phrases without another model call; it is repeatable but does not prove semantic correctness. The optional LLM judge uses the same local model to assess meaning and continuity, but its scores can vary. The runner supports `--judge rubric`, `--judge llm`, and `--judge both` so the two methods can be compared. A separate 20-question launch set checks expected status and citation presence across supported, unsupported, and out-of-scope cases, and leaves a human review slot. A 10-case comparison set adds both-sided, one-sided, out-of-scope, and year-gap cases, with its own live runner and a model-free structure check. Feedback can be summarized with `scripts/summarize_feedback.py` to expose ratings by mode, top not-helpful questions, and topic requests. These are a starter set, not a measured claim of accuracy.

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
3. Ask an in-scope question the corpus cannot support and show the `not_covered` response, the suggested follow-ups, and the coverage-gap form.
4. Ask an unrelated question and show that the app redirects the user to Marvel topics.
5. Open **⚖️ Comics vs. MCU** and ask: “How is Pepper Potts different in the comics and the MCU?” Show the `[C#]`/`[M#]` citations and the separate evidence columns.
6. Ask a comparison the corpus covers on only one side and show the `partial` response.
7. Open **Counterfactuals** and ask: “How would 1970s Storm respond to apartheid in South Africa?”
8. Show the extracted era and characters, then open **Grounding & Sources** to inspect the context records and generated grounding markers.
9. Open **Explore**, pick an era, choose a character, and ask a character-specific question from the spotlight.
10. Explain that the Qdrant index rebuilds automatically when the JSON corpus changes; it does not download new Marvel information or update model knowledge.
11. Submit feedback and explain where it is stored.

A longer walkthrough is in [DEMO.md](DEMO.md).

## Résumé-ready description

**Multiverse Mind Map — Marvel Comics + MCU Assistant**  
Built a Streamlit assistant with a grounded, citation-checked Q&A workflow, a comics-vs-MCU comparison mode, and era-grounded counterfactual analysis. Implemented LLM-based topic routing, structured era and character extraction, and metadata-filtered ChromaDB retrieval over a 56-record curated JSON corpus. Designed task-specific prompts, a Scope → Evidence → Answer workflow, separate `[C#]`/`[M#]` comparison retrieval, citation validation, coverage-aware refusals, suggested follow-ups, per-session rate limits, caching, timeouts, feedback capture, and model-free CI checks; debugged database API and heterogeneous source-schema issues.

### Short résumé bullets

- Built a routed LLM application that grounds Marvel Q&A in retrieved corpus records and separates it from era-grounded counterfactual reasoning.
- Added a comics-vs-MCU comparison workflow with independent retrieval, `[C#]`/`[M#]` citation contracts, and explicit partial-coverage handling instead of model-memory gaps.
- Implemented temporal RAG with ChromaDB metadata filters to constrain retrieved comic and historical context by era, universe, and continuity.
- Designed a Scope → Evidence → Answer workflow with citation validation and explicit `not_covered` responses instead of model-memory answers.
- Integrated local Ollama and hosted Gemini providers with a Streamlit harness, persistent vector index, rate limits, caching, feedback, and CI checks.

## Interview explanation

“I built a Marvel assistant to explore the parts of an LLM product that sit around generation. It has three distinct workflows. The grounded Q&A path runs Scope → Evidence → Answer agents: it checks that the question is Marvel-related, retrieves records filtered by universe and continuity, and only shows an answer whose citations match the retrieved evidence. If the corpus cannot support the question, it says `not_covered` instead of guessing and suggests related questions. The comparison path retrieves comics and MCU evidence separately, labels them `[C#]` and `[M#]`, and requires a citation from each side; if only one side exists it returns `partial` rather than inventing the other. The counterfactual path routes a question into an era, character list, and social issue, then retrieves era-bounded context and asks the model to reason about a historical hypothetical. The app also has rate limits, caching, timeouts, feedback, session history, and an index rebuild control. One lesson was that good prompts are only one part of reliability: database API behavior, inconsistent source schemas, and citation validation caused real failures, so I had to make the harness robust too.”

## Current limitations and next steps

- The indexed corpus is curated and small (56 character records plus era, arc, and link records); coverage depends on the JSON data present in the repository.
- Grounded Q&A returns `not_covered` outside that corpus; it is not a complete Marvel encyclopedia and does not track new releases.
- Topic classification and issue extraction rely on model output and can be wrong.
- The regex-based character and era parser has limited coverage and uses defaults when details are absent.
- Counterfactual grounding labels are generated by the model and are not independently verified; grounded Q&A and comparison citations are checked against retrieved IDs but not against the underlying comics.
- Comparison coverage depends on both universes having relevant records; one-sided questions return `partial`, which is honest but still incomplete.
- Suggested follow-ups and topic requests are lightweight affordances, not a prioritised corpus backlog.
- Session history is temporary and does not provide persistent user memory.
- Rate limits are process-local, so a multi-replica deployment would need a shared store.
- The routing, answer-quality, launch, and comparison sets are a small baseline; they do not yet measure retrieval relevance, semantic citation correctness, or multi-turn behavior, and the launch/comparison cases still need human review sign-off.

Good next additions would be more corpus coverage, a human-reviewed accuracy score, shared rate limiting for multi-replica deployments, and richer entity resolution.
