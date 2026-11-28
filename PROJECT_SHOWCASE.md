# Multiverse Mind Map: Marvel Comics + MCU Assistant

## Project overview

Multiverse Mind Map is a local-first Marvel question-answering app with two answer paths: general questions about Marvel Comics and the MCU, and era-grounded counterfactual questions about how Marvel characters might have responded to real-world issues in their time. A third view presents curated comic-to-social-issue links, character profiles, and a timeline.

The project is a compact example of applying **routing, retrieval, prompt design, and application harness engineering** to a domain-specific assistant. It uses a locally hosted language model through Ollama, ChromaDB for vector search, JSON files as the curated knowledge source, and Streamlit for the interface.

## The user problem

Marvel questions can refer to different continuities, decades, and versions of a character. A broad language-model answer can blur those boundaries or introduce details from a later era. The counterfactual workflow addresses this by collecting the question's key fields and retrieving era-bounded context before generation. A separate Q&A path handles broader comic and MCU questions.

## How a question moves through the system

```mermaid
flowchart TD
    A[User asks a question] --> B{Choose a workflow}
    B --> C[Marvel Comics + MCU Q&A]
    B --> D[Counterfactual]
    C --> E[Marvel scope classifier]
    E -->|In scope| F[Local model answers]
    E -->|Out of scope| G[Show a domain-specific redirect]
    D --> H[Marvel scope classifier]
    H -->|In scope| I[Router extracts era, characters, issue]
    H -->|Out of scope| G
    I --> J[Temporal retrieval from ChromaDB]
    J --> K[Build prompt with profile and era context]
    K --> L[Local model generates answer]
    F --> M[Show answer and add to session history]
    L --> M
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

The distinction between the two answer paths is deliberate. The counterfactual workflow retrieves from the curated corpus. General Marvel Q&A currently goes directly to the local model; it does not use web search, the ChromaDB corpus, or source citations. That path is broader, but its coverage and freshness depend on the model's learned knowledge.

### Prompt engineering

The counterfactual reasoner has a system prompt that defines its role and constraints: preserve the target era's worldview, use supplied comic and historical context, acknowledge uncertainty, and label grounded claims and inferences. A separate task prompt supplies the specific question, era, characters, issue, and retrieved context.

The general Q&A prompt has different goals. It asks the model to distinguish comic continuity from MCU continuity, identify a run or universe when relevant, avoid fabricating issues or dates, and be clear when it may not know a recent release. Keeping these prompts separate prevents one workflow's requirements—for example, strict decade grounding—from distorting the other.

Grounding markers such as `[GROUNDED: source]` and `[INFERRED]` are requested and counted for the UI. They are **not independently verified citations**. A production version should validate source references against retrieved records and make unsupported claims visible.

### Harness and application engineering

The harness is the code surrounding the model calls: input handling, routing, retrieval, prompt assembly, response rendering, history, and index management. In this project it includes:

- A Streamlit UI with separate mind-map, counterfactual, general Q&A, and history tabs.
- A shared, cached pipeline so the LLM, retriever, router, and reasoner are initialized as app resources.
- A persisted ChromaDB collection and a rebuild control for changed source data.
- A source fingerprint to skip index rebuilds when JSON inputs have not changed, plus batched document and query embeddings.
- Session-scoped question history, including which workflow produced each response.
- Explicit out-of-scope feedback before the app attempts a full answer.
- Schema-tolerant indexing for team profiles that store themes and members instead of an individual personality object.

The debugging work also illustrates harness reliability: startup exposed a ChromaDB API requirement for filtered deletion, and indexing exposed variation in the JSON profile schema. Fixing these integration boundaries made the application run, even though neither problem was a prompt-quality issue.

### Evaluation design

The evaluation set separates routing from answer quality. Sixteen labeled routing cases cover in-scope and out-of-scope requests; counterfactual examples also check expected era and character extraction. Six answer cases cover both answer workflows with case-specific quality criteria and critical errors.

Answer evaluation has two modes. The deterministic rubric checks required phrase groups and forbidden phrases without another model call; it is repeatable but does not prove semantic correctness. The optional LLM judge uses the same local model to assess meaning and continuity, but its scores can vary. The runner supports `--judge rubric`, `--judge llm`, and `--judge both` so the two methods can be compared. These are a starter set, not a measured claim of accuracy.

## What this project demonstrates in a portfolio

This project can support a discussion of how to:

1. Turn a broad natural-language request into a structured workflow.
2. Combine deterministic parsing with LLM extraction where language is ambiguous.
3. Use metadata-aware RAG to enforce a domain constraint, rather than treating vector similarity as sufficient.
4. Design different prompts for different product modes.
5. Put scope controls and user-visible feedback around model calls.
6. Debug application behavior across the model client, vector database, source schemas, and UI.
7. State system limitations accurately, including where knowledge is retrieved and where it is generated from model memory.

## Demo flow

1. Open **Marvel Comics + MCU Q&A** and ask: “How are the Infinity Stones different in the comics and the MCU?”
2. Ask an unrelated question and show that the app redirects the user to Marvel topics.
3. Open **Counterfactuals** and ask: “How would 1980s X-Men respond to the AIDS crisis?”
4. Show the extracted era and characters, then open **Grounding & Sources** to inspect the context records and generated grounding markers.
5. Show **Rebuild Index** and explain that it reindexes the repository's JSON corpus; it does not download new Marvel information or update model knowledge.

## Résumé-ready description

**Multiverse Mind Map — Marvel Comics + MCU Assistant**  
Built a Streamlit assistant with separate general Q&A and era-grounded counterfactual workflows. Implemented LLM-based topic routing, structured era and character extraction, and metadata-filtered ChromaDB retrieval over curated JSON profiles and historical context. Designed task-specific prompts, local-model orchestration, session history, and an index rebuild flow; debugged database API and heterogeneous source-schema issues.

### Short résumé bullets

- Built a routed LLM application that separates general Marvel Q&A from era-grounded counterfactual reasoning.
- Implemented temporal RAG with ChromaDB metadata filters to constrain retrieved comic and historical context by era.
- Designed separate prompts for continuity-aware Marvel Q&A and evidence-conditioned counterfactual analysis.
- Integrated a local Ollama model with a Streamlit harness, persistent vector index, scope handling, and session history.

## Interview explanation

“I built a Marvel assistant to explore the parts of an LLM product that sit around generation. It has two distinct workflows: general Marvel/MCU Q&A and counterfactual questions that need era-specific context. For counterfactuals, I route the request into structured fields, retrieve records whose era metadata overlaps the target, and assemble those records with the question in a dedicated prompt. The app also has an explicit scope check, session history, and an index rebuild control. One lesson was that good prompts are only one part of reliability: database API behavior and inconsistent source schemas caused startup failures, so I had to make the harness robust too. The general Q&A path still relies on model knowledge rather than live sources, and the grounding labels are not verified citations.”

## Current limitations and next steps

- The indexed corpus is curated and small; coverage depends on the JSON data present in the repository.
- General Q&A does not retrieve evidence or provide citations, and the local model may not know new releases.
- Topic classification and issue extraction rely on model output and can be wrong.
- The regex-based character and era parser has limited coverage and uses defaults when details are absent.
- Session history is temporary and does not provide persistent user memory.
- Grounding labels are generated by the model and are not checked against source records.
- The routing and answer-quality set is a small baseline; no scores have been collected yet, and it does not measure retrieval relevance, latency, citation validity, or multi-turn behavior.

Good next additions would be running and expanding the evaluation set, source-backed retrieval for general Q&A, explicit uncertainty handling, richer entity resolution, and citations validated against indexed documents.
