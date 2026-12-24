"""Streamlit app: interactive timeline + Q&A interface."""
from __future__ import annotations

import streamlit as st
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from core.llm import create_llm
from core.retriever import TemporalRetriever
from core.router import Router
from core.reasoner import CounterfactualReasoner
from core.agents import MarvelQAOrchestrator
from core.feedback import feedback_destination, record_feedback
from core.runtime import CallTimeout, RateLimiter, TTLCache, run_with_timeout

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
LOGGER.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

st.set_page_config(page_title="Multiverse Mind Map", layout="wide")
st.title("🌌 Multiverse Mind Map")
st.caption(
    "Marvel Comics and MCU Q&A, comics-vs-MCU comparisons, "
    "plus timeline-grounded counterfactuals."
)
st.caption(
    "Unofficial fan project. Not affiliated with Marvel or Disney. "
    "Answers are AI-generated; verify important details."
)

# Init (cached)
def load_streamlit_secrets():
    """Expose deployment secrets without overwriting explicit local environment variables."""
    keys = (
        "LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL",
        "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIMENSIONS",
        "GEMINI_MAX_ATTEMPTS", "GEMINI_RETRY_BASE_SECONDS",
        "GEMINI_RETRY_MAX_SECONDS", "GEMINI_MIN_INTERVAL_SECONDS",
        "VECTOR_BACKEND", "QDRANT_URL", "QDRANT_API_KEY", "QDRANT_COLLECTION",
        "QUERY_LIMIT_PER_SESSION", "DAILY_QUERY_LIMIT", "CACHE_TTL_SECONDS",
        "CACHE_MAX_ENTRIES", "QUERY_TIMEOUT_SECONDS", "LLM_TIMEOUT_SECONDS",
        "FEEDBACK_LOG_PATH", "FEEDBACK_BACKEND", "FEEDBACK_TIMEOUT_SECONDS",
        "SUPABASE_URL", "SUPABASE_KEY", "SUPABASE_SERVICE_ROLE_KEY",
        "SUPABASE_ANON_KEY", "SUPABASE_FEEDBACK_TABLE",
        "GOOGLE_SHEET_WEBHOOK_URL", "GOOGLE_SHEET_WEBHOOK_TOKEN",
        "LOG_LEVEL", "OLLAMA_MODEL", "OLLAMA_BASE_URL",
    )
    # Accessing st.secrets can copy every secret into os.environ. Snapshot explicit
    # local values first so `LLM_PROVIDER=ollama streamlit run app.py` still works.
    existing = {key: os.environ[key] for key in keys if key in os.environ}
    try:
        values = {key: st.secrets.get(key) for key in keys}
    except Exception:
        values = {}
    for key in keys:
        if key in existing:
            os.environ[key] = existing[key]
        elif values.get(key) is not None:
            os.environ[key] = str(values[key])


load_streamlit_secrets()


@st.cache_resource
def init_pipeline():
    llm = create_llm()
    retriever = TemporalRetriever(data_dir="data", llm=llm)
    router = Router(llm)
    reasoner = CounterfactualReasoner(llm, retriever)
    qa_orchestrator = MarvelQAOrchestrator(router, retriever, llm)
    return llm, retriever, router, reasoner, qa_orchestrator


@st.cache_resource
def get_runtime_services():
    cache = TTLCache(
        max_entries=int(os.getenv("CACHE_MAX_ENTRIES", "128")),
        ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "3600")),
    )
    limiter = RateLimiter()
    return cache, limiter


try:
    llm, retriever, router, reasoner, qa_orchestrator = init_pipeline()
except Exception as exc:  # pragma: no cover - depends on external services
    LOGGER.exception("Could not initialize the Marvel pipeline")
    st.error(
        "The Marvel data or model provider could not be initialized. "
        "Check the model and vector-store settings, then reload the app."
    )
    st.caption(f"Details: {type(exc).__name__}: {exc}")
    st.stop()

answer_cache, limiter = get_runtime_services()


def query_timeout_seconds() -> float:
    try:
        return float(os.getenv("QUERY_TIMEOUT_SECONDS", "120"))
    except ValueError:
        return 120.0


def run_guardrailed(
    mode: str,
    question: str,
    universe: str | None,
    continuity: str | None,
    call,
):
    """Apply the session/daily budget, cache, and timeout to one user request."""
    cache_key = (
        mode,
        question.strip().lower(),
        universe,
        continuity,
        getattr(retriever, "index_version", ""),
    )
    cached = answer_cache.get(cache_key)
    if cached is not None:
        LOGGER.info(
            "marvel_query mode=%s status=%s cached=true latency_ms=0",
            mode,
            cached.get("status", "unknown") if isinstance(cached, dict) else "unknown",
        )
        return cached, True

    allowed, message = limiter.check_and_consume(st.session_state)
    if not allowed:
        st.warning(message)
        return None

    started = time.perf_counter()
    try:
        result = run_with_timeout(call, query_timeout_seconds())
    except CallTimeout:
        st.error(
            "The model took too long to respond. Try a shorter question or retry in a moment."
        )
        return None
    except Exception as exc:  # pragma: no cover - depends on external services
        LOGGER.exception("Marvel query failed")
        st.error(
            "The Marvel service is temporarily unavailable. "
            "You can still explore the timeline while it recovers."
        )
        st.caption(f"Details: {type(exc).__name__}")
        return None

    answer_cache.set(cache_key, result)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    status = result.get("status", "unknown") if isinstance(result, dict) else "unknown"
    if isinstance(result, dict):
        if "evidence" in result:
            evidence_count = len(result.get("evidence", []))
        else:
            evidence_count = len(result.get("comics_evidence", [])) + len(
                result.get("mcu_evidence", [])
            )
        filters = result.get("filters") or {}
    else:
        evidence_count = 0
        filters = {}
    if "comics" in filters:
        log_universe = "comics+mcu"
        log_continuity = "per-side"
    else:
        log_universe = filters.get("universe") or "any"
        log_continuity = filters.get("continuity") or "any"
    LOGGER.info(
        "marvel_query mode=%s status=%s cached=false evidence=%d latency_ms=%d "
        "universe=%s continuity=%s",
        mode,
        status,
        evidence_count,
        elapsed_ms,
        log_universe,
        log_continuity,
    )
    return result, False


def run_counterfactual(question: str) -> dict:
    if not router.is_marvel_related(question):
        return {
            "status": "out_of_scope",
            "answer": (
                "I can answer questions about Marvel Comics and the MCU. "
                "Try asking about a Marvel character, storyline, comic, film, or series."
            ),
            "parsed": None,
            "result": None,
        }
    parsed = router.parse(question)
    result = reasoner.reason(parsed)
    return {
        "status": "answered",
        "answer": result["answer"],
        "parsed": parsed,
        "result": result,
    }


def render_feedback_destination() -> None:
    """Tell the user up front whether feedback persists on this deployment."""
    destination = feedback_destination()
    if destination.session_only:
        st.caption(
            "ℹ️ **Session-only feedback:** submissions stay in this browser "
            "session and are not stored permanently. Set `FEEDBACK_BACKEND` "
            "to `supabase`, `google_sheet`, or `jsonl` to persist them."
        )
    elif destination.backend == "jsonl":
        st.caption(
            "💾 **Saved locally:** feedback is appended to "
            f"`{os.getenv('FEEDBACK_LOG_PATH', 'feedback/feedback.jsonl')}`. "
            "On a read-only hosted filesystem this falls back to session-only."
        )
    else:
        st.caption(f"💾 **Saved permanently:** feedback is sent to {destination.label}.")


def render_feedback_result(result) -> None:
    if not result.saved:
        st.caption(
            "ℹ️ Feedback was submitted, but this deployment is session-only; "
            "it was not stored permanently."
        )
        if result.detail:
            st.caption(result.detail)
        return
    st.caption(f"✅ Feedback saved to {result.label}.")
    if result.detail:
        st.caption(result.detail)


def render_feedback(mode: str, question: str, answer: str) -> None:
    digest = hashlib.sha256(f"{mode}|{question}".encode("utf-8")).hexdigest()[:12]
    result_key = f"feedback_result_{digest}"
    previous = st.session_state.get(result_key)
    if previous is not None:
        render_feedback_result(previous)
        return

    with st.expander("📝 Was this helpful?"):
        render_feedback_destination()
        with st.form(f"feedback_form_{digest}", clear_on_submit=True):
            rating = st.radio(
                "Rating",
                ["👍 Helpful", "👎 Not helpful"],
                horizontal=True,
                key=f"feedback_rating_{digest}",
            )
            comment = st.text_area(
                "What was missing or wrong? (optional)",
                key=f"feedback_comment_{digest}",
                height=80,
            )
            submitted = st.form_submit_button("Send feedback")
            if submitted:
                result = record_feedback(
                    mode=mode,
                    question=question,
                    answer=answer,
                    rating=rating,
                    comment=comment,
                    metadata={
                        "backend": retriever.backend,
                        "index_version": getattr(retriever, "index_version", ""),
                    },
                )
                st.session_state.setdefault("session_feedback", []).append(
                    {
                        "mode": mode,
                        "question": question,
                        "answer": answer,
                        "rating": rating,
                        "comment": comment,
                    }
                )
                st.session_state[result_key] = result
                if result.saved and result.persistent:
                    st.success(f"Thanks — feedback saved to {result.label}.")
                elif result.saved:
                    st.success("Thanks — feedback saved.")
                else:
                    st.warning(
                        "Thanks — this deployment is session-only, so the "
                        "feedback was not stored permanently."
                    )
                if result.detail:
                    st.caption(result.detail)


def _first_sentences(text: str, limit: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return " ".join(part for part in parts[:limit] if part)


def set_widget_value(key: str, value: str) -> None:
    st.session_state[key] = value


def render_suggestions(
    suggestions: list[str], target_key: str, prefix: str
) -> None:
    if not suggestions:
        return
    st.markdown("**Try a related question:**")
    for index, suggestion in enumerate(suggestions):
        digest = hashlib.sha256(suggestion.encode("utf-8")).hexdigest()[:8]
        st.button(
            suggestion,
            key=f"{prefix}_{index}_{digest}",
            on_click=set_widget_value,
            args=(target_key, suggestion),
        )


def render_topic_request(question: str) -> None:
    digest = hashlib.sha256(f"topic|{question}".encode("utf-8")).hexdigest()[:12]
    result_key = f"topic_request_result_{digest}"
    previous = st.session_state.get(result_key)
    if previous is not None:
        render_feedback_result(previous)
        return
    with st.expander("📬 Request this topic"):
        render_feedback_destination()
        with st.form(f"topic_request_form_{digest}", clear_on_submit=True):
            note = st.text_area(
                "What should the corpus cover? (optional)",
                key=f"topic_request_note_{digest}",
                height=80,
            )
            submitted = st.form_submit_button("Send topic request")
            if submitted:
                result = record_feedback(
                    mode="Coverage gap",
                    question=question,
                    answer="",
                    rating="topic_request",
                    comment=note,
                    metadata={
                        "backend": retriever.backend,
                        "index_version": getattr(retriever, "index_version", ""),
                    },
                )
                st.session_state.setdefault("session_feedback", []).append(
                    {
                        "mode": mode,
                        "question": question,
                        "answer": answer,
                        "rating": rating,
                        "comment": note,
                    }
                )
                st.session_state[result_key] = result
                if result.saved and result.persistent:
                    st.success(f"Thanks — the topic request was saved to {result.label}.")
                elif result.saved:
                    st.success("Thanks — the topic request was saved.")
                else:
                    st.warning(
                        "Thanks — this deployment is session-only, so the topic "
                        "request was not stored permanently."
                    )
                if result.detail:
                    st.caption(result.detail)


def render_evidence_column(
    title: str, evidence: list[dict], empty_message: str
) -> None:
    st.markdown(f"#### {title}")
    if not evidence:
        st.info(empty_message)
        return
    for item in evidence:
        labels = [item["universe"], item["continuity"]]
        if item.get("era"):
            labels.append(item["era"])
        st.markdown(
            f"**[{item['citation']}] {item['source_title']}** "
            f"· {' · '.join(labels)}"
        )
        st.caption(f"Source record: `{item['source_path']}`")
        st.write(item["text"])


def render_comparison_result(result: dict, question: str) -> None:
    status = result["status"]
    if status == "out_of_scope":
        st.info(result["answer"])
        render_suggestions(
            result.get("suggestions", []),
            "compare_question_input",
            "compare_suggest",
        )
        return

    if status == "answered":
        st.markdown("### Comparison")
        st.markdown(result["answer"])
        st.session_state.setdefault("history", []).append({
            "question": question,
            "mode": "Comics vs. MCU comparison",
            "answer": result["answer"],
        })
        render_feedback("Comics vs. MCU comparison", question, result["answer"])
    else:
        st.warning(result["answer"])

    comics_evidence = result.get("comics_evidence", [])
    mcu_evidence = result.get("mcu_evidence", [])
    if comics_evidence or mcu_evidence:
        col1, col2 = st.columns(2)
        with col1:
            render_evidence_column(
                "Comics evidence",
                comics_evidence,
                "No comics evidence found for this question.",
            )
        with col2:
            render_evidence_column(
                "MCU evidence",
                mcu_evidence,
                "No MCU evidence found for this question.",
            )

    if status != "answered":
        render_suggestions(
            result.get("suggestions", []),
            "compare_question_input",
            "compare_suggest",
        )
        render_topic_request(question)

    with st.expander("🤖 Workflow agents"):
        st.write(" → ".join(result.get("agents", [])))
        filters = result.get("filters") or {}
        if filters:
            for side in ("comics", "mcu"):
                side_filters = filters.get(side, {})
                applied = ", ".join(
                    f"{key}={value}"
                    for key, value in side_filters.items()
                    if value
                )
                st.caption(
                    f"{side.title()} filters: "
                    + (applied or "no universe or continuity filter inferred.")
                )


def render_spotlight_grounded(
    result: dict, question: str, question_key: str
) -> None:
    if result["status"] == "out_of_scope":
        st.info(result["answer"])
        render_suggestions(
            result.get("suggestions", []),
            question_key,
            f"spotlight_suggest_{question_key}",
        )
        return
    if result["status"] == "not_covered":
        st.warning(result["answer"])
        if result.get("evidence"):
            with st.expander("📚 Retrieved records considered"):
                for item in result["evidence"]:
                    st.markdown(
                        f"**[{item['citation']}] {item['source_title']}** "
                        f"· {item['universe']} · {item['continuity']}"
                    )
                    st.write(item["text"])
        render_suggestions(
            result.get("suggestions", []),
            question_key,
            f"spotlight_suggest_{question_key}",
        )
        return

    st.markdown("### Answer")
    st.markdown(result["answer"])
    with st.expander("📚 Evidence and sources"):
        for item in result["evidence"]:
            labels = [item["universe"], item["continuity"]]
            if item["era"]:
                labels.append(item["era"])
            st.markdown(
                f"**[{item['citation']}] {item['source_title']}** "
                f"· {' · '.join(labels)}"
            )
            st.write(item["text"])

    st.session_state.setdefault("history", []).append({
        "question": question,
        "mode": "Grounded Marvel Comics + MCU Q&A",
        "answer": result["answer"],
    })
    render_feedback(
        "Grounded Marvel Comics + MCU Q&A", question, result["answer"]
    )


def render_spotlight_counterfactual(payload: dict, question: str) -> None:
    if payload["status"] == "out_of_scope":
        st.info(payload["answer"])
        return

    parsed = payload["parsed"]
    result = payload["result"]
    st.markdown(
        f"**Era:** {parsed['era']} | "
        f"**Characters:** {', '.join(parsed['characters'])} | "
        f"**Issue:** {parsed['social_issue']}"
    )
    st.markdown("### Answer")
    st.markdown(result["answer"])
    with st.expander("📚 Grounding & Sources"):
        st.write(f"**Context used:** {', '.join(result['context_used'])}")
        if result["grounding"]["grounded"]:
            st.write(
                "**Grounded claims:** "
                + ", ".join(result["grounding"]["grounded"])
            )
        st.write(f"**Inferences marked:** {result['grounding']['inferred_count']}")

    st.session_state.setdefault("history", []).append({
        "question": question,
        "mode": "Counterfactual",
        "era": parsed["era"],
        "answer": result["answer"],
    })
    render_feedback("Counterfactual", question, result["answer"])


def render_character_spotlight(profile: dict, era: str, era_data: dict) -> None:
    name = profile["entity"]
    universe = profile.get("universe", "comics")
    role = profile.get("role", "hero")
    key_suffix = re.sub(
        r"[^a-zA-Z0-9_-]+", "_", f"{era}_{profile['_path']}"
    )

    st.divider()
    st.subheader(name)
    st.caption(f"{era} · {universe} · {role}")

    details = []
    if profile.get("team"):
        details.append(f"**Team:** {profile['team']}")
    if profile.get("first_appearance"):
        details.append(f"**First appearance:** {profile['first_appearance']}")
    if details:
        st.markdown(" · ".join(details))
    if profile.get("supports"):
        st.markdown("**Supports:** " + ", ".join(profile["supports"]))
    traits = (profile.get("personality") or {}).get("traits", [])
    if traits:
        st.markdown("**Traits:** " + ", ".join(traits[:4]))
    lens = profile.get("political_lens", "")
    if lens:
        st.markdown("**Why they matter:** " + _first_sentences(lens, 2))

    issue_names = [
        issue["name"] for issue in era_data.get("social_issues", [])
    ]
    if issue_names:
        st.markdown("**Era issues:** " + ", ".join(issue_names[:4]))
    default_issue = issue_names[0] if issue_names else "the issues of their era"

    st.markdown(f"#### Ask about {name}")
    st.caption(
        f"Try “Who is {name} in {universe}?” or "
        f"“How would {name} respond to {default_issue}?”"
    )
    mode = st.radio(
        "Question type",
        ["Grounded Q&A", "Counterfactual"],
        horizontal=True,
        key=f"spotlight_mode_{key_suffix}",
    )
    if mode == "Grounded Q&A":
        placeholder = f"e.g., Who is {name} in {universe}?"
    else:
        placeholder = f"e.g., How would {name} respond to {default_issue}?"
    question = st.text_input(
        "Your question",
        placeholder=placeholder,
        key=f"spotlight_question_{key_suffix}",
    )

    if st.button(
        "Ask",
        disabled=not question.strip() or not limiter.has_budget(st.session_state),
        key=f"spotlight_ask_{key_suffix}",
    ):
        if mode == "Grounded Q&A":
            universe_filter = universe if universe in {"comics", "mcu"} else None
            outcome = run_guardrailed(
                "grounded_qa",
                question.strip(),
                universe_filter,
                None,
                lambda: qa_orchestrator.ask(
                    question.strip(), universe=universe_filter
                ),
            )
            if outcome is not None:
                result, cached = outcome
                if cached:
                    st.caption("⚡ Served from cache")
                render_spotlight_grounded(
                    result,
                    question.strip(),
                    f"spotlight_question_{key_suffix}",
                )
        else:
            outcome = run_guardrailed(
                "counterfactual",
                question.strip(),
                None,
                None,
                lambda: run_counterfactual(question.strip()),
            )
            if outcome is not None:
                payload, cached = outcome
                if cached:
                    st.caption("⚡ Served from cache")
                render_spotlight_counterfactual(payload, question.strip())


# Load character profiles and era context for the timeline.
def load_character_profiles():
    profiles = []
    for path in sorted(Path("data/characters").glob("*.json")):
        data = json.loads(path.read_text())
        data["_path"] = path.name
        profiles.append(data)
    return profiles


def parse_year_range(value: str) -> tuple[int, int] | None:
    match = re.search(r"(\d{4})\s*(?:-|–|—|to)\s*(\d{4})", value or "")
    if not match:
        return None
    start, end = int(match.group(1)), int(match.group(2))
    return (start, end) if start <= end else (end, start)


def character_in_era(profile: dict, era_range: tuple[int, int]) -> bool:
    profile_range = parse_year_range(profile.get("era", ""))
    if profile_range is None:
        return False
    return profile_range[0] <= era_range[1] and era_range[0] <= profile_range[1]


character_profiles = load_character_profiles()
era_files = sorted(Path("data/eras").glob("*.json"))
timeline = []
for era_path in era_files:
    era_data = json.loads(era_path.read_text())
    era_range = parse_year_range(era_data.get("era", ""))
    if era_range is not None:
        timeline.append((era_data["era"], era_range, era_data))
timeline.sort(key=lambda item: item[1][0])

# --- TAB 1: Q&A, TAB 2: Comparison, TAB 3: Counterfactuals, TAB 4: Explore, TAB 5: History ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📖 Marvel Comics + MCU Q&A",
    "⚖️ Comics vs. MCU",
    "💬 Counterfactuals",
    "🧭 Explore",
    "📜 History",
])

with tab4:
    st.subheader("Timeline")
    st.caption(
        "Pick an era to see its social context and the characters active at the time. "
        "Choose a character to read a compact profile and ask a question about them."
    )

    for start in range(0, len(timeline), 3):
        row = timeline[start:start + 3]
        cols = st.columns(len(row))
        row_spotlights = []

        for col, (era, era_range, era_data) in zip(cols, row):
            with col:
                st.markdown(f"### {era}")

                issues = [
                    issue["name"] for issue in era_data.get("social_issues", [])
                ]
                if issues:
                    st.caption("Social context: " + " · ".join(issues[:3]))

                comics = era_data.get("comics_published", [])
                if comics:
                    st.caption("Comics: " + comics[0])

                era_characters = [
                    profile for profile in character_profiles
                    if character_in_era(profile, era_range)
                ]
                heroes = sorted({
                    profile["entity"] for profile in era_characters
                    if profile.get("role", "hero") == "hero"
                })
                supporting = sorted({
                    profile["entity"] for profile in era_characters
                    if profile.get("role") == "supporting"
                })

                if heroes:
                    st.markdown("**Heroes:** " + ", ".join(heroes))
                if supporting:
                    st.caption("Supporting: " + ", ".join(supporting))
                if not era_characters:
                    st.caption("No character records for this period yet.")

                if era_characters:
                    options = sorted({
                        profile["entity"] for profile in era_characters
                    })
                    selected = st.selectbox(
                        "Choose a character",
                        options,
                        index=None,
                        placeholder="Select a character",
                        key=f"timeline_character_{era}",
                    )
                    if selected:
                        row_spotlights.append((era, era_data, selected))

        for era, era_data, selected in row_spotlights:
            era_range = parse_year_range(era)
            matches = [
                profile for profile in character_profiles
                if profile["entity"] == selected
                and era_range is not None
                and character_in_era(profile, era_range)
            ]
            if matches:
                render_character_spotlight(matches[0], era, era_data)

# --- TAB 3: Counterfactuals ---
with tab3:
    st.subheader("Ask a Counterfactual Question")
    st.caption(
        "Example: 'How would Professor X have framed the mutant registration debate in 1964?'"
    )
    
    if "example_question" in st.session_state:
        st.session_state.question_input = st.session_state.pop("example_question")
    question = st.text_input(
        "Your question:",
        placeholder="e.g., How would 1980s X-Men respond to the AIDS crisis?",
        key="question_input",
    )
    
    if st.button("⚡ Run", disabled=not question or not limiter.has_budget(st.session_state)):
        outcome = run_guardrailed(
            "counterfactual",
            question,
            None,
            None,
            lambda: run_counterfactual(question),
        )
        if outcome is not None:
            payload, cached = outcome
            if cached:
                st.caption("⚡ Served from cache")
            if payload["status"] == "out_of_scope":
                st.info(payload["answer"])
            else:
                parsed = payload["parsed"]
                result = payload["result"]
                st.markdown(
                    f"**Era:** {parsed['era']} | "
                    f"**Characters:** {', '.join(parsed['characters'])} | "
                    f"**Issue:** {parsed['social_issue']}"
                )

                st.markdown("### Answer")
                st.markdown(result["answer"])

                # Grounding panel
                with st.expander("📚 Grounding & Sources"):
                    st.write(f"**Context used:** {', '.join(result['context_used'])}")
                    if result["grounding"]["grounded"]:
                        st.write(
                            "**Grounded claims:** "
                            + ", ".join(result["grounding"]["grounded"])
                        )
                    st.write(f"**Inferences marked:** {result['grounding']['inferred_count']}")

                render_feedback("Counterfactual", question, result["answer"])

                st.session_state.setdefault("history", []).append({
                    "question": question,
                    "mode": "Counterfactual",
                    "era": parsed["era"],
                    "answer": result["answer"],
                })

# --- TAB 1: General Marvel Comics and MCU Q&A ---
with tab1:
    st.subheader("Ask about Marvel Comics or the MCU")
    st.caption(
        "Ask about characters, teams, story arcs, powers, films, shows, or how the comics and MCU differ. "
        "Answers may not cover the latest releases."
    )
    if "qa_example_question" in st.session_state:
        st.session_state.marvel_question_input = st.session_state.pop("qa_example_question")
    marvel_question = st.text_area(
        "Your Marvel question:",
        placeholder="e.g., How are the Infinity Stones different in the comics and the MCU?",
        key="marvel_question_input",
        height=100,
    )
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        selected_universe = st.selectbox(
            "Universe filter",
            ["Any indexed universe", "Comics", "MCU"],
            help="Choose a universe to constrain retrieval. MCU answers require indexed MCU evidence.",
        )
    with filter_col2:
        selected_continuity = st.text_input(
            "Continuity filter (optional)",
            placeholder="e.g., Earth-616",
            help="Only returns records explicitly tagged with this continuity. Current legacy records are tagged unspecified.",
        )
    if st.button(
        "🔎 Ask Marvel",
        disabled=not marvel_question.strip() or not limiter.has_budget(st.session_state),
        key="ask_marvel",
    ):
        universe_filter = {
            "Any indexed universe": None,
            "Comics": "comics",
            "MCU": "mcu",
        }[selected_universe]
        continuity_filter = selected_continuity.strip() or None
        outcome = run_guardrailed(
            "grounded_qa",
            marvel_question.strip(),
            universe_filter,
            continuity_filter,
            lambda: qa_orchestrator.ask(
                marvel_question.strip(),
                universe=universe_filter,
                continuity=continuity_filter,
            ),
        )
        if outcome is not None:
            result, cached = outcome
            if cached:
                st.caption("⚡ Served from cache")
            if result["status"] == "out_of_scope":
                st.info(result["answer"])
                render_suggestions(
                    result.get("suggestions", []),
                    "marvel_question_input",
                    "qa_suggest",
                )
            elif result["status"] == "not_covered":
                st.warning(result["answer"])
                if result["evidence"]:
                    with st.expander("📚 Retrieved records considered"):
                        for item in result["evidence"]:
                            st.markdown(
                                f"**[{item['citation']}] {item['source_title']}** "
                                f"· {item['universe']} · {item['continuity']}"
                            )
                            st.caption(f"Source record: `{item['source_path']}`")
                            st.write(item["text"])
                render_suggestions(
                    result.get("suggestions", []),
                    "marvel_question_input",
                    "qa_suggest",
                )
                render_topic_request(marvel_question.strip())
            else:
                st.markdown("### Answer")
                st.markdown(result["answer"])
                with st.expander("📚 Evidence and sources", expanded=True):
                    for item in result["evidence"]:
                        labels = [item["universe"], item["continuity"]]
                        if item["era"]:
                            labels.append(item["era"])
                        st.markdown(
                            f"**[{item['citation']}] {item['source_title']}** "
                            f"· {' · '.join(labels)}"
                        )
                        st.caption(f"Source record: `{item['source_path']}`")
                        st.write(item["text"])
                st.session_state.setdefault("history", []).append({
                    "question": marvel_question.strip(),
                    "mode": "Grounded Marvel Comics + MCU Q&A",
                    "answer": result["answer"],
                })
            if result["status"] != "out_of_scope":
                render_feedback(
                    "Grounded Marvel Comics + MCU Q&A",
                    marvel_question.strip(),
                    result["answer"],
                )
            with st.expander("🤖 Workflow agents"):
                st.write(" → ".join(result["agents"]))
                if result.get("filters"):
                    st.caption(
                        "Applied filters: " + ", ".join(
                            f"{key}={value}" for key, value in result["filters"].items() if value
                        ) if any(result["filters"].values()) else "No universe or continuity filter inferred."
                    )

# --- TAB 2: Comics vs. MCU comparison ---
with tab2:
    st.subheader("Compare the comics and the MCU")
    st.caption(
        "Ask a question that has answers in both continuities. "
        "The app retrieves each side separately and shows the evidence."
    )
    if "compare_example_question" in st.session_state:
        st.session_state.compare_question_input = st.session_state.pop(
            "compare_example_question"
        )
    compare_question = st.text_area(
        "Your comparison question:",
        placeholder="e.g., How is Pepper Potts different in the comics and the MCU?",
        key="compare_question_input",
        height=100,
    )
    if st.button(
        "⚖️ Compare",
        disabled=not compare_question.strip()
        or not limiter.has_budget(st.session_state),
        key="compare_button",
    ):
        outcome = run_guardrailed(
            "comparison",
            compare_question.strip(),
            None,
            None,
            lambda: qa_orchestrator.compare(compare_question.strip()),
        )
        if outcome is not None:
            result, cached = outcome
            if cached:
                st.caption("⚡ Served from cache")
            render_comparison_result(result, compare_question.strip())

# --- TAB 5: History ---
with tab5:
    st.subheader("Recent Questions")
    history = st.session_state.get("history", [])
    if not history:
        st.info("Your questions and answers will appear here during this session.")
    else:
        for item in reversed(history):
            label = item.get("mode", "Counterfactual")
            if item.get("era"):
                label = f"{label} · {item['era']}"
            with st.expander(f"{item['question']} ({label})"):
                st.markdown(item["answer"])

    st.divider()
    feedback_entries = st.session_state.get("session_feedback", [])
    st.subheader(f"📝 Session feedback ({len(feedback_entries)})")
    if not feedback_entries:
        st.caption("Feedback given on any tab appears here.")
    else:
        for index, entry in enumerate(list(feedback_entries)):
            with st.expander(
                f"{entry.get('rating','')} · {entry.get('mode','')} — "
                f"{entry.get('question','')[:60]}",
                expanded=False,
            ):
                st.markdown(f"**Mode:** {entry.get('mode','')}")
                st.markdown(f"**Rating:** {entry.get('rating','')}")
                st.markdown(f"**Question:** {entry.get('question','')}")
                if entry.get("answer"):
                    st.markdown(f"**Answer:** {entry.get('answer','')[:400]}")
                if entry.get("comment"):
                    st.markdown(f"**Comment:** {entry.get('comment','')}")
        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "⬇️ Download session feedback (JSON)",
                data=json.dumps(feedback_entries, ensure_ascii=False, indent=2),
                file_name="session_feedback.json",
                mime="application/json",
                key="download_session_feedback_history",
            )
        with c2:
            if st.button("💾 Save all to feedback/feedback.jsonl", key="save_session_feedback_history"):
                try:
                    from core.feedback import feedback_path
                    path = feedback_path()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a", encoding="utf-8") as handle:
                        for entry in feedback_entries:
                            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    st.session_state["session_feedback"] = []
                    st.success(f"Saved {len(feedback_entries)} entries to {path}.")
                    st.rerun()
                except OSError as exc:
                    st.warning(f"Could not write file: {exc}")

with st.sidebar:
    st.subheader("⚙️ Settings")

    used = limiter.per_session_limit - limiter.remaining_session(st.session_state)
    st.caption(
        f"Questions this session: {used} / {limiter.per_session_limit} · "
        f"daily budget remaining: {limiter.remaining_daily()} / {limiter.daily_limit}"
    )

    if st.button("🧹 Clear Answer Cache"):
        answer_cache.clear()
        st.success("Answer cache cleared.")

    st.divider()
    st.markdown("**Grounded Q&A examples:**")
    qa_examples = [
        "Who is Storm in Marvel comics?",
        "What is Pepper Potts' role in the MCU?",
        "Who is Kamala Khan in the MCU?",
        "What is the Dark Phoenix Saga about?",
        "Who is Wasp in the 1960s comics?",
    ]
    for ex in qa_examples:
        if st.button(ex[:52] + "...", key="qa_" + ex[:24]):
            st.session_state["qa_example_question"] = ex
            st.rerun()

    st.divider()
    st.markdown("**Comparison examples:**")
    compare_examples = [
        "How is Pepper Potts different in the comics and the MCU?",
        "How is Captain Marvel different in the comics and the MCU?",
        "How is Jane Foster different in the comics and the MCU?",
    ]
    for ex in compare_examples:
        if st.button(ex[:52] + "...", key="cmp_" + ex[:24]):
            st.session_state["compare_example_question"] = ex
            st.rerun()

    st.divider()
    st.markdown("**Counterfactual examples:**")
    examples = [
        "How would 1960s Wasp respond to being sidelined as 'the girl' on the team?",
        "How would 1970s Storm respond to apartheid in South Africa?",
        "How would 1980s She-Hulk respond to workplace harassment?",
        "How would 1960s Jean Grey respond to mutant registration?",
        "How would 2010s Pepper Potts respond to being treated as 'just the assistant'?",
        "How would 1965 Cap respond to the military using Hulk as a weapon?",
    ]
    for ex in examples:
        if st.button(ex[:52] + "...", key=ex[:24]):
            st.session_state["example_question"] = ex
            st.rerun()

    st.divider()
    st.caption(
        "Unofficial fan project. Not affiliated with Marvel or Disney. "
        "Generated answers may be incomplete; check important details."
    )
