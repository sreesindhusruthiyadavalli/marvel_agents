"""Streamlit app: interactive mind map + Q&A interface."""
import streamlit as st
import json
import os
from pathlib import Path
from core.llm import create_llm
from core.retriever import TemporalRetriever
from core.router import Router
from core.reasoner import CounterfactualReasoner
from core.agents import MarvelQAOrchestrator

st.set_page_config(page_title="Multiverse Mind Map", layout="wide")
st.title("🌌 Multiverse Mind Map")
st.caption("Marvel Comics and MCU Q&A, plus timeline-grounded counterfactuals.")
st.caption(
    "Unofficial fan project. Not affiliated with Marvel or Disney. "
    "Answers are generated from a small curated corpus; verify important details."
)

# Init (cached)
def load_streamlit_secrets():
    """Expose deployment secrets without overwriting explicit local environment variables."""
    keys = (
        "LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL",
        "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIMENSIONS",
        "VECTOR_BACKEND", "QDRANT_URL", "QDRANT_API_KEY", "QDRANT_COLLECTION",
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

llm, retriever, router, reasoner, qa_orchestrator = init_pipeline()

# Load links and character profiles for the mind map
links = json.loads(Path("data/links.json").read_text())["links"]


def load_character_profiles():
    profiles = []
    for path in sorted(Path("data/characters").glob("*.json")):
        data = json.loads(path.read_text())
        data["_path"] = path.name
        profiles.append(data)
    return profiles


character_profiles = load_character_profiles()
era_files = sorted(Path("data/eras").glob("*.json"))
female_heroes = sum(
    1 for profile in character_profiles
    if profile.get("gender") == "female" and profile.get("role") == "hero"
)
supporting_roles = sum(
    1 for profile in character_profiles if profile.get("role") == "supporting"
)
st.caption(
    f"Corpus: {len(character_profiles)} character records · "
    f"{female_heroes} female heroes · {supporting_roles} supporting roles · "
    f"{len(era_files)} eras · {len(links)} comic-to-social-issue links"
)

# --- TAB 1: Mind Map ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Mind Map",
    "💬 Counterfactuals",
    "📖 Marvel Comics + MCU Q&A",
    "📜 History",
])

with tab1:
    st.subheader("Comic ↔ Social Issue Links")
    st.caption("Each link connects a comic event to a real-world social issue.")
    
    for link in links:
        with st.expander(f"**{link['comic_event']}** ↔ {link['social_event']}"):
            st.write(f"**Connection:** {link['connection']}")
            st.write(f"**Characters:** {', '.join(link['characters'])}")

    # Timeline visualization
    st.subheader("Timeline Overview")
    
    timeline_data = {}
    for f in era_files:
        data = json.loads(f.read_text())
        timeline_data[data["era"]] = data
    
    # Render the timeline in rows so the newer eras do not squeeze into tiny columns.
    eras_sorted = sorted(timeline_data.items())
    for start in range(0, len(eras_sorted), 3):
        cols = st.columns(min(3, len(eras_sorted) - start))
        for col, (era, data) in zip(cols, eras_sorted[start:start + 3]):
            with col:
                st.markdown(f"### {era}")
                for issue in data["social_issues"][:3]:
                    st.markdown(f"- **{issue['name']}**")
                if data.get("comics_published"):
                    st.markdown("**Comics:**")
                    for comic in data["comics_published"][:3]:
                        st.markdown(f"- {comic}")

    # Character directory: heroes plus the supporting characters who make their work visible.
    st.subheader("Character Directory")
    st.caption(
        "Heroes and supporting characters, including the people who run the companies, "
        "agencies, labs, and households behind the heroes' public work."
    )
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        role_filter = st.multiselect(
            "Role", ["hero", "supporting"], default=["hero", "supporting"]
        )
    with filter_col2:
        gender_filter = st.multiselect(
            "Gender", ["female", "male", "mixed", "unspecified"],
            default=["female", "male", "mixed", "unspecified"],
        )
    with filter_col3:
        universe_filter = st.multiselect(
            "Universe", ["comics", "mcu"], default=["comics", "mcu"]
        )

    filtered_profiles = [
        profile for profile in character_profiles
        if profile.get("role", "hero") in role_filter
        and profile.get("gender", "unspecified") in gender_filter
        and profile.get("universe", "comics") in universe_filter
    ]
    directory_rows = [
        {
            "Character": profile["entity"],
            "Role": profile.get("role", "hero"),
            "Team": profile.get("team", ""),
            "Era": profile.get("era", ""),
            "Universe": profile.get("universe", "comics"),
            "First appearance": profile.get("first_appearance", ""),
            "Supports": ", ".join(profile.get("supports", [])),
        }
        for profile in filtered_profiles
    ]
    if directory_rows:
        st.dataframe(directory_rows, hide_index=True, width="stretch")
    else:
        st.info("No character records match those filters.")

    # Character era browser
    st.subheader("Character-Era Profiles")
    char_names = sorted({profile["entity"] for profile in filtered_profiles})
    if not char_names:
        st.info("No profiles to show for the selected filters.")
    else:
        selected_char = st.selectbox("Character", char_names)
        matching = [
            profile for profile in filtered_profiles
            if profile["entity"] == selected_char
        ]
        for profile in matching:
            label = (
                f"**{profile['entity']} — {profile['era']}** "
                f"· {profile.get('universe', 'comics')} · {profile.get('role', 'hero')}"
            )
            with st.expander(label):
                st.caption(
                    f"Team: {profile.get('team', 'N/A')} · "
                    f"First appearance: {profile.get('first_appearance', 'N/A')}"
                )
                if profile.get("supports"):
                    st.write("**Supports:** " + ", ".join(profile["supports"]))
                p = profile.get("personality", {})
                if "traits" in p:
                    st.write("**Traits:** " + ", ".join(p["traits"][:4]))
                if "speech_patterns" in p:
                    st.write("**Speech:** " + ", ".join(p["speech_patterns"][:3]))
                st.write(f"**Political lens:** {profile.get('political_lens', 'N/A')}")
                st.write("**Cannot do:** " + ", ".join(
                    profile.get("what_he_cannot_do",
                                profile.get("what_they_cannot_do", []))[:3]
                ))

# --- TAB 2: Counterfactuals ---
with tab2:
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
    
    if st.button("⚡ Run", disabled=not question):
        with st.spinner("Checking the topic..."):
            in_scope = router.is_marvel_related(question)
        if not in_scope:
            st.info("I can answer questions about Marvel Comics and the MCU. Try asking about a Marvel character, storyline, comic, film, or series.")
        else:
            with st.spinner("Routing..."):
                parsed = router.parse(question)
            
            st.markdown(f"**Era:** {parsed['era']} | **Characters:** {', '.join(parsed['characters'])} | **Issue:** {parsed['social_issue']}")
            
            with st.spinner("Reasoning..."):
                result = reasoner.reason(parsed)
            
            st.markdown("### Answer")
            st.markdown(result["answer"])
            
            # Grounding panel
            with st.expander("📚 Grounding & Sources"):
                st.write(f"**Context used:** {', '.join(result['context_used'])}")
                if result["grounding"]["grounded"]:
                    st.write(f"**Grounded claims:** {', '.join(result['grounding']['grounded'])}")
                st.write(f"**Inferences marked:** {result['grounding']['inferred_count']}")
            
            st.session_state.setdefault("history", []).append({
                "question": question,
                "mode": "Counterfactual",
                "era": parsed["era"],
                "answer": result["answer"]
            })

# --- TAB 3: General Marvel Comics and MCU Q&A ---
with tab3:
    st.subheader("Ask about Marvel Comics or the MCU")
    st.caption(
        "Ask about characters, teams, story arcs, powers, films, shows, or how the comics and MCU differ. "
        "Answers may not cover the latest releases."
    )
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
            help="The current corpus primarily contains comic-era records; MCU answers require indexed MCU evidence.",
        )
    with filter_col2:
        selected_continuity = st.text_input(
            "Continuity filter (optional)",
            placeholder="e.g., Earth-616",
            help="Only returns records explicitly tagged with this continuity. Current legacy records are tagged unspecified.",
        )
    if st.button("🔎 Ask Marvel", disabled=not marvel_question.strip(), key="ask_marvel"):
        universe_filter = {
            "Any indexed universe": None,
            "Comics": "comics",
            "MCU": "mcu",
        }[selected_universe]
        with st.spinner("Marvel Q&A agents are working..."):
            result = qa_orchestrator.ask(
                marvel_question.strip(),
                universe=universe_filter,
                continuity=selected_continuity.strip() or None,
            )

        if result["status"] == "out_of_scope":
            st.info(result["answer"])
        elif result["status"] == "not_covered":
            st.warning(result["answer"])
            if result["evidence"]:
                with st.expander("📚 Retrieved records considered"):
                    for item in result["evidence"]:
                        st.markdown(
                            f"**[{item['citation']}] {item['source_title']}** "
                            f"· {item['universe']} · {item['continuity']}"
                        )
                        st.caption(f"Corpus record: `{item['source_path']}`")
                        st.write(item["text"])
        else:
            st.markdown("### Answer")
            st.markdown(result["answer"])
            with st.expander("📚 Evidence and corpus sources", expanded=True):
                for item in result["evidence"]:
                    labels = [item["universe"], item["continuity"]]
                    if item["era"]:
                        labels.append(item["era"])
                    st.markdown(
                        f"**[{item['citation']}] {item['source_title']}** "
                        f"· {' · '.join(labels)}"
                    )
                    st.caption(f"Corpus record: `{item['source_path']}`")
                    st.write(item["text"])
            st.session_state.setdefault("history", []).append({
                "question": marvel_question.strip(),
                "mode": "Grounded Marvel Comics + MCU Q&A",
                "answer": result["answer"],
            })
        with st.expander("🤖 Workflow agents"):
            st.write(" → ".join(result["agents"]))
            if result.get("filters"):
                st.caption(
                    "Applied filters: " + ", ".join(
                        f"{key}={value}" for key, value in result["filters"].items() if value
                    ) if any(result["filters"].values()) else "No universe or continuity filter inferred."
                )

# --- TAB 4: History ---
with tab4:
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

with st.sidebar:
    st.subheader("⚙️ Settings")

    if st.button("🔄 Rebuild Index"):
        retriever._load_all_data(force=True)
        st.success("Index rebuilt!")
    
    st.divider()
    st.markdown("**Quick Examples:**")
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

    st.divider()
    st.caption(
        "Unofficial fan project. Not affiliated with Marvel or Disney. "
        "The corpus contains original summaries, not reproduced comic pages. "
        "Generated answers may be incomplete; check important details."
    )
