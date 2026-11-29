"""Streamlit app: interactive mind map + Q&A interface."""
import streamlit as st
import json
import os
from pathlib import Path
from core.llm import create_llm
from core.retriever import TemporalRetriever
from core.router import Router
from core.reasoner import CounterfactualReasoner
from core.prompts import GENERAL_MARVEL_SYSTEM_PROMPT

st.set_page_config(page_title="Multiverse Mind Map", layout="wide")
st.title("🌌 Multiverse Mind Map")
st.caption("Marvel Comics and MCU Q&A, plus timeline-grounded counterfactuals.")

# Init (cached)
def load_streamlit_secrets():
    """Expose deployment secrets to the shared provider configuration."""
    for key in (
        "LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL",
        "GEMINI_EMBEDDING_MODEL", "GEMINI_EMBEDDING_DIMENSIONS",
        "VECTOR_BACKEND", "QDRANT_URL", "QDRANT_API_KEY", "QDRANT_COLLECTION",
    ):
        if key not in os.environ:
            try:
                value = st.secrets.get(key)
            except Exception:
                value = None
            if value is not None:
                os.environ[key] = str(value)


load_streamlit_secrets()


@st.cache_resource
def init_pipeline():
    llm = create_llm()
    retriever = TemporalRetriever(data_dir="data", llm=llm)
    router = Router(llm)
    reasoner = CounterfactualReasoner(llm, retriever)
    return llm, retriever, router, reasoner

llm, retriever, router, reasoner = init_pipeline()

# Load links for mind map
links = json.loads(Path("data/links.json").read_text())["links"]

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
    
    # Load all era data
    era_files = sorted(Path("data/eras").glob("*.json"))
    timeline_data = {}
    for f in era_files:
        data = json.loads(f.read_text())
        timeline_data[data["era"]] = data
    
    # Render as a horizontal timeline
    cols = st.columns(len(timeline_data))
    for i, (era, data) in enumerate(sorted(timeline_data.items())):
        with cols[i]:
            st.markdown(f"### {era}")
            for issue in data["social_issues"][:3]:
                st.markdown(f"- **{issue['name']}**")
            if data.get("comics_published"):
                st.markdown("**Comics:**")
                for comic in data["comics_published"][:3]:
                    st.markdown(f"- {comic}")

    # Character era browser
    st.subheader("Character-Era Profiles")
    char_files = sorted(Path("data/characters").glob("*.json"))
    char_names = sorted(set(
        json.loads(f.read_text())["entity"] for f in char_files
    ))
    
    selected_char = st.selectbox("Character", char_names)
    if selected_char:
        matching = [
            json.loads(f.read_text()) for f in char_files
            if json.loads(f.read_text())["entity"] == selected_char
        ]
        for profile in matching:
            with st.expander(f"**{profile['entity']} — {profile['era']}**"):
                p = profile.get("personality", {})
                if "traits" in p:
                    st.write("**Traits:** " + ", ".join(p["traits"][:4]))
                if "speech_patterns" in p:
                    st.write("**Speech:** " + ", ".join(p["speech_patterns"][:3]))
                st.write(f"**Political lens:** {profile.get('political_lens', 'N/A')}")
                st.write(f"**Cannot do:** " + ", ".join(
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
    if st.button("🔎 Ask Marvel", disabled=not marvel_question.strip(), key="ask_marvel"):
        with st.spinner("Checking the topic..."):
            in_scope = router.is_marvel_related(marvel_question.strip())
        if not in_scope:
            st.info("I can answer questions about Marvel Comics and the MCU. Try asking about a Marvel character, storyline, comic, film, or series.")
        else:
            with st.spinner("Thinking..."):
                answer = llm.generate(
                    prompt=marvel_question.strip(),
                    system=GENERAL_MARVEL_SYSTEM_PROMPT,
                    temperature=0.3,
                )
            st.markdown("### Answer")
            st.markdown(answer)
            st.session_state.setdefault("history", []).append({
                "question": marvel_question.strip(),
                "mode": "Marvel Comics + MCU Q&A",
                "answer": answer,
            })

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
        "How would 1963 Professor X frame mutant registration?",
        "How would 1964 Stark respond to a Super-Human Registration Act?",
        "How would 1986 X-Men respond to the AIDS crisis?",
        "How would 1965 Cap respond to the military using Hulk as a weapon?",
    ]
    for ex in examples:
        if st.button(ex[:40] + "...", key=ex[:20]):
            st.session_state["example_question"] = ex   
