"""CLI: ask a question, get a grounded counterfactual answer."""
import json
from core.llm import LocalLLM
from core.retriever import TemporalRetriever
from core.router import Router
from core.reasoner import CounterfactualReasoner

def main():
    llm = LocalLLM(model="qwen3:8b")
    retriever = TemporalRetriever(data_dir="data")
    router = Router(llm)
    reasoner = CounterfactualReasoner(llm, retriever)
    
    print("=" * 60)
    print("  MULTIVERSE MIND MAP — Marvel Counterfactual Engine")
    print("  (Local, free, no API keys needed)")
    print("=" * 60)
    print()
    
    while True:
        question = input("\n🔍 Ask (or 'quit'): ").strip()
        if question.lower() in ("quit", "q", "exit"):
            break
        if not question:
            continue
        
        # Route
        print("\n⚙️  Routing...")
        parsed = router.parse(question)
        print(f"   Era: {parsed['era']}")
        print(f"   Characters: {', '.join(parsed['characters'])}")
        print(f"   Social issue: {parsed['social_issue']}")
        
        # Reason
        print("\n🧠 Reasoning (30-90s on local LLM)...")
        result = reasoner.reason(parsed)
        
        # Display
        print("\n" + "─" * 60)
        print(result["answer"])
        print("─" * 60)
        
        # Grounding
        grounding = result["grounding"]
        if grounding["grounded"]:
            print(f"\n📚 Grounded in: {', '.join(grounding['grounded'])}")
        if grounding["inferred_count"]:
            print(f"⚠️  {grounding['inferred_count']} inferences marked")
        print(f"🔗 Context used: {', '.join(result['context_used'])}")

if __name__ == "__main__":
    main()