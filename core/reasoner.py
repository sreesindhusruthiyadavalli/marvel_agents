"""Counterfactual reasoner: builds the grounded prompt and generates the answer."""
import json

from core.llm import LocalLLM
from core.retriever import TemporalRetriever

class CounterfactualReasoner:
    """
    Takes the parsed question + retrieved context and generates
    a grounded, era-appropriate counterfactual answer.
    """
    
    SYSTEM_PROMPT = """You are a Marvel comics scholar who specializes in counterfactual analysis.
You answer questions about how Marvel characters WOULD have responded to real-world social issues
in the era they were active.

RULES:
1. You MUST stay in character for the era. No anachronisms.
2. You MUST ground your answer in the provided comic context.
3. You MUST use the social context provided — do not invent historical events.
4. If you are uncertain, say so. Do not hallucinate.
5. Frame the answer through the character's OWN worldview and vocabulary.
6. Cite specific comic issues only when the supplied context names them. If the context gives only a range, cite the range and do not narrow it to a single issue.
7. Mark inferences with [INFERRED] and grounded facts with [GROUNDED: source]. Use [GROUNDED: ...] only when the supplied context directly supports the claim.
8. Never invent an issue number, date, quotation, or event to make the answer sound more specific.
"""
    
    def __init__(self, llm: LocalLLM, retriever: TemporalRetriever):
        self.llm = llm
        self.retriever = retriever
    
    def reason(self, parsed: dict) -> dict:
        """
        Generate a counterfactual answer.
        
        Returns:
            {
                "answer": str,
                "grounding": list of sources,
                "characters": list,
                "era": str,
                "confidence": str
            }
        """
        era = parsed["era"]
        characters = parsed["characters"]
        social_issue = parsed["social_issue"]
        question = parsed["original_question"]
        
        # 1. Retrieve context (temporally gated)
        # Embed both retrieval queries together, reducing local inference calls.
        context_chunks, era_context = self.retriever.retrieve_batch(
            [
                f"{characters[0]} {social_issue} {era}",
                f"{social_issue} social context",
            ],
            era=era,
            top_k=5,
        )
        
        # 2. Get character profiles (all named characters, not only the first)
        profiles = []
        for character in characters:
            profile = self.retriever.get_character_profile(character, era)
            profile_text = (
                profile if isinstance(profile, str)
                else json.dumps(profile, indent=2, ensure_ascii=False)
            )
            profiles.append(f"--- {character} ---\n{profile_text}")
        char_profile = "\n\n".join(profiles)
        
        era_context = era_context[:3]
        
        # 4. Build the prompt
        prompt = self._build_prompt(
            question=question,
            era=era,
            characters=characters,
            social_issue=social_issue,
            char_profile=char_profile,
            context_chunks=context_chunks,
            era_context=era_context
        )
        
        # 5. Generate
        answer = self.llm.generate(
            prompt=prompt,
            system=self.SYSTEM_PROMPT,
            temperature=0.7
        )
        
        # 6. Extract grounding markers
        grounding = self._extract_grounding(answer)
        
        return {
            "answer": answer,
            "grounding": grounding,
            "characters": characters,
            "era": era,
            "social_issue": social_issue,
            "context_used": [c["metadata"]["entity"] for c in context_chunks]
        }
    
    def _build_prompt(self, **kwargs) -> str:
        char_profile_text = (
            kwargs["char_profile"] if isinstance(kwargs["char_profile"], str)
            else str(kwargs["char_profile"])
        )
        
        context_text = "\n\n".join(
            f"[{c['metadata']['type'].upper()}] {c['text']}"
            for c in kwargs["context_chunks"]
        )
        
        era_text = "\n\n".join(
            f"[ERA CONTEXT] {c['text']}"
            for c in kwargs["era_context"]
        )
        
        return f"""QUESTION: {kwargs['question']}

ERA: {kwargs['era']}
CHARACTERS: {', '.join(kwargs['characters'])}
SOCIAL ISSUE: {kwargs['social_issue']}

--- CHARACTER PROFILE (GROUNDED) ---
{char_profile_text}

--- RETRIEVED COMIC CONTEXT ---
{context_text}

--- SOCIAL/HISTORICAL CONTEXT ---
{era_text}

--- INSTRUCTIONS ---
1. Answer as if you are analyzing this from a comics scholar's perspective.
2. For each character, explain how THEY would respond, using THEIR vocabulary and worldview.
3. Ground every claim in the provided context. Mark [GROUNDED: source] or [INFERRED].
4. Do NOT use any language, technology, or political framework that didn't exist in {kwargs['era']}.
5. If the characters would disagree with each other, show that disagreement.
6. End with a "Multiverse Note" — one sentence connecting this to a broader comic theme.
"""
    
    def _extract_grounding(self, answer: str) -> list[str]:
        """Extract [GROUNDED: ...] and [INFERRED] markers."""
        import re
        grounded = re.findall(r'\[GROUNDED: ([^\]]+)\]', answer)
        inferred = re.findall(r'\[INFERRED\]', answer)
        return {
            "grounded": grounded,
            "inferred_count": len(inferred)
        }
