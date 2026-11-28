"""Intent router: extracts era, characters, and social issue from the question."""
import re
from core.llm import LocalLLM

class Router:
    """
    S.H.I.E.L.D. Command Center: parses the user question and extracts:
    - Target era (decade)
    - Characters involved
    - Social issue being asked about
    """
    
    ERA_PATTERNS = {
        "1960s": r"196[0-9]|sixties|60s",
        "1970s": r"197[0-9]|seventies|70s",
        "1980s": r"198[0-9]|eighties|80s",
        "1990s": r"199[0-9]|nineties|90s",
        "2000s": r"200[0-9]|two thousands|00s",
    }
    
    CHARACTER_PATTERNS = {
        "Tony Stark": r"stark|iron man|tony",
        "Captain America": r"captain america|cap|steve rogers",
        "X-Men": r"x-?men|professor x|xavier|cyclops|magneto|jean grey",
        "Hulk": r"hulk|bruce banner",
        "Spider-Man": r"spider-?man|peter parker",
        "Doctor Strange": r"strange|doctor strange",
        "Wolverine": r"wolverine|logan",
        "Thor": r"thor|odinson",
        "Black Panther": r"black panther|t'challa",
    }
    
    def __init__(self, llm: LocalLLM):
        self.llm = llm
        self._scope_cache = {}
        self._parse_cache = {}

    def is_marvel_related(self, question: str) -> bool:
        """Return True only when the requested answer is about Marvel Comics/MCU."""
        if question in self._scope_cache:
            return self._scope_cache[question]
        result = self.llm.generate(
            prompt=(
                "Classify the user's request by topic. Return exactly IN_SCOPE or OUT_OF_SCOPE.\n"
                "IN_SCOPE means the requested answer is about Marvel Comics, Marvel characters, "
                "Marvel storylines/continuities, or Marvel Studios/MCU films and series. Questions "
                "about Marvel characters interacting with real-world events are also IN_SCOPE.\n"
                "OUT_OF_SCOPE means general knowledge, other franchises (including DC), or a "
                "request that merely mentions Marvel while asking for unrelated information. "
                "When uncertain, return OUT_OF_SCOPE.\n\n"
                f"User request: {question}"
            ),
            system="You are a strict topic classifier. Do not answer the user's question.",
            temperature=0.0,
        )
        in_scope = result.strip().upper() == "IN_SCOPE"
        self._scope_cache[question] = in_scope
        return in_scope
    
    def parse(self, question: str) -> dict:
        """Extract era, characters, and social issue from the question."""
        if question in self._parse_cache:
            return self._parse_cache[question].copy()
        
        # 1. Era detection (regex first, LLM fallback)
        era = self._detect_era(question)
        
        # 2. Character detection
        characters = self._detect_characters(question)
        
        # 3. Social issue (LLM extraction)
        social_issue = self._extract_social_issue(question, era, characters)
        
        parsed = {
            "era": era,
            "characters": characters,
            "social_issue": social_issue,
            "original_question": question
        }
        self._parse_cache[question] = parsed
        return parsed.copy()
    
    def _detect_era(self, question: str) -> str:
        q_lower = question.lower()
        for era, pattern in self.ERA_PATTERNS.items():
            if re.search(pattern, q_lower):
                return era
        # LLM fallback
        prompt = f"What decade is this question about? Answer with just the decade (e.g., '1960s').\nQuestion: {question}"
        result = self.llm.generate(prompt, temperature=0.0)
        for era in self.ERA_PATTERNS:
            if era in result:
                return era
        return "1960s"  # Default
    
    def _detect_characters(self, question: str) -> list[str]:
        q_lower = question.lower()
        found = []
        for char, pattern in self.CHARACTER_PATTERNS.items():
            if re.search(pattern, q_lower):
                found.append(char)
        return found if found else ["X-Men"]  # Default
    
    def _extract_social_issue(self, question: str, era: str, characters: list[str]) -> str:
        prompt = f"""Extract the social/political issue being referenced in this question.
Era: {era}
Characters: {', '.join(characters)}
Question: {question}

Answer with just the issue name (e.g., "Civil Rights", "Nuclear anxiety", "AIDS crisis")."""
        return self.llm.generate(prompt, temperature=0.0).strip()
