"""Intent router: extracts era, characters, and social issue from the question."""
from __future__ import annotations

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
        "2010s": r"201[0-9]|twenty-tens|twenty tens",
        "2020s": r"202[0-9]|twenty-twenties|twenty twenties",
    }
    
    CHARACTER_PATTERNS = {
        "Tony Stark": r"\b(?:tony stark|iron man|tony)\b",
        "Captain America": r"\b(?:captain america|steve rogers|cap)\b",
        "X-Men": r"\b(?:x-?men|professor x|xavier|cyclops|magneto)\b",
        "Hulk": r"(?<!-)\b(?:hulk|bruce banner)\b",
        "Spider-Man": r"\b(?:spider-?man|peter parker)\b",
        "Doctor Strange": r"\b(?:doctor strange|dr\.? strange|stephen strange)\b",
        "Wolverine": r"\b(?:wolverine|logan)\b",
        "Thor": r"\b(?:thor|odinson)\b",
        "Loki": r"\b(?:loki|loki laufeyson)\b",
        "Black Panther": r"\b(?:black panther|t'challa)\b",
        "Wasp": r"\b(?:wasp|janet van dyne)\b",
        "Invisible Woman": r"\b(?:invisible woman|sue storm|susan storm)\b",
        "Jean Grey": r"\b(?:jean grey|marvel girl)\b",
        "Scarlet Witch": r"\b(?:scarlet witch|wanda maximoff)\b",
        "Black Widow": r"\b(?:black widow|natasha romanoff)\b",
        "Storm": r"\b(?:storm|ororo munroe)\b",
        "Carol Danvers": r"\b(?:carol danvers|captain marvel)\b",
        "Ms. Marvel": r"\bms\.? marvel\b",
        "Valkyrie": r"\b(?:valkyrie|brunnhilde)\b",
        "She-Hulk": r"\b(?:she-hulk|jennifer walters)\b",
        "Kitty Pryde": r"\b(?:kitty pryde|shadowcat)\b",
        "Rogue": r"\brogue\b",
        "Monica Rambeau": r"\bmonica rambeau\b",
        "Okoye": r"\bokoye\b",
        "Shuri": r"\bshuri\b",
        "Hope van Dyne": r"\bhope van dyne\b",
        "Kamala Khan": r"\bkamala khan\b",
        "Pepper Potts": r"\b(?:pepper potts|rescue)\b",
        "Peggy Carter": r"\b(?:peggy carter|agent carter)\b",
        "Jane Foster": r"\bjane foster\b",
        "Mary Jane Watson": r"\b(?:mary jane watson|mary jane)\b",
        "MJ": r"\bmj\b",
        "Gwen Stacy": r"\b(?:gwen stacy|spider-gwen)\b",
        "Betty Ross": r"\bbetty ross\b",
        "Darcy Lewis": r"\bdarcy lewis\b",
        "Nakia": r"\bnakia\b",
        "Happy Hogan": r"\bhappy hogan\b",
        "Wong": r"\bwong\b",
    }
    
    def __init__(self, llm: LocalLLM):
        self.llm = llm
        self._scope_cache = {}
        self._parse_cache = {}

    MARVEL_CUES = re.compile(
        r"\b(?:marvel|mcu|avengers|x-?men|mutants?|comics?|earth-\d+|asgard|wakanda|kree|skrull)\b",
        re.IGNORECASE,
    )

    def _mentions_known_character(self, question: str) -> bool:
        q_lower = question.lower()
        return any(
            re.search(pattern, q_lower)
            for pattern in self.CHARACTER_PATTERNS.values()
        )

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
        # The classifier can be overly conservative on compound questions such
        # as "comics vs. MCU in 1965". A known Marvel character plus an
        # explicit Marvel cue is enough to keep the request in scope; the
        # grounded workflow will still refuse when the corpus cannot answer.
        if (
            not in_scope
            and self.MARVEL_CUES.search(question)
            and self._mentions_known_character(question)
        ):
            in_scope = True
        self._scope_cache[question] = in_scope
        return in_scope
    
    def parse(self, question: str) -> dict:
        """Extract era, characters, and social issue from the question."""
        if question in self._parse_cache:
            return self._parse_cache[question].copy()
        
        # 1. Era detection (regex first, LLM fallback)
        era = self._detect_era(question)
        
        # 2. Character detection
        characters = self._detect_characters(question, era)
        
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
    
    def _detect_characters(self, question: str, era: str | None = None) -> list[str]:
        q_lower = question.lower()
        found = []
        for char, pattern in self.CHARACTER_PATTERNS.items():
            if re.search(pattern, q_lower):
                found.append(char)
        # In the 1980s comics, "Captain Marvel" is Monica Rambeau, not Carol Danvers.
        if (
            era == "1980s"
            and "Carol Danvers" in found
            and "captain marvel" in q_lower
            and "carol" not in q_lower
            and "danvers" not in q_lower
        ):
            found = ["Monica Rambeau" if char == "Carol Danvers" else char for char in found]
        return found if found else ["X-Men"]  # Default
    
    def _extract_social_issue(self, question: str, era: str, characters: list[str]) -> str:
        prompt = f"""Extract the social/political issue being referenced in this question.
Era: {era}
Characters: {', '.join(characters)}
Question: {question}

Answer with just the issue name (e.g., "Civil Rights", "Nuclear anxiety", "AIDS crisis")."""
        return self.llm.generate(prompt, temperature=0.0).strip()
