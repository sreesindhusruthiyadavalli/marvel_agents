"""Small, explicit multi-agent workflow for corpus-grounded Marvel Q&A."""
from __future__ import annotations

import re
from typing import Any

from core.prompts import COMPARISON_MARVEL_QA_PROMPT, GROUNDED_MARVEL_QA_PROMPT
from core.retriever import TemporalRetriever
from core.router import Router


class ScopeAgent:
    """Reject requests outside Marvel Comics and the MCU."""

    name = "Scope Agent"

    def __init__(self, router: Router):
        self.router = router

    def run(self, question: str) -> bool:
        return self.router.is_marvel_related(question)


class EvidenceAgent:
    """Infer explicit corpus filters, retrieve records, and attach citation IDs."""

    name = "Evidence Agent"
    CONTINUITY_PATTERNS = (
        (r"\b(?:earth\s*[- ]?\s*616|616\s+continuity)\b", "earth-616"),
        (r"\b(?:earth\s*[- ]?\s*1610|ultimate\s+(?:universe|comics))\b", "earth-1610"),
    )

    def __init__(self, retriever: TemporalRetriever, top_k: int = 6):
        self.retriever = retriever
        self.top_k = top_k

    @classmethod
    def infer_filters(
        cls,
        question: str,
        universe: str | None = None,
        continuity: str | None = None,
    ) -> dict[str, str | None]:
        q = question.lower()
        if universe is None:
            asks_mcu = bool(re.search(
                r"\b(?:mcu|marvel cinematic universe|films?|movies?|disney\+|tv series)\b", q
            ))
            asks_comics = bool(re.search(r"\b(?:comics?|comic books?|issues?|runs?)\b", q))
            if asks_mcu != asks_comics:
                universe = "mcu" if asks_mcu else "comics"
        if continuity is None:
            for pattern, value in cls.CONTINUITY_PATTERNS:
                if re.search(pattern, q):
                    continuity = value
                    break
        return {
            "universe": universe.lower() if universe else None,
            "continuity": continuity.strip().lower() if continuity else None,
        }

    def run(
        self,
        question: str,
        universe: str | None = None,
        continuity: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        filters = self.infer_filters(question, universe, continuity)
        records = self.retriever.search(
            question,
            top_k=self.top_k,
            universe=filters["universe"],
            continuity=filters["continuity"],
        )
        evidence = []
        for index, record in enumerate(records, start=1):
            metadata = record.get("metadata") or {}
            evidence.append({
                "citation": f"S{index}",
                "text": record.get("text", ""),
                "distance": record.get("distance"),
                "entity": metadata.get("entity", ""),
                "source_title": metadata.get("source_title") or metadata.get("entity", "Corpus record"),
                "source_type": metadata.get("source_type") or metadata.get("type", "record"),
                "source_path": metadata.get("source_path", ""),
                "universe": metadata.get("universe", "unspecified"),
                "continuity": metadata.get("continuity", "unspecified"),
                "era": metadata.get("era", ""),
                "era_start": metadata.get("era_start", 0),
                "era_end": metadata.get("era_end", 9999),
            })
        return evidence, filters


class AnswerAgent:
    """Synthesize a short response using only the evidence supplied."""

    name = "Answer Agent"

    def __init__(self, llm):
        self.llm = llm

    def run(self, question: str, evidence: list[dict[str, Any]]) -> dict[str, str]:
        evidence_text = "\n\n".join(
            f"[{item['citation']}] Universe: {item['universe']}; "
            f"continuity: {item['continuity']}; era: {item['era'] or 'unspecified'}; "
            f"source: {item['source_title']} ({item['source_path']})\n"
            f"Record text: {item['text']}"
            for item in evidence
        )
        response = self.llm.generate(
            prompt=(
                f"USER QUESTION:\n{question}\n\n"
                f"RETRIEVED CORPUS EVIDENCE:\n{evidence_text}"
            ),
            system=GROUNDED_MARVEL_QA_PROMPT,
            temperature=0.1,
        ).strip()
        coverage_match = re.search(
            r"^\s*COVERAGE:\s*(SUPPORTED|NOT_COVERED)[ \t]*(?:\r?\n|$)",
            response,
            flags=re.IGNORECASE,
        )
        if not coverage_match:
            return {
                "status": "not_covered",
                "answer": "The answer could not be verified against the retrieved corpus records, so I’m withholding a factual response.",
            }
        answer = response[coverage_match.end():].strip()
        if coverage_match.group(1).upper() != "SUPPORTED" or not answer:
            return {
                "status": "not_covered",
                "answer": answer or "The retrieved records do not provide enough evidence to answer reliably.",
            }
        valid_citations = {item["citation"] for item in evidence}
        used_citations = set(re.findall(r"\[(S\d+)\]", answer))
        if not used_citations or not used_citations.issubset(valid_citations):
            return {
                "status": "not_covered",
                "answer": "The generated answer did not include verifiable citations to the retrieved records, so I’m withholding it.",
            }
        return {"status": "answered", "answer": answer}


class ComparisonAnswerAgent:
    """Synthesize a side-by-side comics/MCU answer from separately retrieved evidence."""

    name = "Comparison Agent"

    def __init__(self, llm):
        self.llm = llm

    @staticmethod
    def _format_evidence(evidence: list[dict[str, Any]], universe: str) -> str:
        return "\n\n".join(
            f"[{item['citation']}] Universe: {universe}; "
            f"continuity: {item['continuity']}; era: {item['era'] or 'unspecified'}; "
            f"source: {item['source_title']} ({item['source_path']})\n"
            f"Record text: {item['text']}"
            for item in evidence
        )

    def run(
        self,
        question: str,
        comics_evidence: list[dict[str, Any]],
        mcu_evidence: list[dict[str, Any]],
    ) -> dict[str, str]:
        response = self.llm.generate(
            prompt=(
                f"USER QUESTION:\n{question}\n\n"
                f"RETRIEVED COMICS EVIDENCE:\n"
                f"{self._format_evidence(comics_evidence, 'comics')}\n\n"
                f"RETRIEVED MCU EVIDENCE:\n"
                f"{self._format_evidence(mcu_evidence, 'mcu')}"
            ),
            system=COMPARISON_MARVEL_QA_PROMPT,
            temperature=0.1,
        ).strip()
        coverage_match = re.search(
            r"^\s*COVERAGE:\s*(SUPPORTED|NOT_COVERED)[ \t]*(?:\r?\n|$)",
            response,
            flags=re.IGNORECASE,
        )
        if not coverage_match:
            return {
                "status": "not_covered",
                "answer": "The comparison could not be verified against the retrieved corpus records, so I’m withholding a factual response.",
            }
        answer = response[coverage_match.end():].strip()
        if coverage_match.group(1).upper() != "SUPPORTED" or not answer:
            return {
                "status": "not_covered",
                "answer": answer or "The retrieved records do not provide enough evidence to compare both universes reliably.",
            }

        valid_citations = {
            item["citation"] for item in comics_evidence + mcu_evidence
        }
        used_citations = set(re.findall(r"\[([CM]\d+)\]", answer))
        if not used_citations or not used_citations.issubset(valid_citations):
            return {
                "status": "not_covered",
                "answer": "The generated comparison did not include verifiable citations to the retrieved records, so I’m withholding it.",
            }
        if not any(citation.startswith("C") for citation in used_citations):
            return {
                "status": "not_covered",
                "answer": "The comparison did not cite a comics record, so I’m withholding it.",
            }
        if not any(citation.startswith("M") for citation in used_citations):
            return {
                "status": "not_covered",
                "answer": "The comparison did not cite an MCU record, so I’m withholding it.",
            }
        return {"status": "answered", "answer": answer}


class MarvelQAOrchestrator:
    """Runs scope -> evidence -> answer agents in a visible, sequential workflow."""

    YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")

    DEFAULT_FOLLOWUPS = (
        "Who is Storm in Marvel comics?",
        "What is Pepper Potts' role in the MCU?",
        "What is the Dark Phoenix Saga about?",
        "Who is Kamala Khan in the MCU?",
        "How is Pepper Potts different in the comics and the MCU?",
    )

    def __init__(self, router: Router, retriever: TemporalRetriever, llm):
        self.scope_agent = ScopeAgent(router)
        self.evidence_agent = EvidenceAgent(retriever)
        self.answer_agent = AnswerAgent(llm)
        self.comparison_agent = ComparisonAnswerAgent(llm)

    @classmethod
    def _requested_years(cls, question: str) -> set[int]:
        return {int(match.group()) for match in cls.YEAR_PATTERN.finditer(question)}

    QUESTION_STOPWORDS = {
        "the", "and", "are", "how", "what", "who", "why", "when", "where",
        "does", "did", "is", "in", "on", "of", "to", "for", "with", "between",
        "different", "differ", "compare", "comparison", "comics", "comic", "mcu",
        "cinematic", "universe", "film", "films", "movie", "movies", "character",
        "characters", "role", "story", "about", "same", "both", "their", "they",
        "this", "that", "from", "was", "were", "has", "have", "had", "can",
    }

    @staticmethod
    def _label_evidence(
        evidence: list[dict[str, Any]], prefix: str
    ) -> list[dict[str, Any]]:
        return [
            {**item, "citation": f"{prefix}{index}"}
            for index, item in enumerate(evidence, start=1)
        ]

    @classmethod
    def _question_terms(cls, question: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", question.lower())
            if len(token) > 2 and token not in cls.QUESTION_STOPWORDS
        }

    @classmethod
    def _select_comparison_evidence(
        cls,
        question: str,
        evidence: list[dict[str, Any]],
        limit: int = 2,
    ) -> list[dict[str, Any]]:
        """Keep the records whose title actually names the question's subject.

        Vector search returns related neighbours; comparison answers work best
        with a small, focused set per universe rather than a long noisy list.
        Matching only the entity/source title avoids treating an incidental
        mention inside a record's body (or tags) as evidence for that subject.
        """
        terms = cls._question_terms(question)
        if not terms or not evidence:
            return evidence[:limit]
        scored = []
        for index, item in enumerate(evidence):
            # Era records are context, not subject evidence; their fallback
            # "entity" is a long list of comics and can cause false matches.
            if item.get("source_type") == "era":
                continue
            haystack = " ".join(
                str(item.get(field, ""))
                for field in ("entity", "source_title")
            ).lower()
            score = sum(
                1 for term in terms
                if re.search(rf"\b{re.escape(term)}\b", haystack)
            )
            scored.append((score, -index, item))
        if not scored:
            return []
        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        best_score = scored[0][0]
        if best_score == 0:
            # No record mentions the question's subject. Treat the side as
            # missing instead of handing unrelated neighbours to the model.
            return []
        return [
            item for score, _, item in scored if score == best_score
        ][:limit]

    @classmethod
    def _suggest_followups(
        cls,
        question: str,
        evidence: list[dict[str, Any]],
        limit: int = 3,
    ) -> list[str]:
        """Offer useful next questions instead of leaving a coverage gap as a dead end."""
        suggestions: list[str] = []
        seen = {question.strip().lower()}
        for item in evidence:
            source_type = item.get("source_type")
            title = item.get("entity") or item.get("source_title")
            universe = item.get("universe")
            era = item.get("era")
            candidate = None
            if source_type == "character" and title:
                if universe == "comics":
                    suffix = " in Marvel comics"
                elif universe == "mcu":
                    suffix = " in the MCU"
                else:
                    suffix = ""
                candidate = f"Who is {title}{suffix}?"
            elif source_type == "arc" and title:
                candidate = f"What is {title} about?"
            elif source_type == "era" and era:
                candidate = f"What social issues shaped the {era}?"
            if candidate and candidate.lower() not in seen:
                suggestions.append(candidate)
                seen.add(candidate.lower())
            if len(suggestions) >= limit:
                return suggestions[:limit]
        for default in cls.DEFAULT_FOLLOWUPS:
            if len(suggestions) >= limit:
                break
            if default.lower() not in seen:
                suggestions.append(default)
                seen.add(default.lower())
        return suggestions[:limit]

    @staticmethod
    def _year_is_covered(years: set[int], evidence: list[dict[str, Any]]) -> bool:
        """Return True when a character or arc record covers at least one named year."""
        if not years:
            return True
        for item in evidence:
            if item.get("source_type") not in {"character", "arc"}:
                continue
            start = int(item.get("era_start") or 0)
            end = int(item.get("era_end") or 9999)
            if any(start <= year <= end for year in years):
                return True
        return False

    def ask(
        self,
        question: str,
        universe: str | None = None,
        continuity: str | None = None,
    ) -> dict[str, Any]:
        if not self.scope_agent.run(question):
            return {
                "status": "out_of_scope",
                "answer": "I can answer questions about Marvel Comics and the MCU. Try asking about a Marvel character, storyline, comic, film, or series.",
                "evidence": [],
                "filters": {},
                "agents": [self.scope_agent.name],
                "suggestions": self._suggest_followups(question, []),
            }

        evidence, filters = self.evidence_agent.run(question, universe, continuity)
        if not evidence:
            return {
                "status": "not_covered",
                "answer": "The current Marvel corpus does not contain evidence for this question and selected filters, so I can’t answer it reliably yet.",
                "evidence": [],
                "filters": filters,
                "agents": [self.scope_agent.name, self.evidence_agent.name],
                "suggestions": self._suggest_followups(question, []),
            }

        years = self._requested_years(question)
        if not self._year_is_covered(years, evidence):
            named = ", ".join(str(year) for year in sorted(years))
            return {
                "status": "not_covered",
                "answer": (
                    f"The current corpus does not contain a character or arc record covering "
                    f"{named}, so it cannot answer that part of the question reliably. "
                    "It will not substitute a nearby era's roster or status."
                ),
                "evidence": evidence,
                "filters": filters,
                "agents": [self.scope_agent.name, self.evidence_agent.name],
                "suggestions": self._suggest_followups(question, evidence),
            }

        answer_result = self.answer_agent.run(question, evidence)
        if answer_result["status"] == "not_covered":
            return {
                "status": "not_covered",
                "answer": answer_result["answer"],
                "evidence": evidence,
                "filters": filters,
                "agents": [self.scope_agent.name, self.evidence_agent.name, self.answer_agent.name],
                "suggestions": self._suggest_followups(question, evidence),
            }
        return {
            "status": "answered",
            "answer": answer_result["answer"],
            "evidence": evidence,
            "filters": filters,
            "agents": [self.scope_agent.name, self.evidence_agent.name, self.answer_agent.name],
        }

    def compare(
        self,
        question: str,
        continuity: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve comics and MCU evidence separately, then compare them."""
        if not self.scope_agent.run(question):
            return {
                "status": "out_of_scope",
                "answer": "I can answer questions about Marvel Comics and the MCU. Try asking about a Marvel character, storyline, comic, film, or series.",
                "comics_evidence": [],
                "mcu_evidence": [],
                "filters": {},
                "agents": [self.scope_agent.name],
                "suggestions": self._suggest_followups(question, []),
            }

        comics_evidence, comics_filters = self.evidence_agent.run(
            question, universe="comics", continuity=continuity
        )
        mcu_evidence, mcu_filters = self.evidence_agent.run(
            question, universe="mcu", continuity=continuity
        )
        comics_evidence = self._select_comparison_evidence(
            question, comics_evidence
        )
        mcu_evidence = self._select_comparison_evidence(question, mcu_evidence)
        comics_evidence = self._label_evidence(comics_evidence, "C")
        mcu_evidence = self._label_evidence(mcu_evidence, "M")
        filters = {"comics": comics_filters, "mcu": mcu_filters}
        agents = [self.scope_agent.name, self.evidence_agent.name]
        combined_evidence = comics_evidence + mcu_evidence

        if not combined_evidence:
            return {
                "status": "not_covered",
                "answer": (
                    "The current corpus does not contain evidence for either the comics "
                    "or MCU side of this comparison."
                ),
                "comics_evidence": [],
                "mcu_evidence": [],
                "filters": filters,
                "agents": agents,
                "suggestions": self._suggest_followups(question, []),
            }

        years = self._requested_years(question)
        if not (
            self._year_is_covered(years, comics_evidence)
            and self._year_is_covered(years, mcu_evidence)
        ):
            named = ", ".join(str(year) for year in sorted(years))
            return {
                "status": "not_covered",
                "answer": (
                    f"The current corpus does not contain a character or arc record covering "
                    f"{named} on both sides, so it cannot answer that part of the question "
                    "reliably. It will not substitute a nearby era's roster or status."
                ),
                "comics_evidence": comics_evidence,
                "mcu_evidence": mcu_evidence,
                "filters": filters,
                "agents": agents,
                "suggestions": self._suggest_followups(question, combined_evidence),
            }

        if not comics_evidence or not mcu_evidence:
            missing = "comics" if not comics_evidence else "MCU"
            present = "MCU" if not comics_evidence else "comics"
            return {
                "status": "partial",
                "answer": (
                    f"The current corpus has {present} evidence for this question but no "
                    f"{missing} evidence. I can show the {present} side, but I won’t fill "
                    f"the {missing} side from model memory."
                ),
                "comics_evidence": comics_evidence,
                "mcu_evidence": mcu_evidence,
                "filters": filters,
                "agents": agents,
                "suggestions": self._suggest_followups(question, combined_evidence),
            }

        answer_result = self.comparison_agent.run(
            question, comics_evidence, mcu_evidence
        )
        if answer_result["status"] == "not_covered":
            return {
                "status": "not_covered",
                "answer": answer_result["answer"],
                "comics_evidence": comics_evidence,
                "mcu_evidence": mcu_evidence,
                "filters": filters,
                "agents": agents + [self.comparison_agent.name],
                "suggestions": self._suggest_followups(question, combined_evidence),
            }
        return {
            "status": "answered",
            "answer": answer_result["answer"],
            "comics_evidence": comics_evidence,
            "mcu_evidence": mcu_evidence,
            "filters": filters,
            "agents": agents + [self.comparison_agent.name],
        }
