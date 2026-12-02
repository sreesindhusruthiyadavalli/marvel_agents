"""Small, explicit multi-agent workflow for corpus-grounded Marvel Q&A."""
from __future__ import annotations

import re
from typing import Any

from core.prompts import GROUNDED_MARVEL_QA_PROMPT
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


class MarvelQAOrchestrator:
    """Runs scope -> evidence -> answer agents in a visible, sequential workflow."""

    YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")

    def __init__(self, router: Router, retriever: TemporalRetriever, llm):
        self.scope_agent = ScopeAgent(router)
        self.evidence_agent = EvidenceAgent(retriever)
        self.answer_agent = AnswerAgent(llm)

    @classmethod
    def _requested_years(cls, question: str) -> set[int]:
        return {int(match.group()) for match in cls.YEAR_PATTERN.finditer(question)}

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
            }

        evidence, filters = self.evidence_agent.run(question, universe, continuity)
        if not evidence:
            return {
                "status": "not_covered",
                "answer": "The current Marvel corpus does not contain evidence for this question and selected filters, so I can’t answer it reliably yet.",
                "evidence": [],
                "filters": filters,
                "agents": [self.scope_agent.name, self.evidence_agent.name],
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
            }

        answer_result = self.answer_agent.run(question, evidence)
        if answer_result["status"] == "not_covered":
            return {
                "status": "not_covered",
                "answer": answer_result["answer"],
                "evidence": evidence,
                "filters": filters,
                "agents": [self.scope_agent.name, self.evidence_agent.name, self.answer_agent.name],
            }
        return {
            "status": "answered",
            "answer": answer_result["answer"],
            "evidence": evidence,
            "filters": filters,
            "agents": [self.scope_agent.name, self.evidence_agent.name, self.answer_agent.name],
        }
