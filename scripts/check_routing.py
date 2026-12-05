"""Fast, model-free regression checks for routing and profile lookup.

Run from the repository root:

    python scripts/check_routing.py

This does not call Ollama or build a vector index. It checks the regex routing
fields and the era/alias resolution used by direct character-profile lookup.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.agents import EvidenceAgent
from core.retriever import TemporalRetriever
from core.router import Router


class StubLLM:
    """Minimal stand-in so routing can run without a model server."""

    def generate(self, *args, **kwargs) -> str:
        return "unspecified issue"


class StubRetriever:
    data_dir = ROOT / "data"


def check_routes() -> list[str]:
    failures = []
    router = Router(StubLLM())
    cases = json.loads((ROOT / "extraction/evals/routing_cases.json").read_text())
    for case in cases:
        expected = case.get("expected_route")
        if not expected:
            continue
        era = router._detect_era(case["question"])
        characters = router._detect_characters(case["question"], era)
        if era != expected["era"] or characters != expected["characters"]:
            failures.append(
                f"{case['id']}: got era={era!r} characters={characters!r}; "
                f"expected era={expected['era']!r} characters={expected['characters']!r}"
            )
    return failures


def check_profile_lookup() -> list[str]:
    checks = [
        ("Ms. Marvel", "1970s", "carol_danvers_1970s.json"),
        ("Ms. Marvel", "2020s", "kamala_khan_2020s.json"),
        ("Captain Marvel", "1980s", "monica_rambeau_1980s.json"),
        ("Captain Marvel", "2010s", "carol_danvers_2010s.json"),
        ("Wasp", "1960s", "wasp_1960s.json"),
        ("Wasp", "2010s", "hope_van_dyne_2010s.json"),
        ("MJ", "1960s", "mary_jane_watson_1960s.json"),
        ("MJ", "2010s", "mj_2010s.json"),
        ("Mary Jane Watson", "2010s", "mj_2010s.json"),
        ("She-Hulk", "1980s", "she_hulk_1980s.json"),
        ("Pepper Potts", "2010s", "pepper_potts_2010s.json"),
        ("X-Men", "1963-1969", "xmen_1960s.json"),
        ("Thor", "1960s", "thor_1960s.json"),
        ("Loki", "1960s", "loki_1960s.json"),
        ("Spider-Man", "1960s", "spider_man_1960s.json"),
        ("Wolverine", "1970s", "wolverine_1970s.json"),
        ("Black Panther", "1960s", "black_panther_1960s.json"),
        ("Doctor Strange", "1960s", "doctor_strange_1960s.json"),
        ("Magneto", "1960s", "magneto_1960s.json"),
        ("Thor", "2010s", "thor_2010s.json"),
        ("Spider-Man", "2010s", "spider_man_2010s.json"),
        ("Black Panther", "2010s", "black_panther_2010s.json"),
        ("Doctor Strange", "2010s", "doctor_strange_2010s.json"),
        ("Loki", "2010s", "loki_2010s.json"),
        ("Wolverine", "2024", "wolverine_2020s.json"),
    ]
    failures = []
    for character, era, expected in checks:
        actual = TemporalRetriever._character_filename(
            StubRetriever(), character, era
        ).name
        if actual != expected:
            failures.append(
                f"profile lookup {character!r} in {era!r}: got {actual!r}; expected {expected!r}"
            )
    return failures


def check_filter_inference() -> list[str]:
    checks = [
        ("What is Pepper Potts' role in the MCU?", None, None, {"universe": "mcu", "continuity": None}),
        ("Who is Storm in Marvel comics?", None, None, {"universe": "comics", "continuity": None}),
        ("Who is Storm on Earth-616?", None, None, {"universe": None, "continuity": "earth-616"}),
        ("Who is Storm?", "mcu", None, {"universe": "mcu", "continuity": None}),
        ("Who is Storm?", None, "Earth-616", {"universe": None, "continuity": "earth-616"}),
    ]
    failures = []
    for question, universe, continuity, expected in checks:
        actual = EvidenceAgent.infer_filters(question, universe, continuity)
        if actual != expected:
            failures.append(
                f"filter inference {question!r}: got {actual!r}; expected {expected!r}"
            )
    return failures


def main() -> int:
    failures = check_routes() + check_profile_lookup() + check_filter_inference()
    if failures:
        print("Routing checks failed:\n")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Routing checks passed.")
    print("  - routing cases: all expected era/character fields match")
    print("  - profile lookup: all era/alias mappings resolve")
    print("  - evidence filters: universe/continuity inference and overrides match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
