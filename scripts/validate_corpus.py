"""Validate the curated JSON corpus before indexing or deploying.

Run from the repository root:

    python scripts/validate_corpus.py

The script exits non-zero when a required field is missing or a record cannot be
parsed. It is intentionally dependency-free so it can run in CI before the
embedding model is available.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ERA_RE = re.compile(r"^\d{4}(?:-\d{4})?$")


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.relative_to(ROOT)} is not valid JSON: {exc}") from exc


def check_era(value: str, path: Path, errors: list[str]) -> None:
    if not isinstance(value, str) or not ERA_RE.match(value):
        errors.append(f"{path.relative_to(ROOT)}: era must look like YYYY or YYYY-YYYY, got {value!r}")
        return
    if "-" in value:
        start, end = (int(part) for part in value.split("-"))
        if start > end:
            errors.append(f"{path.relative_to(ROOT)}: era start {start} is after end {end}")


def validate_characters(errors: list[str]) -> Counter:
    counts: Counter = Counter()
    seen: set[tuple[str, str, str]] = set()
    required = ("entity", "era", "first_appearance", "key_issues", "universe", "continuity")
    for path in sorted((DATA / "characters").glob("*.json")):
        data = load(path)
        for field in required:
            if not data.get(field):
                errors.append(f"{path.relative_to(ROOT)}: missing required field {field!r}")
        check_era(data.get("era", ""), path, errors)
        if not data.get("personality") and not data.get("members"):
            errors.append(f"{path.relative_to(ROOT)}: needs a personality object or team members")
        if not data.get("political_lens"):
            errors.append(f"{path.relative_to(ROOT)}: missing political_lens")
        if not (data.get("what_he_cannot_do") or data.get("what_they_cannot_do")):
            errors.append(f"{path.relative_to(ROOT)}: missing cannot-do boundaries")
        key = (
            str(data.get("entity", "")).strip().lower(),
            str(data.get("era", "")).strip(),
            str(data.get("universe", "comics")).strip().lower(),
        )
        if key in seen:
            errors.append(f"{path.relative_to(ROOT)}: duplicate entity/era/universe {key}")
        seen.add(key)
        counts[data.get("role", "hero")] += 1
        counts[f"gender:{data.get('gender', 'unspecified')}"] += 1
        counts[f"universe:{data.get('universe', 'comics')}"] += 1
    return counts


def validate_eras(errors: list[str]) -> int:
    count = 0
    for path in sorted((DATA / "eras").glob("*.json")):
        data = load(path)
        count += 1
        check_era(data.get("era", ""), path, errors)
        issues = data.get("social_issues")
        if not isinstance(issues, list) or not issues:
            errors.append(f"{path.relative_to(ROOT)}: social_issues must be a non-empty list")
            continue
        for index, issue in enumerate(issues):
            for field in ("name", "key_events", "cultural_tone"):
                if not issue.get(field):
                    errors.append(
                        f"{path.relative_to(ROOT)}: social_issues[{index}] missing {field!r}"
                    )
    return count


def validate_arcs(errors: list[str]) -> int:
    count = 0
    for path in sorted((DATA / "arcs").glob("*.json")):
        data = load(path)
        count += 1
        for field in ("arc", "era", "issues", "themes", "social_parallels"):
            if not data.get(field):
                errors.append(f"{path.relative_to(ROOT)}: missing required field {field!r}")
        if data.get("era"):
            check_era(data["era"], path, errors)
    return count


def validate_links(errors: list[str]) -> int:
    path = DATA / "links.json"
    data = load(path)
    links = data.get("links")
    if not isinstance(links, list) or not links:
        errors.append(f"{path.relative_to(ROOT)}: links must be a non-empty list")
        return 0
    for index, link in enumerate(links):
        for field in ("comic_event", "social_event", "connection", "characters"):
            if not link.get(field):
                errors.append(f"{path.relative_to(ROOT)}: links[{index}] missing {field!r}")
    return len(links)


def main() -> int:
    errors: list[str] = []
    character_counts = validate_characters(errors)
    era_count = validate_eras(errors)
    arc_count = validate_arcs(errors)
    link_count = validate_links(errors)

    if errors:
        print("Corpus validation failed:\n")
        for error in errors:
            print(f"- {error}")
        return 1

    print("Corpus validation passed.")
    print(f"  characters: {sum(v for k, v in character_counts.items() if not ':' in k)}")
    print(f"  heroes: {character_counts.get('hero', 0)}")
    print(f"  supporting: {character_counts.get('supporting', 0)}")
    print(f"  female: {character_counts.get('gender:female', 0)}")
    print(f"  comics records: {character_counts.get('universe:comics', 0)}")
    print(f"  MCU records: {character_counts.get('universe:mcu', 0)}")
    print(f"  eras: {era_count}")
    print(f"  arcs: {arc_count}")
    print(f"  links: {link_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
