"""Summarize the append-only feedback log.

Examples:

    python scripts/summarize_feedback.py
    python scripts/summarize_feedback.py --json
    python scripts/summarize_feedback.py --limit 20
    FEEDBACK_LOG_PATH=/tmp/feedback.jsonl python scripts/summarize_feedback.py

This turns the "top not covered questions" metric into a concrete corpus
backlog without requiring a database or a model call. It reads the local
JSONL log only; when FEEDBACK_BACKEND is Supabase or Google Sheets, query
that store directly instead.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def feedback_path() -> Path:
    return Path(os.getenv("FEEDBACK_LOG_PATH", "feedback/feedback.jsonl"))


def normalize_rating(rating: str | None) -> str:
    value = (rating or "").strip().lower()
    if value == "topic_request":
        return "topic_request"
    if "not helpful" in value:
        return "not_helpful"
    if "helpful" in value:
        return "helpful"
    return "unknown"


def load_entries(path: Path) -> tuple[list[dict[str, Any]], int]:
    entries: list[dict[str, Any]] = []
    malformed = 0
    if not path.exists():
        return entries, malformed
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if isinstance(entry, dict):
            entries.append(entry)
        else:
            malformed += 1
    return entries, malformed


def top_questions(entries: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    counts = Counter(
        (entry.get("question") or "").strip()
        for entry in entries
        if (entry.get("question") or "").strip()
    )
    return [
        {"question": question, "count": count}
        for question, count in counts.most_common(limit)
    ]


def summarize(entries: list[dict[str, Any]], limit: int = 10) -> dict[str, Any]:
    ratings = Counter(normalize_rating(entry.get("rating")) for entry in entries)
    modes = Counter(entry.get("mode") or "unknown" for entry in entries)

    not_helpful = [
        entry for entry in entries
        if normalize_rating(entry.get("rating")) == "not_helpful"
    ]
    topic_requests = [
        entry for entry in entries
        if normalize_rating(entry.get("rating")) == "topic_request"
    ]
    comments = [
        {
            "mode": entry.get("mode") or "unknown",
            "question": entry.get("question") or "",
            "rating": normalize_rating(entry.get("rating")),
            "comment": (entry.get("comment") or "").strip(),
        }
        for entry in entries
        if (entry.get("comment") or "").strip()
    ]

    return {
        "entry_count": len(entries),
        "ratings": dict(ratings),
        "modes": dict(modes),
        "top_not_helpful_questions": top_questions(not_helpful, limit),
        "top_topic_requests": top_questions(topic_requests, limit),
        "recent_comments": comments[-limit:],
    }


def print_summary(path: Path, summary: dict[str, Any], malformed: int) -> None:
    print(f"Feedback log: {path}")
    print(f"Entries: {summary['entry_count']} (malformed lines: {malformed})")
    if summary["entry_count"] == 0:
        print("No feedback recorded yet.")
        return

    print("\nRatings:")
    for rating in ("helpful", "not_helpful", "topic_request", "unknown"):
        count = summary["ratings"].get(rating, 0)
        if count:
            print(f"  {rating}: {count}")

    print("\nBy mode:")
    for mode, count in sorted(
        summary["modes"].items(), key=lambda item: item[1], reverse=True
    ):
        print(f"  {mode}: {count}")

    print("\nTop not-helpful questions:")
    if summary["top_not_helpful_questions"]:
        for item in summary["top_not_helpful_questions"]:
            print(f"  {item['count']}x {item['question']}")
    else:
        print("  (none)")

    print("\nTop topic requests:")
    if summary["top_topic_requests"]:
        for item in summary["top_topic_requests"]:
            print(f"  {item['count']}x {item['question']}")
    else:
        print("  (none)")

    print("\nRecent comments:")
    if summary["recent_comments"]:
        for item in summary["recent_comments"]:
            print(
                f"  [{item['mode']}] {item['rating']}: "
                f"{item['question']} — {item['comment']}"
            )
    else:
        print("  (none)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Feedback JSONL path (defaults to FEEDBACK_LOG_PATH or feedback/feedback.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of top questions and recent comments to show (default: 10).",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the summary as JSON."
    )
    args = parser.parse_args()

    path = args.path or feedback_path()
    entries, malformed = load_entries(path)
    summary = summarize(entries, limit=args.limit)
    if args.json:
        print(json.dumps(
            {"path": str(path), "malformed_lines": malformed, **summary},
            ensure_ascii=False,
            indent=2,
        ))
    else:
        print_summary(path, summary, malformed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
