"""Build or refresh the vector index ahead of a deployment.

Use this before launching the app so the first visitor does not pay the
embedding cost, and to populate a hosted Qdrant collection during deploys.

Examples:

    python scripts/build_index.py
    VECTOR_BACKEND=qdrant python scripts/build_index.py --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.llm import create_llm
from core.retriever import TemporalRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reindex even when the stored fingerprint matches the corpus.",
    )
    args = parser.parse_args()

    llm = create_llm()
    retriever = TemporalRetriever(
        data_dir=str(ROOT / "data"),
        llm=llm,
        auto_load=not args.force,
    )
    if args.force:
        retriever._load_all_data(force=True)

    if retriever.backend == "chroma":
        count = retriever.collection.count()
        collection_name = retriever.collection.name
    else:
        count = retriever.qdrant.count(retriever.collection_name).count
        collection_name = retriever.collection_name

    print("Index ready.")
    print(f"  backend: {retriever.backend}")
    print(f"  collection: {collection_name}")
    print(f"  documents: {count}")
    print(f"  index_version: {retriever.index_version[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
