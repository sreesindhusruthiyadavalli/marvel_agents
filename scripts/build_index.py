"""Build or refresh the vector index ahead of a deployment.

Use this before launching the app so the first visitor does not pay the
embedding cost, and to populate a hosted Qdrant collection during deploys.

Qdrant updates are incremental by default: unchanged records reuse their
existing vectors and only new or edited records are embedded. The result is
built in a staging collection and swapped in only after it is complete. An
embedding-model or dimension change is detected automatically and re-embeds
everything; use ``--force`` (or ``--full``) only to re-embed unchanged content
on purpose.

The script loads `.streamlit/secrets.toml` when present, so a local run uses
the same Gemini + Qdrant configuration as the deployed app. Explicit
environment variables always win, and CI can run without a secrets file.

Examples:

    python scripts/build_index.py
    python scripts/build_index.py --force
    python scripts/build_index.py --secrets path/to/secrets.toml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.llm import create_llm
from core.retriever import TemporalRetriever

DEFAULT_SECRETS_PATH = ROOT / ".streamlit" / "secrets.toml"


def _read_toml(path: Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        try:
            import tomli as tomllib
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Reading a secrets file on Python < 3.11 requires tomli. "
                "Run `pip install -r requirements.txt`, or pass settings as "
                "environment variables instead."
            ) from exc
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_secrets(path: Path, explicit: bool) -> None:
    """Export secrets to the environment without overriding explicit values."""
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"Secrets file not found: {path}")
        return

    values = _read_toml(path)
    loaded = 0
    for key, value in values.items():
        if not isinstance(value, (str, int, float, bool)):
            continue
        if key in os.environ:
            continue
        os.environ[key] = str(value)
        loaded += 1
    print(
        f"Loaded {loaded} setting(s) from {path} "
        "(environment variables take precedence)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        "--full",
        dest="force",
        action="store_true",
        help="Re-embed every document instead of reusing unchanged vectors.",
    )
    parser.add_argument(
        "--secrets",
        type=Path,
        default=None,
        help=(
            "Secrets file to load. Defaults to .streamlit/secrets.toml when it "
            "exists."
        ),
    )
    parser.add_argument(
        "--no-secrets",
        action="store_true",
        help="Ignore .streamlit/secrets.toml and use environment variables only.",
    )
    args = parser.parse_args()

    if not args.no_secrets:
        secrets_path = args.secrets or DEFAULT_SECRETS_PATH
        load_secrets(secrets_path, explicit=args.secrets is not None)

    llm = create_llm()
    retriever = TemporalRetriever(
        data_dir=str(ROOT / "data"),
        llm=llm,
        auto_load=not args.force,
    )
    if args.force:
        retriever._load_all_data(force=True)

    if retriever.backend == "qdrant" and type(llm).__name__ == "LocalLLM":
        print(
            "Warning: Qdrant is selected with local Ollama embeddings. If this "
            "collection is shared with the hosted app, the next hosted start "
            "will rebuild it with Gemini embeddings.",
            file=sys.stderr,
        )

    if retriever.backend == "chroma":
        count = retriever.collection.count()
        collection_name = retriever.collection.name
    else:
        count = retriever.qdrant.count(retriever.collection_name).count
        collection_name = retriever.collection_name

    print("Index ready.")
    print(f"  requested: {'full rebuild' if args.force else 'incremental'}")
    print(f"  provider: {type(llm).__name__}")
    print(f"  backend: {retriever.backend}")
    print(f"  collection: {collection_name}")
    print(f"  documents: {count}")
    print(f"  index_version: {retriever.index_version[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
