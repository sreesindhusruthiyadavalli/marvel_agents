"""Shared `.streamlit/secrets.toml` loader for command-line scripts.

Environment variables always take precedence, so CI can use repository secrets
and local overrides still work. Scripts can add the standard arguments with
``add_secrets_arguments`` and load them with ``load_secrets_from_args``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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


def load_secrets(
    path: Path | None = None,
    *,
    explicit: bool = False,
    override: bool = False,
) -> int:
    """Export scalar secrets to the environment and return how many were set.

    A missing default file is ignored; a missing explicitly requested file is
    an error.
    """
    secrets_path = Path(path) if path is not None else DEFAULT_SECRETS_PATH
    if not secrets_path.exists():
        if explicit:
            raise FileNotFoundError(f"Secrets file not found: {secrets_path}")
        return 0

    values = _read_toml(secrets_path)
    loaded = 0
    for key, value in values.items():
        if not isinstance(value, (str, int, float, bool)):
            continue
        if key in os.environ and not override:
            continue
        os.environ[key] = str(value)
        loaded += 1
    return loaded


def add_secrets_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--secrets`` and ``--no-secrets`` options."""
    parser.add_argument(
        "--secrets",
        "--secret",
        dest="secrets",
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


def load_secrets_from_args(args: argparse.Namespace) -> Path | None:
    """Load secrets using parsed arguments and return the file used, if any."""
    if getattr(args, "no_secrets", False):
        return None

    requested = getattr(args, "secrets", None)
    path = requested or DEFAULT_SECRETS_PATH
    loaded = load_secrets(path, explicit=requested is not None)
    if not path.exists():
        return None
    if loaded:
        print(
            f"Loaded {loaded} setting(s) from {path} "
            "(environment variables take precedence)."
        )
    return path
