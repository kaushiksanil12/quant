"""Thin executable CLI entrypoint for ``paper_runner``."""

from __future__ import annotations

from backend.paper.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
