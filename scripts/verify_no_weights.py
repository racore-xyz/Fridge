#!/usr/bin/env python3
"""Fail when checkpoint-like or unexpectedly large files enter this repository."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx"}
MAX_BYTES = 10 * 1024 * 1024


def find_violations() -> list[str]:
    violations: list[str] = []
    ignored_parts = {".git", ".venv", "venv", "__pycache__", ".pytest_cache"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in ignored_parts for part in path.parts):
            continue
        relative = path.relative_to(ROOT)
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            violations.append(f"blocked checkpoint extension: {relative}")
        elif path.stat().st_size > MAX_BYTES:
            violations.append(f"file exceeds {MAX_BYTES} bytes: {relative}")
    return violations


def main() -> int:
    violations = find_violations()
    if violations:
        print("Repository weight-safety check failed:", file=sys.stderr)
        for item in violations:
            print(f"- {item}", file=sys.stderr)
        return 1
    print("OK: no checkpoint artifacts or unexpectedly large files found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

