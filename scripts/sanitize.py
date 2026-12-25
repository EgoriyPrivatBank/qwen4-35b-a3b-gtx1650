#!/usr/bin/env python3
"""Replace local home path and account name in repository text files.

Run after all tests and before final verification/publishing. Idempotent.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", "models", "engines", "upstream", "logs", "__pycache__", ".local"}
NAME = os.environ.get("USER", "")
HOME = str(Path.home())
TEXT_EXT = {".md", ".txt", ".json", ".jsonl", ".py", ".sh", ".yaml", ".yml", ".svg", ".toml"}


def main() -> int:
    n = 0
    patterns = [
        (re.compile(re.escape(HOME)), "$HOME"),
        (re.compile(r"/home/[A-Za-z0-9._-]+"), "$HOME"),
    ]
    if NAME:
        patterns.append((re.compile(r"(?i)\b" + re.escape(NAME) + r"\b"), "user"))
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(x in SKIP for x in p.parts) or p.suffix.lower() not in TEXT_EXT:
            continue
        try:
            s = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        t = s
        for rx, rep in patterns:
            t = rx.sub(rep, t)
        if t != s:
            p.write_text(t, encoding="utf-8")
            n += 1
            print("sanitized", p.relative_to(ROOT))
    print(f"sanitized {n} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
