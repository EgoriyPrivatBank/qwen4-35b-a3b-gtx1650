#!/usr/bin/env python3
"""Static verification for this research repository.

Checks JSON/JSONL syntax, Python syntax, required deliverables, leaked private
paths/tokens, and that no model weights are tracked by git. Run before publishing:
    python3 scripts/verify_repo.py --strict
"""
from __future__ import annotations

import argparse
import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "models", "engines", "upstream", "logs", "__pycache__", ".local"}
TEXT_EXT = {".md", ".txt", ".json", ".jsonl", ".py", ".sh", ".yaml", ".yml", ".svg", ".toml", ".cfg", ".ini"}
PRIVATE = [
    (re.compile(r"/home/[A-Za-z0-9_.-]+"), "absolute /home path"),
    (re.compile(r"(?i)\b" + "ye" + "hor" + r"\b"), "local username"),
    (re.compile(r"\b(?:hf|ghp|github_pat)_[A-Za-z0-9_]{20,}\b"), "token-like string"),
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "API key-like string"),
    (re.compile(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\.\d+\b"), "private IP"),
]
WEIGHT = re.compile(r"\.(gguf|safetensors|bin|pt|pth|onnx)$", re.I)


def text_files():
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in TEXT_EXT or p.name in {"LICENSE", ".gitignore"}:
            yield p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    errors, warnings = [], []
    for p in text_files():
        rel = p.relative_to(ROOT)
        try:
            s = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"{rel}: not UTF-8")
            continue
        if p.suffix == ".json":
            try:
                json.loads(s)
            except Exception as e:
                errors.append(f"{rel}: invalid JSON: {e}")
        if p.suffix == ".jsonl":
            for i, line in enumerate(s.splitlines(), 1):
                if line.strip():
                    try:
                        json.loads(line)
                    except Exception as e:
                        errors.append(f"{rel}:{i}: invalid JSONL: {e}")
        if p.suffix == ".py":
            try:
                py_compile.compile(str(p), doraise=True)
            except Exception as e:
                errors.append(f"{rel}: py_compile: {e}")
        for rx, why in PRIVATE:
            for m in rx.finditer(s):
                errors.append(f"{rel}: {why}: {m.group(0)!r}")
    for req in ["README.md", "REPORT.md", "LICENSE", ".gitignore", "NOTES.md",
                "configs/models.json", "configs/engines.json",
                "prompts/prompt_tasks.jsonl", "prompts/orchestration_tasks.jsonl"]:
        if not (ROOT / req).exists():
            errors.append(f"missing required file: {req}")
    try:
        tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()
    except Exception as e:
        errors.append(f"git ls-files failed: {e}")
        tracked = []
    for f in tracked:
        if WEIGHT.search(f):
            errors.append(f"model weight tracked by git: {f}")
    for f in tracked:
        if f.startswith(("models/", "engines/", "upstream/", "logs/")):
            errors.append(f"local artifact tracked by git: {f}")
    gi = ROOT / ".gitignore"
    if gi.exists():
        g = gi.read_text()
        for pat in ["*.gguf", "*.safetensors"]:
            if pat not in g:
                warnings.append(f".gitignore lacks {pat}")
    print(f"checked {sum(1 for _ in text_files())} text files, {len(tracked)} tracked files")
    for w in warnings:
        print("WARN", w)
    for e in errors:
        print("ERROR", e)
    if errors and a.strict:
        return 1
    print("OK" if not errors else "FAILED")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
