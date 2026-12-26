#!/usr/bin/env python3
"""Static verification for this research repository.

Checks JSON/JSONL syntax, Python syntax, required deliverables, leaked private
paths/usernames/tokens/private IPs (current files and git history), and that no
model weights are tracked by git. Run before publishing:
    python3 scripts/verify_repo.py --strict

Synthetic RFC1918 examples that must remain in frozen prompts/answers are listed
with a reason in configs/privacy-whitelist.json; every other private IP is an
error.
"""
from __future__ import annotations

import argparse
import getpass
import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "models", "engines", "upstream", "logs", "__pycache__", ".local"}
TEXT_EXT = {".md", ".txt", ".json", ".jsonl", ".py", ".sh", ".yaml", ".yml", ".svg", ".toml", ".cfg", ".ini"}
USERNAME = getpass.getuser()
PRIVATE = [
    (re.compile(r"/home/[A-Za-z0-9_.-]+"), "absolute /home path"),
    (re.compile(r"(?i)\b" + re.escape(USERNAME) + r"\b"), "local username"),
    (re.compile(r"\b(?:hf|ghp|github_pat)_[A-Za-z0-9_]{20,}\b"), "token-like string"),
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "API key-like string"),
]
IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
WEIGHT = re.compile(r"\.(gguf|safetensors|bin|pt|pth|onnx)$", re.I)
WHITELIST = ROOT / "configs" / "privacy-whitelist.json"


def load_whitelist() -> dict[str, str]:
    if not WHITELIST.exists():
        return {}
    data = json.loads(WHITELIST.read_text())
    raw = data.get("private_ips", {})
    out = {}
    for ip, why in raw.items():
        if isinstance(why, str):
            reason = why
        else:
            reason = (why or {}).get("reason", "")
        if reason.strip():
            out[ip] = reason.strip()
    return out


def scan(label: str, s: str, allowed_ips: dict[str, str], errors: list[str]) -> None:
    for rx, why in PRIVATE:
        for m in rx.finditer(s):
            errors.append(f"{label}: {why}: {m.group(0)!r}")
    for m in IP_RE.finditer(s):
        ip = m.group(0)
        if ip not in allowed_ips:
            errors.append(f"{label}: private IP: {ip!r}")


def text_files():
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in TEXT_EXT or p.name in {"LICENSE", ".gitignore"}:
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--no-history", action="store_true", help="skip the git-history privacy scan")
    a = ap.parse_args()
    errors, warnings = [], []
    allowed_ips = load_whitelist()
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
        scan(str(rel), s, allowed_ips, errors)
    for req in ["README.md", "REPORT.md", "LICENSE", ".gitignore", "NOTES.md",
                "configs/models.json", "configs/engines.json",
                "prompts/prompt_tasks.jsonl", "prompts/orchestration_tasks.jsonl"]:
        if not (ROOT / req).exists():
            errors.append(f"missing required file: {req}")
    tracked = []
    try:
        tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()
    except Exception as e:
        errors.append(f"git ls-files failed: {e}")
    for f in tracked:
        if WEIGHT.search(f):
            errors.append(f"model weight tracked by git: {f}")
        if f.startswith(("models/", "engines/", "upstream/", "logs/")):
            errors.append(f"local artifact tracked by git: {f}")
    if not a.no_history:
        try:
            history = subprocess.check_output(
                ["git", "-C", str(ROOT), "log", "--all", "-p", "--no-color", "--no-ext-diff"],
                text=True, errors="replace",
            )
            scan("git history", history, allowed_ips, errors)
        except Exception as e:
            errors.append(f"git history scan failed: {e}")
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
