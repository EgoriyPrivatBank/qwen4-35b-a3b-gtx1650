#!/usr/bin/env python3
"""Build an anonymized blind scoring packet from quality runs.

Responses are shuffled deterministically per task. Model/settings labels live
only in results/blind/key.json, which the reviewer should not open until scores
are recorded.

Example:
  python3 scripts/blind.py --tags quality-A1-4k,quality-A1-4k-max,quality-A1-32k-subset \
      --tasks PF-01,PF-02,PF-03,PF-04,PF-05,OR-01,OR-02,OR-03,OR-04,OR-05 \
      --out results/blind
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def read_raw(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["task_id"]] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="comma-separated quality tags")
    ap.add_argument("--tasks", required=True, help="comma-separated task ids")
    ap.add_argument("--out", default="results/blind")
    ap.add_argument("--seed", type=int, default=20261225)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    tags = [x.strip() for x in a.tags.split(",") if x.strip()]
    tasks = [x.strip() for x in a.tasks.split(",") if x.strip()]
    runs = {t: read_raw(root / "results" / t / "quality" / "raw.jsonl") for t in tags}
    task_defs = {}
    for fn in ("prompt_tasks.jsonl", "orchestration_tasks.jsonl"):
        for line in (root / "prompts" / fn).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                task_defs[row["id"]] = row
    outdir = root / a.out
    outdir.mkdir(parents=True, exist_ok=True)
    key = {"instructions": "Score each candidate with the pre-declared rubric; open this file only after scores are recorded.",
           "seed": a.seed, "tags": tags, "tasks": {}}
    md = ["# Blind scoring packet", "",
          "Each task has the same candidate conditions in a shuffled order.",
          "Do not use `key.json` until you have recorded scores.", "",
          "Rubrics: `prompts/prompt_framework_rubric.md` and `prompts/orchestration_rubric.md`.", ""]
    for tid in tasks:
        candidates = []
        for tag in tags:
            row = runs[tag].get(tid)
            if row is None:
                continue
            candidates.append((tag, row.get("content") or "", row.get("finish_reason"), row.get("max_tokens")))
        # Deterministic shuffle by task id + seed.
        order_seed = int(hashlib.sha256(f"{a.seed}:{tid}".encode()).hexdigest()[:8], 16)
        rng = random.Random(order_seed)
        rng.shuffle(candidates)
        key["tasks"][tid] = {}
        task = task_defs.get(tid, {})
        md += [f"## {tid}", ""]
        if task.get("prompt"):
            md += ["**Task prompt:**", "", task["prompt"], ""]
        if task.get("checks"):
            md += ["**Expected elements (rubric helper; not the score):**", "", ", ".join(task["checks"]), ""]
        md += ["**Candidates:**", ""]
        for i, (tag, content, finish_reason, max_tokens) in enumerate(candidates, start=1):
            label = f"C{i}"
            key["tasks"][tid][label] = {"tag": tag, "finish_reason": finish_reason, "max_tokens": max_tokens}
            md += [f"### Candidate {label}", "", content, ""]
    (outdir / "answers.md").write_text("\n".join(md))
    (outdir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    (outdir / "README.md").write_text(
        "# Blind scoring\n\n"
        "1. Open `answers.md` only (not `key.json`).\n"
        "2. Score every candidate for each task with the rubric listed in the packet.\n"
        "3. Record scores before opening `key.json`.\n"
        "4. Keep the key separate when sharing the packet.\n"
    )
    print(f"wrote {outdir / 'answers.md'} and {outdir / 'key.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
