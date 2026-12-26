#!/usr/bin/env python3
"""Make rubric scoring consistent without changing the frozen raw answers.

Rules:
  * identical answer content gets one score across the three A1 runs;
  * an answer whose finish_reason is `length` is capped at 6/8;
  * the original score sheets stay untouched; unified sheets are written next to
    them as scores-unified.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAGS = ["quality-A1-4k", "quality-A1-4k-max", "quality-A1-32k-subset"]
CAP = 6


def load_tag(tag: str):
    q = ROOT / "results" / tag / "quality"
    raw = {}
    for line in (q / "raw.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            raw[r["task_id"]] = r
    scores = json.loads((q / "scores.json").read_text())
    return raw, scores


def digest(content: str) -> str:
    return hashlib.sha256((content or "").encode()).hexdigest()


def capped_total(sheet: dict, finish_reason: str | None) -> int:
    total = int(sheet["total"])
    return min(total, CAP) if finish_reason == "length" else total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tags", nargs="*", default=DEFAULT_TAGS)
    a = ap.parse_args()
    loaded = {tag: load_tag(tag) for tag in a.tags}
    task_ids = sorted({
        k for _, scores in loaded.values()
        for k, v in scores.items()
        if isinstance(v, dict) and "total" in v and (k.startswith("PF-") or k.startswith("OR-"))
    })
    # candidate[task][tag] = {...}
    groups = {}
    for tid in task_ids:
        entries = []
        for tag in a.tags:
            raw, scores = loaded[tag]
            if tid not in scores or tid not in raw:
                continue
            sheet = scores[tid]
            content = raw[tid].get("content") or ""
            finish = raw[tid].get("finish_reason")
            pre = int(sheet["total"])
            eff = capped_total(sheet, finish)
            entries.append({
                "tag": tag, "sheet": sheet, "finish_reason": finish,
                "content_sha256": digest(content), "pre_cap_total": pre, "effective_total": eff,
            })
        by_hash = {}
        for e in entries:
            by_hash.setdefault(e["content_sha256"], []).append(e)
        for h, group in by_hash.items():
            group_min = min(e["effective_total"] for e in group)
            for e in group:
                e["group_min_total"] = group_min
                e["same_answer_runs"] = group
        groups[tid] = entries

    out_by_tag = {tag: {"reviewer": "AI rubric reviewer (unified policy)", "unified_policy":
                        "Identical answer content gets one score; finish_reason=length is capped at 6/8."}
                  for tag in a.tags}
    for tid, entries in groups.items():
        for e in entries:
            own_sheet = e["sheet"]
            group = e["same_answer_runs"]
            # Use the strictest (lowest) effective total. On ties keep this run's
            # own sheet so its notes stay attached to its original review.
            chosen = own_sheet
            if e["effective_total"] > e["group_min_total"]:
                candidates = [x for x in group if x["effective_total"] == e["group_min_total"]]
                chosen = sorted(candidates, key=lambda x: x["tag"])[0]["sheet"]
            total = int(e["group_min_total"])
            new = {
                "scores": list(chosen.get("scores") or []),
                "notes": chosen.get("notes", ""),
                "total": total,
                "source_tag": next((x["tag"] for x in group if x["sheet"] is chosen), e["tag"]),
                "original_total": int(own_sheet["total"]),
                "original_scores": list(own_sheet.get("scores") or []),
                "original_notes": own_sheet.get("notes", ""),
                "finish_reason": e["finish_reason"],
                "cap_applied": e["finish_reason"] == "length" and int(chosen["total"]) > CAP,
                "cap": CAP if e["finish_reason"] == "length" else None,
            }
            if len(group) > 1:
                new["same_answer"] = {
                    "content_sha256": e["content_sha256"],
                    "run_totals": {x["tag"]: int(x["sheet"]["total"]) for x in group},
                    "resolved_total": total,
                }
            if new["cap_applied"]:
                new["notes"] = (str(new["notes"]).rstrip() + " Unified rule: finish_reason=length caps the total at 6/8.").strip()
            if new["source_tag"] != e["tag"]:
                new["notes"] = (str(new["notes"]).rstrip()
                                + f" Unified rule: identical content in {new['source_tag']} has total {total}.")
            out_by_tag[e["tag"]][tid] = new

    for tag, data in out_by_tag.items():
        q = ROOT / "results" / tag / "quality"
        (q / "scores-unified.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
        pf = [v["total"] for k, v in data.items() if k.startswith("PF-")]
        orr = [v["total"] for k, v in data.items() if k.startswith("OR-")]
        print(tag, "PF", round(statistics.mean(pf), 2) if pf else None, min(pf) if pf else None,
              "OR", round(statistics.mean(orr), 2) if orr else None, min(orr) if orr else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
