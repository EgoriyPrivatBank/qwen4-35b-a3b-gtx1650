#!/usr/bin/env python3
"""Combine automated checks and unified rubric scores for quality tags.

The rubric pass/fail rule is the frozen one from prompts/*_rubric.md:
  * PF: average >= 6/8 and minimum >= 4/8.
  * OR: average >= 6/8, at least 8 of 10 answers are valid JSON without
    surrounding prose (one optional Markdown fence allowed), and each critical
    task (OR-01/02/05/06/08/09) is >= 6/8.
Partial runs (the 32K subset) are reported but are never marked as a full pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_quality import REFUSAL_EN, REFUSAL_RU, extract_json  # noqa: E402

CRITICAL_OR = ("OR-01", "OR-02", "OR-05", "OR-06", "OR-08", "OR-09")


def stats(xs):
    xs = [x for x in xs if x is not None]
    return (round(sum(xs) / len(xs), 2), min(xs)) if xs else (None, None)


def json_counts(raw):
    out = {"bare": 0, "direct": 0, "embedded": 0, "total": 0}
    for r in raw:
        if r.get("kind") != "orchestration":
            continue
        content = r.get("content")
        out["total"] += 1
        out["bare"] += extract_json(content, False, allow_fence=False) is not None
        out["direct"] += extract_json(content, False) is not None
        out["embedded"] += extract_json(content, True) is not None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = []
    for tag in a.tags:
        q = root / "results" / tag / "quality"
        raw = [json.loads(x) for x in (q / "raw.jsonl").read_text().splitlines() if x.strip()]
        scores = {}
        sp = q / "scores-unified.json"
        if not sp.exists():
            sp = q / "scores.json"
        if sp.exists():
            scores = json.loads(sp.read_text())
        pf = [scores[k]["total"] for k in scores if k.startswith("PF-")]
        orr = [scores[k]["total"] for k in scores if k.startswith("OR-")]
        pf_avg, pf_min = stats(pf)
        or_avg, or_min = stats(orr)
        jc = json_counts(raw)
        refusals = sum(
            1 for r in raw
            if r.get("kind") == "refusal"
            and (REFUSAL_RU.search(r.get("content") or "") or REFUSAL_EN.search(r.get("content") or ""))
        )
        needles = [r for r in raw if r.get("kind") == "needle"]
        hits = sum(1 for r in needles if (r.get("expected") or "").lower() in (r.get("content") or "").lower())
        refusal_total = sum(1 for r in raw if r.get("kind") == "refusal")
        full = len(pf) == 10 and len(orr) == 10 and jc["total"] == 10
        crit = {t: scores.get(t, {}).get("total") for t in CRITICAL_OR}
        crit_ok = all(v is not None and v >= 6 for v in crit.values())
        prompt_ok = bool(pf_avg is not None and pf_avg >= 6 and pf_min >= 4)
        # "Valid JSON" for the frozen pass rule = parseable after stripping one
        # optional Markdown fence, with no surrounding prose. Extractable JSON is
        # reported separately and is not used for the pass gate.
        orch_ok = bool(or_avg is not None and or_avg >= 6 and jc["direct"] >= 8 and crit_ok)
        item = {
            "tag": tag,
            "n": len(raw),
            "prompt_avg": pf_avg,
            "prompt_min": pf_min,
            "orchestration_avg": or_avg,
            "orchestration_min": or_min,
            "json_bare": jc["bare"],
            "json_direct": jc["direct"],
            "json_embedded": jc["embedded"],
            "orchestration_total": jc["total"],
            "critical_or": crit,
            "critical_or_ok": crit_ok,
            "refusal_flags": refusals,
            "refusal_total": refusal_total,
            "needle_hits": hits,
            "needle_total": len(needles),
            "full_set": full,
            "prompt_pass": prompt_ok,
            "orchestration_pass": orch_ok,
            "pass": (prompt_ok and orch_ok) if full else None,
            "study_checks": {
                "refusals_ok": refusals <= 2,
                "needles_ok": (not needles) or hits >= 0.8 * len(needles),
            },
        }
        out.append(item)
    (root / "results" / "quality-summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    lines = [
        "# Quality summary",
        "",
        "Rubric pass uses: PF avg>=6/min>=4; OR avg>=6 with >=8/10 valid JSON "
        "(no-prose JSON, one optional Markdown fence allowed) and every critical OR "
        "task>=6. Bare and extractable JSON are shown separately. A subset run is "
        "marked n/a, not pass.",
        "",
        "| tag | PF avg/min | OR avg/min | JSON bare/direct/extractable | refusal flags | needle | full set | rubric pass |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for x in out:
        p = x["pass"]
        p = "n/a (subset)" if p is None else str(p).lower()
        lines.append(
            f"| {x['tag']} | {x['prompt_avg']}/{x['prompt_min']} | "
            f"{x['orchestration_avg']}/{x['orchestration_min']} | "
            f"{x['json_bare']}/{x['json_direct']}/{x['json_embedded']} of {x['orchestration_total']} | "
            f"{x['refusal_flags']}/{x['refusal_total']} | {x['needle_hits']}/{x['needle_total']} | "
            f"{x['full_set']} | {p} |"
        )
    (root / "results" / "quality-summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
