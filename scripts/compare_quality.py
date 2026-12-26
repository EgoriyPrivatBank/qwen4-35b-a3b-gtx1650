#!/usr/bin/env python3
"""Compare rubric scores and automated checks only on tasks present in all runs.

Example:
  python3 scripts/compare_quality.py \
      --run 4K-old=results/quality-A1-4k/quality/scores-unified.json \
      --run 4K-max=results/quality-A1-4k-max/quality/scores-unified.json \
      --run 32K=results/quality-A1-32k-subset/quality/scores-unified.json \
      --out-json results/quality-A1-common-4k-32k.json \
      --out-md results/quality-A1-common-4k-32k.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def task_key(task: str) -> tuple[int, str]:
    return (0 if task.startswith("PF-") else 1, task)


def read_run(label: str, scores_path: str) -> dict:
    p = Path(scores_path)
    if not p.is_absolute():
        p = ROOT / p
    scores = json.loads(p.read_text())
    auto_path = p.parent / "automated.json"
    auto = json.loads(auto_path.read_text()) if auto_path.exists() else None
    tasks = {
        k: {"total": v["total"], "scores": v.get("scores"), "notes": v.get("notes", "")}
        for k, v in scores.items() if isinstance(v, dict) and "total" in v
    }
    items = {x["task_id"]: x for x in (auto or {}).get("items", [])}
    return {
        "label": label,
        "scores_path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
        "reviewer": scores.get("reviewer"),
        "tasks": tasks,
        "automated": items,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], help="LABEL=path/to/scores.json")
    ap.add_argument("--old", help="alias for --run 4K-old=<scores.json>")
    ap.add_argument("--max", help="alias for --run 4K-max=<scores.json>")
    ap.add_argument("--subset", help="alias for --run 32K=<scores.json>")
    ap.add_argument("--tasks", default="", help="comma-separated task ids; default = intersection")
    ap.add_argument("--out-json", default="results/quality-A1-common-4k-32k.json")
    ap.add_argument("--out-md", default="results/quality-A1-common-4k-32k.md")
    a = ap.parse_args()
    runs = []
    run_specs = list(a.run)
    if a.old:
        run_specs.append(f"4K-old={a.old}")
    if a.max:
        run_specs.append(f"4K-max={a.max}")
    if a.subset:
        run_specs.append(f"32K={a.subset}")
    if not run_specs:
        ap.error("at least one --run or --old/--max/--subset is required")
    for spec in run_specs:
        if "=" not in spec:
            raise SystemExit(f"expected LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        runs.append(read_run(label, path))
    if a.tasks:
        tasks = sorted([x.strip() for x in a.tasks.split(",") if x.strip()], key=task_key)
    else:
        sets = [set(r["tasks"]) for r in runs]
        tasks = sorted(set.intersection(*sets), key=task_key)
    if not tasks:
        raise SystemExit("no common tasks")
    for r in runs:
        missing = [t for t in tasks if t not in r["tasks"]]
        if missing:
            raise SystemExit(f"{r['label']} missing tasks: {missing}")

    out = {
        "common_tasks": tasks,
        "runs": [],
        "note": "Only tasks scored in every listed run are included. Automated fields come from each run's automated.json.",
    }
    for r in runs:
        rows = []
        for t in tasks:
            row = {"task": t, "total": r["tasks"][t]["total"]}
            item = r["automated"].get(t)
            if item:
                row.update({
                    "finish_reason": item.get("finish_reason"),
                    "json_bare": item.get("json_bare"),
                    "json_direct": item.get("json_direct"),
                    "json_embedded": item.get("json_embedded"),
                    "error": item.get("error"),
                })
            rows.append(row)
        pf = [x["total"] for x in rows if x["task"].startswith("PF-")]
        orr = [x["total"] for x in rows if x["task"].startswith("OR-")]
        auto = [x for x in rows if "finish_reason" in x]
        out["runs"].append({
            "label": r["label"],
            "scores_path": r["scores_path"],
            "reviewer": r["reviewer"],
            "rows": rows,
            "summary": {
                "pf_avg": sum(pf) / len(pf) if pf else None,
                "pf_min": min(pf) if pf else None,
                "or_avg": sum(orr) / len(orr) if orr else None,
                "or_min": min(orr) if orr else None,
                "truncated": [x["task"] for x in auto if x.get("finish_reason") != "stop"],
                "or_json_bare": sum(bool(x.get("json_bare")) for x in auto if x["task"].startswith("OR-")),
                "or_json_direct": sum(bool(x.get("json_direct")) for x in auto if x["task"].startswith("OR-")),
                "or_json_embedded": sum(bool(x.get("json_embedded")) for x in auto if x["task"].startswith("OR-")),
                "or_total": len([x for x in auto if x["task"].startswith("OR-")]),
            },
        })
    out_path = ROOT / a.out_json if not Path(a.out_json).is_absolute() else Path(a.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    rendered = out["runs"]
    md = ["| Task | " + " | ".join(r["label"] for r in rendered) + " |",
          "|---|" + "---:|" * len(rendered)]
    for t in tasks:
        md.append("| " + t + " | " + " | ".join(str(next(x["total"] for x in r["rows"] if x["task"] == t)) for r in rendered) + " |")
    md.append("| **PF avg** | " + " | ".join(f"{r['summary']['pf_avg']:.2f}" for r in rendered) + " |")
    md.append("| **OR avg** | " + " | ".join(f"{r['summary']['or_avg']:.2f}" for r in rendered) + " |")
    md.append("| **PF min** | " + " | ".join(str(r["summary"]["pf_min"]) for r in rendered) + " |")
    md.append("| **OR min** | " + " | ".join(str(r["summary"]["or_min"]) for r in rendered) + " |")
    md.append("| **Truncated** | " + " | ".join(", ".join(r["summary"]["truncated"]) or "none" for r in rendered) + " |")
    md.append("| **OR JSON bare/direct/extractable** | " + " | ".join(
        f"{r['summary']['or_json_bare']}/{r['summary']['or_json_direct']}/{r['summary']['or_json_embedded']} of {r['summary']['or_total']}" for r in rendered) + " |")
    md_path = ROOT / a.out_md if not Path(a.out_md).is_absolute() else Path(a.out_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
