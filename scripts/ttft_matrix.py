#!/usr/bin/env python3
"""Aggregate the controlled cold/warm-file-cache TTFT probes.

The matrix reconciles the 45.8 s (warm file cache, 4K) and 71.8 s (single
cold-file-cache, 4K+500 tail) observations.  Cold rows use one server start per
repetition (`--evict-before-start`); warm rows use one server and skip the
first, unmeasured prompt (`rep 0`).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [
    ("4K final, cold file cache", ["ttft-final-4k-cold-r0", "ttft-final-4k-cold-r1", "ttft-final-4k-cold-r2"], None, 4096),
    ("4K final, warm file cache", ["ttft-final-4k-warm-r"], [1, 2, 3], 4096),
    ("4K+500, cache flags, cold file cache", ["ttft-cache-4596-cold-r0", "ttft-cache-4596-cold-r1", "ttft-cache-4596-cold-r2"], None, 4596),
    ("4K+500, cache flags, warm file cache", ["ttft-cache-4596-warm-r"], [1, 2, 3], 4596),
    ("4K+500, final flags, warm file cache", ["ttft-final-4596-warm-r"], [1, 2, 3], 4596),
    ("4K, cache flags, warm file cache", ["ttft-cache-4096-warm-r"], [1, 2, 3], 4096),
]


def load(tags, reps):
    rows = []
    for tag in tags:
        p = ROOT / "results" / tag / "ttft.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for r in d["reps"]:
            if reps is not None and r["rep"] not in reps:
                continue
            rows.append({
                "tag": tag,
                "ttft_s": r["ttft_s"],
                "prefill_tok_s": r["timings"]["prompt_per_second"],
                "decode_tok_s": r["timings"]["predicted_per_second"],
                "read_bytes": r.get("read_bytes_delta"),
                "startup_s": d["meta"].get("startup_s"),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default="results/ttft-matrix.json")
    ap.add_argument("--out-md", default="results/ttft-matrix.md")
    a = ap.parse_args()
    out = {}
    for label, tags, reps, prompt in GROUPS:
        rows = load(tags, reps)
        if not rows:
            continue
        ttft = [r["ttft_s"] for r in rows]
        out[label] = {
            "prompt_tokens": prompt,
            "n": len(rows),
            "ttft_s": ttft,
            "ttft_median": statistics.median(ttft),
            "ttft_range": [min(ttft), max(ttft)],
            "prefill_median": statistics.median(r["prefill_tok_s"] for r in rows),
            "decode_median": statistics.median(r["decode_tok_s"] for r in rows),
            "read_gb": [r["read_bytes"] / 1e9 for r in rows if r["read_bytes"] is not None],
            "startup_median": statistics.median(r["startup_s"] for r in rows if r["startup_s"] is not None),
            "rows": rows,
        }
    (ROOT / a.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    md = ["| Condition | Prompt tokens | n | TTFT s, median (range) | Prefill tok/s | Decode tok/s | Read GB | Startup s |",
          "|---|---:|---:|---|---:|---:|---:|---:|"]
    for label, e in out.items():
        rg = e["ttft_range"]
        reads = ", ".join(f"{x:.2f}" for x in e["read_gb"])
        md.append(f"| {label} | {e['prompt_tokens']} | {e['n']} | {e['ttft_median']:.2f} ({rg[0]:.2f}–{rg[1]:.2f}) | {e['prefill_median']:.2f} | {e['decode_median']:.2f} | {reads} | {e['startup_median']:.1f} |")
    (ROOT / a.out_md).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
