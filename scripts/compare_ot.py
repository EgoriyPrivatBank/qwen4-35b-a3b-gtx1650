#!/usr/bin/env python3
"""Summarize the 3-rep 4K with-`-ot` / without-`-ot` benchmark.

The input is two bench.py JSON files made with the same prompt, ncmoe, KV and
context settings. The output includes the cold request and the cached repeat
that bench.py sends immediately after each cold request.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["ttft_s", "prompt_per_second", "predicted_per_second", "read_bytes"]


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def rng(vals):
    vals = [v for v in vals if v is not None]
    return [min(vals), max(vals)] if vals else None


def summarize(path: str) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    d = json.loads(p.read_text())
    runs = d["runs"]
    if len(runs) != 1:
        raise SystemExit(f"expected one length in {p}")
    reps = runs[0]["reps"]
    out = {
        "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
        "server_args": d["meta"].get("server_args"),
        "reps": len(reps),
        "cold": {
            "ttft_s": med([r["cold"]["ttft_s"] for r in reps]),
            "ttft_range": rng([r["cold"]["ttft_s"] for r in reps]),
            "prefill_tok_s": med([r["cold"]["timings"]["prompt_per_second"] for r in reps]),
            "prefill_range": rng([r["cold"]["timings"]["prompt_per_second"] for r in reps]),
            "decode_tok_s": med([r["cold"]["timings"]["predicted_per_second"] for r in reps]),
            "decode_range": rng([r["cold"]["timings"]["predicted_per_second"] for r in reps]),
            "read_bytes": med([r["cold"].get("read_bytes_delta") for r in reps]),
            "read_bytes_range": rng([r["cold"].get("read_bytes_delta") for r in reps]),
        },
        "cache": {
            "ttft_s": med([r["cache"]["ttft_s"] for r in reps]),
            "ttft_range": rng([r["cache"]["ttft_s"] for r in reps]),
            "reused_tokens": med([r["cache"]["timings"].get("cache_n") for r in reps]),
            "prompt_n": med([r["cache"]["timings"].get("prompt_n") for r in reps]),
            "read_bytes": med([r["cache"].get("read_bytes_delta") for r in reps]),
            "read_range": rng([r["cache"].get("read_bytes_delta") for r in reps]),
        },
        "peak": {
            "rss_kb": runs[0]["peak"].get("hwm_kb"),
            "swap_used_kb": runs[0]["peak"].get("swap_used_kb"),
            "gpu_used_mib": runs[0]["peak"].get("gpu_used_mib"),
            "read_bytes": runs[0]["peak"].get("read_bytes"),
        },
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-ot", required=True)
    ap.add_argument("--without-ot", required=True)
    ap.add_argument("--decode-interleaved", default="results/decode-interleaved/decode.json",
                    help="use the 256-token interleaved medians for the decode column")
    ap.add_argument("--out-json", default="results/ot-4k-comparison.json")
    ap.add_argument("--out-md", default="results/ot-4k-comparison.md")
    a = ap.parse_args()
    data = {"with_ot": summarize(a.with_ot), "without_ot": summarize(a.without_ot)}
    decode_path = ROOT / a.decode_interleaved if not Path(a.decode_interleaved).is_absolute() else Path(a.decode_interleaved)
    if decode_path.exists():
        dec = json.loads(decode_path.read_text())
        summary = dec["summary"]
        for key, label in (("without_ot", "A1-no-ot"), ("with_ot", "A1-ot")):
            data[key]["cold"]["decode_tok_s"] = summary[label]["decode_median"]
            data[key]["cold"]["decode_range"] = summary[label]["decode_range"]
            data[key]["decode_reps"] = summary[label]["n"]
            data[key]["decode_predicted_n"] = summary[label]["predicted_n"]
        data["decode_source"] = str(decode_path.relative_to(ROOT)) if decode_path.is_relative_to(ROOT) else str(decode_path)
    out = ROOT / a.out_json if not Path(a.out_json).is_absolute() else Path(a.out_json)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    rows = [
        ("Cold TTFT s, median (range)", f"{data['without_ot']['cold']['ttft_s']:.2f} ({data['without_ot']['cold']['ttft_range'][0]:.2f}–{data['without_ot']['cold']['ttft_range'][1]:.2f})", f"{data['with_ot']['cold']['ttft_s']:.2f} ({data['with_ot']['cold']['ttft_range'][0]:.2f}–{data['with_ot']['cold']['ttft_range'][1]:.2f})"),
        ("Prefill tok/s, median (range)", f"{data['without_ot']['cold']['prefill_tok_s']:.2f} ({data['without_ot']['cold']['prefill_range'][0]:.2f}–{data['without_ot']['cold']['prefill_range'][1]:.2f})", f"{data['with_ot']['cold']['prefill_tok_s']:.2f} ({data['with_ot']['cold']['prefill_range'][0]:.2f}–{data['with_ot']['cold']['prefill_range'][1]:.2f})"),
        ("Decode tok/s, median (range)", f"{data['without_ot']['cold']['decode_tok_s']:.2f} ({data['without_ot']['cold']['decode_range'][0]:.2f}–{data['without_ot']['cold']['decode_range'][1]:.2f})", f"{data['with_ot']['cold']['decode_tok_s']:.2f} ({data['with_ot']['cold']['decode_range'][0]:.2f}–{data['with_ot']['cold']['decode_range'][1]:.2f})"),
        ("Total run disk read GB (decimal)", f"{data['without_ot']['peak']['read_bytes']/1e9:.2f}", f"{data['with_ot']['peak']['read_bytes']/1e9:.2f}"),
        ("Peak swap GiB", f"{data['without_ot']['peak']['swap_used_kb']/2**20:.2f}", f"{data['with_ot']['peak']['swap_used_kb']/2**20:.2f}"),
        ("Peak RSS GiB", f"{data['without_ot']['peak']['rss_kb']/2**20:.2f}", f"{data['with_ot']['peak']['rss_kb']/2**20:.2f}"),
        ("Cached-turn TTFT s, median", f"{data['without_ot']['cache']['ttft_s']:.3f}", f"{data['with_ot']['cache']['ttft_s']:.3f}"),
        ("Reused/cached tokens, median (timings.cache_n)", f"{data['without_ot']['cache']['reused_tokens']:.0f}", f"{data['with_ot']['cache']['reused_tokens']:.0f}"),
        ("Cached turn re-evaluated tokens, median", f"{data['without_ot']['cache']['prompt_n']:.0f}", f"{data['with_ot']['cache']['prompt_n']:.0f}"),
        ("Cached turn disk read KB, median", f"{data['without_ot']['cache']['read_bytes']/1024:.1f}", f"{data['with_ot']['cache']['read_bytes']/1024:.1f}"),
    ]
    md = ["| Metric | no `-ot` | `-ot` |", "|---|---:|---:|"]
    for combo in rows:
        md.append("| " + " | ".join(str(x) for x in combo) + " |")
    outmd = ROOT / a.out_md if not Path(a.out_md).is_absolute() else Path(a.out_md)
    outmd.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
