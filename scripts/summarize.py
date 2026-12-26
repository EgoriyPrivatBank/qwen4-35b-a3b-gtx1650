#!/usr/bin/env python3
"""Collect completed bench.json files into one machine-readable and markdown table."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-index", default="results/index.json")
    ap.add_argument("--out-md", default="results/summary.md")
    return ap.parse_args()


def median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def main() -> int:
    a = parse_args()
    rows = []
    for p in sorted((ROOT / "results").glob("*/bench.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        runs = d.get("runs") or []
        if not runs:
            continue
        meta = d.get("meta", {})
        for run in runs:
            reps = run.get("reps") or []
            if not reps:
                continue
            cold = reps[0].get("cold") or {}
            if cold.get("ttft_s") is None:
                continue
            sm = run.get("summary") or {}
            peak = run.get("peak") or {}
            cache_reused = sm.get("cache_reused_tokens_median")
            if cache_reused is None:
                cache_reused = median([
                    ((r.get("cache") or {}).get("timings") or {}).get("cache_n")
                    for r in reps
                ])
            rows.append({
                "tag": p.parent.name, "variant": meta.get("variant"),
                "quant": meta.get("quant"), "length": run.get("length"),
                "ctx": run.get("ctx"), "repeats": len(reps),
                "ttft_s": sm.get("cold_ttft_s_median"), "prefill_tok_s": sm.get("cold_prompt_per_s_median"),
                "decode_tok_s": sm.get("cold_decode_per_s_median"),
                "cache_ttft_s": sm.get("cache_ttft_s_median"),
                "cache_hit_tokens": cache_reused,
                "decode_source": "32-token bench",
                "startup_s": run.get("startup_s"),
                "peak_rss_gib": (peak.get("rss_kb") or 0) / 1024**2,
                "peak_swap_gib": (peak.get("swap_used_kb") or 0) / 1024**2,
                "peak_gpu_gib": (peak.get("gpu_used_mib") or 0) / 1024,
                "process_vmswap_gib": ((peak.get("final") or {}).get("VmSwap") or 0) / 1024**2,
                "read_gib": (peak.get("read_bytes") or 0) / 1024**3,
                "args": meta.get("server_args"), "binary": meta.get("binary"),
                "argv": meta.get("argv"),
            })
    # A 256-token interleaved run is the authoritative 4K decode measurement for
    # these tags; the old bench files used 32-token generations.
    dec_path = ROOT / "results" / "decode-interleaved" / "decode.json"
    if dec_path.exists():
        try:
            dec_summary = json.loads(dec_path.read_text()).get("summary", {})
        except Exception:
            dec_summary = {}
        overlay = {"A1-final-q8-4k": "A1-no-ot", "A1-ot-4k": "A1-ot"}
        for r in rows:
            key = overlay.get(r["tag"])
            item = dec_summary.get(key) if key else None
            if item and item.get("decode_median") is not None:
                r["decode_tok_s"] = item["decode_median"]
                r["decode_source"] = "256-token interleaved"
    index_path = ROOT / a.out_index if not Path(a.out_index).is_absolute() else Path(a.out_index)
    md_path = ROOT / a.out_md if not Path(a.out_md).is_absolute() else Path(a.out_md)
    index_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    lines = [
        "| tag | variant | ctx | TTFT s | prefill tok/s | decode tok/s | cache TTFT s | peak RSS GiB | swap GiB | GPU GiB | read GiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['tag']} | {r['variant']} | {r['length']} | {r['ttft_s']:.1f} | {r['prefill_tok_s'] or 0:.1f} | {r['decode_tok_s'] or 0:.2f} | {r['cache_ttft_s'] or 0:.2f} | {r['peak_rss_gib']:.2f} | {r['peak_swap_gib']:.2f} | {r['peak_gpu_gib']:.2f} | {r['read_gib']:.2f} |")
    text = "\n".join(lines) + ("\n\n4K A1 and A1-`-ot` decode use `results/decode-interleaved/decode.json` "
                                "(5 reps, 256 tokens). B-smoke is kept as measured (f16 KV, 32 tokens); "
                                "the 256-token B comparison is in the interleaved file. Other decode values "
                                "are from the original bench runs (32 tokens).\n")
    md_path.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
