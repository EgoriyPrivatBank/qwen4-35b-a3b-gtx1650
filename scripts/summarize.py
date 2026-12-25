#!/usr/bin/env python3
"""Collect completed bench.json files into one machine-readable and markdown table."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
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
            rows.append({
                "tag": p.parent.name, "variant": meta.get("variant"),
                "quant": meta.get("quant"), "length": run.get("length"),
                "ctx": run.get("ctx"), "repeats": len(reps),
                "ttft_s": sm.get("cold_ttft_s_median"), "prefill_tok_s": sm.get("cold_prompt_per_s_median"),
                "decode_tok_s": sm.get("cold_decode_per_s_median"),
                "cache_ttft_s": sm.get("cache_ttft_s_median"),
                "cache_hit_tokens": sm.get("cache_cached_tokens_median"),
                "startup_s": run.get("startup_s"),
                "peak_rss_gib": (peak.get("rss_kb") or 0) / 1024**2,
                "peak_swap_gib": (peak.get("swap_used_kb") or 0) / 1024**2,
                "peak_gpu_gib": (peak.get("gpu_used_mib") or 0) / 1024,
                "process_vmswap_gib": ((peak.get("final") or {}).get("VmSwap") or 0) / 1024**2,
                "read_gib": (peak.get("read_bytes") or 0) / 1024**3,
                "args": meta.get("server_args"), "binary": meta.get("binary"),
                "argv": meta.get("argv"),
            })
    (ROOT / "results" / "index.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    lines = [
        "| tag | variant | ctx | TTFT s | prefill tok/s | decode tok/s | cache TTFT s | peak RSS GiB | swap GiB | GPU GiB | read GiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['tag']} | {r['variant']} | {r['length']} | {r['ttft_s']:.1f} | {r['prefill_tok_s'] or 0:.1f} | {r['decode_tok_s'] or 0:.2f} | {r['cache_ttft_s'] or 0:.2f} | {r['peak_rss_gib']:.2f} | {r['peak_swap_gib']:.2f} | {r['peak_gpu_gib']:.2f} | {r['read_gib']:.2f} |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "summary.md").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
