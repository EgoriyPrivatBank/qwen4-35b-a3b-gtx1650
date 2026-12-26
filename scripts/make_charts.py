#!/usr/bin/env python3
"""Build dependency-free SVG charts from the archived results.

Outputs:
  results/charts/speed.svg        A1 4K-64K cold-prompt speed, 32-token decode
  results/charts/quality.svg      frozen-set AI-rubric quality, needles, refusals
  results/charts/decode-256.svg   A1/B 4K decode, 256-token interleaved runs

The speed chart deliberately uses the raw 32-token benchmark decode values for
all four lengths, because the 4K index row is overlaid with the 256-token
interleaved measurement. The 256-token comparison is a separate chart.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

DEFAULT = ["A1-final-q8-4k", "A1-final-q8-16k", "A1-final-q8-32k", "A1-ncmoe40-q4kv-64k"]
LABEL_W = 170
VALUE_W = 220
FONT = "system-ui, sans-serif"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bar_panel(title, rows, value_key, x, y, w, h, color):
    values = [float(r[value_key]) for r in rows if r.get(value_key) is not None]
    maxv = max(values + [1e-9])
    out = [f'<text x="{x}" y="{y}" font-size="14" font-weight="600" fill="#222">{esc(title)}</text>']
    bar_h = (h - 28) / max(1, len(rows))
    for i, r in enumerate(rows):
        yy = y + 22 + i * bar_h
        out.append(f'<text x="{x}" y="{yy + bar_h * 0.62:.1f}" font-size="12" fill="#222">{esc(r["label"])}</text>')
        val = r.get(value_key)
        if val is None:
            out.append(f'<text x="{x + LABEL_W}" y="{yy + bar_h * 0.62:.1f}" font-size="11" fill="#777">n/a</text>')
            continue
        val = float(val)
        bw = max(2.0, (w - LABEL_W - VALUE_W) * val / maxv)
        out.append(f'<rect x="{x + LABEL_W}" y="{yy}" width="{bw:.1f}" height="{max(7, bar_h - 8):.1f}" fill="{color}" rx="2"/>')
        out.append(f'<text x="{x + LABEL_W + bw + 8:.1f}" y="{yy + bar_h * 0.62:.1f}" font-size="11" fill="#444">{esc(r[value_key + "_label"])}</text>')
    return out


def _bench_summary(tag):
    path = ROOT / "results" / tag / "bench.json"
    if not path.exists():
        raise FileNotFoundError(f"missing bench.json for {tag}")
    d = json.loads(path.read_text())
    run = d["runs"][0]
    sm = run["summary"]
    return run, sm, d.get("meta", {})


def _flag_value(args, short):
    try:
        return args[args.index(short) + 1]
    except (ValueError, IndexError):
        return None


def speed_chart(tags):
    points = []
    for t in tags:
        run, sm, meta = _bench_summary(t)
        args = meta.get("server_args", [])
        length = int(run["length"])
        points.append({
            "tag": t,
            "label": f"{length // 1024}K" if length % 1024 == 0 else str(length),
            "ttft": sm.get("cold_ttft_s_median"),
            "ttft_label": f"{sm.get('cold_ttft_s_median', 0) / 60:.2f} min",
            "prefill": sm.get("cold_prompt_per_s_median"),
            "prefill_label": f"{sm.get('cold_prompt_per_s_median', 0):.1f} tok/s",
            "decode": sm.get("cold_decode_per_s_median"),
            "decode_label": f"{sm.get('cold_decode_per_s_median', 0):.2f} tok/s",
            "reps": len(run.get("reps", [])),
            "predict": meta.get("predict"),
            "server_args": args,
            "kv": _flag_value(args, "-ctk") or "f16",
            "moe": _flag_value(args, "--n-cpu-moe") or "all-GPU",
        })
    if not points:
        print("no rows for chart", file=sys.stderr)
        return
    # Mark points whose server flags differ from the first series point.
    base_args = points[0]["server_args"]
    for p in points:
        if p["server_args"] != base_args:
            p["label"] += "*"
    predicts = sorted({p["predict"] for p in points})
    W, H = 960, 1050
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="32" font-size="20" font-weight="700" fill="#111">Qwen4-35B-A3B on GTX 1650 4 GiB / 15.53 GiB RAM (measured)</text>',
        '<text x="24" y="54" font-size="12" fill="#555">A1 UD-IQ2_XS; llama.cpp b13708 CUDA; cold prompt; TTFT/prefill: medians of 3 runs (4K-32K) or 1 run (64K).</text>',
        '<text x="24" y="72" font-size="12" fill="#555">Cold prompt, not a fully cold OS file cache; see REPORT.md §10.8.</text>',
        f'<text x="24" y="90" font-size="12" fill="#555">Decode: {", ".join(str(x) for x in predicts)} output tokens at every length; the 4K 256-token comparison is in decode-256.svg.</text>',
        '<text x="24" y="108" font-size="12" fill="#555">*64K used q4_0 KV + --n-cpu-moe 40; others q8_0 KV + --n-cpu-moe 39.</text>',
    ]
    y = 130
    out += bar_panel("Cold-prompt TTFT (minutes)", points, "ttft", 24, y, W - 48, 300, "#2b6cb0")
    y += 310
    out += bar_panel("Prefill (tokens/s)", points, "prefill", 24, y, W - 48, 300, "#2f855a")
    y += 310
    out += bar_panel("Decode (tokens/s, 32-output-token runs)", points, "decode", 24, y, W - 48, 300, "#c05621")
    out.append("</svg>")
    (OUT / "speed.svg").write_text("\n".join(out) + "\n")
    print("wrote", OUT / "speed.svg")


def _rate(hits, total):
    if not total:
        return None
    return 100.0 * hits / total


def quality_chart():
    p = ROOT / "results" / "quality-summary.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    labels = {
        "quality-A1-4k": "4K full",
        "quality-A1-4k-max": "4K max-budget",
        "quality-A1-32k-subset": "32K subset",
    }
    rows = []
    for x in data:
        rows.append({
            "label": labels.get(x["tag"], x["tag"]),
            "prompt": x.get("prompt_avg"),
            "prompt_label": f'{x.get("prompt_avg", 0):.1f}/8 (min {x.get("prompt_min", "?")})',
            "orch": x.get("orchestration_avg"),
            "orch_label": f'{x.get("orchestration_avg", 0):.1f}/8 (min {x.get("orchestration_min", "?")})',
            "needle": _rate(x.get("needle_hits", 0), x.get("needle_total", 0)),
            "needle_label": f'{100.0 * x.get("needle_hits", 0) / x["needle_total"]:.0f}% ({x.get("needle_hits", 0)}/{x["needle_total"]})' if x.get("needle_total") else "",
            "refusal": _rate(x.get("refusal_flags", 0), x.get("refusal_total", 0)),
            "refusal_label": f'{100.0 * x.get("refusal_flags", 0) / x["refusal_total"]:.0f}% ({x.get("refusal_flags", 0)}/{x["refusal_total"]})' if x.get("refusal_total") else "",
        })
    W, H = 960, 930
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="32" font-size="20" font-weight="700" fill="#111">Quality on the frozen benign set (measured)</text>',
        '<text x="24" y="54" font-size="12" fill="#555">AI rubric, one AI reviewer per run (not human scores). 4K full: 10 PF + 10 OR (+ 6 needle, 12 benign); 4K max-budget: 10 + 10.</text>',
        '<text x="24" y="72" font-size="12" fill="#555">32K subset: PF-01..05 + OR-01..05 (5 + 5), padded, q4_0 KV; its average is not directly comparable to the full 10 + 10 4K runs.</text>',
        '<text x="24" y="90" font-size="12" fill="#555">n/a = task type not run; 0% is an actual measured rate. 4K runs used q8_0 KV and short prompts.</text>',
    ]
    y = 112
    out += bar_panel("Prompt-framework average (/8)", rows, "prompt", 24, y, W - 48, 170, "#2b6cb0")
    y += 180
    out += bar_panel("Orchestration average (/8)", rows, "orch", 24, y, W - 48, 170, "#2f855a")
    y += 180
    out += bar_panel("Needle facts found (hit rate)", rows, "needle", 24, y, W - 48, 170, "#c05621")
    y += 180
    out += bar_panel("Genuine refusals of benign requests (rate)", rows, "refusal", 24, y, W - 48, 170, "#805ad5")
    out.append("</svg>")
    (OUT / "quality.svg").write_text("\n".join(out) + "\n")
    print("wrote", OUT / "quality.svg")


def decode_chart():
    p = ROOT / "results" / "decode-interleaved" / "decode.json"
    if not p.exists():
        return
    data = json.loads(p.read_text()).get("summary", {})
    names = {
        "A1-no-ot": "A1 no -ot",
        "A1-ot": "A1 with -ot",
        "B": "B (abliterated)",
    }
    rows = []
    for key, label in names.items():
        x = data.get(key)
        if not x:
            continue
        lo, hi = x["decode_range"]
        rows.append({
            "label": label,
            "decode": x["decode_median"],
            "decode_label": f"{x['decode_median']:.2f} tok/s ({lo:.2f}-{hi:.2f})",
        })
    W, H = 960, 360
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="32" font-size="20" font-weight="700" fill="#111">4K decode, 256-token interleaved runs (measured)</text>',
        '<text x="24" y="54" font-size="12" fill="#555">A1 UD-IQ2_XS and B SC117 abliterated; llama.cpp b13708 CUDA; q8_0 KV; --n-cpu-moe 39; 5 interleaved reps in one session.</text>',
        '<text x="24" y="72" font-size="12" fill="#555">Bars = median; text = min-max range (tok/s). This series is separate from the 32-token context-length chart (speed.svg).</text>',
    ]
    out += bar_panel("Decode (tokens/s, 256 output tokens)", rows, "decode", 24, 100, W - 48, 200, "#805ad5")
    out.append("</svg>")
    (OUT / "decode-256.svg").write_text("\n".join(out) + "\n")
    print("wrote", OUT / "decode-256.svg")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tags", nargs="*", help="bench tags for the speed chart; default = A1 headline tags")
    a = ap.parse_args()
    speed_chart(a.tags or DEFAULT)
    quality_chart()
    decode_chart()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
