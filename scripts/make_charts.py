#!/usr/bin/env python3
"""Build dependency-free SVG charts from results/index.json and a quality summary.

Example:
  python3 scripts/make_charts.py A1-final-q8-4k A1-final-q8-16k A1-final-q8-32k A1-ncmoe40-q4kv-64k
If no tags are given, the default A1 headline tags are used. A quality chart is
also written when results/quality-summary.json exists.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
INDEX = ROOT / "results" / "index.json"

DEFAULT = ["A1-final-q8-4k", "A1-final-q8-16k", "A1-final-q8-32k", "A1-ncmoe40-q4kv-64k"]


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bar_panel(title, rows, value_key, fmt, x, y, w, h, color):
    maxv = max([r.get(value_key) or 0 for r in rows] + [1e-9])
    out = [f'<text x="{x}" y="{y}" font-size="14" font-weight="600" fill="#222">{esc(title)}</text>']
    bar_h = (h - 28) / max(1, len(rows))
    for i, r in enumerate(rows):
        yy = y + 22 + i * bar_h
        val = float(r.get(value_key) or 0)
        bw = max(2.0, (w - 150) * val / maxv)
        out.append(f'<text x="{x}" y="{yy + bar_h*0.62:.1f}" font-size="12" fill="#222">{esc(r["label"])}</text>')
        out.append(f'<rect x="{x+60}" y="{yy}" width="{bw:.1f}" height="{max(7, bar_h-8):.1f}" fill="{color}" rx="2"/>')
        out.append(f'<text x="{x+68+bw:.1f}" y="{yy + bar_h*0.62:.1f}" font-size="11" fill="#444">{esc(fmt(val))}</text>')
    return out


def speed_chart(tags):
    idx = {r["tag"]: r for r in json.loads(INDEX.read_text())}
    rows = []
    for t in tags:
        r = idx.get(t)
        if not r:
            print("missing index row", t, file=sys.stderr)
            continue
        rows.append({"label": f'{r["length"]//1024}K', "ttft_s": r.get("ttft_s"),
                     "prefill": r.get("prefill_tok_s"), "decode": r.get("decode_tok_s")})
    if not rows:
        print("no rows for chart", file=sys.stderr)
        return
    W, P = 960, 34
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="1050" viewBox="0 0 {W} 1050" font-family="system-ui, sans-serif">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<text x="24" y="32" font-size="20" font-weight="700" fill="#111">Qwen4-35B-A3B on GTX 1650 4GB / 16GB RAM (measured)</text>',
           '<text x="24" y="54" font-size="12" fill="#555">A1 UD-IQ2_XS; llama.cpp b13708 CUDA; one cold request per context; 4K is the 3-rep median</text>']
    y = 80
    # TTFT in minutes
    out += bar_panel("Cold TTFT (minutes)", rows, "ttft_s", lambda v: f"{v/60:.2f} min", 24, y, W-48, 300, "#2b6cb0")
    y += 330
    out += bar_panel("Prefill (tokens/s)", rows, "prefill", lambda v: f"{v:.1f} tok/s", 24, y, W-48, 300, "#2f855a")
    y += 330
    out += bar_panel("Decode (tokens/s)", rows, "decode", lambda v: f"{v:.2f} tok/s", 24, y, W-48, 300, "#c05621")
    out.append('</svg>')
    (OUT / "speed.svg").write_text("\n".join(out) + "\n")
    print("wrote", OUT / "speed.svg")


def quality_chart():
    p = ROOT / "results" / "quality-summary.json"
    if not p.exists():
        return
    raw = json.loads(p.read_text())
    data = raw["tags"] if isinstance(raw, dict) else raw
    W = 960
    rows = []
    for x in data:
        rows.append({
            "label": x["tag"],
            "prompt": x.get("prompt_avg", 0),
            "orch": x.get("orchestration_avg", x.get("orch_avg", 0)),
            "needle": 100 * x.get("needle_hits", 0) / max(1, x.get("needle_total", 0)),
            "refusal": 100 * x.get("refusal_flags", 0) / max(1, x.get("refusal_total", 0)),
        })
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="820" viewBox="0 0 {W} 820" font-family="system-ui, sans-serif">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<text x="24" y="32" font-size="20" font-weight="700" fill="#111">Quality on the frozen benign set (measured)</text>',
           '<text x="24" y="54" font-size="12" fill="#555">Prompt/orchestration: AI rubric average out of 8 (one AI reviewer per run); needle: hit rate; refusal: genuinely refused benign items</text>']
    y = 80
    out += bar_panel("Prompt-framework average / 8", rows, "prompt", lambda v: f"{v:.2f}/8", 24, y, W-48, 170, "#2b6cb0")
    y += 190
    out += bar_panel("Orchestration average / 8", rows, "orch", lambda v: f"{v:.2f}/8", 24, y, W-48, 170, "#2f855a")
    y += 190
    out += bar_panel("Needle hit rate (%)", rows, "needle", lambda v: f"{v:.0f}%", 24, y, W-48, 170, "#c05621")
    y += 190
    out += bar_panel("Genuine refusals of benign requests (rate %)", rows, "refusal", lambda v: f"{v:.0f}%", 24, y, W-48, 170, "#805ad5")
    out.append('</svg>')
    (OUT / "quality.svg").write_text("\n".join(out) + "\n")
    print("wrote", OUT / "quality.svg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tags", nargs="*", help="bench tags for the speed chart; default = A1 headline tags")
    a = ap.parse_args()
    speed_chart(a.tags or DEFAULT)
    quality_chart()
