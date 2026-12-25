#!/usr/bin/env python3
"""Run a small matrix of llama.cpp configurations and collect their bench summaries.

Input: a JSON file with {"configs":[{"name":"...","args":["--n-cpu-moe","38",...]}]}.
Each entry invokes scripts/bench.py in a fresh server and writes results/<tag>/bench.json.
The aggregate is results/screen-<variant>-<stamp>.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--plan", required=True, help="JSON file with configs[]")
    ap.add_argument("--lengths", default="1024")
    ap.add_argument("--repeats", default="1")
    ap.add_argument("--predict", default="32")
    ap.add_argument("--stamp", default=None)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    stamp = a.stamp or time.strftime("%Y%m%d-%H%M%S")
    rows = []
    for c in plan["configs"]:
        name = c["name"]
        tag = f"screen-{a.variant}-{name}-{stamp}"
        cmd = [sys.executable, str(ROOT / "scripts/bench.py"), "--variant", a.variant,
               "--lengths", a.lengths, "--repeats", a.repeats, "--predict", a.predict,
               "--tag", tag, *c.get("args", [])]
        print("RUN", name, " ".join(cmd), flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        bp = ROOT / "results" / tag / "bench.json"
        row = {"name": name, "tag": tag, "rc": r.returncode, "wall_s": round(time.time() - t0, 1),
               "args": c.get("args", []), "bench": str(bp.relative_to(ROOT)) if bp.exists() else None}
        if bp.exists():
            d = json.loads(bp.read_text())
            runs = d.get("runs", [])
            if runs:
                rr = runs[0].get("reps", [])
                if rr:
                    cold = rr[0].get("cold", {})
                    row.update({"ttft_s": cold.get("ttft_s"),
                                "prefill_tok_s": (cold.get("timings") or {}).get("prompt_per_second"),
                                "decode_tok_s": (cold.get("timings") or {}).get("predicted_per_second"),
                                "peak_rss_kb": (runs[0].get("peak") or {}).get("rss_kb"),
                                "peak_swap_kb": (runs[0].get("peak") or {}).get("swap_used_kb"),
                                "peak_gpu_mib": (runs[0].get("peak") or {}).get("gpu_used_mib")})
        rows.append(row)
        print("DONE", json.dumps(row, ensure_ascii=False), flush=True)
    outp = ROOT / "results" / f"screen-{a.variant}-{stamp}.json"
    outp.write_text(json.dumps({"variant": a.variant, "plan": a.plan, "lengths": a.lengths,
                                "configs": rows}, ensure_ascii=False, indent=1))
    print("wrote", outp, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
