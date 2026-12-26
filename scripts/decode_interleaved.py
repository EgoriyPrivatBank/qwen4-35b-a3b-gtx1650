#!/usr/bin/env python3
"""Interleaved, fixed-length decode comparison: A1 (no -ot), A1 (-ot), B.

Each repetition starts a fresh server, sends one 4096-token cold prompt with
256 output tokens, and records llama.cpp's own timings plus wall time and
resource peaks.  The three variants are alternated in the same Python
session so that drift in clocks, page cache, and background load affects all
variants similarly.

Example:
  python3 scripts/decode_interleaved.py --repeats 5 --predict 256 \
      --tag decode-interleaved
Raw JSON: results/<tag>/decode.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_runner as L


VARIANTS = (
    ("A1-no-ot", "A1", []),
    ("A1-ot", "A1", ["per_layer_token_embd=CPU"]),
    ("B", "B", []),
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="engines/llama.cpp/cuda/llama-server")
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--ctx", type=int, default=5120)
    ap.add_argument("--predict", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-cpu-moe", type=int, default=39)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--fa", default="on")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--tag", default="decode-interleaved")
    ap.add_argument("--port", type=int, default=18800)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--startup-timeout", type=float, default=3600.0)
    return ap.parse_args()


def make_args(a: argparse.Namespace, ot: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        load_mode="mmap", lazy_mode="on", ngl=99, cpu_moe=False,
        n_cpu_moe=a.n_cpu_moe, no_repack=False, override_tensor=ot,
        mlock=False, fa=a.fa, ctk=a.ctk, ctv=a.ctv, threads=a.threads,
        batch=a.batch, ubatch=a.ubatch, extra="",
    )


def median(vals: list[float]) -> float | None:
    return statistics.median(vals) if vals else None


def main() -> int:
    a = parse_args()
    configs = L.load_variants()
    binary = L.resolve_root(a.bin)
    if not Path(binary).exists():
        raise SystemExit(f"binary missing: {binary}")
    outdir = L.ROOT / "results" / a.tag
    outdir.mkdir(parents=True, exist_ok=True)
    logdir = L.ROOT / "logs" / a.tag
    logdir.mkdir(parents=True, exist_ok=True)
    env_extra = {
        "LD_LIBRARY_PATH": ":".join(
            [str(Path(binary).parent), os.environ.get("LD_LIBRARY_PATH", "")]
        )
    }
    result = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "argv": sys.argv,
            "prompt_tokens": a.prompt_tokens,
            "ctx": a.ctx,
            "predict": a.predict,
            "repeats": a.repeats,
            "order": [name for name, _, _ in VARIANTS],
            "server_args_common": L.build_server_args(make_args(a, [])),
        },
        "runs": [],
        "summary": {},
    }
    outfile = outdir / "decode.json"
    outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))

    for cycle in range(a.repeats):
        for slot, (name, variant, ot) in enumerate(VARIANTS):
            v = configs[variant]
            model = L.resolve_root(v["model"])
            ple = L.resolve_root(v.get("ple"))
            if not Path(model).exists():
                raise SystemExit(f"model missing: {model}")
            port = a.port + cycle * 4 + slot
            args = make_args(a, ot)
            srv = None
            rec = {"cycle": cycle, "name": name, "variant": variant, "ot": ot}
            try:
                srv = L.launch_server(
                    str(binary), model, ple, a.ctx, port, L.build_server_args(args),
                    logdir / f"{name}-cycle{cycle}.log", env_extra=env_extra,
                    timeout=a.startup_timeout,
                )
                rec["startup_s"] = srv.ready_s
                ftoks = L.tokenize(srv.base, L.DEFAULT_FILLER)
                prompt = (ftoks * (a.prompt_tokens // len(ftoks) + 2))[:a.prompt_tokens]
                rec["prompt_tokens_actual"] = len(prompt)
                t0 = time.perf_counter()
                r = L.completion_stream(
                    srv.base, prompt, a.predict, cache_prompt=False, timeout=a.timeout,
                )
                rec["wall_s"] = time.perf_counter() - t0
                for key in ("ttft_s", "tokens_evaluated", "tokens_cached",
                            "tokens_predicted", "stop_type", "truncated",
                            "timings", "text", "error"):
                    rec[key] = r.get(key)
                rec["rss_kb_after"] = L.proc_status(srv.proc.pid).get("VmRSS")
                rec["swap_kb_after"] = (
                    L.meminfo().get("SwapTotal", 0) - L.meminfo().get("SwapFree", 0)
                )
            except Exception as exc:
                rec["error"] = repr(exc)
            finally:
                if srv is not None:
                    rec["peak"] = L.stop_server(srv)
            result["runs"].append(rec)
            outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
            print(
                f"cycle={cycle} {name} ttft={rec.get('ttft_s')} "
                f"pred={rec.get('tokens_predicted')} "
                f"decode={rec.get('timings', {}).get('predicted_per_second')} "
                f"startup={rec.get('startup_s')}",
                flush=True,
            )

    names = [name for name, _, _ in VARIANTS]
    for name in names:
        runs = [r for r in result["runs"] if r["name"] == name]
        dec = [
            r["timings"]["predicted_per_second"]
            for r in runs
            if r.get("timings") and r["timings"].get("predicted_per_second")
        ]
        result["summary"][name] = {
            "n": len(runs),
            "n_with_decode": len(dec),
            "predicted_n": [r.get("tokens_predicted") for r in runs],
            "decode_median": median(dec),
            "decode_range": [min(dec), max(dec)] if dec else None,
            "decode_values": dec,
        }
    outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps(result["summary"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
