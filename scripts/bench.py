#!/usr/bin/env python3
"""Benchmark llama-server: cold prefill, decode, TTFT, prompt-cache reuse and memory.

Example:
  python3 scripts/bench.py --variant A1 --lengths 4096,16384 --repeats 1 --tag A1-smoke
A server is started separately for each length with -c = length + ctx-extra.
Raw JSON is written to results/<tag>/bench.json.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_runner as L


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["A1", "A2", "A3", "B", "C"])
    ap.add_argument("--bin", default="engines/llama.cpp/cuda/llama-server")
    ap.add_argument("--libdir", action="append", default=[])
    ap.add_argument("--lengths", default="4096,16384,32768,65536")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--predict", type=int, default=128)
    ap.add_argument("--cache-predict", type=int, default=8)
    ap.add_argument("--ctx-extra", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--n-cpu-moe", type=int, default=38)
    ap.add_argument("--cpu-moe", action="store_true")
    ap.add_argument("--repack", action="store_true", help="explicitly enable repack (already default)")
    ap.add_argument("--no-repack", action="store_true", help="disable weight repacking")
    ap.add_argument("--mlock", action="store_true")
    ap.add_argument("--override-tensor", action="append", default=[], help="extra -ot patterns; empty by default because -ot per_layer_token_embd=CPU disables lazy read in b13708")
    ap.add_argument("--fa", default="on")
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--load-mode", default="mmap")
    ap.add_argument("--lazy-mode", default="on")
    ap.add_argument("--extra", default="")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--startup-timeout", type=float, default=3600.0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--status-file", default=None)
    a = ap.parse_args()
    a.no_repack = bool(a.no_repack)
    if a.tag is None:
        a.tag = f"{a.variant}-{a.ctk}-{a.ctv}-t{a.threads}-ncmoe{a.n_cpu_moe}"
    return a


def median(vals: list[float]) -> float | None:
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def main() -> int:
    a = parse_args()
    variants = L.load_variants()
    v = variants[a.variant]
    model = L.resolve_root(v["model"])
    ple = L.resolve_root(v.get("ple"))
    binary = L.resolve_root(a.bin)
    if not Path(model).exists():
        raise SystemExit(f"model missing: {model}")
    if ple and not Path(ple).exists():
        raise SystemExit(f"PLE table missing: {ple}")
    if not Path(binary).exists():
        raise SystemExit(f"binary missing: {binary}")
    lengths = [int(x) for x in a.lengths.split(",") if x.strip()]
    outdir = L.ROOT / "results" / a.tag
    outdir.mkdir(parents=True, exist_ok=True)
    logdir = L.ROOT / "logs" / a.tag
    logdir.mkdir(parents=True, exist_ok=True)
    env_extra = {}
    libdirs = [a.bin.rsplit("/", 1)[0]] + a.libdir
    libdirs = [str(L.resolve_root(x)) if not os.path.isabs(x) else x for x in libdirs]
    env_extra["LD_LIBRARY_PATH"] = ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])

    baseline = L.meminfo()
    session = {k: os.environ.get(k, "") for k in ("XDG_SESSION_TYPE", "WAYLAND_DISPLAY", "DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE")}
    result = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "variant": a.variant,
            "label": v.get("label"),
            "source": v.get("source"),
            "quant": v.get("quant"),
            "model": v["model"],
            "ple": v.get("ple"),
            "binary": a.bin,
            "binary_version": L.version_text(binary),
            "server_args": L.build_server_args(a),
            "argv": sys.argv,
            "host": {"cpu": "Ryzen 7 5700X", "ram_gb": 15.53, "gpu": "GTX 1650 4GB"},
            "lengths": lengths,
            "repeats": a.repeats,
            "predict": a.predict,
            "cache_predict": a.cache_predict,
            "system": {
                "mem_total_kb": L.meminfo().get("MemTotal"),
                "swap_total_kb": L.meminfo().get("SwapTotal"),
            },
            "baseline": baseline,
            "baseline_gpu_used_mib": L.gpu_used(),
            "session": session,
        },
        "runs": [],
    }
    outfile = outdir / "bench.json"
    outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))

    for i, length in enumerate(lengths):
        ctx = length + a.ctx_extra
        port = a.port + i * 2
        print(f"[{a.tag}] length={length} ctx={ctx} port={port}", flush=True)
        srv = None
        run = {"length": length, "ctx": ctx, "port": port, "reps": []}
        try:
            srv = L.launch_server(
                str(binary), model, ple, ctx, port, L.build_server_args(a),
                logdir / f"server-{length}.log", env_extra=env_extra,
                timeout=a.startup_timeout,
            )
            run["startup_s"] = srv.ready_s
            run["startup_peak"] = srv.startup_peak
            run["baseline"] = srv.baseline
            run["props"] = srv.props
            base = srv.base
            ftoks = L.tokenize(base, L.DEFAULT_FILLER)
            if not ftoks:
                raise RuntimeError("tokenization returned zero tokens")
            prompt = (ftoks * (length // len(ftoks) + 2))[:length]
            for rep in range(a.repeats):
                L.post_erase(base)
                io0 = L.proc_status(srv.proc.pid)
                cold = L.completion_stream(base, prompt, a.predict, cache_prompt=False,
                                           timeout=a.timeout)
                io1 = L.proc_status(srv.proc.pid)
                cache = None
                if not a.no_cache:
                    io2 = L.proc_status(srv.proc.pid)
                    cache = L.completion_stream(base, prompt, a.cache_predict,
                                                 cache_prompt=True, timeout=a.timeout)
                    io3 = L.proc_status(srv.proc.pid)
                    cache["read_bytes_delta"] = io3.get("read_bytes", 0) - io2.get("read_bytes", 0)
                    cache["rchar_delta"] = io3.get("rchar", 0) - io2.get("rchar", 0)
                cold["read_bytes_delta"] = io1.get("read_bytes", 0) - io0.get("read_bytes", 0)
                cold["rchar_delta"] = io1.get("rchar", 0) - io0.get("rchar", 0)
                run["reps"].append({"rep": rep, "cold": cold, "cache": cache})
                print(f"  rep {rep}: cold ttft={cold.get('ttft_s')} prefill={cold.get('timings', {}).get('prompt_per_second')} decode={cold.get('timings', {}).get('predicted_per_second')} prompt_n={cold.get('timings', {}).get('prompt_n')} cache_n={cold.get('timings', {}).get('cache_n')} cache_ttft={cache.get('ttft_s') if cache else None}", flush=True)
            run["peak"] = L.stop_server(srv)
            srv = None
        except Exception as e:
            run["error"] = repr(e)
            print(f"  ERROR: {e!r}", flush=True)
            if srv is not None:
                try:
                    run["peak"] = L.stop_server(srv)
                except Exception:
                    pass
        # aggregate
        colds = [r["cold"] for r in run.get("reps", [])]
        caches = [r["cache"] for r in run.get("reps", []) if r.get("cache")]
        run["summary"] = {
            "cold_ttft_s_median": median([c.get("ttft_s") for c in colds]),
            "cold_prompt_per_s_median": median([c.get("timings", {}).get("prompt_per_second") for c in colds]),
            "cold_decode_per_s_median": median([c.get("timings", {}).get("predicted_per_second") for c in colds]),
            "cold_wall_s_median": median([c.get("wall_s") for c in colds]),
            "cold_prompt_tokens_median": median([c.get("timings", {}).get("prompt_n") for c in colds]),
            "cold_reused_tokens_median": median([c.get("timings", {}).get("cache_n") for c in colds]),
            "cold_read_bytes_median": median([c.get("read_bytes_delta") for c in colds]),
            "cache_ttft_s_median": median([c.get("ttft_s") for c in caches]),
            "cache_prompt_tokens_median": median([c.get("timings", {}).get("prompt_n") for c in caches]),
            "cache_reused_tokens_median": median([c.get("timings", {}).get("cache_n") for c in caches]),
            "cache_decode_per_s_median": median([c.get("timings", {}).get("predicted_per_second") for c in caches]),
            "peak_rss_kb": run.get("peak", {}).get("rss_kb"),
            "peak_hwm_kb": run.get("peak", {}).get("hwm_kb"),
            "peak_gpu_used_mib": run.get("peak", {}).get("gpu_used_mib"),
            "peak_mem_available_min_kb": run.get("peak", {}).get("mem_available_min_kb"),
            "peak_swap_used_kb": run.get("peak", {}).get("swap_used_kb"),
            "peak_read_bytes": run.get("peak", {}).get("read_bytes"),
        }
        result["runs"].append(run)
        outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
        if a.status_file:
            Path(a.status_file).write_text(json.dumps({"tag": a.tag, "last_length": length, "runs": len(result["runs"])}, ensure_ascii=False))
    print(f"wrote {outfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
