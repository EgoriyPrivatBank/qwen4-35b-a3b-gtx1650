#!/usr/bin/env python3
"""Probe cold TTFT for a controlled prompt length and server configuration.

Unlike bench.py, this script can evict the model/PLE files from the Linux page
cache before each repetition (POSIX_FADV_DONTNEED) and records the resident
bytes and process IO for every repetition.  It is intended for the TTFT
reconciliation in REPORT.md section 10, not as a general benchmark.

Example:
  python3 scripts/ttft_probe.py --variant A1 --prompt-tokens 4096 \
      --ctx 5120 --ctk q8_0 --ctv q8_0 --repeats 3 --tag ttft-final-4k \
      --evict-each
Raw JSON: results/<tag>/ttft.json
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_runner as L


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A1")
    ap.add_argument("--bin", default="engines/llama.cpp/cuda/llama-server")
    ap.add_argument("--libdir", action="append", default=[])
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--ctx", type=int, default=0, help="0 = prompt-tokens + 1024")
    ap.add_argument("--predict", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--n-cpu-moe", type=int, default=39)
    ap.add_argument("--cpu-moe", action="store_true")
    ap.add_argument("--repack", action="store_true")
    ap.add_argument("--no-repack", action="store_true")
    ap.add_argument("--mlock", action="store_true")
    ap.add_argument("--override-tensor", action="append", default=[])
    ap.add_argument("--fa", default="on")
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--load-mode", default="mmap")
    ap.add_argument("--lazy-mode", default="on")
    ap.add_argument("--slot-save-path", action="store_true")
    ap.add_argument("--evict-each", action="store_true",
                    help="try to evict model/PLE pages before every repetition; "
                         "mapped pages may survive, so use separate --evict-before-start "
                         "runs for cold repetitions")
    ap.add_argument("--evict-before-start", action="store_true",
                    help="drop model/PLE page cache before launching the server")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=18400)
    ap.add_argument("--extra", default="")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--startup-timeout", type=float, default=3600.0)
    a = ap.parse_args()
    a.no_repack = bool(a.no_repack)
    if not a.ctx:
        a.ctx = a.prompt_tokens + 1024
    return a


def resident_bytes(paths: list[str]) -> int | None:
    try:
        out = subprocess.check_output(
            ["fincore", "-J", "-b", *paths], text=True, timeout=60,
        )
        data = json.loads(out)
        return sum(int(x.get("res", 0)) for x in data.get("fincore", []))
    except Exception:
        return None


def evict(paths: list[str]) -> None:
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except Exception as exc:
            print(f"evict failed for {path}: {exc}", file=sys.stderr)


def main() -> int:
    a = parse_args()
    v = L.load_variants()[a.variant]
    model = L.resolve_root(v["model"])
    ple = L.resolve_root(v.get("ple"))
    binary = L.resolve_root(a.bin)
    if not Path(model).exists():
        raise SystemExit(f"model missing: {model}")
    if ple and not Path(ple).exists():
        raise SystemExit(f"PLE table missing: {ple}")
    if not Path(binary).exists():
        raise SystemExit(f"binary missing: {binary}")
    files = [model] + ([ple] if ple else [])

    outdir = L.ROOT / "results" / a.tag
    outdir.mkdir(parents=True, exist_ok=True)
    logdir = L.ROOT / "logs" / a.tag
    logdir.mkdir(parents=True, exist_ok=True)
    if a.slot_save_path:
        slot_dir = outdir / "slots"
        slot_dir.mkdir(exist_ok=True)
        a.extra = (a.extra + f" --slot-save-path {slot_dir}").strip()

    env_extra = {}
    libdirs = [str(Path(binary).parent)] + a.libdir
    libdirs = [str(L.resolve_root(x)) if not os.path.isabs(x) else x for x in libdirs]
    env_extra["LD_LIBRARY_PATH"] = ":".join(
        libdirs + [os.environ.get("LD_LIBRARY_PATH", "")]
    )

    if a.evict_before_start:
        evict(files)
        time.sleep(0.5)
    result = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "variant": a.variant,
            "model": v["model"],
            "ple": v.get("ple"),
            "binary": a.bin,
            "binary_version": L.version_text(binary),
            "server_args": L.build_server_args(a),
            "prompt_tokens_requested": a.prompt_tokens,
            "ctx": a.ctx,
            "predict": a.predict,
            "repeats": a.repeats,
            "evict_each": a.evict_each,
            "evict_before_start": a.evict_before_start,
            "argv": sys.argv,
            "resident_bytes_before_start": resident_bytes(files),
            "baseline": {
                "mem_available_kb": L.meminfo().get("MemAvailable"),
                "swap_used_kb": L.meminfo().get("SwapTotal", 0)
                - L.meminfo().get("SwapFree", 0),
                "gpu_used_mib": L.gpu_used(),
            },
        },
        "reps": [],
    }
    outfile = outdir / "ttft.json"
    outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))

    srv = L.launch_server(
        str(binary), model, ple, a.ctx, a.port, L.build_server_args(a),
        logdir / "server.log", env_extra=env_extra,
        timeout=a.startup_timeout,
    )
    result["meta"]["startup_s"] = srv.ready_s
    result["meta"]["startup_peak"] = srv.startup_peak
    result["meta"]["props"] = srv.props
    outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    try:
        ftoks = L.tokenize(srv.base, L.DEFAULT_FILLER)
        if not ftoks:
            raise RuntimeError("tokenization returned zero tokens")
        prompt = (ftoks * (a.prompt_tokens // len(ftoks) + 2))[:a.prompt_tokens]
        result["meta"]["prompt_tokens_actual"] = len(prompt)
        for rep in range(a.repeats):
            if a.evict_each:
                evict(files)
                time.sleep(0.5)
            resident_before = resident_bytes(files)
            io0 = L.proc_status(srv.proc.pid)
            t0 = time.perf_counter()
            r = L.completion_stream(
                srv.base, prompt, a.predict, cache_prompt=False, timeout=a.timeout,
            )
            elapsed = time.perf_counter() - t0
            io1 = L.proc_status(srv.proc.pid)
            rec = {
                "rep": rep,
                "wall_s": elapsed,
                "ttft_s": r.get("ttft_s"),
                "tokens_evaluated": r.get("tokens_evaluated"),
                "tokens_cached": r.get("tokens_cached"),
                "tokens_predicted": r.get("tokens_predicted"),
                "stop_type": r.get("stop_type"),
                "timings": r.get("timings"),
                "text": r.get("text"),
                "error": r.get("error"),
                "resident_before_bytes": resident_before,
                "read_bytes_delta": io1.get("read_bytes", 0) - io0.get("read_bytes", 0),
                "rchar_delta": io1.get("rchar", 0) - io0.get("rchar", 0),
                "mem_available_after_kb": L.meminfo().get("MemAvailable"),
                "swap_used_after_kb": L.meminfo().get("SwapTotal", 0)
                - L.meminfo().get("SwapFree", 0),
            }
            result["reps"].append(rec)
            outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    finally:
        result["peak"] = L.stop_server(srv)
        outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
