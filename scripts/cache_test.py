#!/usr/bin/env python3
"""Measure prompt-cache reuse across turns for shared 4K/16K/32K prefixes.

Each turn appends a new 500-token tail plus the previous answer; llama-server
reports `tokens_evaluated` and `tokens_cached` for each request.

Example:
  python3 scripts/cache_test.py --variant A1 --tag cache-A1-4k
Raw JSON: results/<tag>/cache.json
"""
from __future__ import annotations

import argparse
import json
import os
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
    ap.add_argument("--lengths", default="4096,16384,32768")
    ap.add_argument("--tail", type=int, default=500)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--predict", type=int, default=16)
    ap.add_argument("--tag", default="cache-A1")
    ap.add_argument("--port", type=int, default=18300)
    ap.add_argument("--ctx", type=int, default=35840)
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
    ap.add_argument("--extra", default="")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--startup-timeout", type=float, default=3600.0)
    a = ap.parse_args()
    a.no_repack = bool(a.no_repack)
    return a


def main() -> int:
    a = parse_args()
    v = L.load_variants()[a.variant]
    model = L.resolve_root(v["model"])
    ple = L.resolve_root(v.get("ple"))
    binary = L.resolve_root(a.bin)
    outdir = L.ROOT / "results" / a.tag
    outdir.mkdir(parents=True, exist_ok=True)
    logdir = L.ROOT / "logs" / a.tag
    logdir.mkdir(parents=True, exist_ok=True)
    # llama-server only exposes /slots/0?action=erase when --slot-save-path
    # is set; without it post_erase silently has no effect and the next
    # length would inherit the previous prefix. Enable it for this test.
    slot_dir = outdir / "slots"
    slot_dir.mkdir(exist_ok=True)
    if "--slot-save-path" not in a.extra:
        a.extra = (a.extra + f" --slot-save-path {slot_dir}").strip()
    env_extra = {}
    if os.path.exists(binary):
        libdirs = [str(Path(binary).parent)] + a.libdir
        libdirs = [str(L.resolve_root(x)) if not os.path.isabs(x) else x for x in libdirs]
        env_extra["LD_LIBRARY_PATH"] = ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])
    result = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "variant": a.variant,
            "model": v["model"],
            "ple": v.get("ple"),
            "binary": a.bin,
            "binary_version": L.version_text(binary),
            "server_args": L.build_server_args(a),
            "lengths": [int(x) for x in a.lengths.split(",") if x.strip()],
            "tail_tokens": a.tail,
            "turns": a.turns,
            "predict": a.predict,
            "argv": sys.argv,
        },
        "turns": [],
    }
    outfile = outdir / "cache.json"
    outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    srv = L.launch_server(str(binary), model, ple, a.ctx, a.port, L.build_server_args(a),
                          logdir / "server.log", env_extra=env_extra,
                          timeout=a.startup_timeout)
    result["meta"]["startup_s"] = srv.ready_s
    result["meta"]["startup_peak"] = srv.startup_peak
    result["meta"]["props"] = srv.props
    try:
        unit = L.DEFAULT_FILLER
        unit_tokens = L.tokenize(srv.base, unit)
        tail_unit_tokens = None
        for length in [int(x) for x in a.lengths.split(",") if x.strip()]:
            L.post_erase(srv.base)
            prefix = (unit_tokens * (length // len(unit_tokens) + 2))[:length]
            # A per-turn tail is different text, so a cached prefix must cover
            # the previous history up to (but not including) this tail.
            tail_text = (f"Turn {length}: the next note is routine and unrelated. "
                         + unit)
            tail_all = L.tokenize(srv.base, tail_text * 20)
            if len(tail_all) < a.tail:
                raise RuntimeError(f"tail tokenizer returned only {len(tail_all)} tokens")
            prompt = prefix + tail_all[:a.tail]
            for turn in range(a.turns):
                if turn:
                    # Keep the previous answer in the conversation, then append
                    # a fresh tail. The previous answer is what a real chat does.
                    prompt = prompt + prev_tokens + tail_all[(turn * a.tail) % max(1, len(tail_all) - a.tail):][:a.tail]
                t0 = time.perf_counter()
                r = L.completion_stream(srv.base, prompt, a.predict, cache_prompt=True,
                                        timeout=a.timeout)
                rec = {
                    "length": length,
                    "turn": turn,
                    "prompt_tokens": len(prompt),
                    "tokens_evaluated": r.get("tokens_evaluated"),
                    "tokens_cached": r.get("tokens_cached"),
                    "ttft_s": r.get("ttft_s"),
                    "wall_s": r.get("wall_s"),
                    "tokens_predicted": r.get("tokens_predicted"),
                    "timings": r.get("timings"),
                    "text": r.get("text"),
                    "error": r.get("error"),
                }
                result["turns"].append(rec)
                outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                prev_tokens = L.tokenize(srv.base, r.get("text") or "")
    finally:
        result["peak"] = L.stop_server(srv)
        outfile.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
