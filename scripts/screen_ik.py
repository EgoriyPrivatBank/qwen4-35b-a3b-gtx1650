#!/usr/bin/env python3
"""One-shot 4K smoke for ik_llama.cpp (flags differ from mainline llama.cpp)."""
from __future__ import annotations
import argparse, json, os, sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_runner as L

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A1")
    ap.add_argument("--bin", default="upstream/ik_llama.cpp/build-cpu/bin/llama-server")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--predict", type=int, default=32)
    ap.add_argument("--port", type=int, default=18120)
    ap.add_argument("--tag", default="screen-A1-ik-cpu")
    a = ap.parse_args()
    v = L.load_variants()[a.variant]
    model, ple = L.resolve_root(v["model"]), L.resolve_root(v["ple"])
    binary = L.resolve_root(a.bin)
    args = ["-ngl", "0", "--ngram-file", str(ple), "-t", "8", "--threads-batch", "8",
            "-b", "2048", "-ub", "512", "-fa", "on", "-ctk", "f16", "-ctv", "f16"]
    outdir = L.ROOT / "results" / a.tag; outdir.mkdir(parents=True, exist_ok=True)
    log = L.ROOT / "logs" / a.tag / "server.log"; log.parent.mkdir(parents=True, exist_ok=True)
    srv = None
    try:
        srv = L.launch_server(str(binary), str(model), None, a.length + 1024, a.port, args,
                              log, timeout=1800)
        base = srv.base
        ftoks = L.tokenize(base, L.DEFAULT_FILLER)
        prompt = (ftoks * (a.length // len(ftoks) + 2))[:a.length]
        cold = L.completion_stream(base, prompt, a.predict, cache_prompt=False, timeout=1800)
        cache = L.completion_stream(base, prompt, 8, cache_prompt=True, timeout=1800)
        load_s = srv.ready_s
        peak = L.stop_server(srv); srv = None
        out = {"tag": a.tag, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "variant": a.variant, "binary": a.bin, "version": L.version_text(str(binary)),
               "args": args, "load_s": load_s, "cold": cold, "cache": cache,
               "peak": peak}
        (outdir / "bench.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"{a.tag}: cold ttft={cold.get('ttft_s')} prefill={cold.get('timings',{}).get('prompt_per_second')} decode={cold.get('timings',{}).get('predicted_per_second')} cache_ttft={cache.get('ttft_s')}")
    except Exception as e:
        print("ERROR:", repr(e))
        if srv is not None:
            try: L.stop_server(srv)
            except Exception: pass
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
