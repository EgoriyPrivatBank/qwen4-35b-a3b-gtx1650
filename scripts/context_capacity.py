#!/usr/bin/env python3
"""Launch a server at a requested context size and send one short prompt.

This verifies that the context allocation loads without OOM and that the server
answers at that config. It does NOT fill the context; use bench.py --lengths N
for prefill timing. 128K capacity is checked here because a full 128K prefill is
too slow on this machine to be a practical test.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_runner as L

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-cpu-moe", type=int, default=38)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--extra", default="-nkvo")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=18200)
    a = ap.parse_args()
    a.ngl, a.cpu_moe, a.no_repack = 99, False, False
    a.fa, a.batch, a.ubatch = "on", 2048, 512
    a.load_mode, a.lazy_mode, a.mlock = "mmap", "on", False
    a.override_tensor = []
    v = L.load_variants()[a.variant]
    model = L.resolve_root(v["model"])
    ple = L.resolve_root(v.get("ple"))
    binary = L.resolve_root("engines/llama.cpp/cuda/llama-server")
    logdir = ROOT / "logs" / a.tag
    outdir = ROOT / "results" / a.tag
    logdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    env = {"LD_LIBRARY_PATH": str(Path(binary).parent) + ":" + __import__("os").environ.get("LD_LIBRARY_PATH", "")}
    try:
        srv = L.launch_server(str(binary), model, ple, a.ctx, a.port,
                              L.build_server_args(a, a.ctx), logdir / "server.log",
                              env_extra=env, timeout=1800.0)
    except Exception as e:
        out = {"ok": False, "error": repr(e), "ctx": a.ctx, "argv": sys.argv}
        (outdir / "capacity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(json.dumps(out, ensure_ascii=False))
        return 2
    try:
        t0 = time.perf_counter()
        toks = L.tokenize(srv.base, "Reply with exactly OK.")
        r = L.completion_stream(srv.base, toks, n_predict=8,
                                cache_prompt=False, timeout=600.0)
        r["wall_s"] = time.perf_counter() - t0
        peak = L.stop_server(srv)
        out = {"ok": "error" not in r, "ctx": a.ctx, "server_args": srv.cmd,
               "server_version": srv.version, "startup_s": srv.ready_s,
               "result": r, "peak": peak, "argv": sys.argv}
    except Exception as e:
        out = {"ok": False, "error": repr(e), "ctx": a.ctx, "argv": sys.argv}
        try:
            out["peak"] = L.stop_server(srv)
        except Exception:
            pass
    (outdir / "capacity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("ok", "ctx", "startup_s") if k in out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
