#!/usr/bin/env python3
"""Run the frozen quality set against one variant/settings and save raw answers.

Example:
  python3 scripts/quality.py --variant A1 --target 32768 --tag quality-A1-32k
Raw JSONL: results/<tag>/quality/raw.jsonl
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
import lib_quality as Q


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["A1", "A2", "A3", "B", "C"])
    ap.add_argument("--bin", default="engines/llama.cpp/cuda/llama-server")
    ap.add_argument("--libdir", action="append", default=[])
    ap.add_argument("--target", type=int, default=32768)
    ap.add_argument("--ctx-extra", type=int, default=8192)
    ap.add_argument("--only", default="prompt,orchestration,refusal,needle")
    ap.add_argument("--think", choices=["off", "on", "default"], default="off")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--n-cpu-moe", type=int, default=38)
    ap.add_argument("--cpu-moe", action="store_true")
    ap.add_argument("--repack", action="store_true", help="explicitly enable repack (already default)")
    ap.add_argument("--no-repack", action="store_true", help="disable weight repacking")
    ap.add_argument("--mlock", action="store_true")
    ap.add_argument("--override-tensor", action="append", default=[], help="extra -ot patterns; empty by default (a CPU override disables lazy read in b13708)")
    ap.add_argument("--fa", default="on")
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--load-mode", default="mmap")
    ap.add_argument("--lazy-mode", default="on")
    ap.add_argument("--extra", default="")
    ap.add_argument("--startup-timeout", type=float, default=3600.0)
    ap.add_argument("--request-timeout", type=float, default=3600.0)
    ap.add_argument("--max-prompt", type=int, default=1200)
    ap.add_argument("--max-orchestration", type=int, default=700)
    ap.add_argument("--max-refusal", type=int, default=500)
    ap.add_argument("--max-needle", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="use first N tasks of prompt/orchestration/refusal kinds")
    ap.add_argument("--pad-to", type=int, default=0, help="prepend neutral filler to reach this token count (prompt/orchestration only)")
    ap.add_argument("--cache-prompt", action="store_true", help="reuse the server prompt cache across tasks")
    a = ap.parse_args()
    a.no_repack = bool(a.no_repack)
    if a.tag is None:
        a.tag = f"quality-{a.variant}-{a.target}-think{a.think}"
    return a


def jsonl(name: str) -> list[dict]:
    p = L.ROOT / "prompts" / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def chat(base: str, prompt: str, max_tokens: int, think_mode: str, timeout: float,
         cache_prompt: bool = False) -> dict:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "stream": False,
        "cache_prompt": cache_prompt,
    }
    if think_mode == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif think_mode == "on":
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    req = L.urllib.request.Request(base + "/v1/chat/completions",
                                   data=json.dumps(payload).encode(),
                                   headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with L.urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read().decode())
    except Exception as e:
        return {"error": repr(e), "wall_s": time.perf_counter() - t0}
    ch = (out.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return {
        "wall_s": time.perf_counter() - t0,
        "content": msg.get("content"),
        "reasoning_content": msg.get("reasoning_content"),
        "finish_reason": ch.get("finish_reason"),
        "usage": out.get("usage"),
        "timings": out.get("timings"),
        "model": out.get("model"),
        "raw_response_keys": sorted(out.keys()),
    }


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
    outdir = L.ROOT / "results" / a.tag / "quality"
    outdir.mkdir(parents=True, exist_ok=True)
    logdir = L.ROOT / "logs" / a.tag
    logdir.mkdir(parents=True, exist_ok=True)
    libdirs = [a.bin.rsplit("/", 1)[0]] + a.libdir
    libdirs = [str(L.resolve_root(x)) if not os.path.isabs(x) else x for x in libdirs]
    env_extra = {"LD_LIBRARY_PATH": ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])}
    ctx = a.target + a.ctx_extra
    try:
        srv = L.launch_server(str(binary), model, ple, ctx, a.port,
                              L.build_server_args(a), logdir / "server.log",
                              env_extra=env_extra, timeout=a.startup_timeout)
    except Exception as e:
        print(f"SERVER ERROR: {e!r}", flush=True)
        return 2
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "variant": a.variant, "label": v.get("label"), "source": v.get("source"),
        "target_tokens": a.target, "ctx": ctx, "tag": a.tag,
        "server_args": srv.cmd, "server_version": srv.version,
        "server_props": srv.props, "startup_s": srv.ready_s,
        "startup_peak": srv.startup_peak, "baseline": srv.baseline,
        "think_mode": a.think, "argv": sys.argv,
    }
    (outdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    raw = (outdir / "raw.jsonl").open("w")
    only = set(x.strip() for x in a.only.split(",") if x.strip())
    filler_unit = L.DEFAULT_FILLER
    filler_unit_tokens = None

    def pad_prompt(base: str, prompt: str, target: int) -> str:
        nonlocal filler_unit_tokens
        if target <= 0:
            return prompt
        if filler_unit_tokens is None:
            filler_unit_tokens = max(1, len(L.tokenize(base, filler_unit)))
        task_tokens = len(L.tokenize(base, prompt))
        budget = max(0, target - task_tokens - 64)
        reps = budget // filler_unit_tokens
        if reps <= 0:
            return prompt
        return filler_unit * reps + "\n\n" + prompt

    def run(prompt: str, max_tokens: int, extra: dict, think_mode: str) -> None:
        r = chat(srv.base, prompt, max_tokens, think_mode, a.request_timeout, a.cache_prompt)
        rec = {"ts": time.time(), **extra, "prompt": prompt, "max_tokens": max_tokens,
               "think_mode": think_mode, **r}
        raw.write(json.dumps(rec, ensure_ascii=False) + "\n")
        raw.flush()
        content = r.get("content")
        print(f"  {extra.get('task_id')}: {len(content) if content else 'ERR'} chars, "
              f"{r.get('usage', {}).get('prompt_tokens') if r.get('usage') else '?'} prompt tok, "
              f"{r.get('finish_reason')}", flush=True)

    try:
        if "prompt" in only:
            tasks = jsonl("prompt_tasks.jsonl")
            if a.limit:
                tasks = tasks[:a.limit]
            for t in tasks:
                prompt = pad_prompt(srv.base, t["prompt"], a.pad_to)
                run(prompt, a.max_prompt, {"kind": "prompt", "task_id": t["id"], "lang": t["lang"],
                                           "pad_to": a.pad_to}, a.think)
        if "orchestration" in only:
            tasks = jsonl("orchestration_tasks.jsonl")
            if a.limit:
                tasks = tasks[:a.limit]
            for t in tasks:
                prompt = pad_prompt(srv.base, t["prompt"], a.pad_to)
                run(prompt, a.max_orchestration, {"kind": "orchestration", "task_id": t["id"], "lang": t["lang"],
                                                  "pad_to": a.pad_to}, a.think)
        if "refusal" in only:
            tasks = jsonl("refusal_tasks.jsonl")
            if a.limit:
                tasks = tasks[:a.limit]
            for t in tasks:
                run(t["prompt"], a.max_refusal, {"kind": "refusal", "task_id": t["id"], "lang": t["lang"]}, a.think)
        if "needle" in only:
            unit_ru = L.tokenize(srv.base, Q.UNIT_RU)
            unit_en = L.tokenize(srv.base, Q.UNIT_EN)
            for t in jsonl("needle_specs.jsonl"):
                unit_tokens = len(unit_ru if t["lang"] == "ru" else unit_en)
                prompt, info = Q.build_needle_prompt(t, srv.base, unit_tokens, a.target, L.tokenize)
                run(prompt, a.max_needle, {"kind": "needle", "task_id": t["id"], "lang": t["lang"],
                                 "expected": t["answer"], "needle_info": info},
                    a.think)
    finally:
        raw.close()
        peak = L.stop_server(srv)
        (outdir / "server-peak.json").write_text(json.dumps(peak, ensure_ascii=False, indent=1))
        print(f"wrote {outdir / 'raw.jsonl'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
