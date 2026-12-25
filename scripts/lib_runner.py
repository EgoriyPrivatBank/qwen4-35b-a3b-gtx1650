#!/usr/bin/env python3
"""Shared helpers for launching llama-server and measuring it (stdlib only)."""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILLER = (
    "The maintenance team checks the inventory, reviews the schedule, and records "
    "routine observations in the operations log. This paragraph is neutral filler "
    "used only to create a long context; it contains no answers to any question. "
    "Work continues in the same orderly way from one paragraph to the next. "
) * 12


def load_variants() -> dict[str, dict]:
    return json.loads((ROOT / "configs" / "variants.json").read_text())


def resolve_root(path: str | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    return str(p if p.is_absolute() else ROOT / p)


def http_json(url: str, payload: Any = None, timeout: float = 60.0) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def post_erase(base: str) -> None:
    try:
        http_json(base + "/slots/0?action=erase", {}, timeout=30)
    except Exception:
        # older/newer server may return 404; not fatal for the test
        pass


def tokenize(base: str, content: str) -> list[int]:
    out = http_json(base + "/tokenize", {"content": content, "add_special": False}, timeout=120)
    toks = out.get("tokens", [])
    return [t["id"] if isinstance(t, dict) else int(t) for t in toks]


def proc_status(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:", "VmSize:")):
                k, v = line.split(":", 1)
                out[k] = int(v.strip().split()[0])
    except Exception:
        pass
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith(("read_bytes:", "rchar:")):
                k, v = line.split(":", 1)
                out[k] = int(v.strip())
    except Exception:
        pass
    return out


def meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            out[k] = int(v.strip().split()[0])
    except Exception:
        pass
    return out


def gpu_used() -> int | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        if r.returncode != 0:
            return None
        vals = [int(x.strip()) for x in r.stdout.strip().splitlines() if x.strip()]
        return sum(vals) if vals else None
    except Exception:
        return None


@dataclass
class Monitor:
    pid: int
    interval: float = 0.25
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    peak: dict[str, Any] = field(default_factory=dict)

    def start(self) -> None:
        self.peak = {
            "rss_kb": 0, "hwm_kb": 0, "vms_kb": 0, "swap_used_kb": 0,
            "mem_available_min_kb": None, "gpu_used_mib": 0, "gpu_samples": 0,
            "read_bytes": 0, "rchar": 0,
        }
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            st = proc_status(self.pid)
            mi = meminfo()
            p = self.peak
            p["rss_kb"] = max(p["rss_kb"], st.get("VmRSS", 0))
            p["hwm_kb"] = max(p["hwm_kb"], st.get("VmHWM", 0))
            p["vms_kb"] = max(p["vms_kb"], st.get("VmSize", 0))
            sw = mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)
            p["swap_used_kb"] = max(p["swap_used_kb"], sw)
            avail = mi.get("MemAvailable")
            if avail is not None:
                p["mem_available_min_kb"] = avail if p["mem_available_min_kb"] is None else min(p["mem_available_min_kb"], avail)
            g = gpu_used()
            if g is not None:
                p["gpu_used_mib"] = max(p["gpu_used_mib"], g)
                p["gpu_samples"] += 1
            p["read_bytes"] = max(p["read_bytes"], st.get("read_bytes", 0))
            p["rchar"] = max(p["rchar"], st.get("rchar", 0))
            self._stop.wait(self.interval)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        st = proc_status(self.pid)
        self.peak["final"] = st
        return self.peak


@dataclass
class Server:
    proc: subprocess.Popen
    port: int
    base: str
    log_path: Path
    ready_s: float
    cmd: list[str]
    monitor: Monitor
    startup_peak: dict[str, Any]
    props: dict[str, Any]
    baseline: dict[str, Any]
    version: str
    log: Any = None


class ServerStartError(RuntimeError):
    pass


def version_text(binary: str) -> str:
    try:
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"unavailable: {e}"


def launch_server(binary: str, model: str, ple: str | None, ctx: int, port: int,
                  args: list[str], log_path: Path, env_extra: dict[str, str] | None = None,
                  timeout: float = 1800.0, np_slots: int = 1) -> Server:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "-m", model]
    if ple:
        cmd += ["--ple", ple]
    cmd += ["-c", str(ctx), "--host", "127.0.0.1", "--port", str(port), "-np", str(np_slots)]
    cmd += args
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    base = f"http://127.0.0.1:{port}"
    props: dict[str, Any] = {}
    baseline = {
        "gpu_used_mib": gpu_used(),
        "mem_total_kb": meminfo().get("MemTotal"),
        "swap_total_kb": meminfo().get("SwapTotal"),
        "mem_available_kb": meminfo().get("MemAvailable"),
        "swap_used_kb": meminfo().get("SwapTotal", 0) - meminfo().get("SwapFree", 0),
    }
    log = log_path.open("w")
    log.write("CMD: " + " ".join(shlex.quote(x) for x in cmd) + "\n")
    log.flush()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    monitor = Monitor(proc.pid)
    monitor.start()
    try:
        deadline = time.perf_counter() + timeout
        ready_s = None
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                raise ServerStartError(f"server exited rc={proc.returncode}; see {log_path}")
            try:
                http_json(base + "/health", timeout=5)
                ready_s = time.perf_counter() - t0
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(1.0)
            except Exception:
                time.sleep(1.0)
        if ready_s is None:
            raise ServerStartError(f"server not ready in {timeout}s; see {log_path}")
        try:
            props = http_json(base + "/props", timeout=30)
        except Exception as e:
            props = {"error": str(e)}
        if isinstance(props, dict):
            # the full chat template can be large; keep it separately on demand
            props = {k: v for k, v in props.items() if k != "chat_template"}
        startup = monitor.stop()
        monitor = Monitor(proc.pid)
        monitor.start()
        return Server(proc=proc, port=port, base=base, log_path=log_path, ready_s=ready_s,
                      cmd=cmd, monitor=monitor, startup_peak=startup, props=props,
                      baseline=baseline, version=version_text(binary), log=log)
    except Exception:
        monitor.stop()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        log.close()
        raise


def stop_server(s: Server) -> dict[str, Any]:
    peak = s.monitor.stop()
    try:
        os.killpg(s.proc.pid, signal.SIGTERM)
    except Exception:
        pass
    try:
        s.proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(s.proc.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            s.proc.wait(timeout=10)
        except Exception:
            pass
    if s.log:
        s.log.close()
    return peak


def completion_stream(base: str, prompt_tokens: list[int], n_predict: int,
                      cache_prompt: bool, timeout: float = 3600.0,
                      ignore_eos: bool = True) -> dict[str, Any]:
    payload = {
        "prompt": prompt_tokens,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "repeat_penalty": 1.0,
        "stream": True,
        "cache_prompt": cache_prompt,
        "ignore_eos": ignore_eos,
        "timings_per_token": False,
        "sse_ping_interval": -1,
    }
    req = urllib.request.Request(base + "/completion", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    last = None
    full = []
    final: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
                if first is None and (ev.get("content") or ev.get("tokens")):
                    first = time.perf_counter() - t0
                content = ev.get("content")
                if content:
                    full.append(content)
                if "timings" in ev:
                    final["timings"] = ev["timings"]
                for k in ("tokens_evaluated", "tokens_cached", "stop_type", "truncated",
                          "tokens_predicted", "id_slot"):
                    if k in ev:
                        final[k] = ev[k]
                last = time.perf_counter() - t0
    except Exception as e:
        return {"error": repr(e), "wall_s": time.perf_counter() - t0}
    return {
        "wall_s": last if last is not None else time.perf_counter() - t0,
        "ttft_s": first,
        "content_chars": sum(len(x) for x in full),
        "text": "".join(full)[:2000],
        **final,
    }


def build_server_args(a: Any, ctx: int | None = None) -> list[str]:
    args: list[str] = []
    args += ["--load-mode", a.load_mode, "--lazy-mode", a.lazy_mode]
    args += ["-ngl", str(a.ngl)]
    if getattr(a, "cpu_moe", False):
        args += ["--cpu-moe"]
    elif getattr(a, "n_cpu_moe", -1) is not None and a.n_cpu_moe >= 0:
        args += ["--n-cpu-moe", str(a.n_cpu_moe)]
    if getattr(a, "no_repack", False):
        args += ["--no-repack"]
    for ot in (getattr(a, "override_tensor", None) or []):
        args += ["-ot", ot]
    if getattr(a, "mlock", False):
        args += ["--mlock"]
    if getattr(a, "fa", None) not in (None, "", "default"):
        args += ["-fa", str(a.fa)]
    if getattr(a, "ctk", None):
        args += ["-ctk", str(a.ctk)]
    if getattr(a, "ctv", None):
        args += ["-ctv", str(a.ctv)]
    args += ["-t", str(a.threads), "--threads-batch", str(a.threads)]
    args += ["-b", str(a.batch), "-ub", str(a.ubatch)]
    if getattr(a, "extra", None):
        args += shlex.split(a.extra)
    return args
