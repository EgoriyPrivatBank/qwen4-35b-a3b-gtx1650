#!/usr/bin/env python3
"""Download GGUF files declared in configs/download-plan.json.

Usage:
    python3 scripts/download.py SET [SET ...] [--dry-run]

Each set is written to models/<SET>/<basename>.  A file is considered complete
only when its byte size matches the manifest and its SHA256 matches the
manifest.  Completed files are marked with <basename>.sha256.ok and skipped on
later runs.  Small files use a resumable curl; large files are fetched as
parallel HTTP range chunks (default 4 connections) and assembled only after
all chunks pass the size check, then the whole file is SHA256-verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "configs" / "download-plan.json"
MODELS = ROOT / "models"
FREE_RESERVE = 15 * 1024**3  # keep at least 15 GiB free on the target SSD


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def single_download(url: str, dest: Path, expected_size: int) -> None:
    curl = [
        "curl", "--fail", "--location", "--retry", "8", "--retry-delay", "5",
        "--retry-all-errors", "--connect-timeout", "30",
        "--speed-limit", "1024", "--speed-time", "30", "--continue-at", "-",
        "--silent", "--show-error", "--output", str(dest), url,
    ]
    for attempt in (1, 2):
        r = subprocess.run(curl)
        if r.returncode == 0 and dest.exists() and dest.stat().st_size == expected_size:
            return
        if r.returncode == 33 and dest.exists() and dest.stat().st_size == expected_size:
            return
        if r.returncode == 33:
            dest.unlink(missing_ok=True)
            continue
        raise SystemExit(f"curl failed with {r.returncode} for {url}")
    raise SystemExit(f"could not download {url}")


def _fetch_chunk(url: str, start: int, end: int, part: Path) -> int:
    want = end - start + 1
    curl = [
        "curl", "--fail", "--location", "--retry", "8", "--retry-delay", "3",
        "--retry-all-errors", "--connect-timeout", "30",
        "--speed-limit", "1024", "--speed-time", "30", "--silent", "--show-error",
        "--range", f"{start}-{end}", "--output", str(part), url,
    ]
    for attempt in (1, 2, 3):
        r = subprocess.run(curl)
        if r.returncode == 0 and part.exists() and part.stat().st_size == want:
            return want
        part.unlink(missing_ok=True)
        if r.returncode != 0 and attempt == 3:
            raise SystemExit(f"chunk {start}-{end} failed: curl rc={r.returncode}")
    raise SystemExit(f"chunk {start}-{end} size mismatch")


def download(url: str, dest: Path, expected_size: int,
             connections: int = 4, chunk_bytes: int = 128 * 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest.parent).free
    needed = expected_size + FREE_RESERVE
    if free < needed:
        raise SystemExit(
            f"refusing {dest.name}: need {needed / 2**30:.1f} GiB "
            f"(file + 15 GiB reserve), only {free / 2**30:.1f} GiB free on "
            f"{dest.parent}"
        )
    if expected_size < 2 * chunk_bytes or connections <= 1:
        single_download(url, dest, expected_size)
        return
    parts = dest.with_name(dest.name + ".parts")
    parts.mkdir(exist_ok=True)
    chunks = []
    for i in range(0, (expected_size + chunk_bytes - 1) // chunk_bytes):
        start = i * chunk_bytes
        end = min(expected_size, start + chunk_bytes) - 1
        part = parts / f"{i:06d}.part"
        if not (part.exists() and part.stat().st_size == end - start + 1):
            chunks.append((i, start, end, part))
    total = (expected_size + chunk_bytes - 1) // chunk_bytes
    done = total - len(chunks)
    lock = threading.Lock()

    def run(item):
        i, start, end, part = item
        got = _fetch_chunk(url, start, end, part)
        with lock:
            nonlocal done
            done += 1
            print(f"  chunk {done}/{total} ({start}-{end}, {got} B)", flush=True)

    if chunks:
        with ThreadPoolExecutor(max_workers=connections) as ex:
            futures = [ex.submit(run, c) for c in chunks]
            for fut in as_completed(futures):
                fut.result()
    # Assemble in place and delete each part as soon as it has been appended.
    # Peak usage is therefore roughly one model, not model + parts + building.
    # If interrupted, resume from the largest whole-chunk prefix of .building.
    building = dest.with_name(dest.name + ".building")
    if building.exists():
        size = building.stat().st_size
        if size > expected_size:
            raise SystemExit(f"{building} is larger than expected ({size} > {expected_size})")
        if size == expected_size:
            copied = total
        else:
            copied = min(total, size // chunk_bytes)
            with building.open("r+b") as out:
                out.truncate(copied * chunk_bytes)
    else:
        copied = 0
        building.touch()
    with building.open("ab") as out:
        for i in range(copied, total):
            part = parts / f"{i:06d}.part"
            want = min(expected_size, (i + 1) * chunk_bytes) - i * chunk_bytes
            if not part.exists() or part.stat().st_size != want:
                raise SystemExit(f"missing/incorrect chunk {part} ({want} expected)")
            with part.open("rb") as inp:
                shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
            out.flush()
            part.unlink()
    if building.stat().st_size != expected_size:
        raise SystemExit(f"assembled size mismatch: {building.stat().st_size} != {expected_size}")
    building.replace(dest)
    shutil.rmtree(parts)

def process(set_name: str, set_data: dict, dry_run: bool,
            connections: int, chunk_bytes: int) -> None:
    for f in set_data["files"]:
        dest = MODELS / set_name / Path(f["path"]).name
        marker = dest.with_name(dest.name + ".sha256.ok")
        expected_size = f["size"]
        role = f.get("role", "")
        print(f"[{time.strftime('%F %T')}] {set_name}: {dest.name} "
              f"({expected_size / 1e9:.2f} GB, {role})", flush=True)
        if marker.exists():
            print("  already verified, skipping", flush=True)
            continue
        if dest.exists() and dest.stat().st_size == expected_size:
            print("  size matches, verifying sha256", flush=True)
        else:
            if dry_run:
                print("  DRY RUN would download", f["url"], flush=True)
                continue
            download(f["url"], dest, expected_size, connections, chunk_bytes)
            if dest.stat().st_size != expected_size:
                raise SystemExit(f"size mismatch: {dest} "
                                 f"{dest.stat().st_size} != {expected_size}")
        actual = sha256(dest)
        if actual.lower() != f["sha256"].lower():
            raise SystemExit(f"sha256 mismatch: {dest} {actual} != {f['sha256']}")
        marker.write_text(actual + "\n")
        print(f"  OK sha256 {actual}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--connections", type=int, default=4)
    ap.add_argument("--chunk-mib", type=int, default=128)
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text())
    sets = plan["sets"]
    if args.list:
        for name, data in sets.items():
            print(name, sum(f["size"] for f in data["files"]) / 1e9, "GB")
        return 0
    if not args.sets:
        ap.error("give at least one set name (use --list)")
    unknown = [s for s in args.sets if s not in sets]
    if unknown:
        raise SystemExit(f"unknown sets: {unknown}")
    for name in args.sets:
        process(name, sets[name], args.dry_run, args.connections,
                args.chunk_mib * 1024 * 1024)
    return 0


if __name__ == "__main__":
    sys.exit(main())
