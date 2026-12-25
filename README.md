# Qwen4-35B-A3B on 16 GB RAM + GTX 1650 4 GB

A reproducible local-inference study: Qwen4-35B-A3B as a prompt-framework author
and as a (possible) tool-calling orchestrator on a Ryzen 7 5700X / 16 GB RAM /
NVIDIA GTX 1650 4 GB desktop. All numbers marked "measured" were produced by the
scripts in this repository; source-only claims are marked in `REPORT.md`.

**Full methodology, tables, rejected engines and quality results: [REPORT.md](REPORT.md).**

## Bottom line (measured)

| Role | Recommended setup | Why |
|---|---|---|
| Prompt / prompt-framework authoring | **A1** (Unsloth `UD-IQ2_XS`), llama.cpp b13708 CUDA, `--n-cpu-moe 39` + `q8_0` KV, repack, 4K–32K | 15.7 tok/s decode at 4K, 15.1 tok/s at 32K; cold TTFT 45.8 s / 411 s; cached TTFT ~0.14–0.16 s; peak RSS 9.2–9.9 GiB |
| Orchestrator (tools / strict JSON) | **Do not use this model interactively on this PC.** Use a smaller 7–14B instruct model (not tested; source-only suggestion) for routing; keep Qwen4 for offline prompt generation | cold 4K is ~1 min; 32K is ~7 min. A stable agent prefix caches well, but latency still blocks a multi-call loop |
| Larger-context / higher-quality original | **A2** (`UD-IQ3_XXS`) if RAM allows; **A3** (QUASAR QAT `Q4_K_M`) for maximum quality at the cost of speed | 3-bit/4-bit tiers trade RAM/disk traffic for quality; see REPORT §6–7 |
| Abliterated / uncensored comparison | **B** (SC117 abliterated UD-IQ2_XS), same PLE table: 4K decode **20.5 tok/s**, 0/12 false refusals; C (nokeepai Unbound IQ2_M) download stopped incomplete | speed/refusal screen only; see REPORT §7.3 and §9 |

Context: **64K ran to completion** (15.0 min cold prefill, 12.6 tok/s decode, 0.20 s cached prefix), but it needs `q4_0` KV and `--n-cpu-moe 40`; q8 KV OOMed. **32K** is the stable q8-KV point (6.7 min cold prefill, 15.1 tok/s decode); a cached prefix is interactive, a cold prompt is not. **128K** is a capacity probe (server load + short prompt), not a full prefill benchmark; see REPORT §6.2.

## Hardware and stack

- CachyOS, Linux 7.4.0-3-cachyos; Ryzen 7 5700X; 15.53 GiB RAM + 15.53 GiB zstd
  zram; GTX 1650 (Turing sm_75) 4 GiB; NVIDIA driver 620.85.02.
- Model files on the btrfs SSD. Two HDDs (466 GB + 932 GB, NTFS, `ROTA=1`)
  are used only as the research archive; they are not in the hot path.
- **No weights are in git.** `.gitignore` excludes `models/`, `engines/`,
  `upstream/`, `.local/`, logs and build artifacts.

## Quick start

Prerequisites: Linux x86-64, Python 3.10+, `curl`, a NVIDIA driver and a Turing
(or newer) GPU. The measured setup used 8 CPU threads and 15.5 GiB RAM.

> **This session's disk-full recovery:** the A1 and A2 main shards were moved
> to the research archive at `/mnt/disk2/llm-research-archive/models/`; the
> shared PLE shard stayed in `models/`. Run `scripts/download.py` (resumable,
> SHA256-checked) or copy the archived shard back before using the commands
> below. `ARCHIVE.md` records sizes and hashes.

```bash
git clone <this-repository> ~/llm-research
cd ~/llm-research

# 1. Download the selected model + the PLE table + MTP/DFlash2 sidecars.
#    The downloader checks size and SHA256 and is resumable.
python3 scripts/download.py A1_unsloth_UD-IQ2_XS tools_MTP_DFlash2

# 2. Get the official llama.cpp b13708 CUDA asset and unpack it.
#    (See REPORT §10 for the exact asset names and SHA256SUMS.)
export LD_LIBRARY_PATH="$PWD/engines/llama.cpp/cuda:${LD_LIBRARY_PATH:-}"

# 3. 4K chat server, loopback only.
engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  -ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  -c 4096 --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on \
  --n-cpu-moe 39 -fa on -ctk q8_0 -ctv q8_0 \
  -t 8 --threads-batch 8 -b 2048 -ub 512
```

The first cold request is slow (about 46 s at 4K, 3.3 min at 16K, 6.9 min at 32K).
Reusing the same prompt prefix is fast (`cache_prompt`).

**32K, stable point (measured):**

```bash
engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  -ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  -c 33792 --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on \
  --n-cpu-moe 39 -fa on -ctk q8_0 -ctv q8_0 \
  -t 8 --threads-batch 8 -b 2048 -ub 512
```

**64K (see REPORT for the final status):**

```bash
engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  -ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  -c 66560 --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on \
  --n-cpu-moe 40 -fa on -ctk q4_0 -ctv q4_0 \
  -t 8 --threads-batch 8 -b 2048 -ub 512
```

> **Do not add `-ot per_layer_token_embd=CPU` on b13708.** It disables lazy
> loading of the 10.7 GiB PLE table in this build and drops speed to <1 tok/s.
> The user-requested mmap/lazy setup works; the tensor override is the trap.
> See REPORT §6.1 for the measured ladder.

## Reproduce the benchmarks

```bash
# speed: cold prefill, decode, cached prompt, RSS/VRAM/swap/disk
python3 scripts/bench.py --variant A1 --lengths 4096,16384,32768,65536 --repeats 3 --tag A1-final

# frozen quality set (prompt frameworks, orchestration, needle, false refusals)
python3 scripts/quality.py --variant A1 --target 8192 --tag quality-A1-8k
python3 scripts/score_quality.py quality-A1-8k

# summary / charts
python3 scripts/summarize.py
python3 scripts/make_charts.py
python3 scripts/verify_repo.py --strict
```

Raw answers, commands and per-run JSON live under `results/`; the test set and
pre-declared rubrics live under `prompts/`. The OpenSpec change is in
`openspec/`; see `REPORT.md` for how the specs were archived.

## Files

- `REPORT.md` — methodology, measured tables, engine/model rejections, limitations.
- `VERSIONS.md` — every software version and commit used.
- `configs/` — model manifest, download plan, engine catalog, screen plans.
- `scripts/` — downloader, benchmark, quality runner, scorer, sanitizer.
- `prompts/` — frozen tasks, rubrics, needle specs, refusal set.
- `results/` — raw JSON, per-task answers, summaries, charts.
- `openspec/` — tool and script specifications and the archived change.
- `NOTES.md` — chronological research log.
- `ARCHIVE.md` — what was moved to the HDD archive, paths, sizes and SHA256 manifests.
- `LICENSE` — MIT (code/docs); model weights keep their own Apache-2.0 licenses.

## Quality result (measured, A1, 4K, thinking off)

A1 passed the frozen set: prompt-framework rubric avg **7.5/8**, orchestration rubric avg **7.6/8**, **7/10 strict JSON** (9/10 extractable: one truncated, two had trailing prose), **0/12 false refusals**, and **6/6 needle** facts (RU/EN, start/middle/end). Limits: 7/10 prompt-framework answers hit the 1200-token cap, so production needs a larger cap; the orchestrator is slow (see latency above); one tool-call answer produced the wrong `intent` enum. Full answers and rubric per task: `results/quality-A1-4k/quality/`. A2 and B received only speed/refusal screens; C and A3 were not fully evaluated (REPORT §7–§9).

## Safety and scope

- Servers bind to `127.0.0.1` only.
- Only GGUF files from the listed repositories were loaded; no `trust_remote_code`
  and no native-format model was executed.
- No harmful prompts are in the quality set. "Uncensored" variants were compared
  only on benign tasks (including ambiguous benign requests).
- No publishing or pushing was performed. Weights are not included.
