# Qwen4-35B-A3B on 16 GB RAM + GTX 1650 4 GB

> **Предварительные результаты (preliminary results).** Single-machine study,
> not a final benchmark. Hardware: CachyOS, Ryzen 7 5700X (8C/16T), 15.53 GiB
> RAM + 15.53 GiB zram, NVIDIA GTX 1650 4 GiB (Turing sm_75), MSI B550M
> PRO-VDH WIFI, SSD plus an HDD used only for the archive. Main limits: A1 is the only variant
> with a full quality run; the 32K quality check is a 5 PF + 5 OR subset; A2/B/C
> are screens, not complete quality runs; 128K is a capacity probe, not a full
> prefill; no human blind scores; the 7–14B routing hybrid is an untested
> hypothesis. TTFT depends on the OS file cache: the 4K table uses a warm file
> cache, while a fully cold 4K start is 73–87 s; fully cold 32K/64K was not
> measured. See `REPORT.md` §9–§10 for details.

A reproducible local-inference study: Qwen4-35B-A3B as a prompt-framework author
and as a (possible) tool-calling orchestrator on a Ryzen 7 5700X / 16 GB RAM /
NVIDIA GTX 1650 4 GB desktop. All numbers marked "measured" were produced by the
scripts in this repository; source-only claims are marked in `REPORT.md`.

**Full methodology, tables, rejected engines and quality results: [REPORT.md](REPORT.md).**

## Bottom line (measured)

| Role | Recommended setup | Why |
|---|---|---|
| Prompt / prompt-framework authoring | **A1** (Unsloth `UD-IQ2_XS`), llama.cpp b13708 CUDA, `--n-cpu-moe 39` + `q8_0` KV, repack, 4K–32K | 15.7 tok/s decode at 4K, 15.1 tok/s at 32K; cold-prompt TTFT 45.8 s / 401 s with a warm file cache (fully cold 4K: 73–87 s); full-prefix cache TTFT ~0.14–0.16 s, a new 500-token tail costs ~6–8 s; peak RSS 9.0–9.4 GiB |
| Orchestrator (tools / strict JSON) | **Do not use this model interactively on this PC.** Untested hypothesis: use a smaller 7–14B instruct model on the GPU for routing, and keep Qwen4 for offline prompt generation | cold 4K is 0.75–1.5 min depending on the file cache; 32K is ~7 min with a warm file cache. A stable agent prefix caches well, but latency still blocks a multi-call loop; the 7–14B hybrid is not measured here |
| Larger-context / higher-quality original | **A2** (`UD-IQ3_XXS`) if RAM allows; **A3** (QUASAR QAT `Q4_K_M`) for maximum quality at the cost of speed | 3-bit/4-bit tiers trade RAM/disk traffic for quality; see REPORT §6–7 |
| Abliterated / uncensored comparison | **B** (SC117 abliterated UD-IQ2_XS), same PLE table: 4K decode **20.5 tok/s**, 0/12 false refusals; C (nokeepai Unbound IQ2_M) download stopped incomplete | speed/refusal screen only; see REPORT §7.3 and §9 |

Context: **64K ran to completion** (15.0 min cold-prompt prefill with a warm file cache, 12.6 tok/s decode, 0.20 s cached prefix), but it needs `q4_0` KV and `--n-cpu-moe 40`; q8 KV OOMed. **32K** is the stable q8-KV point (6.7 min cold-prompt prefill with a warm file cache, 15.1 tok/s decode); a cached prefix is interactive, a cold prompt is not. **128K** is a capacity probe (server load + short prompt), not a full prefill benchmark; see REPORT §6.2. A follow-up with a new 500-token tail re-evaluates 501 tokens and costs ~6–8 s at every length (§10.2).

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

> **Disk-full recovery:** A1's main shard was restored to the SSD and
> re-hashed; the shared PLE shard is also on the SSD. A2's main shard and the
> other archive artifacts remain on the HDD archive at
> `/mnt/disk2/llm-research-archive/`. `ARCHIVE.md` records the ledger.

```bash
git clone <this-repository> ~/llm-research
cd ~/llm-research

# 1. Download the selected model + the PLE table + MTP/DFlash2 sidecars.
#    The downloader checks size and SHA256 and is resumable.
python3 scripts/download.py A1_unsloth_UD-IQ2_XS tools_MTP_DFlash2

# 2. Get the official llama.cpp b13708 CUDA asset and unpack it.
#    (See VERSIONS.md and configs/engines.json for asset names and SHA256SUMS.)
export LD_LIBRARY_PATH="$PWD/engines/llama.cpp/cuda:${LD_LIBRARY_PATH:-}"

# 3. 4K chat server, loopback only.
engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  -ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  -c 5120 --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on \
  --n-cpu-moe 39 -fa on -ctk q8_0 -ctv q8_0 \
  -t 8 --threads-batch 8 -b 2048 -ub 512
```

The first cold-prompt request is slow (about 46 s at 4K, 3.3 min at 16K,
6.7 min at 32K with a warm file cache; a fully cold 4K file cache gives
73–87 s, and fully cold 32K was not measured).
Reusing the same prompt prefix is fast (`cache_prompt`); a new 500-token tail
re-evaluates 501 tokens and costs ~6–8 s (REPORT §10.2).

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

> **`-ot` is optional, not a trap (corrected measurement).** A 4K, three-rep
> comparison gives `-ot per_layer_token_embd=CPU` 20.60 tok/s decode vs 15.72
> without it, at +49% disk read and 3.19 vs 1.87 GiB swap. The earlier “<1 tok/s”
> reading came from a 4-token probe and does not reproduce. The launch commands
> keep `-ot` off for lower read/swap. See REPORT §10.5.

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

# publication-number audit and follow-up checks
python3 scripts/audit_numbers.py --output results/audit.json
python3 scripts/cache_test.py --variant A1 --lengths 4096,16384,32768 --tag cache-A1
# cold-vs-warm file-cache TTFT, -ot table, same-task quality comparison
python3 scripts/ttft_probe.py --variant A1 --prompt-tokens 4096 --ctx 5120 \
  --ctk q8_0 --ctv q8_0 --n-cpu-moe 39 --repeats 3 --evict-before-start \
  --tag ttft-final-4k-cold
python3 scripts/ttft_matrix.py
python3 scripts/compare_ot.py --with-ot results/A1-ot-4k/bench.json \
  --without-ot results/A1-final-q8-4k/bench.json
python3 scripts/compare_quality.py --old results/quality-A1-4k/quality/scores.json \
  --max results/quality-A1-4k-max/quality/scores.json \
  --subset results/quality-A1-32k-subset/quality/scores.json \
  --out-json results/quality-A1-common-4k-32k.json \
  --out-md results/quality-A1-common-4k-32k.md
python3 scripts/blind.py --tags quality-A1-4k,quality-A1-4k-max,quality-A1-32k-subset \
  --tasks PF-01,PF-02,PF-03,PF-04,PF-05,OR-01,OR-02,OR-03,OR-04,OR-05 --out results/blind
```

Raw answers, commands and per-run JSON live under `results/`; the test set and
pre-declared rubrics live under `prompts/`. OpenSpec changes are archived in
`openspec/`; see `REPORT.md` for how the specs were updated.

## Files

- `REPORT.md` — methodology, measured tables, engine/model rejections, limitations.
- `VERSIONS.md` — every software version and commit used.
- `configs/` — model manifest, download plan, engine catalog, screen plans.
- `scripts/` — downloader, benchmark, quality runner, scorer, sanitizer,
  number audit, cache test, TTFT probe/matrix, comparison tools, GGUF metadata
  reader and blind packet builder.
- `prompts/` — frozen tasks, rubrics, needle specs, refusal set.
- `results/` — raw JSON, per-task answers, summaries, charts.
- `openspec/` — tool and script specifications and the archived change.
- `NOTES.md` — chronological research log.
- `ARCHIVE.md` — what was moved to the HDD archive, paths, sizes and SHA256 manifests.
- `LICENSE` — MIT (code/docs); model weights keep their own Apache-2.0 licenses.

## Quality result (measured, A1, thinking off)

A1 passed the frozen set. The original 4K run (PF 1200 / OR 700) scored **7.5/8** PF and **7.6/8** OR, **7/10 strict JSON** (9/10 extractable), **0/12 false refusals**, and **6/6 needle** facts; it is preserved in `results/quality-A1-4k/`. A follow-up 4K rerun with larger budgets (PF 3000 / OR 1800) scored **7.1/8** PF and **7.6/8** OR, 7/10 strict JSON and 10/10 extractable; PF-09 still hit 3000 tokens and is capped at 6/8. A 32K padded subset (PF-01..05, OR-01..05) scored **7.8/8 + 7.8/8**, 5/5 strict JSON, and **6/6 needle** hits. **Same tasks only:** on those five PF + five OR tasks, 4K-max scored 7.4/7.4 and 32K scored 7.8/7.8 (same AI reviewer; 32K prompts padded, 4K not); do not compare 32K's 5+5 average with a 10-task 4K average. Limits: the 32K subset is only five PF + five OR; A2/B have no full quality run; C and A3 were not fully evaluated. Full answers, old/new scores and rubric per task are under `results/quality-A1-4k*/quality/`; see REPORT §7 and §10.

## Safety and scope

- Servers bind to `127.0.0.1` only.
- Only GGUF files from the listed repositories were loaded; no `trust_remote_code`
  and no native-format model was executed.
- No harmful prompts are in the quality set. "Uncensored" variants were compared
  only on benign tasks (including ambiguous benign requests).
- No publishing or pushing was performed. Weights are not included.
