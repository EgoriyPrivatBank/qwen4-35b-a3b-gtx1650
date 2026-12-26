# Qwen4-35B-A3B on 16 GB RAM + GTX 1650 4 GB

> **Предварительные результаты (preliminary results).** Single-machine study,
> not a final benchmark. Hardware: CachyOS, Ryzen 7 5700X (8C/16T), 15.53 GiB
> RAM + 15.53 GiB zram, NVIDIA GTX 1650 4 GiB (Turing sm_75), MSI B550M
> PRO-VDH WIFI, SSD plus an HDD used only for the archive. Main limits: A1 is the only variant
> with a full quality run; the 32K quality check is a 5 PF + 5 OR subset; A2/B/C
> are screens, not complete quality runs; 128K is a capacity probe, not a full
> prefill; no human blind scores; the 7–14B routing hybrid is an untested
> hypothesis. A1 does **not** clear the full orchestration rubric: valid JSON
> (no surrounding prose, optional fence) is **7/10**, below the required 8/10.
> TTFT depends on the OS file cache: the 4K table uses a warm file
> cache, while a fully cold 4K start is 73–87 s; fully cold 32K/64K was not
> measured. See `REPORT.md` §9–§10 for details.

A reproducible local-inference study: Qwen4-35B-A3B as a prompt-framework author
and as a (possible) tool-calling orchestrator on a Ryzen 7 5700X / 16 GB RAM /
NVIDIA GTX 1650 4 GB desktop. All numbers marked "measured" were produced by the
scripts in this repository; source-only claims are marked in `REPORT.md`.

**Full methodology, tables, rejected engines and quality results: [REPORT.md](REPORT.md).**

## Charts (measured)

![4K decode with 256 output tokens](results/charts/decode-256.svg)
*4K, 256 output tokens: A1 no `-ot`, A1 with `-ot`, B (abliterated); 5 interleaved reps, median and range, q8_0 KV. Separate from the 32-token series below.*

![Cold-prompt speed across context lengths](results/charts/speed.svg)
*A1: cold-prompt TTFT, prefill, and 32-token decode at 4K–64K. `64K*` used q4_0 KV and `--n-cpu-moe 40`; the 4K 256-token result is not plotted here.*

![Quality on the frozen set](results/charts/quality.svg)
*AI rubric (not human): 4K full 10+10, 4K max-budget 10+10, 32K subset 5+5. The 32K subset is not directly comparable with the full-set averages; n/a = task type not run.*

## Bottom line (measured)

| Role | Recommended setup | Why |
|---|---|---|
| Prompt / prompt-framework authoring | **A1** (Unsloth `UD-IQ2_XS`), llama.cpp b13708 CUDA, `--n-cpu-moe 39` + `q8_0` KV, repack, 4K–32K | Quality (unified, AI rubric): 4K PF **6.4/8** (min 6), OR **7.5/8** (min 6), critical OR ≥6; 4K-max 7.1 / 7.6; 32K subset 7.8 / 7.8. **Full orchestration rubric: fail (no-prose JSON 7/10 < 8/10).** Speed: 19.1 tok/s decode at 4K (256-token interleaved; §10.9), 15.1 tok/s at 32K (32-token run) — **different runs (256 vs 32 output tokens), so these two rates do not measure the effect of context length**; cold-prompt TTFT 45.8 s / 401 s with a warm file cache (fully cold 4K: 73–87 s); full-prefix cache TTFT ~0.14–0.16 s, a new 500-token tail costs ~6–8 s; peak RSS 9.0–9.4 GiB |
| Orchestrator (tools / strict JSON) | **Do not use this model interactively on this PC.** Untested hypothesis: use a smaller 7–14B instruct model on the GPU for routing, and keep Qwen4 for offline prompt generation | cold 4K is 0.75–1.5 min depending on the file cache; 32K is ~7 min with a warm file cache. A stable agent prefix caches well, but latency still blocks a multi-call loop; the 7–14B hybrid is not measured here. **Strict-JSON reliability is weak:** bare JSON **1/10**, no-prose JSON (fence allowed) **7/10**, extractable **9/10**; the rubric needs 8/10 valid JSON, so A1 does **not** pass the full orchestration rubric. Any batch use needs JSON extraction, schema validation and retry; forced schema/grammar decoding is an **untested** option |
| Abliterated / uncensored comparison | **B** (SC117 abliterated UD-IQ2_XS), same PLE table: 4K decode **19.9 tok/s** (256-token interleaved, q8 KV), 0/12 false refusals; C (nokeepai Unbound IQ2_M) download stopped incomplete | speed/refusal screen only; see REPORT §7.3 and §9 |

Context: **64K ran to completion** (15.0 min cold-prompt prefill with a warm file cache, 12.6 tok/s decode from a 32-token run, 0.20 s cached prefix), but it needs `q4_0` KV and `--n-cpu-moe 40`; q8 KV OOMed. **32K** is the stable q8-KV point (6.7 min cold-prompt prefill with a warm file cache, 15.1 tok/s decode from a 32-token run); a cached prefix is interactive, a cold prompt is not. The 4K **19.1 tok/s** and 32K **15.1 tok/s** decode rates come from different runs (256 vs 32 output tokens), so they cannot be used to judge the effect of context length. **128K** is a capacity probe (server load + short prompt), not a full prefill benchmark; see REPORT §6.2. A follow-up with a new 500-token tail re-evaluates 501 tokens and costs ~6–8 s at every length (§10.2).

**Quality takeaway.** A1 does **not** pass the full orchestration rubric: prompt scores (6.4 average, min 6) and OR average (7.5, critical OR ≥6) clear their thresholds, but valid JSON — no surrounding prose, one optional Markdown fence allowed — is **7/10**, below the required **8/10**. Only **1/10** answers are bare JSON; **9/10** contain extractable JSON. The larger-budget 4K run (PF 7.1, OR 7.6) has the same 7/10 no-prose JSON, so it also fails that gate; the 32K subset has 5/5 no-prose JSON but is only 5 PF + 5 OR tasks. For orchestration, the caller must extract JSON from prose, validate the schema and retry on truncation or invalid output. Constrained/grammar decoding (a forced JSON schema or `response_format`) is an **untested hypothesis**, not a measured result.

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
base_url="https://github.com/ggml-org/llama.cpp/releases/download/b13708"
mkdir -p engines/llama.cpp/downloads engines/llama.cpp/cuda
for f in llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz \
         cudart-llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz SHA256SUMS; do
  [ -s "engines/llama.cpp/downloads/$f" ] || \
    curl -fL --retry 3 -o "engines/llama.cpp/downloads/$f" "$base_url/$f"
done
(cd engines/llama.cpp/downloads && \
  grep -E '(llama-b13708-bin-ubuntu-cuda-13\.5-x64\.tar\.gz|cudart-llama-b13708-bin-ubuntu-cuda-13\.5-x64\.tar\.gz)$' SHA256SUMS \
    | sha256sum -c -)
tar -xzf engines/llama.cpp/downloads/llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz \
  --strip-components=1 -C engines/llama.cpp/cuda
tar -xzf engines/llama.cpp/downloads/cudart-llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz \
  --strip-components=1 -C engines/llama.cpp/cuda
export LD_LIBRARY_PATH="$PWD/engines/llama.cpp/cuda:${LD_LIBRARY_PATH:-}"

# 3. 4K chat server, loopback only.
engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  -c 5120 -np 1 --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on \
  -ngl 99 --n-cpu-moe 39 -fa on -ctk q8_0 -ctv q8_0 \
  -t 8 --threads-batch 8 -b 2048 -ub 512
```

The first cold-prompt request is slow (about 46 s at 4K, 3.3 min at 16K,
6.7 min at 32K with a warm file cache; a fully cold 4K file cache gives
73–87 s, and fully cold 32K was not measured).
Reusing the same prompt prefix is fast (`cache_prompt`); a new 500-token tail
re-evaluates 501 tokens and costs ~6–8 s (REPORT §10.2).

All three commands set `-np 1`. Without it `llama-server` defaults to automatic
slot count, multiplies the KV allocation, and 32K with `q8_0` KV can fail on 4 GB
VRAM.

**32K, stable point (measured):**

```bash
engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  -c 33792 -np 1 --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on \
  -ngl 99 --n-cpu-moe 39 -fa on -ctk q8_0 -ctv q8_0 \
  -t 8 --threads-batch 8 -b 2048 -ub 512
```

**64K (see REPORT for the final status):**

```bash
engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  -c 66560 -np 1 --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on \
  -ngl 99 --n-cpu-moe 40 -fa on -ctk q4_0 -ctv q4_0 \
  -t 8 --threads-batch 8 -b 2048 -ub 512
```

> **`-ot` is not a decode win (corrected measurement).** A 5-rep, 256-token
> interleaved 4K run gives 19.14 tok/s without `-ot` vs 20.02 with
> `-ot per_layer_token_embd=CPU` (ranges 18.52–20.23 vs 19.40–20.59, overlapping).
> The difference is within run-to-run spread, so no decode advantage is claimed.
> The controlled three-rep bench still shows +49% disk read (11.07 vs 7.41 GB)
> and more swap (3.19 vs 1.87 GiB) with `-ot`; the launch commands keep it off.
> See REPORT §10.5 and §10.9.

## Reproduce the benchmarks

```bash
# speed, 4K–32K with the final q8-KV placement (cold prefill, decode, cached prompt)
python3 scripts/bench.py --variant A1 --lengths 4096,16384,32768 --repeats 3 \
  --n-cpu-moe 39 --ctk q8_0 --ctv q8_0 --tag A1-final-q8

# 64K is a separate configuration: q4_0 KV and ncmoe40 are required
python3 scripts/bench.py --variant A1 --lengths 65536 --repeats 1 \
  --n-cpu-moe 40 --ctk q4_0 --ctv q4_0 --tag A1-ncmoe40-q4kv-64k

# frozen quality set (prompt frameworks, orchestration, needle, false refusals)
# 4K is the measured full run; the 64K block below is a separate configuration.
python3 scripts/quality.py --variant A1 --target 4096 --ctx-extra 1024 \
  --n-cpu-moe 39 --ctk q8_0 --ctv q8_0 --think off --tag quality-A1-4k
python3 scripts/score_quality.py quality-A1-4k

# larger output budget at 4K (same tasks and rubric; q8 KV)
python3 scripts/quality.py --variant A1 --target 4096 --ctx-extra 6144 \
  --only prompt,orchestration --max-prompt 3000 --max-orchestration 1800 \
  --cache-prompt --n-cpu-moe 39 --ctk q8_0 --ctv q8_0 --tag quality-A1-4k-max
python3 scripts/score_quality.py quality-A1-4k-max

# padded 32K subset (PF-01..05, OR-01..05, needles; q4_0 KV)
python3 scripts/quality.py --variant A1 --target 32768 --ctx-extra 3072 \
  --only prompt,orchestration,needle --limit 5 --pad-to 32768 --cache-prompt \
  --n-cpu-moe 39 --ctk q4_0 --ctv q4_0 --max-prompt 2500 \
  --max-orchestration 1800 --tag quality-A1-32k-subset
python3 scripts/score_quality.py quality-A1-32k-subset
python3 scripts/unify_quality_scores.py

# 64K quality parameters (NOT run in this study; q4_0 KV and ncmoe40 are required
# at 64K; expect a very long run). Keep the long-context padding explicit.
python3 scripts/quality.py --variant A1 --target 65536 --ctx-extra 1024 \
  --n-cpu-moe 40 --ctk q4_0 --ctv q4_0 --pad-to 65536 \
  --only prompt,orchestration,needle --limit 5 \
  --tag quality-A1-64k-subset

# summary / charts
python3 scripts/summarize.py
python3 scripts/make_charts.py
python3 scripts/verify_repo.py --strict

# publication-number audit and follow-up checks
python3 scripts/audit_numbers.py --output results/audit.json
python3 scripts/decode_interleaved.py --repeats 5 --predict 256 --tag decode-interleaved
python3 scripts/cache_test.py --variant A1 --lengths 4096,16384,32768 --tail 500 --ctk q4_0 --ctv q4_0 --tag cache-A1-clean
# cold-vs-warm file-cache TTFT, -ot table, same-task quality comparison
python3 scripts/ttft_probe.py --variant A1 --prompt-tokens 4096 --ctx 5120 \
  --ctk q8_0 --ctv q8_0 --n-cpu-moe 39 --repeats 3 --evict-before-start \
  --tag ttft-final-4k-cold
python3 scripts/ttft_matrix.py
python3 scripts/compare_ot.py --with-ot results/A1-ot-4k/bench.json \
  --without-ot results/A1-final-q8-4k/bench.json
python3 scripts/compare_quality.py --old results/quality-A1-4k/quality/scores-unified.json \
  --max results/quality-A1-4k-max/quality/scores-unified.json \
  --subset results/quality-A1-32k-subset/quality/scores-unified.json \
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

**A1 does not pass the full orchestration rubric.** Under the unified policy its 4K scores are **6.4/8** PF (min 6) and **7.5/8** OR (min 6; critical OR 01/02/05/06/08/09 all ≥6), but valid JSON — no surrounding prose, one optional Markdown fence allowed — is **7/10**, below the required 8/10. Only **1/10** answers are bare JSON, **7/10** contain JSON without prose (fence allowed), and **9/10** contain extractable JSON; **0/12 false refusals**, **6/6 needle** facts. The original raw sheet's 7.5/8 PF and 7.6/8 OR are preserved as historical provenance (same answers, before the identical-answer and 6/8 length-cap rules); they are not the headline scores. Both original and unified sheets are in `results/quality-A1-4k/quality/`. A follow-up 4K run with larger budgets (PF 3000 / OR 1800) scored **7.1/8** PF (min 5) and **7.6/8** OR (min 7), 1/10 bare, 7/10 without prose, 10/10 extractable; PF-09 still hit 3000 tokens and is capped at 6/8, so this run also fails the 8/10 no-prose JSON gate. A 32K padded subset (PF-01..05, OR-01..05; PF 2500 / OR 1800) scored **7.8/8 + 7.8/8**, 0/5 bare, 5/5 without prose, 5/5 extractable, and **6/6 needle** hits; it is a subset, not a full pass. **Same tasks only:** on those five PF + five OR tasks, 4K-old (unified) scored 6.4/7.2, 4K-max 7.4/7.4, and 32K 7.8/7.8 (same AI reviewer). This is **not** a controlled length comparison: 32K used q4_0 KV, context 35840, a padded prompt, and `--cache-prompt` (the first request evaluated 32,425 tokens; later tasks reused the prefix and evaluated only ~499–540 tokens), while 4K-max used q8 KV, context 10240, unpadded prompts. Do not compare 32K's 5+5 average with a 10-task 4K average. For orchestration the caller must extract JSON from prose, validate it against the schema and retry on truncation or invalid output; constrained/grammar decoding (forced JSON schema or `response_format`) is an **untested hypothesis**, not measured here. Limits: the 32K subset is only five PF + five OR; A2/B have no full quality run; C and A3 were not fully evaluated. Full answers, old/new scores and rubric per task are under `results/quality-A1-4k*/quality/`; see REPORT §7 and §10.

## Safety and scope

- Servers bind to `127.0.0.1` only.
- Only GGUF files from the listed repositories were loaded; no `trust_remote_code`
  and no native-format model was executed.
- No harmful prompts are in the quality set. "Uncensored" variants were compared
  only on benign tasks (including ambiguous benign requests).
- No publishing or pushing was performed. Weights are not included.
