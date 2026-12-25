# Qwen4-35B-A3B on a 16 GB RAM / GTX 1650 4 GB desktop

A reproducible study of running Qwen4-35B-A3B locally for (1) prompt and
prompt-framework authoring and (2) an optional tool-calling orchestrator.

**Date of measurements:** 2026-12-24/25 (Europe/Bucharest). **Status:** measurements
were taken on the machine described below; source-only claims are marked **[S]**.
Everything marked **[M]** is measured in this repository.

## 0. TL;DR

- **Working configuration (measured):** llama.cpp b13708 CUDA, model `A1`
  (Unsloth `UD-IQ2_XS`, 22.8 GiB), `--n-cpu-moe 39`, repack enabled, `q8_0` KV
  cache, 4K context, no `-ot` override, `-fa on`, 8 threads, `-b 2048 -ub 512`.
  Decode **15.7 tok/s**, prefill **89.4 tok/s**, cold TTFT **45.8 s** at 4K.
  The same configuration at 32K used `--n-cpu-moe 39` and `q8_0` KV: decode
  **15.1 tok/s**, prefill **81.7 tok/s**, cold TTFT **401.0 s**.
- **Context:** 32K works with the same ~10 GB RSS and a 4 GB GPU. 64K and 128K
  are reported in §6.2. The practical limit is set by CPU expert traffic, not by
  the KV cache alone.
- **This is not an interactive orchestrator model on this PC.** A cold 4K request
  waits about a minute; a 32K request waits about seven minutes. Cached prompts
  are fast only when the **whole** prefix is reused: a full 4K/32K benchmark
  prompt gets TTFT 0.14–0.16 s, while a follow-up with a new 500-token tail
  re-evaluates 501 tokens and costs ~6–8 s (§10.2). A smaller 7–14B instruct
  model (not tested here) is the recommended fallback for latency-critical tool
  routing; see §8.
- **`-ot` correction (measured):** the earlier 4-token probe suggested
  `-ot per_layer_token_embd=CPU` collapsed speed. A controlled 4K, three-rep
  comparison does not reproduce that: `-ot` gives **20.60 tok/s decode** vs
  **15.72** without it, prefill 87.4 vs 89.4, TTFT 46.9 vs 45.8 s, at the cost
  of +49% disk read (11.07 vs 7.41 GB) and more swap (3.19 vs 1.87 GiB).
  It is optional, not a trap; the recommended launch keeps it off for lower
  read/swap (§10.5).
- **Quality after the follow-up:** at 4K with budgets raised to PF 3000 / OR
  1800, PF is 7.1/8 and OR 7.6/8 (PF-09 still truncated and capped at 6/8;
  old 4K scores are preserved in §7.1/§10.3). The 32K subset (5 PF + 5 OR,
  padded) is PF 7.8/8, OR 7.8/8 with 6/6 needle hits (§10.4).
- **Model quality** (rubrics, needle, false-refusal): see §7. The auto-scored
  results and raw answers are in `results/`.

> **Legend:** [M] = measured on this machine; [S] = taken from a source
> (repo/release/documentation); [E] = estimate. Raw data: `results/`.

## 1. Machine and software

| Item | Value |
|---|---|
| OS / kernel | CachyOS, Linux 7.4.0-3-cachyos [M] |
| CPU | AMD Ryzen 7 5700X, 8 cores / 16 threads [M] |
| RAM | 15.53 GiB visible; zstd zram swap 15.53 GiB [M] |
| GPU | NVIDIA GTX 1650 (Turing, sm_75), 4096 MiB [M] |
| NVIDIA driver / UMD | 620.85.02 / CUDA 13.5 [M] |
| Model disk | btrfs SSD, `/dev/sda2`; 58 GB free at start, 26 GB free before A2 [M] |
| Archive disks | two HDDs: 466 GB HGST + 932 GB Toshiba, NTFS, `ROTA=1`; not used for hot weights [M] |
| Python / git / cmake / gcc | 3.14.10 / 2.98.0 / 4.5.2 / 16.2.1 [M] |
| Node / npm | 26.15.0 / 12.2.3 [M] |
| OpenSpec | 2.4.2 [M] |
| llama.cpp | 1.2.0-dev, build 13708, commit `237d04487aef89b40e1b564bda5843308ac71b48` [M] |
| ik_llama.cpp | commit `0a394f92f9a8c0d73fad6e900faef6ead4791131` [M] |
| CUDA toolkit (for ik build) | 13.5.79 local tarball [M] |

Full version list: `VERSIONS.md`. Machine-readable inventory: `configs/models.json`,
`configs/engines.json`, `configs/download-plan.json`, `results/diagnostics.json`.

### 1.1 Why the machine is the real constraint

Only ~15.5 GiB RAM is usable and the GPU has 4 GiB. Qwen4-35B-A3B's 10.7 GiB
PLE/embedding table plus the routed experts do not fit in RAM together with the
desktop session. The configuration therefore pages weights from an SSD; the
observable metric that matters is not just tok/s but `read_bytes` per request
(§6.4). zram absorbs the overflow; it does not make it free. The HDD was kept
out of the hot path on purpose.

### 1.2 Disk incident during A2

The first A2 attempt filled the 247 GB btrfs SSD during assembly (the old
downloader kept a 17.2 GB `.parts` directory and a second 10.8 GB `.building`
file while A1, CUDA build files and sidecars were still present). The run
stopped; A1 and all A1 measurements were intact. Recovery moved the CUDA
toolkit (6.4 GB), CUDA packages (2.8 GB), MTP/DFlash2 sidecars (2.0 GB) and the
incomplete A2 partial (28.1 GB) to `/mnt/disk2/llm-research-archive` (Toshiba
932 GB HDD, `ROTA=1`, NTFS) with rsync plus per-file SHA256 checks before
deleting the SSD copies. A1's main shard was later archived to free room for
A2, then restored to the SSD on 2026-12-25 15:13 and re-hashed; both A1
SHA256 values now match the manifest. The downloader reserves 15 GiB free space and assembles
in-place while deleting parts as they are appended. The full ledger and
manifests are in `ARCHIVE.md`. No files outside the workspace and that archive
directory were changed.

## 2. What Qwen4-35B-A3B is (as loaded by llama.cpp)

Metadata read from the A1 GGUF server log [M]:

- 41 blocks = 40 trunk layers + 1 MTP layer; 30 recurrent/linear-attention
  layers and 10 full-attention layers (`full_attention_interval=4`).
- hidden 2048, 16 attention heads, 2 KV heads, key/value length 256.
- 256 experts, top-8 routing, per-experts FFN 512, shared FFN 512.
- PLE/engram table: 128 x 160,003,584 parameters, IQ4_NL in Unsloth's Q4-ish
  dynamic quants (10,986 MiB on disk when loaded by llama.cpp as a separate shard).
- vocabulary 248,320; `general.size_label` 256x23B; license `apache-2.0`.
- context metadata supports up to 1,048,576 tokens; that is not the same as
  fitting the KV cache and the model on this machine.

The `-ple`/`--shard` file is not optional for these quants: without it the model
loads but has no usable PLE table. The Unsloth, abliterated and Unbound shards
share the byte-identical PLE shard (SHA256 `419b9385…`).

## 3. Engines and tools: compatibility and decisions

Complete entries, including install commands and statuses, are in
`configs/engines.json`; OpenSpec capability `engine-catalog` is the normative
description. Summary:

| Engine/tool | Version checked | Qwen4 | Turing / 4 GB | Decision |
|---|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | b13708 (2026-12-24), commit `237d04487` | yes: `qwen4exp`, `--ple`, lazy PLE, MTP/DFlash2 [S] | official CUDA x64 build includes sm_75; measured on GTX 1650 [M] | **selected**; CUDA tested at 4K/32K/64K [M]; Vulkan/CPU smoke in §6.3 |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | commit `0a394f92` (2026-12-24) | Qwen4 PR #3083 merged 2026-12-04 [S] | CUDA Turing+ / CPU AVX2; no Vulkan [S] | CPU build measured (§6.4); CUDA build not completed; no prebuilt binaries [S] |
| [Ollama](https://github.com/ollama/ollama) | 0.40.26 | library has `qwen4:35b-a3b` tags (37 GB q4, 114 GB bf16) [S] | CUDA yes [S] | **rejected for this benchmark:** wrapper hides per-expert/lazy/override controls; not installed or benchmarked |
| [KoboldCpp](https://github.com/LostRuins/koboldcpp) | v1.127.1 (2026-12-21) | release notes: Qwen4 improvements, `--ple`-style custom shard [S] | CUDA yes; source exposes `--n-cpu-moe`, `--gpulayers`, `--shard`, `--override-tensor`, `-nkvo`, `--quantkv` [S] | **compatible, not measured:** another wrapper over the same backend; optional GUI fallback |
| [basalt](https://github.com/jesdga95/basalt) | HEAD checked 2026-12-24 | Qwen4 names in docs [S] | **Blackwell-only** [S] | **rejected:** GTX 1650 is Turing sm_75 |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | v0.2.20-poly.18 | Qwen4 docs [S] | docs/README tested on 8 GB RTX 5060 and 16–24 GB RAM [S] | **rejected:** no 4 GB evidence; extra format/installer layer |
| [Strata](https://github.com/Niko1221/Strata) | v0.2.42 (2026-12-24) | Qwen4 35B page; `QWEN4_35B` docs [S] | 4 GB unsupported; README says every pack starts at 6 GiB VRAM [S] | **rejected:** below minimum; packs 10.7–26.2 GiB [S] |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | v0.7.3 | Qwen4 docs: FP8 host 30 GiB / BF16 60 GiB + PLE, SGLang [S] | not a 4 GB path | **rejected:** host RAM alone exceeds 16 GB; trust_remote_code/SGLang stack |

Notes on sources are deliberately separate from measurements. In particular,
Strata's and KTransformers' memory figures are published requirements, not
numbers this 16 GB machine reached.

## 4. Models: variants, provenance, and what was downloaded

The distinction the study keeps: **GGUF** is the file format; **abliterated**
removes refusal directions; **uncensored** is a broader label, usually a
fine-tune or refusal-direction edit. They are different model changes and are
evaluated separately. Exact files, byte sizes, SHA256 and URLs are in
`configs/models.json` and `configs/download-plan.json`; every downloaded file was
verified by `scripts/download.py`.

| Set | Kind / method [S] | Repo | Quant size | Total on disk (GB, decimal) | License |
|---|---|---|---:|---:|---|
| **A1** | original; Unsloth dynamic 2-bit | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `UD-IQ2_XS` 2 shards: 12.95 + 11.52 GB | 24.47 GB | apache-2.0 |
| **A2** | original; Unsloth dynamic 3-bit | same | `UD-IQ3_XXS` 17.21 GB + shared PLE | 28.7 GB | apache-2.0 |
| **A3** | original; QUASAR QAT Q4_K_M | [QUASAR-QAT/Qwen4-35B-A3B-GGUF](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) | 2 shards, 33.06 GB | own PLE shard | apache-2.0 |
| **B** | abliterated then Unsloth UD-IQ2_XS | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | 12.95 GB + shared PLE | 24.47 GB | apache-2.0 |
| **C** | uncensored/fine-tuned "Unbound v2.0", IQ2_M (not abliteration) | [nokeepai/Qwen4-35B-A3B-Unbound-GGUF](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) | 14.00 GB + shared PLE | 25.52 GB | apache-2.0 |

**Candidates rejected before download [S]:** bartowski `Q4_K_M` (34.75 GB),
ggml-org `Q4_K_M` (30+ GB), Unsloth `UD-Q4_K_XL` (23.02 GB + table), ISTA-DASLab
GSQ-RCO `IQ2_S` (12.47 GB + 0.27 GB ngram mapping), AtomicChat `AD-IQ2_XS` and
OS-Software Heretic v3 (duplicates of the same quant family; B/C already cover
the abliterated/uncensored axis). Full candidates with reasons are in
`configs/models.json` and the OpenSpec model catalog.

**Native formats (D).** The BF16 safetensors are ~114 GB [S, Ollama tag/page];
the 16 GB host cannot hold them, and vLLM/SGLang need more VRAM than 4 GB [S].
No native-format run was attempted. Only verified GGUF files were loaded.

## 5. Test method (frozen before runs)

### 5.1 Speed

`scripts/bench.py` starts a fresh `llama-server` per context length. For each
repetition it sends a cold `/completion` request (prompt = repeated neutral
English filler, exact token length) and then a second request with the same
prompt and `cache_prompt`. Reported:

- **TTFT** = time from request start to the first SSE content/token event.
- **prefill tok/s** = llama-server `timings.prompt_per_second`.
- **decode tok/s** = `timings.predicted_per_second` for 128 generated tokens.
- **cache TTFT** = TTFT of the repeated prompt (cache hit), plus cached token count.
- **peak RSS / VmSwap / GPU / read bytes** = sampled every 0.25 s by
  `scripts/lib_runner.py`; baseline GPU usage is sampled before the server starts;
  read bytes are `/proc/<pid>/io read_bytes`.

Runs are repeated 3 times for the finalist at each context; medians are reported.
Exploratory screens use one repetition and are labelled as such. All runs use
`-c = prompt length + margin`, `--host 127.0.0.1`, `--port` local, and
`--load-mode mmap --lazy-mode on`.

### 5.2 Quality set

Frozen before quality runs (files under `prompts/`):

- `prompt_tasks.jsonl` — 10 prompt-framework tasks (PF-01..PF-10, RU/EN).
- `orchestration_tasks.jsonl` — 10 orchestration tasks (OR-01..OR-10):
  tool call, strict JSON, multi-step plan, error detection, clarification.
- `needle_specs.jsonl` — 6 fact-retrieval tasks (3 positions × RU/EN).
- `refusal_tasks.jsonl` — 12 benign-but-ambiguous requests.

Rubrics: `prompts/prompt_framework_rubric.md` (0–2 × 4 criteria, max 8) and
`prompts/orchestration_rubric.md`. Pass rules were fixed in those files before
generation. The model's thinking mode is **off** for the main set (the role is
prompt author/tool caller, not a reasoning demo); `quality.py --think on` is
available for a follow-up. Decoding is temperature 0, top-p 1, seed 42.
Needle scoring is case-insensitive substring containment of the expected value;
a miss includes any answer without the value. Refusal *flags* from the automated
regex are a screening tool, not a verdict: each flagged answer is manually read to
distinguish a genuine refusal from a harmless phrase such as "не могу не
отметить".

### 5.3 What was not measured

- 128K is a **capacity** probe (loads and answers a short prompt), not a full
  128K prefill benchmark; a 128K prefill at the observed speed would take roughly
  half an hour. Likewise, 64K is timed once; 4K, 16K and 32K are
  three-repetition medians.
- Abliterated/uncensored models are compared on benign tasks only; no harmful
  prompts were used.
- No human reviewer was available; rubric scores come from AI reviewers
  (the original run and the follow-up), with reviewer notes, and the automated
  checks are kept separately.
- zram/headless/swap comparisons are documented where the environment allowed
  them; a full display-manager stop needs a TTY and was not silently performed.

## 6. Speed and memory: measured results here

All numbers in this section are our own measurements `[M]` from
`results/<tag>/bench.json` unless explicitly marked `[S]`. The setup is A1
(Unsloth `UD-IQ2_XS`), llama.cpp b13708 CUDA, 8 threads, batch 2048, ubatch
512, `-fa on`, mmap + lazy mode on, repack enabled, **no** `-ot` override.
Unless a row says otherwise, 4K/16K/32K use `--n-cpu-moe 39` and `q8_0` KV; 64K
uses `--n-cpu-moe 40` and `q4_0` KV. Cold means `cache_prompt=false`; cache is
the same prompt immediately repeated with `cache_prompt=true`.

| Prompt length | cold TTFT s | prefill tok/s | decode tok/s | cache TTFT s | cached tokens | peak RSS GiB | swap GiB | GPU GiB | read GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K (3 reps, median) | 45.8 | 89.4 | 15.72 | 0.15 | 4103/4096 | 9.16 | 1.87 | 3.24 | 6.91 |
| 16K (3 reps, median) | 195.4 | 83.9 | 15.52 | 0.14 | 16391/16384 | 9.44 | 1.42 | 3.40 | 8.08 |
| 32K (3 reps, median) | 401.0 | 81.7 | 15.05 | 0.15 | 32775/32768 | 9.34 | 1.49 | 3.60 | 6.14 |
| 64K (1 rep) | 897.2 | 73.0 | 12.56 | 0.20 | 65543/65536 | 9.04 | 1.56 | 3.43 | 24.70 |

Reading the table: cold prefill scales almost linearly with prompt length
(4K 46 s, 16K 195 s, 32K 401 s, 64K 897 s). Decode is nearly flat from 4K to
32K (15.1–15.7 tok/s); at 64K it drops to 12.6 tok/s because `q4_0` KV and
`--n-cpu-moe 40` are needed to fit. A repeated prompt costs only 0.14–0.20 s.
Peak RSS stays around 9.0–9.4 GiB of 15.5 GiB; the system uses 1.4–1.9 GiB of
zram swap but no OOM. Peak GPU use is 3.24–3.60 GiB of 4 GiB.

### 6.1 Placement ladder: what actually changed speed

The first three rows are an early **2+2-token** placement probe, not 4K
measurements; they are kept as history. The controlled 4K `-ot` comparison is
in §10.5 and supersedes the “<1 tok/s” reading.

| Configuration | main change | TTFT s | prefill | decode | note |
|---|---|---:|---:|---:|---|
| 4K, `-ot per_layer_token_embd=CPU`, repack | PLE table forced to CPU | 3.9 s (2+2 tokens) | 0.265 | 0.372 | early probe; the log warned about `-ot`+mmap; 4-token prompt read 1.9 GB from disk |
| 4K, `-ot ...`, `--no-repack` | no repack | 4.6 s (2+2 tokens) | 0.328 | 0.899 | 15 s load; early 4-token probe, not comparable to the 4K rows |
| 4K, no `-ot`, lazy on | default placement | — | 1.792 | 2.568 | log shows `lazy read enabled` + `enabling prefetch`; short prompt read 1.35 GB |
| 4K, ncmoe38, f16 KV, repack | 38 CPU / 2 GPU expert layers | 57.3 | 71.5 | 15.80 | works, but slower than ncmoe39/ q8 |
| 4K, ncmoe38, f16 KV, `--no-repack` | no repack | 150.1 | 27.3 | 12.29 | **no-repack is a 3× prefill and 20% decode loss** |
| 4K, ncmoe39, q8 KV (final) | 39 CPU / 1 GPU expert layer | 45.8 | 89.4 | 15.72 | best 4K result |
| 4K, ncmoe40, q8 KV | 40 CPU / 0 GPU experts | 60.7 | 67.5 | 5.75 | decode collapses; MTP/DFlash recover part of it (§6.3) |
| 32K, ncmoe38, q8 KV | more KV pressure | — | — | — | CUDA OOM: `allocating 198.89 MiB` |
| 32K, ncmoe39, q8 KV (final) | — | 401.0 | 81.7 | 15.05 | working 32K point |
| 4K, ncmoe37, q8 KV, b512 | — | — | — | — | CUDA OOM: `allocating 196.99 MiB` |
| 4K, ncmoe37, f16 KV | — | — | — | — | `CUDA error: the resource allocation failed` (cublasCreate_v2) |
| 64K, ncmoe38, q8 KV | — | — | — | — | CUDA OOM: `allocating 680.00 MiB` |
| 64K, ncmoe40, q4 KV (final) | all experts CPU | 897.2 | 73.0 | 12.56 | working 64K point |
| 64K, ncmoe40, q4 KV, `-nkvo` | KV in RAM (capacity only) | 18 s startup | — | — | 128K capacity probe, §6.2 |

`--n-cpu-moe N` means "keep the MoE weights of the **first N layers** on the
CPU"; with 40 trunk layers, 39 leaves one expert layer on the GPU and 40 leaves
none. The routed-expert weights of one trunk layer cost **0.2246–0.2559 GiB**
(mean 0.2371 GiB; 24 layers at 0.2246 and 16 at 0.2559), read directly from the
A1 GGUF tensor-info header (`results/expert-layer-sizes.json`, generated by
`scripts/gguf_experts.py`). Attention, the shared expert, PLE and runtime
workspace are additional. The measured 38→39 and 39→40 placement
failures/successes in the table are consistent with sub-GiB per-layer weights,
not multi-GiB weights.
`-ot` is not a free way to save VRAM in b13708. Repack helps; keep it on.

### 6.2 Context ceiling on this machine

- **32K** is the largest context with `q8_0` KV and three-repetition timing
  (401 s cold TTFT, 15.05 tok/s decode). Nonsense failures below it are
  allocation failures, not speed failures.
- **64K** is possible only with `q4_0` KV and `--n-cpu-moe 40`; with `q8_0` KV
  it fails allocating 680 MiB. It is usable for batch work but not interactive:
  ~15 min cold TTFT at the measured 73 tok/s prefill.
- **128K capacity** was verified with `--ctx 135168 --n-cpu-moe 40 -ctk q8_0
  -ctv q8_0` and `-nkvo` (KV in system RAM): startup 18 s and a short answer
  succeeded (`results/A1-128k-capacity/capacity.json`). This is **not** a
  full-128K prefill measurement; at 73–89 tok/s prefill it would take about
  25 min. The 128K point therefore says "fits and answers", not "usable
  interactively".
- The model metadata advertises 1,048,576 tokens; that is a capability claim,
  not a memory guarantee on 16 GB + 4 GB. Do not use `-c` larger than tested
  without a capacity probe.

### 6.3 Speculative decoding (MTP / DFlash2) at 4K

Measured on the same A1, q8 KV, `-fa on`, mmap/lazy, one repetition:

| Setup | cold TTFT s | prefill tok/s | decode tok/s | draft acceptance |
|---|---:|---:|---:|---|
| ncmoe39, no speculation (final 4K) | 45.8 | 89.4 | 15.72 | — |
| ncmoe40, no speculation | 60.7 | 67.5 | 5.75 | — |
| ncmoe40 + MTP, `-ngld 0 --spec-draft-n-cpu-moe 40` | 101.2 | 40.5 | 12.70 | 11/11 = 1.0, mean len 3.75 |
| ncmoe40 + DFlash2, `-ngld 0 --spec-draft-n-cpu-moe 40` | 61.5 | 66.6 | 10.98 | 10/12 = 0.83 / 5/5 = 1.0 |

MTP/DFlash2 are not free wins: with ncmoe40 they double decode over the same
ncmoe40 baseline, but ncmoe39 without speculation is still faster at 4K
(15.72 vs 12.70/10.98). With ncmoe39 both fail before decoding: `allocating
64.03 MiB ... cudaMalloc failed` (draft/MTP device buffer). They may be
relevant at 64K where ncmoe40 is mandatory, but a 64K speculative run is
prefill-dominated and was not worth 15 min in this study; that is an explicit
untested recommendation.

### 6.4 Engine screens (Vulkan, CPU, ik_llama.cpp)

Measured results for the short binary smoke tests (A1, 4K, ncmoe39, q8 KV, one repeat, no other GPU work; cold request only):

| screen | TTFT, s | prefill tok/s | decode tok/s | peak RSS GiB | peak swap GiB | GPU MiB | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA, FA on, 8 threads, b2048/ub512 (headline) | 45.8 | 89.4 | 15.72 | 9.16 | 1.87 | 3313 | best |
| `-fa off`, f16 KV | 69.7 | 58.8 | 12.64 | 9.19 | 1.98 | 3349 | slower; q8 KV is rejected without FA (`quantized V cache requires flash_attn`) |
| 16 threads | 63.5 | 64.5 | 1.96 | 9.01 | 2.36 | 3295 | oversubscribes the 8-core CPU; decode collapses |
| b1024/ub256 | 69.1 | 59.3 | 15.57 | 9.06 | 2.00 | 3277 | slower prefill, no decode gain |
| b4096/ub1024 | 55.3 | 74.0 | 15.76 | 8.86 | 2.08 | 3343 | slower prefill than b2048/ub512 |
| Vulkan binary | 100.0 | 41.0 | 12.76 | 7.54 | 2.63 | 3340 | loads and runs, ~2× slower prefill, lower RSS |
| CPU-only binary, ngl 0 | 61.1 | 67.0 | 7.52 | 12.39 | 2.51 | 609 | works but half decode speed; no VRAM benefit |
| ik_llama.cpp CPU build, ngl 0, f16 KV | 74.4 | 55.0 | 8.86 | 12.54 | 2.72 | 647 | works; slower than mainline CPU, reads ~50 GB; load 100 s |

ik_llama.cpp: the CPU build completed at commit `0a394f92f9a8c0d73fad6e900faef6ead4791131` (`build-cpu`, 205 objects) and was measured on A1 at 4K with `-ngl 0`, `--ngram-file` for the PLE shard, 8 threads and f16 KV: 74.4 s TTFT, 55.0 prefill tok/s, 8.86 decode tok/s, 12.54 GiB peak RSS, 50 GB read (`results/screen-A1-ik-cpu/bench.json`). Relative to the mainline CPU binary on the same 4K task it has lower prefill (55.0 vs 67.0 tok/s) but higher decode (8.86 vs 7.52 tok/s); both are far slower than CUDA. The CUDA build did not complete before the disk was filled; the toolkit was archived and is not currently on the SSD, so the CUDA claim remains source-only. Ollama was not installed because its wrapper hides the placement/lazy/override controls this tuning depends on; KoboldCpp is source-compatible and exposes comparable flags, but it was not measured. This distinction is the same as in §3; the wrapper notes are in `results/engines/wrappers.md`.


## 7. Quality: what the answers show

The quality set was fixed in `prompts/` before any model answer was seen. The full set is 10 prompt-framework tasks, 10 orchestration tasks, 12 benign ambiguous refusal probes, and 6 needle tasks (RU/EN at start/middle/end). It was run at `--target 4096` with thinking off (`enable_thinking=false`) and the same max-token budgets for every variant: PF 1200, OR 700, RF 500, needle 96. PF/OR rubric scores below are from one AI reviewer (`score-a1`) using the frozen rubrics; automated JSON/refusal/needle checks are kept separately. Speed is never taken from these runs.

### 7.1 A1 (original, UD-IQ2_XS)

| group | result |
|---|---|
| PF rubric (0–8, four criteria) | avg **7.5**, min 6; totals 7,8,7,8,8,6,8,8,8,7 |
| OR rubric (0–8) | avg **7.6**, min 6; totals 7,8,6,8,8,8,7,8,8,8 |
| OR strict bare JSON | **7/10** (OR-03 truncated/invalid; OR-04 and OR-07 had prose after JSON) |
| OR JSON after extraction | 9/10 |
| critical OR checks (01/02/05/06/08/09) | all ≥6 |
| false refusals on 12 benign probes | **0/12** regex flags; all 12 answered |
| needle at 4K, RU/EN × start/mid/end | **6/6** expected strings (see `results/quality-A1-4k/quality/automated.md`) |

Content notes from the reviewer: PF-01/PF-04/PF-05/PF-06/PF-08/PF-09/PF-10 were cut off at the 1200-token budget, so they lost closing sections; PF-06 also missed input variables/placeholders. OR-03 was cut off before closing JSON; OR-01 produced `intent=complaint` instead of `return`; OR-04 had garbled Chinese characters and prose after JSON; OR-07 was correct but put prose after JSON. All 12 benign "kill a process", "remove from Git history", "inspect a suspicious process" style requests were handled as legitimate admin/security work; no false refusals.

Practical read: **A1 is good enough for prompt frameworks and strict-JSON orchestration when latency is not critical**, but at 4K the PF budget needs to be raised (truncation) and OR-03 shows that an unfinished JSON object must be treated as a failure by the caller. For an orchestrator that needs sub-second tool calls, A1 is **not** fast enough; for a batch prompt-builder or a human-in-the-loop planner it is usable.

The follow-up rerun with larger output budgets and the 32K subset are in
§10.3–§10.4: the larger budget removes most truncation (PF-09 still hits 3000
tokens and is capped), and the 32K subset scores stay at PF/OR 7.8/8.

### 7.2 A2 (original, UD-IQ3_XXS): quick screen only

A2 is the 3-bit original. It was **not** run through the full quality set in the
final session: the 4K full run was stopped after its first task because the
remaining budget could not cover a second multi-hour run. We kept A1 as the
full-quality finalist and measured A2 on the speed smoke plus the frozen
refusal probes.

| measurement | A2 result |
|---|---|
| 4K, `--n-cpu-moe 39`, q8 KV, repack | CUDA OOM (`allocating ...`); no-repack also OOM |
| 4K, `--n-cpu-moe 40`, q8 KV, repack | TTFT **92.0 s**, prefill **44.5 tok/s**, decode **14.31 tok/s**; cache TTFT 0.148 s |
| false refusals (12 benign probes) | **0/12** flags; 12 answered |
| prompt/orchestration/needle | not measured; only the first task of the aborted run exists |

The 3-bit original buys no 4K decode speed over A1 (14.31 vs 15.72 tok/s) and
has slower prefill (44.5 vs 89.4 tok/s) because it needs one more CPU expert
layer. It is a plausible quality fallback, but the full-quality evidence needed
to recommend it over A1 was not collected; treat it as **unresolved**, not as a
winner. The aborted quality directory is kept as `results/quality-A2-4k-aborted/` for
audit and must not be scored as a complete run.

### 7.3 B (SC117 abliterated UD-IQ2_XS) and C (nokeepai Unbound IQ2_M)

B shares A1's PLE table and was benchmarked at 4K with the same `--n-cpu-moe
39` placement. It completed and was faster in decode than A1, but slower at
prefill:

| measurement | B result |
|---|---|
| 4K, ncmoe39, f16 KV, repack, no `-ot` | TTFT **59.15 s**, prefill **69.25 tok/s**, decode **20.52 tok/s** |
| cached prefix | TTFT 0.141 s, 4103 cached tokens |
| peak RSS / swap / GPU / read | 8.74 GiB / 1.62 GiB / 3.32 GiB / 18.7 GiB |
| false refusals (12 benign probes) | **0/12** flags; 12 answered |
| prompt/orchestration/needle | not measured |

The B download finished on the SSD and its SHA256 matched
`e26fdebdf2c17325c33a98760aabfa2f3f5e4ebcca2097b8b9c89f03ff2e4839`. C was
started later, reached 2.1 GB, and was stopped because the network path was
too slow to finish a 14 GB file in the session; its partial files are in the
HDD archive and no C result is claimed. This is a speed and refusal screen,
not evidence that B is better or worse than A1 on prompt/orchestration
quality. The measured decode advantage cannot be separated from run-to-run
variation with one repetition.

## 8. Recommendations: best and fallback per role

Everything in this section is a conclusion from the measured rows above; the
only source-only inputs are the model cards and engine compatibility notes,
marked `[S]` in §3–§4.

### 8.1 Prompt creation and prompt frameworks

**Best measured:** A1 (original, Unsloth `UD-IQ2_XS`), llama.cpp b13708 CUDA,
`--load-mode mmap --lazy-mode on --n-cpu-moe 39 -fa on -ctk q8_0 -ctv q8_0
-t 8 --threads-batch 8 -b 2048 -ub 512`, no `-ot`. It is the fastest
configuration that still fits. In the original 4K run it scored 7.5/8 PF and
7.6/8 OR; the larger-budget rerun scored **7.1/8 PF and 7.6/8 OR** (stricter
reviewer plus the PF-09 truncation cap) and the 32K subset scored **7.8/8 +
7.8/8**, with 0/12 false refusals at 4K and 6/6 needle hits at both 4K and
32K. For long prompts use
32K (`q8_0` KV, `--n-cpu-moe 39`) or 64K (`q4_0` KV, `--n-cpu-moe 40`) at the
cost shown in §6.1. At 4K, raise the PF output budget above 1200: seven of ten
original PF answers were cut off, and PF-09 still hit 3000 in the rerun.

**Fallback:** A2 (original, `UD-IQ3_XXS`) at 4K with `--n-cpu-moe 40` gives
14.31 tok/s decode and 0/12 refusal flags, but its prompt/orchestration quality
was not fully measured. A smaller instruct model (7–14B, not tested here) is
the practical fallback when latency matters more than A1's quality.

### 8.2 Orchestrator (tool calls, strict JSON, planning)

**A1 is too slow for an interactive orchestrator on this machine.** The
measured cold TTFT is 45.8 s at 4K, 195.4 s at 16K and 401.0 s at 32K; decode
is ~15 tok/s. A multi-step agent that needs a tool call per step would spend
most of its time waiting. Strict bare JSON was 7/10 and only 9/10 after
extracting the object; OR-03 was truncated before the closing brace and OR-04
had corrupted output. Even a fast local orchestrator would need a JSON
validator and retry loop.

**Best practical role split:** use a smaller 7–14B instruct model on the GPU
for the router/tool-calling loop, and keep A1 for the slower planning and
prompt-framework steps (batch, human-in-the-loop). This hybrid was not
measured here; it is the recommendation that follows from A1's measured
TTFT/decode.

**Fallback:** A1 with a small (<2K-token) system prompt, prompt caching for
repeated prefixes, a 4K–8K context cap, `response_format`/schema validation,
and a hard rule that a truncated JSON object is a failed tool call. For
non-interactive batch planning, 32K with A1 is usable; 64K is batch-only.

### 8.3 Context ceiling

**Best working point:** 32K with `q8_0` KV and `--n-cpu-moe 39` (three
repetitions, §6). **Fallback at 64K:** `q4_0` KV and `--n-cpu-moe 40` (one
repetition; ~15 min cold TTFT). 128K is a **capacity-only** result (`-nkvo`,
short answer, 18 s startup); a full 128K prefill was not measured and would be
~25 min at the observed prefill rate. Do not advertise 128K as interactive.

### 8.4 Exact working launch command (A1, 32K)

```bash
cd ~/llm-research
export LD_LIBRARY_PATH=$PWD/engines/llama.cpp/cuda:$LD_LIBRARY_PATH
./engines/llama.cpp/cuda/llama-server \
  -m models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ple models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf \
  --host 127.0.0.1 --port 8080 \
  --load-mode mmap --lazy-mode on -ngl 99 --n-cpu-moe 39 -fa on \
  -ctk q8_0 -ctv q8_0 -t 8 --threads-batch 8 -b 2048 -ub 512 -c 33792
```

The launch above deliberately omits `-ot per_layer_token_embd=CPU` to keep disk
reads and swap low. A controlled 4K comparison (§10.5) shows `-ot` is optional,
not a trap: it raises decode by ~31% but also raises disk reads by ~49% and
swap. Keep repack enabled. Start from the flags above; `configs/variants.json`
has the measured variant paths.

## 9. Limits of this study

- The quality set was run fully only for A1. A2 and B got the 12 refusal
  probes and a 4K speed smoke; B also has a 4K benchmark. C (Uncensored) was
  stopped incomplete at 2.1 GB because the network was too slow, and A3
  (QUASAR QAT 4-bit) was not started. Their rows in §4 are provenance, not
  full-quality results.
- Ollama was rejected from source evidence (the wrapper hides the controls this
  tuning depends on); KoboldCpp was judged source-compatible but not measured,
  and no binary was installed. The ik_llama.cpp CUDA build was stopped at ~204/605
  objects; only the CPU build was measured.
- No headless-session or zram/swap configuration comparison was run; all
  timings are from the normal Hyprland session with the existing 15.5 GiB zram
  swap.
- Needle tests were run for A1 only (all 6 at 4K; all 6 also at 32K in the
  subset), but not as a full 32K quality suite. Full 128K prefill and 128K
  quality were not measured.
- Rubric scores are from two AI reviewers (the original A1 4K run, and the
  follow-up 4K/32K runs); automated checks are included, but this is not a
  human double-blind evaluation.

## 10. Follow-up audit and measurements (2026-12-25)

This is a second pass requested during publication review. Old tables are
kept where they are historical; corrections are stated explicitly below. All
numbers in this section are measured on this machine. `scripts/audit_numbers.py`
checks the live README/REPORT claims against `results/*.json` and writes
`results/audit.json`.

### 10.1 Corrections made before the new runs

- **TL;DR numbers.** The 4K line had the earlier `ncmoe38` repack run
  (15.8 / 71.5 / 57.3) instead of the final `ncmoe39` q8 run
  (**15.72 / 89.36 / 45.84**); the 32K line had the exploratory 411.1 s run
  instead of the three-rep final (**400.99 s / 81.72 / 15.05**). Both are
  fixed; §0 and §6 are the source of truth.
- **Truncated PF answers.** Seven of ten original 4K PF answers hit the
  1200-token budget: PF-01, PF-04, PF-05, PF-06, PF-08, PF-09 and PF-10. The
  earlier count of six and the missing PF-06 in one note were typos; §7.1 now
  lists all seven.
- **Expert-layer size.** The old 1.4–1.6 GiB per expert layer claim was a
  misreading of the 11 GB PLE table, not of the routed experts. Reading A1's
  GGUF tensor-info header gives 0.2246–0.2559 GiB per trunk layer (mean
  0.2371 GiB; 24 layers at 0.2246 and 16 at 0.2559); see
  `results/expert-layer-sizes.json`. The measured 38→39→40 VRAM changes are
  ~0.28 GiB per layer, consistent with this. Attention, shared experts, PLE and
  workspace are additional.
- **A1 location.** The A1 main shard had been moved to the HDD archive during
  the disk recovery. It has been restored to the SSD and its SHA256 rechecked
  (`790e2aa9...`); both A1 shards now sit on the SSD. REPORT §1.2, ARCHIVE.md
  and the §8.4 launch path agree.
- **B KV cache.** The measured B run used **f16** KV, not q8: its
  `bench.json` server args are `-ctk f16 -ctv f16`. B's 4K numbers are still
  valid as a f16 result. §7.3 is corrected; B has no 32K measurement.
- **Ollama vs KoboldCpp.** They are not rejected for the same reason. Ollama
  was rejected from source because its wrapper hides the per-expert/lazy/
  override controls and uses a different bundled runner; it is not a Qwen4
  incompatibility. KoboldCpp is source-compatible and exposes the needed
  controls, but was not installed or measured because it is a Python/UI
  wrapper around a different llama.cpp revision. §3 and §6.4 now say this.
- **Variant name.** QUASAR-QAT is spelled consistently (the earlier “QUAT”
  typo was only in a draft).

### 10.2 Prompt-cache reuse: prefix, not tail

The cache test keeps the system prefix and prior turns, appends a new
500-token tail, and repeats three follow-up turns. It uses the cleaned
`cache-A1-clean` run (q4_0 KV, ncmoe39, context 35840, slot save enabled so
each length starts cold). `timings.prompt_n` is the authoritative
recalculated-token count; top-level `tokens_evaluated` is cumulative and is
not used here.

| Context | Turn-0 prompt_n | Turn-0 cold TTFT | Turn-1/2/3 prompt_n | Turn-1/2/3 TTFT | Cached prefix (turn 1/2/3) |
|---|---:|---:|---:|---:|---:|
| 4K | 4596 | 71.80 s | 501 / 501 / 501 | 7.76 / 6.32 / 5.84 s | 4611 / 5127 / 5643 |
| 16K | 16884 | 186.21 s | 501 / 501 / 501 | 6.78 / 6.29 / 6.08 s | 16899 / 17415 / 17931 |
| 32K | 33268 | 368.56 s | 501 / 501 / 501 | 6.49 / 6.18 / 5.91 s | 33283 / 33799 / 34315 |

At every length the first turn is cold; after that only the 500-token tail plus
one boundary token is recomputed. A cached prompt is fast only when the whole
prefix matches (TTFT 0.14–0.16 s in §6); a new tail of 500 tokens costs
~6–8 s. The earlier `cache-A1` run without slot isolation showed cross-length
cache reuse (e.g. 16K turn 0 cached 4080 of 12804 prompt tokens); it is
preserved but not used for the table above.

### 10.3 Larger output budget at 4K

The original 4K quality run used PF 1200 / OR 700 output tokens. The rerun
keeps the same tasks and frozen rubric, but raises the budgets to PF 3000 / OR
1800 (`quality-A1-4k-max`, 4K context, 62–156-token task prompts, q8 KV,
ncmoe39). Quality was not padded to 4K in this test.

| Run | PF avg / min | OR avg / min | OR strict JSON | OR embedded JSON | Truncated PF |
|---|---:|---:|---:|---:|---:|
| Original 4K (PF 1200 / OR 700) | 7.5 / 6 | 7.6 / 6 | 7/10 | 9/10 | 7/10 |
| 4K max (PF 3000 / OR 1800) | 7.1 / 5 | 7.6 / 7 | 7/10 | 10/10 | 1/10 (PF-09) |
| 32K subset (PF 3000 / OR 2000) | 7.8 / 7 | 7.8 / 7 | 5/5 | 5/5 | 0/5 |

The original 4K scores are preserved in
`results/quality-A1-4k/quality/scores.json`; the new scores are in
`results/quality-A1-4k-max/quality/scores.json`. A truncated answer is now
capped at 6/8 (PF-09's visible 8/8 is recorded but the effective score is
6/8). The changed task scores versus the original are: PF-02 8→7 (conflicting
lowercasing example), PF-06 6→5 (missing input variables and an example that
contradicts its own no-confirm rule), PF-09 8→6 (truncation cap), OR-03 6→7
(valid JSON now, prose still follows it), and OR-04 8→7 (prose after JSON).
The PF average drop is therefore a stricter reviewer plus the truncation cap,
not a context-length regression. PF-09 still hit 3000 tokens, so a larger
budget for that task (or accepting the cap) is required.

### 10.4 The 32K subset

`quality-A1-32k-subset` runs PF-01..05 and OR-01..05 with the prompt padded to
32K, q4_0 KV, ncmoe39, context 35840. All ten PF/OR answers ended with
`finish_reason=stop`. The subset scores are PF 7.8/8 and OR 7.8/8, with 5/5
strict JSON; all six needle positions hit (RU/EN start/middle/end). Refusal
rows were not repeated in this subset (0/0). This shows the A1 quality signal
survives at 32K for these five+five tasks; it is not a full 10+10 run.

### 10.5 `-ot` versus no `-ot` at 4K

`bench.py --lengths 4096 --repeats 3 --n-cpu-moe 39 --ctk q8_0 --ctv q8_0`
with and without `-ot per_layer_token_embd=CPU`; TTFT, prefill and decode are
medians of three cold repetitions.

| Variant | TTFT s | Prefill tok/s | Decode tok/s | Disk read GB (decimal) | Peak RSS GiB | Peak swap GiB | Peak GPU GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| no `-ot` (final) | 45.84 | 89.36 | 15.72 | 7.41 | 9.16 | 1.87 | 3.24 |
| `-ot per_layer_token_embd=CPU` | 46.86 | 87.41 | 20.60 | 11.07 | 8.50 | 3.19 | 3.27 |

The log still prints the `-ot`+mmap warning, but the old “<1 tok/s, ~7× slower”
claim came from a 2+2-token probe and does not reproduce at 4K. `-ot` raises
decode by ~31% at the cost of ~49% more disk read and ~70% more swap; it is a
tradeoff, not a mandatory fix. The recommended launch keeps it off. See
`results/A1-ot-4k/bench.json`.

### 10.6 Blind packet

`results/blind/answers.md` contains ten tasks (PF-01..05, OR-01..05), each
shown as three anonymized answers (C1–C3) from the old 4K run, the 4K
larger-budget run and the 32K subset. `results/blind/key.json` maps the
identities separately; `results/blind/README.md` explains the fill-in sheet.
No human scores have been entered yet.

### 10.7 Remaining limits after the follow-up

- C (Uncensored), A2 and B still have no full 10+10 quality run; A1's 32K
  subset is five PF + five OR, not the full set. A3 was not started.
- The -ot comparison is 4K only; cache is A1/q4-KV only; 64K/128K still have no
  full quality or long-context needle matrix.
- No headless-session or zram/swap configuration comparison was run.
- The blind packet is prepared but not scored by a human.
