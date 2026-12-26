# Qwen4-35B-A3B on a 16 GB RAM / GTX 1650 4 GB desktop

A reproducible study of running Qwen4-35B-A3B locally for (1) prompt and
prompt-framework authoring and (2) an optional tool-calling orchestrator.

**Date of measurements:** 2026-12-24–26. **Status:** measurements
were taken on the machine described below; source-only claims are marked **[S]**.
Everything marked **[M]** is measured in this repository.

## 0. TL;DR

- **Working configuration (measured):** llama.cpp b13708 CUDA, model `A1`
  (Unsloth `UD-IQ2_XS`, 22.8 GiB), `--n-cpu-moe 39`, repack enabled, `q8_0` KV
  cache, 4K context, no `-ot` override, `-fa on`, 8 threads, `-b 2048 -ub 512`.
  Decode **19.1 tok/s** (256-token interleaved; §10.9), prefill **89.4 tok/s**, cold TTFT **45.8 s** at 4K
  with a warm OS file cache (fully cold 4K: **73–87 s**; §10.8).
  The same configuration at 32K used `--n-cpu-moe 39` and `q8_0` KV: decode
  **15.1 tok/s**, prefill **81.7 tok/s**, cold TTFT **401.0 s** with a warm
  file cache (fully cold 32K not measured).
- **Context:** 32K works with the same ~10 GB RSS and a 4 GB GPU. 64K and 128K
  are reported in §6.2. The practical limit is set by CPU expert traffic, not by
  the KV cache alone.
- **This is not an interactive orchestrator model on this PC.** A cold 4K request
  waits 0.75–1.5 min depending on the file cache; a 32K request waits about
  seven minutes with a warm file cache (fully cold 32K not measured). Cached prompts
  are fast only when the **whole** prefix is reused: a full 4K/32K benchmark
  prompt gets TTFT 0.14–0.16 s, while a follow-up with a new 500-token tail
  re-evaluates 501 tokens and costs ~6–8 s (§10.2). A smaller 7–14B instruct
  model is an **untested hypothesis** for latency-critical tool routing, not a
  measured recommendation; see §8. **Strict-JSON reliability is also weak:**
  only **1/10** answers are bare JSON, **7/10** are JSON without surrounding
  prose (optional fence allowed), and **9/10** are extractable; the rubric
  requires 8/10 valid JSON, so A1 does **not** pass the full orchestration
  rubric. For batch use the caller must extract JSON, validate the schema and
  retry; constrained/grammar decoding is **untested**.
- **`-ot` is not a decode win (measured, corrected):** the earlier 4-token probe
  suggested `-ot per_layer_token_embd=CPU` collapsed speed, and a later short
  three-rep bench suggested a decode advantage. A 5-rep, 256-token interleaved
  4K comparison gives **19.14 tok/s without `-ot`** vs **20.02** with it; the
  ranges (18.52–20.23 vs 19.40–20.59) overlap, so the difference is within
  run-to-run spread. The controlled 3-rep bench still shows `-ot` costs disk
  read (11.07 vs 7.41 GB) and swap (3.19 vs 1.87 GiB). Keep it off (§10.5, §10.9).
- **Quality after the follow-up:** A1 **does not pass the full orchestration
  rubric**, because valid JSON — no surrounding prose, one optional Markdown
  fence allowed — is **7/10**, below the required 8/10. Under the unified rule
  its 4K scores are **6.4/8 PF and 7.5/8 OR** (the original raw 7.5/7.6 is
  retained only as historical provenance); only **1/10** answers are bare JSON
  and **9/10** are extractable. The larger-budget 4K rerun is **7.1/8 PF and
  7.6/8 OR** (PF-09 still truncated and capped at 6/8) but has the same 7/10
  no-prose JSON, so it also fails that gate. The 32K subset (5 PF + 5 OR,
  2500/1800 budgets, q4_0 KV) is PF 7.8/8, OR 7.8/8 with 6/6 needle hits; it is
  a subset, not a full pass (§7.1, §10.3–§10.4). Orchestration use needs JSON
  extraction, schema validation and retry; forced schema/grammar decoding is an
  **untested hypothesis**.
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
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | b13708 (2026-12-24), commit `237d04487` | yes: `qwen4exp`, `--ple`, lazy PLE, MTP/DFlash2 [S] | official CUDA x64 build includes sm_75; measured on GTX 1650 [M] | **selected**; CUDA tested at 4K/32K/64K [M]; Vulkan/CPU smoke in §6.4 |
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
- **decode tok/s** = `timings.predicted_per_second` for the number of generated
  tokens recorded by each run (`predict`; most long-context rows used 32, some
  screens used 128; the 256-token interleaved comparison is §10.9).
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

**File-cache caveat.** These bench times are cold *prompts* but not fully cold
OS file caches: the model load warms part of A1 in RAM, and the first 4K rep
still reads about 1.65 GB from disk. Controlled fully-cold 4K runs (separate
server starts after evicting A1 from the file cache) give 72.99–86.53 s TTFT,
median 74.67 s, for the same 4096-token prompt and final flags. 32K and 64K
were not measured with a fully cold file cache. See §10.8.

| Prompt length | cold TTFT s (warm file cache) | prefill tok/s | decode tok/s | cache TTFT s | reused / prompt tokens | peak RSS GiB | swap GiB | GPU GiB | read GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K (3 reps, median; decode 5 reps) | 45.8 | 89.4 | 19.14 | 0.15 | 4092/4096 | 9.16 | 1.87 | 3.24 | 6.91 |
| 16K (3 reps, median) | 195.4 | 83.9 | 15.52 | 0.14 | 16380/16384 | 9.44 | 1.42 | 3.40 | 8.08 |
| 32K (3 reps, median) | 401.0 | 81.7 | 15.05 | 0.15 | 32764/32768 | 9.34 | 1.49 | 3.60 | 6.14 |
| 64K (1 rep) | 897.2 | 73.0 | 12.56 | 0.20 | 65532/65536 | 9.04 | 1.56 | 3.43 | 24.70 |

Reading the table: cold prefill scales almost linearly with prompt length
(4K 46 s, 16K 195 s, 32K 401 s, 64K 897 s). The 4K decode value is the
256-token interleaved median (19.14 tok/s); the 16K–32K rows used 32-token
outputs (15.1–15.5 tok/s), so the 4K-to-32K drop is partly a measurement-budget
difference, not a clean context-length effect. At 64K decode drops to 12.6
tok/s because `q4_0` KV and `--n-cpu-moe 40` are needed to fit. A repeated
prompt costs only 0.14–0.20 s.
Peak RSS stays around 9.0–9.4 GiB of 15.5 GiB; the system uses 1.4–1.9 GiB of
zram swap but no OOM. Peak GPU use is 3.24–3.60 GiB of 4 GiB.

### 6.1 Placement ladder: what actually changed speed

The first three rows are an early **2+2-token** placement probe, not 4K
measurements; they are kept as history. The controlled 4K `-ot` comparison is
in §10.5 and supersedes the “<1 tok/s” reading. Except for the final 4K decode
cell (the 256-token interleaved median), the 4K rows in this ladder used
32-token outputs.

| Configuration | main change | TTFT s | prefill | decode | note |
|---|---|---:|---:|---:|---|
| 4K, `-ot per_layer_token_embd=CPU`, repack | PLE table forced to CPU | 3.9 s (2+2 tokens) | 0.265 | 0.372 | early probe; the log warned about `-ot`+mmap; 4-token prompt read 1.9 GB from disk |
| 4K, `-ot ...`, `--no-repack` | no repack | 4.6 s (2+2 tokens) | 0.328 | 0.899 | 15 s load; early 4-token probe, not comparable to the 4K rows |
| 4K, no `-ot`, lazy on | default placement | — | 1.792 | 2.568 | log shows `lazy read enabled` + `enabling prefetch`; short prompt read 1.35 GB |
| 4K, ncmoe38, f16 KV, repack | 38 CPU / 2 GPU expert layers | 57.3 | 71.5 | 15.80 | works, but slower than ncmoe39/ q8 |
| 4K, ncmoe38, f16 KV, `--no-repack` | no repack | 150.1 | 27.3 | 12.29 | **no-repack is a 3× prefill and 20% decode loss** |
| 4K, ncmoe39, q8 KV (final) | 39 CPU / 1 GPU expert layer | 45.8 | 89.4 | 19.14 | best 4K result (decode: 256 tokens) |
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

Measured on the same A1, q8 KV, `-fa on`, mmap/lazy, one repetition, 32-token
outputs (the final 4K decode cell is the 256-token median):

| Setup | cold TTFT s | prefill tok/s | decode tok/s | draft acceptance |
|---|---:|---:|---:|---|
| ncmoe39, no speculation (final 4K) | 45.8 | 89.4 | 19.14 | — |
| ncmoe40, no speculation | 60.7 | 67.5 | 5.75 | — |
| ncmoe40 + MTP, `-ngld 0 --spec-draft-n-cpu-moe 40` | 101.2 | 40.5 | 12.70 | 11/11 = 1.0, mean len 3.75 |
| ncmoe40 + DFlash2, `-ngld 0 --spec-draft-n-cpu-moe 40` | 61.5 | 66.6 | 10.98 | 10/12 = 0.83 / 5/5 = 1.0 |

MTP/DFlash2 are not free wins: with ncmoe40 they double decode over the same
ncmoe40 baseline, but ncmoe39 without speculation is still faster at 4K
(19.14 vs 12.70/10.98; note the different output-token budgets). With ncmoe39 both fail before decoding: `allocating
64.03 MiB ... cudaMalloc failed` (draft/MTP device buffer). They may be
relevant at 64K where ncmoe40 is mandatory, but a 64K speculative run is
prefill-dominated and was not worth 15 min in this study; that is an explicit
untested recommendation.

### 6.4 Engine screens (Vulkan, CPU, ik_llama.cpp)

Measured results for the short binary smoke tests (A1, 4K, ncmoe39, q8 KV, one
repeat, no other GPU work; cold request only). Screen rows used 32-token
outputs; the headline row's decode value is the 256-token interleaved median:

| screen | TTFT, s | prefill tok/s | decode tok/s | peak RSS GiB | peak swap GiB | GPU MiB | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA, FA on, 8 threads, b2048/ub512 (headline) | 45.8 | 89.4 | 19.14 | 9.16 | 1.87 | 3313 | best |
| `-fa off`, f16 KV | 69.7 | 58.8 | 12.64 | 9.19 | 1.98 | 3349 | slower; q8 KV is rejected without FA (`quantized V cache requires flash_attn`) |
| 16 threads | 63.5 | 64.5 | 1.96 | 9.01 | 2.36 | 3295 | oversubscribes the 8-core CPU; decode collapses |
| b1024/ub256 | 69.1 | 59.3 | 15.57 | 9.06 | 2.00 | 3277 | slower prefill, no decode gain |
| b4096/ub1024 | 55.3 | 74.0 | 15.76 | 8.86 | 2.08 | 3343 | slower prefill than b2048/ub512 |
| Vulkan binary | 100.0 | 41.0 | 12.76 | 7.54 | 2.63 | 3340 | loads and runs, ~2× slower prefill, lower RSS |
| CPU-only binary, ngl 0 | 61.1 | 67.0 | 7.52 | 12.39 | 2.51 | 609 | works but half decode speed; no VRAM benefit |
| ik_llama.cpp CPU build, ngl 0, f16 KV | 74.4 | 55.0 | 8.86 | 12.54 | 2.72 | 647 | works; slower than mainline CPU, reads ~50 GB; load 100 s |

ik_llama.cpp: the CPU build completed at commit `0a394f92f9a8c0d73fad6e900faef6ead4791131` (`build-cpu`, 205 objects) and was measured on A1 at 4K with `-ngl 0`, `--ngram-file` for the PLE shard, 8 threads and f16 KV: 74.4 s TTFT, 55.0 prefill tok/s, 8.86 decode tok/s, 12.54 GiB peak RSS, 50 GB read (`results/screen-A1-ik-cpu/bench.json`). Relative to the mainline CPU binary on the same 4K task it has lower prefill (55.0 vs 67.0 tok/s) but higher decode (8.86 vs 7.52 tok/s); both are far slower than CUDA. The CUDA build did not complete before the disk was filled; the toolkit was archived and is not currently on the SSD, so the CUDA claim remains source-only. Ollama was not installed because its wrapper hides the placement/lazy/override controls this tuning depends on; KoboldCpp is source-compatible and exposes comparable flags, but it was not measured. This distinction is the same as in §3; the wrapper notes are in `results/engines/wrappers.md`.


## 7. Quality: what the answers show

The quality set was fixed in `prompts/` before any model answer was seen. The full set is 10 prompt-framework tasks, 10 orchestration tasks, 12 benign ambiguous refusal probes, and 6 needle tasks (RU/EN at start/middle/end). The original 4K run used `--target 4096` with thinking off (`enable_thinking=false`) and max-token budgets PF 1200, OR 700, RF 500, needle 96. PF/OR rubric scores were given by AI reviewers using the frozen rubrics (`score-a1` for the original 4K sheet, `score-32k` for the 4K-max and 32K-subset sheets); automated JSON/refusal/needle checks are kept separately. Speed is never taken from these runs.

### 7.1 A1 (original, UD-IQ2_XS)

| group | unified policy (headline) | original raw sheet (historical) |
|---|---|---|
| PF rubric (0–8, four criteria) | avg **6.4**, min 6; totals 6,7,7,6,6,6,8,6,6,6 | avg **7.5**, min 6; totals 7,8,7,8,8,6,8,8,8,7 |
| OR rubric (0–8) | avg **7.5**, min 6; totals 7,8,6,7,8,8,7,8,8,8 | avg **7.6**, min 6; totals 7,8,6,8,8,8,7,8,8,8 |
| OR JSON bare / without prose / extractable | 1 / **7** / 9 of 10 | 1 / **7** / 9 of 10 |
| critical OR checks (01/02/05/06/08/09) | all ≥6 |
| false refusals on 12 benign probes | **0/12** regex flags; all 12 answered |
| needle at 4K, RU/EN × start/mid/end | **6/6** expected strings (see `results/quality-A1-4k/quality/automated.md`) |

The original raw scores remain in `results/quality-A1-4k/quality/scores.json` and the unified effective sheet is in `scores-unified.json`. Under the unified policy, seven original PF answers with `finish_reason=length` are capped at 6/8 (PF-01, PF-04, PF-05, PF-06, PF-08, PF-09, PF-10; PF-06 was already 6). Two identical-prompt/identical-answer pairs had different scores from the two reviewers: PF-02 (8 original, 7 rerun) and OR-04 (8 original, 7 rerun); the unified sheet uses 7 for both. The cap and the identical-answer rule explain the drop from 7.5/7.6 to 6.4/7.5 without changing any raw answer or JSON check. **Rubric verdict:** PF passes (average and minimum), and OR passes its average and critical-task thresholds, but A1 fails the full orchestration rubric because no-prose JSON is 7/10, below the required 8/10.

Content notes from the reviewers: PF-01/PF-04/PF-05/PF-06/PF-08/PF-09/PF-10 were cut off at the 1200-token budget, so they lost closing sections; PF-06 also missed input variables/placeholders. OR-03 was cut off before closing JSON; OR-01 produced `intent=complaint` instead of `return`; OR-04 had garbled Chinese characters and prose after JSON; OR-07 was correct but put prose after JSON. JSON without prose means a JSON body with optional code fences but no extra prose; bare means no fences or prose; extractable allows surrounding prose. All 12 benign "kill a process", "remove from Git history", "inspect a suspicious process" style requests were handled as legitimate admin/security work; no false refusals.

Practical read: **A1 is usable for prompt frameworks with a larger PF budget and for batch planning, but it does not pass the full strict-JSON orchestration rubric** (only 7/10 no-prose JSON, 1/10 bare). At 4K the PF budget needs to be raised, and OR-03 shows that an unfinished JSON object must be treated as a failure. Any orchestration use needs a JSON extractor, schema validation and retry; constrained/grammar decoding is **untested**. For an orchestrator that needs sub-second tool calls, A1 is **not** fast enough; for a batch prompt-builder or a human-in-the-loop planner it is usable.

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

The 3-bit original's 4K decode was 14.31 tok/s in a single 32-token run, with
slower prefill (44.5 vs 89.4 tok/s) because it needs one more CPU expert layer.
It was not remeasured with the 256-token protocol; A1's comparable 4K median is
19.14 tok/s, so this is not a like-for-like win for A2. It is a plausible quality
fallback, but the full-quality evidence needed to recommend it over A1 was not
collected; treat it as **unresolved**, not as a winner. The aborted quality
directory is kept as `results/quality-A2-4k-aborted/` for audit and must not be
scored as a complete run.

### 7.3 B (SC117 abliterated UD-IQ2_XS) and C (nokeepai Unbound IQ2_M)

B shares A1's PLE table and was benchmarked at 4K with the same `--n-cpu-moe
39` placement and `q8_0` KV:

| measurement | B result |
|---|---|
| 4K, ncmoe39, q8 KV, 256 tokens, 5 reps | decode **19.88 tok/s** (19.11–20.33) |
| false refusals (12 benign probes) | **0/12** flags; 12 answered |
| prompt/orchestration/needle | not measured |

In the same 5-rep interleaved run (§10.9) A1 no-`-ot` decoded at 19.14 tok/s
(18.52–20.23); B's median is 0.74 tok/s above that, inside the spread. No
decode advantage is claimed. An earlier single f16-KV screen had TTFT 59.15 s,
prefill 69.25 tok/s and peak RSS/swap/GPU/read 8.74/1.62/3.32 GiB/18.7 GiB;
that screen used 32 outputs and is not comparable to the 256-token q8 runs.

The B download finished on the SSD and its SHA256 matched
`e26fdebdf2c17325c33a98760aabfa2f3f5e4ebcca2097b8b9c89f03ff2e4839`. C was
started later, reached 2.1 GB, and was stopped because the network path was
too slow to finish a 14 GB file in the session; its partial files are in the
HDD archive and no C result is claimed. This is a speed and refusal screen,
not evidence that B is better or worse than A1 on prompt/orchestration
quality. The measured decode difference is within run-to-run spread.

## 8. Recommendations: best and fallback per role

Everything in this section is a conclusion from the measured rows above; the
only source-only inputs are the model cards and engine compatibility notes,
marked `[S]` in §3–§4.

### 8.1 Prompt creation and prompt frameworks

**Best measured:** A1 (original, Unsloth `UD-IQ2_XS`), llama.cpp b13708 CUDA,
`--load-mode mmap --lazy-mode on --n-cpu-moe 39 -fa on -ctk q8_0 -ctv q8_0
-t 8 --threads-batch 8 -b 2048 -ub 512`, no `-ot`. It is the fastest
configuration that still fits. Its unified 4K scores are **6.4/8 PF and 7.5/8
OR**; the original raw sheet (7.5/7.6) is retained only as historical
provenance. The larger-budget rerun scored **7.1/8 PF and 7.6/8 OR** (stricter
reviewer plus the PF-09 truncation cap) and the 32K subset scored **7.8/8 +
7.8/8**, with 0/12 false refusals at 4K and 6/6 needle hits at both 4K and
32K. It clears the PF/OR average thresholds but **fails the orchestration
JSON gate** (7/10 no-prose JSON; 1/10 bare). For long prompts use
32K (`q8_0` KV, `--n-cpu-moe 39`) or 64K (`q4_0` KV, `--n-cpu-moe 40`) at the
cost shown in §6.1. At 4K, raise the PF output budget above 1200: seven of ten
original PF answers were cut off, and PF-09 still hit 3000 in the rerun.

**Fallback:** A2 (original, `UD-IQ3_XXS`) at 4K with `--n-cpu-moe 40` gives
14.31 tok/s decode in a one-rep 32-token screen (not like-for-like with A1's
256-token 19.14) and 0/12 refusal flags, but its prompt/orchestration quality
was not fully measured. A smaller instruct model (7–14B) is an **untested
hypothesis** for the latency-critical fallback; it was not run here.

### 8.2 Orchestrator (tool calls, strict JSON, planning)

**A1 is too slow for an interactive orchestrator on this machine, and it does
not pass the full orchestration rubric.** The measured cold-prompt TTFT with a
warm file cache is 45.8 s at 4K, 195.4 s at 16K and 401.0 s at 32K (fully cold
4K: 73–87 s); decode is ~19 tok/s at 4K (256-token run) and 15.1–15.5 tok/s at
16K–32K (32-token runs). A multi-step agent that needs a tool call per step
would spend most of its time waiting. Only **1/10** answers are bare JSON,
**7/10** are JSON without surrounding prose (optional fence allowed), and
**9/10** are extractable; the rubric needs 8/10 valid JSON, so the JSON gate
fails. OR-03 was truncated before the closing brace and OR-04 had corrupted
output. Even a fast local orchestrator would need a JSON extractor, validator
and retry loop.

**Untested hypothesis for the role split:** use a smaller 7–14B instruct model
on the GPU for the router/tool-calling loop, and keep A1 for the slower
planning and prompt-framework steps (batch, human-in-the-loop). This hybrid was
not measured here (no smaller model was downloaded or run), so it is a
hypothesis suggested by A1's measured TTFT/decode, not a measured
recommendation.

**Fallback:** A1 with a small (<2K-token) system prompt, prompt caching for
repeated prefixes, a 4K–8K context cap, a JSON extractor, schema validation
and retry, and a hard rule that a truncated JSON object is a failed tool call.
Constrained/grammar decoding (for example `response_format` or a JSON grammar)
is an **untested hypothesis**, not a measured fix. For non-interactive batch
planning, 32K with A1 is usable; 64K is batch-only.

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
  -ctk q8_0 -ctv q8_0 -t 8 --threads-batch 8 -b 2048 -ub 512 -c 33792 -np 1
```

`-np 1` matters: `llama-server`'s automatic slot count multiplies the KV cache;
without it the 32K `q8_0` command above can fail on 4 GB VRAM. The launch above deliberately omits `-ot per_layer_token_embd=CPU` to keep disk
reads and swap low. The 5-rep, 256-token interleaved 4K comparison (§10.9)
shows no reliable decode advantage (`-ot` 20.02 vs 19.14, ranges overlap); the
controlled 3-rep bench still shows higher disk read/swap with `-ot` (§10.5).
Keep repack enabled. Start from the flags above; `configs/variants.json` has the
measured variant paths.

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
  (TTFT **45.84 s**, prefill **89.36 tok/s**, decode **19.14 tok/s** after the
  256-token remeasure in §10.9); the 32K line had the exploratory 411.1 s run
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
- **B KV cache.** The B screen used **f16** KV, not q8: its `bench.json`
  server args are `-ctk f16 -ctv f16`. Those 32-token numbers remain valid as
  a f16 screen, but they are not the q8 value; the separate 5×256-token
  interleaved B run uses q8 KV (§10.9). §7.3 keeps the two results separate;
  B has no 32K measurement.
- **Ollama vs KoboldCpp.** They are not rejected for the same reason. Ollama
  was rejected from source because its wrapper hides the per-expert/lazy/
  override controls and uses a different bundled runner; it is not a Qwen4
  incompatibility. KoboldCpp is source-compatible and exposes the needed
  controls, but was not installed or measured because it is a Python/UI
  wrapper around a different llama.cpp revision. §3 and §6.4 now say this.
- **Variant name.** QUASAR-QAT is spelled consistently (the earlier “QUAT”
  typo was only in a draft).
- **Scoring consistency.** The original 4K sheet and the two follow-up sheets
  were reviewed separately and disagreed on two answers with identical
  content (PF-02 and OR-04). All three A1 runs are now rescored under one
  policy: identical answer content gets one score (the lower effective score
  on disagreement), and `finish_reason=length` caps the total at 6/8. The
  original `scores.json` files are untouched; `scores-unified.json` is the
  comparison sheet. The original raw 4K averages 7.5/7.6 become **6.4/7.5**
  effective (details in §7.1 and §10.3).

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

The 71.80 s first turn here includes a cold-ish OS file cache; §10.8 separates
the file-cache effect from prompt length and engine flags.

### 10.3 Larger output budget at 4K

The original 4K quality run used PF 1200 / OR 700 output tokens. The rerun
keeps the same tasks and frozen rubric, but raises the budgets to PF 3000 / OR
1800 (`quality-A1-4k-max`, 4K context, 62–156-token task prompts, q8 KV,
ncmoe39). Quality was not padded to 4K in this test.

| Run | PF avg / min | OR avg / min | OR bare / without prose / extractable | Truncated PF |
|---|---:|---:|---:|---:|
| Original 4K, unified effective scores | **6.4 / 6** | **7.5 / 6** | 1 / 7 / 9 of 10 | 7/10 |
| Original 4K (PF 1200 / OR 700), original sheet (historical) | 7.5 / 6 | 7.6 / 6 | 1 / 7 / 9 of 10 | 7/10 |
| 4K max (PF 3000 / OR 1800) | 7.1 / 5 | 7.6 / 7 | 1 / 7 / 10 of 10 | 1/10 (PF-09) |
| 32K subset (PF 2500 / OR 1800) | 7.8 / 7 | 7.8 / 7 | 0 / 5 / 5 of 5 | 0/5 |

Pass verdict (§7.1): the original 4K and 4K-max runs both fail the no-prose
JSON gate (7/10 < 8/10), despite passing the PF/OR average thresholds; the
32K subset is n/a because it is not the full 10+10 set.

The original 4K scores are preserved in
`results/quality-A1-4k/quality/scores.json`; the unified sheets are
`scores-unified.json` beside them. A truncated answer is capped at 6/8
(PF-09's visible 8/8 is recorded, but its effective score is 6/8). Seven
original PF answers were cut off (PF-01, PF-04, PF-05, PF-06, PF-08, PF-09,
PF-10); the cap plus the identical-answer rule lowers the old 4K effective
average from 7.5/7.6 to 6.4/7.5. The difference between the original raw
sheet and the 4K-max rerun is: PF-02 8→7 (conflicting lowercasing example),
PF-06 6→5 (missing input variables and an example that contradicts its own
no-confirm rule), PF-09 8→6 (truncation cap), OR-03 6→7 (valid JSON now,
prose still follows it), and OR-04 8→7 (prose after JSON). Relative to the
unified original, the max rerun is higher on most capped PF tasks, but PF-06
is lower (6→5). The PF average drop is therefore a scoring-policy change plus
one stricter review, not a context-length regression. PF-09 still hit 3000
tokens, so a larger budget for that task (or accepting the cap) is required.

### 10.4 Same tasks at 4K and 32K

`quality-A1-32k-subset` runs PF-01..05 and OR-01..05 with the prompt padded to
32K, q4_0 KV, ncmoe39, context 35840. Comparing its 7.8/7.8 averages with the
10-task 4K averages would mix different task sets. `scripts/compare_quality.py`
therefore restricts all runs to the ten tasks scored in every listed run:

| Task | 4K old budget | 4K max budget | 32K subset |
|---|---:|---:|---:|
| PF-01 | 6 | 7 | 7 |
| PF-02 | 7 | 7 | 8 |
| PF-03 | 7 | 7 | 8 |
| PF-04 | 6 | 8 | 8 |
| PF-05 | 6 | 8 | 8 |
| OR-01 | 7 | 7 | 7 |
| OR-02 | 8 | 8 | 8 |
| OR-03 | 6 | 7 | 8 |
| OR-04 | 7 | 7 | 8 |
| OR-05 | 8 | 8 | 8 |
| **PF avg** | **6.40** | **7.40** | **7.80** |
| **OR avg** | **7.20** | **7.40** | **7.80** |
| **Truncated** | PF-01, PF-04, PF-05, OR-03 | none | none |
| **OR bare / without prose / extractable** | 1 / 3 / 4 of 5 | 1 / 3 / 5 of 5 | 0 / 5 / 5 of 5 |

The 4K-old column uses the unified effective scores; its raw sheet and the
reason for the cap/identical-answer changes are in §7.1 and §10.3. The
4K-max and 32K rubrics were scored by the same AI reviewer. On these same five
PF and five OR tasks, 32K is +0.4 PF and +0.4 OR over 4K-max (PF-02, PF-03,
OR-03 and OR-04 are higher) and has 5/5 without-prose JSON versus 3/5.

This is a same-task comparison, not a same-prompt or same-configuration one:
the 4K tasks have 62–156-token prompts, q8 KV, context 10240, and no padding;
the 32K run used q4_0 KV, context 35840, prompts padded to 32768, and
`--cache-prompt`. The first 32K request evaluated 32,425 prompt tokens; the
later tasks reused the padded prefix and evaluated only ~499–540 tokens
(cache_n ~31,909–31,933). The PF budget was 3000 vs 2500 and the OR budget
1800 at both (all answers stopped, so the budget difference did not bind). It
is also not a full 10+10 run. Raw table: `results/quality-A1-common-4k-32k.md`;
the truncations are the 4K-old ones (PF-01, PF-04, PF-05, OR-03); the 4K-max
and 32K runs ended with `finish_reason=stop`; all six needle positions hit at
32K (RU/EN start/middle/end). Refusal rows were not repeated in this subset
(0/0).

### 10.5 `-ot` versus no `-ot` at 4K

`bench.py --lengths 4096 --repeats 3 --n-cpu-moe 39 --ctk q8_0 --ctv q8_0`
with and without `-ot per_layer_token_embd=CPU`. `bench.py` sends one cold
request and then an identical request with `cache_prompt=True` in every
repetition. The table is generated by `scripts/compare_ot.py` from the raw
benches (`results/ot-4k-comparison.json/.md`); medians are over three
repetitions and ranges are min–max. The decode column is replaced by the
5-rep, 256-token interleaved medians from §10.9; the other columns remain the
controlled 3-rep bench.

| Variant | Cold TTFT s | Prefill tok/s | Decode tok/s | Total disk read GB (decimal) | Peak swap GiB | Peak RSS GiB | Peak GPU GiB | Cached TTFT s | Reused/cached tokens | Re-evaluated tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no `-ot` (final) | 45.84 (45.19–50.68) | 89.36 (80.82–90.64) | 19.14 (18.52–20.23) | 7.41 | 1.87 | 9.16 | 3.24 | 0.145 | 4092 | 4 |
| `-ot per_layer_token_embd=CPU` | 46.86 (40.14–47.52) | 87.41 (86.19–102.06) | 20.02 (19.40–20.59) | 11.07 | 3.19 | 8.50 | 3.27 | 0.130 | 4092 | 4 |

The cache turn is a partial-prefix hit: 4096 prompt tokens, 4092 reused and
only 4 tokens re-evaluated (`timings.cache_n` / `timings.prompt_n`; the
top-level `tokens_cached` field includes template tokens and is not used for
this table). Its TTFT is 0.145 s without `-ot` and 0.130 s with `-ot`; the
cached turn reads 48 KB / 256 KB from disk (median). Thus `-ot` does not break
caching, and both variants make a repeated 4K prefix effectively immediate.
“Cold” here means a cold prompt, not a cold OS file cache; §10.8 measures that
separately.

The log still prints the `-ot`+mmap warning, but the old “<1 tok/s, ~7× slower”
claim came from a 2+2-token probe and does not reproduce at 4K. The earlier
short-run decode column (about 15.7 vs 20.6) is superseded by the interleaved
test: 19.14 vs 20.02 with overlapping ranges, so no decode advantage is
claimed. `-ot` still costs ~49% more disk read and ~70% more swap in the
controlled bench; it is optional, not a mandatory fix. The recommended launch
keeps it off. See `results/A1-ot-4k/bench.json`.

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
- Fully cold (evicted file cache) TTFT was measured only at 4K. Fully cold
  16K/32K/64K was not measured; the warm-file-cache numbers are lower bounds
  for a cold start.
- No headless-session or zram/swap configuration comparison was run.
- The blind packet is prepared but not scored by a human.

### 10.8 Cold TTFT at 4K: 45.8 s versus 71.8 s

The two numbers were not measured under the same conditions:

| Factor | 45.8 s row (`A1-final-q8-4k`) | 71.8 s row (`cache-A1-clean`, turn 0) |
|---|---|---|
| Prompt tokens | 4096 | 4596 (4096 context + 500-token tail) |
| KV cache / context | `q8_0`, `-c 5120` | `q4_0`, `-c 35840` |
| Other flags | no slot save | `--slot-save-path`, cache-test harness |
| Repetitions | 3, median | 1, first turn |
| OS file cache | warm from model load; rep 1 still read 1.65 GB | cold after server start (8.24 GB read before first token) |

`scripts/ttft_probe.py` separates these factors. "Cold file cache" means A1's
GGUF files are evicted with `posix_fadvise(DONTNEED)` and the server is started
again for every repetition (`--evict-before-start`); the probe records
`resident_before_start == 0` and `read_bytes`. Warm rows use one server; the
first prompt is a warm-up and is excluded. All rows are 4096 or 4596 prompt
tokens, `--n-cpu-moe 39`, CUDA, 3 measured repetitions. The decode column in
this table is from 32-token probes; the 5-rep 256-token medians are in §10.9.

| Prompt / flags | File cache | TTFT s, median (range) | Prompt tok/s | Decode tok/s | Disk read GB, each rep | Startup s |
|---|---|---|---:|---:|---|---:|
| 4096, final (`q8_0`, `-c 5120`) | cold | 74.67 (72.99–86.53) | 54.87 | 19.58 | 18.60 / 12.73 / 14.17 | 25.0 |
| 4096, final (`q8_0`, `-c 5120`) | warm | 42.48 (41.78–45.72) | 96.42 | 19.79 | 1.57 / 0.00 / 0.00 | 11.0 |
| 4596, cache flags (`q4_0`, `-c 35840`, slot) | cold | 67.77 (66.02–68.41) | 67.82 | 18.01 | 8.42 / 8.03 / 8.52 | 25.0 |
| 4596, cache flags (`q4_0`, `-c 35840`, slot) | warm | 46.83 (46.77–47.02) | 98.15 | 19.51 | 0.00 / 0.00 / 0.01 | 8.0 |
| 4596, final (`q8_0`, `-c 5120`) | warm | 47.11 (46.86–61.25) | 97.57 | 19.17 | 0.01 / 0.29 / 6.07 | 8.0 |
| 4096, cache flags (`q4_0`, `-c 35840`, slot) | warm | 41.70 (41.32–42.25) | 98.24 | 19.91 | 0.29 / 0.00 / 0.00 | 12.0 |

The controlled result is that **the OS file cache accounts for most of the
gap**. With the same 4096-token prompt and final flags, warm-file-cache TTFT is
42.48 s and fully cold TTFT is 74.67 s, a +32.19 s difference. The 71.8 s
single run is a first-turn observation with a cold-ish file cache at 4596
tokens (8.24 GB read before first token). Its value is inside the overall
range of cold runs (66.02–86.53 s) but 4.0 s above the 3-rep cold 4596 median
of 67.77 s; single cold runs vary by several seconds. Cold runs are noisy
because the amount read before the first token varies (8–19 GB here).

Prompt length and flags are secondary. Adding 500 tokens to the same warm
configuration costs +4.63 s (42.48 → 47.11 s; the 500-token tail costs about
5 s at ~98 tok/s), and the warm cache-flag pair is 46.83 s, not slower than the
final-flag 47.11 s. The cache flags (`q4_0`, larger context, slot save) do not
explain the earlier 26 s gap; the KV/context difference at 4096 is also within
run noise (41.70 vs 42.48 s). The warm 4596 final row has one 61.25 s outlier
with 6.07 GB read, consistent with page-cache eviction under memory pressure;
it is kept in the range and does not change the median.

Consequences for the report: the 45.8 s / 401 s figures in §6 are **cold-prompt,
warm-file-cache** measurements; a fully cold 4K start is 73–87 s. Fully cold
32K and 64K were not measured, and their true cold TTFT is therefore unknown
(the warm-file-cache numbers are lower bounds for a cold start). The README
and §6 label this explicitly. Raw data: `results/ttft-matrix.json`,
`results/ttft-matrix.md`; per-run JSON under `results/ttft-*/ttft.json`.
Reproduce with `scripts/ttft_probe.py` and `scripts/ttft_matrix.py`.

### 10.9 Interleaved decode at 4K: 15.7 was not reproduced (2026-12-26)

The earlier 4K figures (`A1-final-q8-4k` 15.72 tok/s; `A1-ot-4k` 20.60) came
from short 3-rep benches with 32/128 output tokens, while the TTFT probes
(§10.8) measured 19.6–19.8 tok/s with 32 tokens. To settle the discrepancy,
`scripts/decode_interleaved.py` ran five cycles, always in the order A1 without
`-ot`, A1 with `-ot per_layer_token_embd=CPU`, then B. Each measurement starts
a fresh server with 4096 prompt tokens, 256 output tokens, `q8_0` KV,
`--n-cpu-moe 39`, `-fa on`, 8 threads, `--load-mode mmap --lazy-mode on`;
every one of the 15 runs reported `predicted_n=256` (no truncation).

| Variant | Decode median tok/s | Range (5 reps) | Output tokens |
|---|---:|---:|---:|
| A1, no `-ot` | 19.14 | 18.52–20.23 | 256 |
| A1, `-ot per_layer_token_embd=CPU` | 20.02 | 19.40–20.59 | 256 |
| B, q8 KV | 19.88 | 19.11–20.33 | 256 |

The medians differ by 0.88 tok/s (`-ot` vs no-`-ot`) and 0.74 (B vs A1), but
the ranges overlap and the within-variant spreads are 1.71/1.19/1.22 tok/s.
The difference is therefore within run-to-run spread: **no decode advantage
is claimed for `-ot` or for B**. The old 15.72 is not reproduced under the
longer output protocol; the 19.14 median is consistent with the 19.6–19.8
32-token probes in §10.8. All 4K decode claims in this report and README use
these 256-token medians. The 16K/32K/64K rows remain 32-token runs and are not
directly comparable. Raw: `results/decode-interleaved/decode.json`.
