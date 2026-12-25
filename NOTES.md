# NOTES — Qwen4-35B-A3B local inference research

## Status log
- 2026-12-25: system diagnosed. CachyOS, Ryzen 7 5700X (16 threads), 16 GB RAM, GTX 1650 4 GB (Turing TU117), driver 620.85.02, CUDA UMD 13.5. Root btrfs on SSD (Kingston SA400S37, 47 GB free); 2.5" HDD /mnt/disk1 (NTFS, 332 GB free); 3.5" HDD /mnt/disk2 (NTFS, 444 GB free). Node 26.15.0 (>=20.19; OpenSpec 2.4.2 wants >=22.20.0), npm 12.2.3, openspec CLI missing. zram 15.5 GB swap active.
- Privacy note: this file and repo must be scrubbed of username/paths before publication.

- 2026-12-25 ~02:45: research stopped at stage-4 gate (download plan + OpenSpec/install consent).
  - Hardware: Ryzen 7 5700X (8C/16T), 16 GB DDR4, GTX 1650 4 GB (Turing TU117), driver 620.85.02, CUDA UMD 13.5, Vulkan NVIDIA ICD present, no CUDA toolkit/nvcc. 2.8 GB RAM used at idle, zram 15.5 GB swap, swappiness 150. Root SSD 47 GB free.
  - ~/llm-research skeleton exists (configs engines logs models upstream notes). No git repo, no openspec CLI, no llama.cpp.
  - Qwen4 = 35B MoE (3B active, 40 layers, 256 experts top-8) + 20.5B Engram/PLE table (per_layer_token_embd; 128x160003584). GGUF table shard is 11.52 GB IQ4_NL; Q8 table 21.76 GB; BF16 40.96 GB.
  - Chosen baseline: Unsloth UD-IQ2_XS (12,954,108,000 + 11,520,258,240 B = 22.79 GiB), shares IQ4_NL table with UD-IQ3_XXS / UD-Q4_K_M / SC117 abliterated / nokeepai Unbound.
  - Files/hashes recorded in block b7/b9; fetch again if needed.
  - Download plan (pending user approval, configs/download-plan.json): engines ~1.5 GB; A1 unsloth UD-IQ2_XS 24.47 GB; A2 unsloth UD-IQ3_XXS +17.21 GB (shared table); A3 QUASAR-QAT Q4_K_M 33.06 GB (own table, different author); B SC117 abliterated UD-IQ2_XS +12.95 GB (shared table); C nokeepai Unbound IQ2_M +14.00 GB (shared table); MTP-Q4_K 1.58 GB + DFlash2 Q8 0.43 GB. Total 101.71 GB cumulative (94.72 GiB), peak models+tools 35.07 GB, plus engines; ~3.1 h at measured 9.1 MB/s. Sequence: unsloth table + A1 -> A2 -> B -> C, then delete unsloth table and download QUASAR 4-bit.
  - OpenSpec not installed (skills exist in session); CLI 2.4.2 requires Node>=22.20.0 (local 26.15.0 OK). System npm prefix /usr is root-owned; plan uses user prefix ~/.local without sudo, pending consent. CLI absent = cannot init. No passwordless sudo; swap/system package changes require user. GUI session cannot be stopped without killing agent; headless comparison needs user-run TTY script.

## 2026-12-25 02:53 — consent received, execution started
- User approved: install OpenSpec CLI in user prefix, main download plan, local CUDA toolkit, and TTY/sudo help later for headless/swap comparison.
- OpenSpec 2.4.2 installed in `~/.local` (no sudo); `openspec init --tools dsh --scope project --language ru` succeeded; change `qwen4-local-research` created with 4 capabilities and archived planning artifacts (proposal, specs, design, tasks). Strict validation passes. Change is active, not archived.
- System diagnostics saved in `results/diagnostics.json`; git initialized; MIT LICENSE and `.gitignore` added (weights excluded).
- Background download PID 9489 started at 02:50: A1 unsloth UD-IQ2_XS + MTP Q4_K + DFlash2 Q8_0. Log: `logs/download-A1-tools.log`. Current phase: wait for download; engines build/install and OpenSpec apply in progress.
- Next: download llama.cpp b13707 builds, local CUDA toolkit to build ik_llama.cpp, then dataset/scripts before model tests. Do not stop Hyprland in agent session; TTY commands to be prepared for user later.

## 2026-12-25 03:35 — first A1 runs, critical flag findings
- Downloaded/extracted official llama.cpp build 13708 (`1.2.0-dev`, commit `237d04487`): CUDA, Vulkan, CPU. CUDA binary needs `LD_LIBRARY_PATH=engines/llama.cpp/cuda`.
- A1 (`unsloth/Qwen4-35B-A3B-GGUF` UD-IQ2_XS + shared PLE table) loads in ~15 s with `--no-repack` + mmap.
- **Measured discrepancy:** `-ot per_layer_token_embd=CPU` disables lazy reading of the 10,986 MiB PLE table in build 13708. Log then shows `tensor overrides to CPU are used with mmap enabled - consider using --load-mode none`, and no `lazy read enabled` line. Decode fell to 0.37–0.90 tok/s. With the override removed, the table stays CPU/lazy (`add: tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled`), no warning, and 4K decode rose to 2.57 tok/s (without repack). Scripts now emit no `-ot` by default; `--override-tensor` is available for controlled comparison.
- With all experts on CPU (`--n-cpu-moe 40`), the ~11.3 GB CPU expert working set thrashes the ~10 GB page cache: short-context decode was 2.57 tok/s / prefill 1.79 tok/s even after removing the override (no repack). Moving 2 expert layers to GPU (`38`) gave 4K prefill 27.3 tok/s / decode 12.3 tok/s without repack.
- `--n-cpu-moe 38` (2 expert layers on GPU) works; GPU peak 3.54–3.62 GiB, RAM peak 8.6 GB (no repack) / 10.1 GB (repack). `37` (3 layers) loads but crashes at first request (`cublasCreate_v2` / “the resource allocation failed”); `35` fails at load (`allocating 3204.47 MiB` OOM). With smaller batch/q8 KV, `37` fails at context init (`allocating 196.99 MiB`). **38 is the observed maximum expert offload on 4 GB.**
- Repack (default; do NOT pass `--no-repack`) is much faster here: 4K prefill 71.5 tok/s, decode 15.8 tok/s, TTFT 57.3 s, cached TTFT 0.14 s; 4K peak RSS 10.08 GB, swap peak ~1.19 GB, GPU 3.615 GiB. The earlier a1 baseline `27.3/12.3` was without repack. Repack reads ~10.2 GB at startup but stays in RAM; this is the current best A1 configuration at 4K.
- 64K with `--n-cpu-moe 38`, q8 KV, 2048/512 batch fails at load: `allocating 680.00 MiB ... cudaMalloc failed: out of memory` (KV cache). 32K with q8 KV and repack is running (`results/A1-ncmoe38-q8kv-32k`); 64K will need KV in RAM (`-nkvo`) or fewer GPU layers.
- ik_llama.cpp CUDA build is paused (`kill -STOP -- -17472`) at 152/673 objects to keep benchmark CPU clean. Resume with `kill -CONT -- -17472`; log `logs/build-ik-cuda.log`.
- OpenSpec change remains at 0/34 tasks; task text names `scripts/bench_server.py` and `prompts/rubric.md` while repo uses `scripts/bench.py`, `scripts/score_quality.py`, `prompts/prompt_framework_rubric.md`, `prompts/orchestration_rubric.md`. Reconcile before apply/verify.

## 2026-12-25 03:44–03:46
- 32K A1: `A1-ncmoe39-q8kv-32k` (q8 KV, 39 GPU expert layers, repack) TTFT 411.1 s, prefill 79.7 tok/s, decode 15.08 tok/s, cached TTFT 0.157 s (32775 cached), peak RSS 10.34 GB, system swap used 1.38 GB, GPU 3.68 GiB, process final VmSwap 0.34 GB. 32K loads and runs.
- 64K started with `--n-cpu-moe 40 --ctk q4_0 --ctv q4_0` (KV q4 fits in 4 GB; q8 64K failed with 680 MiB). Bench PID 34916, tag `A1-ncmoe40-q4kv-64k`; log `logs/bench-A1-64k.out`. Prefill is the bottleneck (~13-14 min estimated at 80 tok/s).
- Engine catalog and model provenance written; `scripts/verify_repo.py`, `scripts/sanitize.py`, parallel chunk downloader added. OpenSpec tasks 11/34 checked.

## 2026-12-25 04:00 — A1 64K succeeds; final q8 sweep started

- `A1-ncmoe40-q4kv-64k`: 65536 prompt tokens, cold TTFT 897.2 s, prefill 73.0 tok/s, decode 12.56 tok/s, cached TTFT 0.197 s (65,543 of 65,567 tokens cached). Peak RSS 9.48 GB, peak swap 1.64 GB, GPU 3511 MiB, 26.5 GB read (process rchar). Server start + 15 min prefill + 8 s decode.
- 32K q8/ncmoe39 remains the practical sweet spot: 411.1 s TTFT, 79.7 tok/s prefill, 15.08 decode, 10.34 GB RSS, 3.68 GiB GPU.
- `A1-final-q8` sweep running: 4K, 16K, 32K, 3 repeats each, ncmoe39, q8 KV, f16 FA, batch 2048/ubatch 512, predict 32. PID 48848.
- After it: 128K capacity probe (load + short prompt; `-nkvo`, KV in RAM) and A1 full quality at 4K/8K. 64K is one repeat (15 min cold), recorded as such in REPORT.
- Decision: 64K requires q4 KV and ncmoe40; q8 at 64K OOMed by 680 MiB. 32K can use q8 KV and ncmoe39. Full 64K prefill is ~15 min; cached prefix reuse is ~0.2 s. That is the "practical maximum" for interactive work; 128K is capacity-only unless measured otherwise.


## 2026-12-25 04:05 — benchmark bug: repeated "cold" requests were cache hits

- First `--repeats 3` attempt produced rep 0 cold, rep 1 TTFT 0.13 s: `cache_prompt=True` reused the previous prompt even after `/slots/0?action=erase`. Invalid partial results were deleted (`results/A1-final-q8`, `logs/A1-final-q8`).
- Fix: cold requests now send `cache_prompt=False`; the separate cache check still sends `cache_prompt=True` on the same prompt. 4K final verified: cold 45.8 s, 89.4 prefill tok/s, 15.72 decode; cache TTFT 0.145 s, 4103/4096 cached; peak RSS 9.61 GB, swap 1.96 GB, GPU 3313 MiB. (Cold request still reports `tokens_cached=4127`; it did not reuse — the TTFT proves the full prefill ran.)
- A leftover 16K llama-server from the killed benchmark was found holding 2.7 GiB and killed before rerunning. Future benchmarks must ensure the child server exits; `bench.py` only kills the child it owns.
- 4K final (`A1-final-q8-4k`) done. Queue started for 16K then 32K, 3 repeats each, ncmoe39 q8.


## 2026-12-25 04:41 — 32K final, 128K capacity, MTP

- `A1-final-q8-32k` 3 reps median: TTFT 401.0 s, prefill 81.7 tok/s, decode 15.05 tok/s, cache 0.147 s, RSS 9.34 GiB, swap 1.49 GiB, GPU 3.60 GiB, read 6.14 GiB.
- `A1-128k-capacity` (`--ctx 135168`, ncmoe40, q8 KV, `-nkvo`, mmap/lazy): **loads and answers a short prompt**, startup 18.0 s. This is capacity only; a full 128K prefill was not run (~28 min at current speed).
- MTP 4K with ncmoe39 q8: crashed: `allocating 64.03 MiB on device 0: cudaMalloc failed`; h_nextn device buffer could not allocate. Retried ncmoe40 + q8 + `-ngld 0 --spec-draft-n-cpu-moe 40`: works, TTFT 101.2 s, prefill 40.5, decode 12.70 tok/s, acceptance 1.000 (11/11, mean len 3.75). MTP is not a win on this 4 GB GPU. DFlash2 test running.
- Models still only A1 + tools; A2 not downloaded; no quality run yet.

## 2026-12-25 04:45 — MTP/DFlash2 comparison at 4K

- ncmoe40 q8 baseline: TTFT 60.7 s, prefill 67.5, **decode 5.75** tok/s.
- MTP ncmoe40 q8: TTFT 101.2 s, prefill 40.5, **decode 12.70**, acceptance 1.0 — 2.2× over the same ncmoe40 baseline, but still below ncmoe39 no-spec 15.72.
- DFlash2 ncmoe40 q8: TTFT 61.5 s, prefill 66.6, **decode 10.98**, acceptance 0.83/1.0 — 1.9× over baseline, also below ncmoe39.
- Conclusion: speculative decoding helps only when ncmoe40 is required (64K or VRAM pressure); at 4K ncmoe39 remains fastest. MTP/DFlash2 with ncmoe39 OOMs (64 MiB device buffer), so 64K q4 + MTP is still untested (prefill-dominated).

## 2026-12-25 05:20 — A1 quality in progress; zram pressure discovered

- `quality-A1-4k`: target 4096, ctx 5120, ncmoe39, q8 KV, think off. PF/OR/RF completed; RU needles hit (Ласточка, Клён-42, Марина Соколова), EN needles still prefill. PF rubric avg 7.5 (min 6), OR 7.6 (min 6); OR-03 invalid JSON (truncated), OR-07 extra prose -> only 7/10 strict JSON; OR-01 `intent=complaint`; all critical OR checks >=6. Refusals: 0/12 flags, all answered.
- System swap used 8.6 GiB of 15.5 GiB during quality; llama-server VmRSS 4.8–5.3 GiB and VmSwap 7.3–7.6 GiB. Needle prompt 3800 tokens now prefill at ~13 tok/s (vs ~80–89 tok/s when swap was 1.5 GiB). Not a speed measurement; it is the best direct evidence for the zram/headless risk. No swap settings changed.
- A2 partial: `models/A2_unsloth_UD-IQ3_XXS/*.parts` 12 chunks × 128 MiB (~1.5 GiB); resume after quality. Disk free 25 GB.
- A1 quality rubric: PF avg 7.5, OR avg 7.6 (frozen rubrics, AI reviewer); OR-03 invalid JSON, OR-07 prose after JSON, OR-01 wrong intent, OR-04 garbled Chinese; strict JSON 7/10. PF 7/10 answers hit the 1200-token cap (PF-01,04,05,06,08,09,10); production should raise the cap. Refusals: 0/12 false-refusal flags. Needle answers so far: RU start/mid/end and EN start/mid correct; EN-end still running.
- `quality-A1-4k` completed: 38/38 (10 PF, 10 OR, 12 RF, 6 needle); automated checks: 9/10 JSON extractable (OR-03 invalid), 0/12 refusal flags, **6/6 needle hits**; strict bare JSON 7/10; extractable JSON 9/10. A1 quality pass under the frozen 8/10 extractable-JSON criterion; details in `results/quality-A1-4k/quality/automated.md` and `scores.json`.
- Verified from Hugging Face metadata that B and C second shards are byte-identical to A1's `...-00002-of-00002.gguf` (LFS oid `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`), so reusing one PLE table is legitimate provenance-wise.
- Engine screens (A1 4K, 1 repeat): CUDA FA/8t/b2048-512 = 89.4 prefill / 15.72 decode; FA off f16 = 58.8/12.64; 16 threads = 64.5/1.96; b1024/ub256 = 59.3/15.57; b4096/ub1024 = 74.0/15.76; Vulkan = 41.0/12.76; CPU-only = 67.0/7.52. CUDA default remains best.


## 2026-12-25 13:20–13:35 — ENOSPC recovery

- Recovery message: the session was interrupted by `ENOSPC`; SSD was 100% full. Read NOTES, OpenSpec tasks and disk layout first; no downloads were running on resume.
- Cause: `/dev/sda2` (Kingston SA400S37 SSD, btrfs) filled during the A2 download/assembly. At failure: A2 `.parts` 17.2 GB plus `.building` 10.8 GB (expected first shard 17,214,963,808 B; building was incomplete), repo 62 GB total, `.local` build artifacts 8.6 GB, tools 1.9 GB. Other large consumers outside the repo were Steam 161 GB in `~/.local/share/Steam` and `~/.cache` 7.3 GB; these were **not** touched.
- HDDs verified: `/mnt/disk1` = HGST HTS545050A7E680 (466 GB, `ROTA=1`, NTFS, 332 GB free) and `/mnt/disk2` = TOSHIBA HDWD110 (932 GB, `ROTA=1`, NTFS, 431 GB free). Used only `/mnt/disk2/llm-research-archive`; no files outside the workspace/archive were changed.
- Moved via rsync, then per-file SHA256 source/destination comparison, then deleted the SSD copy:
  - `.local/cuda-toolkit` → archive `artifacts/cuda-toolkit` (3768 files, ~6.4 GB).
  - `.local/downloads` → archive `artifacts/cuda-downloads` (2 files, ~2.8 GB).
  - `models/tools_MTP_DFlash2` → archive `models/tools_MTP_DFlash2` (4 files, ~2.0 GB; tested sidecars).
  - incomplete `models/A2_unsloth_UD-IQ3_XXS` → archive `partials/A2_unsloth_UD-IQ3_XXS` (130 files, ~27 GB). It remains incomplete and is not usable until the SHA256 matches `baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30` (expected size 17,214,963,808 B).
- After moves: `/home` 210 GB used, **36 GB free** (>= 15 GB reserve). A1 remains on SSD: `models/A1_unsloth_UD-IQ2_XS`.
- Integrity checks after the crash: `sha256sum` of both A1 shards matches their `.sha256.ok` and `configs/download-plan.json` (`790e2aa9…a2b155`, `419b9385…8dc4b4`); archived tools hashes match their markers. `sha256sum` manifest of the archived A2 partial saved at `partials/A2_unsloth_UD-IQ3_XXS.sha256`. All JSON/JSONL in configs/results/prompts parsed; `python3 -m py_compile scripts/*.py` passes.
- OpenSpec: `openspec validate qwen4-local-research --strict` still reports only the five long-requirement warnings; no broken specs. `verify_repo.py --strict` still reports the known username/home-path leaks in raw quality answers (to sanitize at the end).
- Next: fix `scripts/download.py` so it does not keep parts *and* a second full-size assembly file (peak = 2× model size); add a free-space guard of 15 GB; then re-download A2 with 8 connections, verify SHA, and continue the research. Do not run benchmarks while recovering; all earlier measurements remain on SSD.

## 2026-12-25 13:35–13:40 — downloader fix and A2 restart

- `scripts/download.py`: added `FREE_RESERVE = 15 GiB` and a preflight check (`expected_size + reserve`); assembly now appends each part to `.building` and unlinks the part immediately, resuming from the largest whole-chunk prefix. Peak should be ≈ one model, not parts + building.
- Tested locally against a Range-capable HTTP server: 2.5 MB file, 1 MB chunks, 2 connections — assembly SHA matched and no parts remained. A first test in `/tmp` correctly failed the space guard because `/tmp` had only 7.8 GiB free; it was not an assembly failure.
- Archive manifests saved: `artifacts/cuda-toolkit.sha256` (3768 files, 6,416,271,394 B), `artifacts/cuda-downloads.sha256` (2 files, 2,770,848,455 B), `models/tools_MTP_DFlash2.sha256` (4 files, 2,009,554,594 B), `partials/A2_unsloth_UD-IQ3_XXS.sha256` (130 files, 28,057,763,936 B). `ARCHIVE.md` is in the repo and copied to the archive root.
- Started A2 re-download on the SSD with the patched downloader and 8 connections; log `logs/download-A2-recovery.log`. The 15 GiB reserve is enforced by the script. Do not start any other SSD write until it finishes and its SHA256 is verified.

- ik_llama.cpp CPU build (`build-cpu`, commit `0a394f92`) was already complete (205/205 objects) before the crash. Measured A1 4K: TTFT 74.4 s, prefill 55.0 tok/s, decode 8.86 tok/s, peak RSS 12.54 GiB, swap 2.72 GiB, GPU 647 MiB, read ~50 GiB, load 100 s; saved `results/screen-A1-ik-cpu/bench.json`. This is slower than mainline CUDA and has lower prefill than mainline CPU, but higher decode than mainline CPU. CUDA ik build is still not completed; archived toolkit is available at `/mnt/disk2/llm-research-archive/artifacts/cuda-toolkit/opt/cuda`.

## 2026-12-25 14:04–14:35 — A2 verified, A1/A2 archived, B/C download

- A2 re-download finished 14:04 with SHA256 `baf836c6...` matched; 4K smoke with `--n-cpu-moe 39` (repack and no-repack) OOM; with `--n-cpu-moe 40`, q8 KV: TTFT 92.0 s, prefill 44.5 tok/s, decode 14.31 tok/s, cache TTFT 0.148 s. Saved `results/A2-smoke-40/bench.json`.
- A2 refusal-only screen (`--ctx-extra 1024 --only refusal`, tag `screen-refusal-A2-4k`): 12/12 answered, 0 regex refusal flags. The full A2 quality run was stopped after the first task; `results/quality-A2-4k-aborted/` is incomplete and must not be scored as a full run.
- Archived A1 main shard (12,954,108,065 B incl. marker; SHA `790e2aa9...`) and A2 main shard (17,214,963,873 B incl. marker; SHA `baf836c6...`) to `/mnt/disk2/llm-research-archive/models/` after SHA-matched copies; kept the shared A1 PLE shard (10.99 GB) on SSD. `ARCHIVE.md` updated; free space ~43 GB before B/C.
- B download first stalled because curl had no read timeout; `scripts/download.py` now uses `--speed-limit 1024 --speed-time 30` for both single-file and chunk curls. Resumed B from completed parts; C was paused to finish B and measure B without network/disk contention.
- The ik CUDA build was stopped at ~204/605 objects to avoid CPU contention during A2/A1 timing; the CPU ik build result is complete. Build can be resumed from `build-cuda-hdd`.

## 2026-12-25 14:45–15:00 — B verified, B speed/refusal, C partial

- B (`SC117 abliterated UD-IQ2_XS`) download completed; SHA256 `e26fdebdf2c17325c33a98760aabfa2f3f5e4ebcca2097b8b9c89f03ff2e4839` matched.
- B 4K bench (ncmoe39, q8 KV, repack, no `-ot`, 1 rep): TTFT 59.15 s, prefill 69.25 tok/s, decode 20.52 tok/s, cache TTFT 0.141 s; peak RSS 8.75 GiB, swap 1.62 GiB, GPU 3.32 GiB, read 18.71 GiB. `results/B-smoke/bench.json`.
- B refusal-only screen: 12/12 answered, 0 regex refusal flags; `results/screen-refusal-B-4k/quality/`. Prompt/orchestration quality was not run for B.
- C (`nokeepai Unbound IQ2_M`) download was restarted with 16 then 32 connections after the 8-connection run was too slow. At 15:00 it is still downloading; no C benchmark or quality result exists yet. The C download is network-limited (~0.7–0.8 GB/min); never delete or use C until the downloader writes the `.sha256.ok` marker.
- Report §7.3 and README now describe B as a speed/refusal screen, C as unfinished, and §9 lists the limits. `make_charts.py` fixed to accept the list-shaped `results/quality-summary.json`.
- Remaining before publication: C (if download completes), final summary/charts, sanitizer, verify_repo, OpenSpec task/archive, git commit (no push).

## 2026-12-25 15:05 — final state

- A1 and A2 main shards were verified and archived to `/mnt/disk2/llm-research-archive/models/`; the shared PLE shard remains in `models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf`. B main shard (verified) stays on SSD. C was stopped at 2.1 GB and its partial files were hash-compared/moved to `partials/C_nokeepai_Unbound_IQ2_M`; it is not usable until re-downloaded and SHA-verified.
- B is the only B/C axis with measured data: 4K ncmoe39 q8 KV, TTFT 59.15 s / prefill 69.25 / decode 20.52, 0/12 refusal flags. C and A3 have no measured results. A2 has 4K speed and refusal only; full quality was aborted and is not scored.
- Report/README state the limits; `REPORT.md` §7.3 and §9, `README.md` bottom line, `ARCHIVE.md` and this file are the places to read before rerunning.
- Final checks run: `python3 -m py_compile scripts/*.py`; `openspec validate qwen4-local-research --strict` (five long-requirement warnings); `python3 scripts/verify_repo.py` (OK after sanitize). To resume: free ≥15 GB, restore a main shard from archive, then continue C/A3 and headless/zram tests; run `openspec` archive only after the remaining tasks are honestly marked.
