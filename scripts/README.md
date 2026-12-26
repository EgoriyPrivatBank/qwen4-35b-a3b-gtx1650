# Scripts

All commands are run from the repository root. Python dependencies: only the
standard library plus the system `curl` and `nvidia-smi`. Set the CUDA library
path before using the prebuilt CUDA binary:

```bash
export LD_LIBRARY_PATH="$PWD/engines/llama.cpp/cuda:${LD_LIBRARY_PATH:-}"
```

| Script | Inputs | Outputs | Example | Acceptance |
|---|---|---|---|---|
| `lib_runner.py` | variant name, server binary, model/table paths, context, args | running server on `127.0.0.1`; peak RSS/VmSwap/GPU/disk; tokenization/stream helpers | imported by the other scripts | server stops on success/error; no non-loopback bind |
| `lib_quality.py` | needle spec, tokenizer callback, target token count | prompt text with the needle at start/middle/end | imported by `quality.py` | positions 0, 0.5, 1 are represented |
| `download.py` | set names from `configs/download-plan.json`; `--list`, `--dry-run`, `--connections`, `--chunk-mib` | files in `models/<set>/` plus `.sha256.ok` markers | `python3 scripts/download.py A1_unsloth_UD-IQ2_XS tools_MTP_DFlash2` | skips verified files; aborts on size or SHA256 mismatch; never commits weights |
| `bench.py` | `--variant`, `--lengths`, `--repeats`, context/KV/placement flags | `results/<tag>/bench.json`, `logs/<tag>/server-<len>.log` | `python3 scripts/bench.py --variant A1 --lengths 4096 --repeats 3 --tag A1-final-4k` | cold + cached request per length; raw repeats and medians; resource peaks |
| `quality.py` | `--variant`, `--target`, `--only`, `--think`, `--max-prompt`, `--max-orchestration`, `--max-refusal`, `--max-needle`, `--limit`, `--pad-to`, `--cache-prompt`, server flags | `results/<tag>/quality/raw.jsonl`, `meta.json`, `server-peak.json` | `python3 scripts/quality.py --variant A1 --target 4096 --max-prompt 3000 --tag quality-A1-4k-max` | one record per task; errors preserved as `error` |
| `score_quality.py` | one or more quality tags | `automated.json`, `automated.md`, `answers/<task>.md`, `results/automated-summary.json` | `python3 scripts/score_quality.py quality-A1-4k quality-A1-32k-subset` | deterministic checks are reproducible; raw answers are exported |
| `screen.py` | `--variant`, `--configs configs/screen-A1.json`, `--lengths`, `--tag` | `results/<tag>/screen.json` | `python3 scripts/screen.py --variant A1 --configs configs/screen-A1.json --lengths 1024 --predict 16 --tag A1-screen` | each config gets a result or an error; a failed config does not stop the rest |
| `quality_summary.py` | one or more quality tags with `quality/raw.jsonl` and optional `scores-unified.json`/`scores.json` | `results/quality-summary.json`, `results/quality-summary.md` | `python3 scripts/quality_summary.py quality-A1-4k` | one row per tag; rubric averages/minima, bare/no-prose/extractable JSON, refusal flags, needle hits, full-set pass flag (subsets get `pass: null`) |
| `unify_quality_scores.py` | quality tags with `scores.json` and `automated.json` | `scores-unified.json` per tag; old scores preserved | `python3 scripts/unify_quality_scores.py quality-A1-4k quality-A1-4k-max` | truncated answers capped at 6/8; identical answers use the lower score; changes recorded |
| `context_capacity.py` | `--variant`, `--ctx`, `--n-cpu-moe`, `--ctk/--ctv`, `--extra`, `--tag` | `results/<tag>/capacity.json` | `python3 scripts/context_capacity.py --variant A1 --ctx 131072 --tag A1-128k-capacity` | records success or OOM/error, startup time and peaks; short answer for success |
| `summarize.py` | `results/*/bench.json`, optional `results/decode-interleaved/decode.json` | `results/index.json`, `results/summary.md` | `python3 scripts/summarize.py` | skips failed runs; overlays the 256-token interleaved 4K decode for A1/A1-ot only; B-smoke stays a separate f16 screen; numbers match raw JSON |
| `make_charts.py` | `results/*/bench.json`, `results/quality-summary.json`, `results/decode-interleaved/decode.json`; optional speed-chart tag list | `results/charts/speed.svg`, `quality.svg`, `decode-256.svg` | `python3 scripts/make_charts.py` | speed chart uses 32-token decode for every context; 256-token 4K decode is a separate chart; 64K flags marked `*`; quality uses `n/a` for unrun task types |
| `screen_ik.py` | `--variant`, `--bin`, `--length`, `--tag`; uses `--ngram-file` because ik_llama.cpp does not accept mainline `--load-mode/--lazy-mode/--ple` | `results/<tag>/bench.json`, server log | `python3 scripts/screen_ik.py --tag screen-A1-ik-cpu` | writes one cold and one cached 4K result or an explicit error |
| `audit_numbers.py` | `README.md`, `REPORT.md`, `results/*.json` | `results/audit.json`, console summary | `python3 scripts/audit_numbers.py` | every checked claim matches its JSON source; 0 failures |
| `gguf_experts.py` | A1 GGUF header | `results/expert-layer-sizes.json` | `python3 scripts/gguf_experts.py --model models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --output results/expert-layer-sizes.json` | 40 trunk expert layers measured; MTP layer and total recorded |
| `cache_test.py` | `--lengths`, `--tail`, `--turns`, `--predict`, server flags | `results/<tag>/cache.json` | `python3 scripts/cache_test.py --variant A1 --lengths 4096,16384,32768 --tail 500 --turns 4 --ctk q4_0 --ctv q4_0 --tag cache-A1` | one row per turn with prompt/evaluated/cached tokens and TTFT |
| `ttft_probe.py` | `--variant`, `--prompt-tokens`, `--ctx`, KV/placement flags, `--repeats`, `--evict-before-start`, `--tag` | `results/<tag>/ttft.json`, `logs/<tag>/server.log` | `python3 scripts/ttft_probe.py --variant A1 --prompt-tokens 4096 --ctx 5120 --ctk q8_0 --ctv q8_0 --n-cpu-moe 39 --repeats 3 --evict-before-start --tag ttft-final-4k-cold` | records per-rep TTFT, prompt/decode timing, read bytes, resident file pages, swap; server stops after run |
| `ttft_matrix.py` | the TTFT matrix tags under `results/ttft-*/ttft.json` | `results/ttft-matrix.json`, `.md` | `python3 scripts/ttft_matrix.py` | aggregates the 3 cold and 3 warm-file-cache TTFT reps; skips missing tags |
| `compare_ot.py` | two 4K `bench.json` files (with and without `-ot`) | `results/ot-4k-comparison.json`, `.md` | `python3 scripts/compare_ot.py --with-ot results/A1-ot-4k/bench.json --without-ot results/A1-final-q8-4k/bench.json` | medians/ranges for cold and cached turns; read/swap/RSS/GPU |
| `decode_interleaved.py` | variants A1 (no `-ot`), A1 with `-ot`, B; `--repeats`, `--predict`, `--tag` | `results/<tag>/decode.json`, `logs/<tag>/run.log` | `python3 scripts/decode_interleaved.py --repeats 5 --predict 256 --tag decode-interleaved` | one fresh server per measurement, interleaved order, medians and ranges; all outputs reach `--predict` |
| `compare_quality.py` | quality tags or explicit `--old/--max/--subset` (`scores-unified.json`, fallback `scores.json`) | `results/quality-A1-common-4k-32k.json`, `.md` | `python3 scripts/compare_quality.py --old results/quality-A1-4k/quality/scores-unified.json --max results/quality-A1-4k-max/quality/scores-unified.json --subset results/quality-A1-32k-subset/quality/scores-unified.json` | intersects task IDs; prints per-task scores and averages for the same tasks only |
| `blind.py` | comma-separated quality tags, task ids, seed | `results/<tag>/answers.md`, `key.json`, `README.md` | `python3 scripts/blind.py --tags quality-A1-4k,quality-A1-4k-max --tasks PF-01,OR-01 --out results/blind` | candidates shuffled per task; mapping exists only in key.json |
| `verify_repo.py` | repository text files and git history | exit code 0/1 and error list | `python3 scripts/verify_repo.py --strict` | JSON/JSONL valid, required files present, no weights staged, no username/home path/token; whitelist and history checks per spec |
| `sanitize.py` | repository text files (skips models/engines/upstream/logs/.git) | in-place replacements or a report | `python3 scripts/sanitize.py` then `python3 scripts/verify_repo.py --strict` | removes the account name and absolute home path from published text |

## Notes

- `bench.py`, `quality.py` and `screen.py` all use `--load-mode mmap --lazy-mode on`
  by default and **do not** pass `-ot per_layer_token_embd=CPU`; the controlled
  4K comparison in `REPORT.md` §10.5/§10.9 found no reliable decode advantage
  (ranges overlap), while `-ot` still costs more disk read and swap.
- `bench.py`/`ttft_probe.py` “cold” means a cold *prompt* (no prefix cache), not a
  cold OS file cache.  `ttft_probe.py --evict-before-start` drops the model and
  PLE page cache before launching the server; use three separate runs for three
  cold-file-cache repetitions.  `--evict-each` inside one server is only
  partial because mapped pages may survive `posix_fadvise(DONTNEED)`.
- `context_capacity.py` passes `-nkvo` through `--extra` by default; the KV cache
  stays in RAM. It is a capacity probe, not a 128K prefill benchmark.
- `screens.sh` runs the one-repeat A1 4K engine screens (FA off, 16 threads, batch variants, Vulkan, CPU-only); it assumes no other GPU benchmark is active and does not stop on a failed config unless `set -e` is removed.
- Tests were run with 8 threads, batch 2048, ubatch 512 and `-fa on` unless the
  result row says otherwise. Always pass `-c` (the harness sets it to prompt length
  plus a margin); never rely on the model's 1M-token metadata.
- Minimal dependency-free tests: `python3 -m unittest discover -s tests`.
  They cover JSON metric separation, cache-median/cap helpers, and privacy
  redaction/whitelist behavior.
