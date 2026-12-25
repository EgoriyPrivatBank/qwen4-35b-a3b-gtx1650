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
| `score_quality.py` | one or more quality tags | `automated.json`, `automated.md`, `answers/<task>.md`, `results/automated-summary.json` | `python3 scripts/score_quality.py quality-A1-8k quality-B-8k` | deterministic checks are reproducible; raw answers are exported |
| `screen.py` | `--variant`, `--configs configs/screen-A1.json`, `--lengths`, `--tag` | `results/<tag>/screen.json` | `python3 scripts/screen.py --variant A1 --configs configs/screen-A1.json --lengths 1024 --predict 16 --tag A1-screen` | each config gets a result or an error; a failed config does not stop the rest |
| `quality_summary.py` | one or more quality tags with `quality/raw.jsonl` and optional `scores.json` | `results/quality-summary.json`, `results/quality-summary.md` | `python3 scripts/quality_summary.py quality-A1-4k` | one row per tag; rubric averages/minima, strict vs extractable JSON, refusal flags, needle hits, pass flag |
| `context_capacity.py` | `--variant`, `--ctx`, `--n-cpu-moe`, `--ctk/--ctv`, `--extra`, `--tag` | `results/<tag>/capacity.json` | `python3 scripts/context_capacity.py --variant A1 --ctx 131072 --tag A1-128k-capacity` | records success or OOM/error, startup time and peaks; short answer for success |
| `summarize.py` | `results/*/bench.json` | `results/index.json`, `results/summary.md` | `python3 scripts/summarize.py` | skips failed runs; numbers match raw JSON |
| `make_charts.py` | `results/index.json`, optional tag list | `results/charts/speed.svg` | `python3 scripts/make_charts.py` | one point per completed length; warns on missing tags |
| `screen_ik.py` | `--variant`, `--bin`, `--length`, `--tag`; uses `--ngram-file` because ik_llama.cpp does not accept mainline `--load-mode/--lazy-mode/--ple` | `results/<tag>/bench.json`, server log | `python3 scripts/screen_ik.py --tag screen-A1-ik-cpu` | writes one cold and one cached 4K result or an explicit error |
| `audit_numbers.py` | `README.md`, `REPORT.md`, `results/*.json` | `results/audit.json`, console summary | `python3 scripts/audit_numbers.py` | every checked claim matches its JSON source; 0 failures |
| `gguf_experts.py` | A1 GGUF header | `results/expert-layer-sizes.json` | `python3 scripts/gguf_experts.py --model models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --output results/expert-layer-sizes.json` | 40 trunk expert layers measured; MTP layer and total recorded |
| `cache_test.py` | `--lengths`, `--tail`, `--turns`, `--predict`, server flags | `results/<tag>/cache.json` | `python3 scripts/cache_test.py --variant A1 --lengths 4096,16384,32768 --tail 500 --turns 4 --ctk q4_0 --ctv q4_0 --tag cache-A1` | one row per turn with prompt/evaluated/cached tokens and TTFT |
| `blind.py` | comma-separated quality tags, task ids, seed | `results/<tag>/answers.md`, `key.json`, `README.md` | `python3 scripts/blind.py --tags quality-A1-4k,quality-A1-4k-max --tasks PF-01,OR-01 --out results/blind` | candidates shuffled per task; mapping exists only in key.json |
| `verify_repo.py` | repository text files | exit code 0/1 and error list | `python3 scripts/verify_repo.py --strict` | JSON/JSONL valid, required files present, no weights staged, no username/home path/token |
| `sanitize.py` | repository text files (skips models/engines/upstream/logs/.git) | in-place replacements or a report | `python3 scripts/sanitize.py` then `python3 scripts/verify_repo.py --strict` | removes the account name and absolute home path from published text |

## Notes

- `bench.py`, `quality.py` and `screen.py` all use `--load-mode mmap --lazy-mode on`
  by default and **do not** pass `-ot per_layer_token_embd=CPU`; the controlled
  4K comparison in `REPORT.md` §10.5 found that override optional (more decode,
  more disk read and swap), not a trap.
- `context_capacity.py` passes `-nkvo` through `--extra` by default; the KV cache
  stays in RAM. It is a capacity probe, not a 128K prefill benchmark.
- `screens.sh` runs the one-repeat A1 4K engine screens (FA off, 16 threads, batch variants, Vulkan, CPU-only); it assumes no other GPU benchmark is active and does not stop on a failed config unless `set -e` is removed.
- Tests were run with 8 threads, batch 2048, ubatch 512 and `-fa on` unless the
  result row says otherwise. Always pass `-c` (the harness sets it to prompt length
  plus a margin); never rely on the model's 1M-token metadata.
