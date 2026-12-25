#!/usr/bin/env bash
# Exploratory one-repeat screens. Run only with no other GPU benchmark active.
set -euo pipefail
cd "$(dirname "$0")/.."
common=(--variant A1 --lengths 4096 --repeats 1 --n-cpu-moe 39 --ctk q8_0 --ctv q8_0)

python3 scripts/bench.py "${common[@]}" --fa off --tag screen-A1-fa-off
python3 scripts/bench.py "${common[@]}" --threads 16 --tag screen-A1-threads16
python3 scripts/bench.py "${common[@]}" --batch 1024 --ubatch 256 --tag screen-A1-b1024-ub256
python3 scripts/bench.py "${common[@]}" --batch 4096 --ubatch 1024 --tag screen-A1-b4096-ub1024
python3 scripts/bench.py --variant A1 --lengths 4096 --repeats 1 --ngl 99 --n-cpu-moe 39 \
  --ctk q8_0 --ctv q8_0 --bin engines/llama.cpp/vulkan/llama-server --tag screen-A1-vulkan
python3 scripts/bench.py --variant A1 --lengths 4096 --repeats 1 --ngl 0 --n-cpu-moe -1 \
  --ctk f16 --ctv f16 --threads 8 --batch 2048 --ubatch 512 \
  --bin engines/llama.cpp/cpu/llama-server --tag screen-A1-cpu
