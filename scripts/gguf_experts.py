#!/usr/bin/env python3
"""Sum per-layer routed-expert tensor sizes directly from a GGUF header.

This reads only the GGUF metadata/tensor-info section (no tensor data), so it is
safe on a 13 GB shard. Routing experts are the tensors whose names match
``blk.<N>.ffn_*_exps.weight``. The MTP/nextn layer (blk.40 in A1) is reported
separately because llama.cpp does not load it in a normal (non-MTP) run.

Example:
  python3 scripts/gguf_experts.py \
    --model models/A1_unsloth_UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
    --output results/expert-layer-sizes.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import struct
from pathlib import Path

# Standard GGML block-size/type-size pairs (block_size, bytes_per_block).
# Source: ggml/src/ggml.c / gguf-py/gguf/constants.py GGML_QUANT_SIZES.
QUANT_SIZES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}
TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}
GIB = 1024 ** 3


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, t: int) -> None:
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: None,
              10: 8, 11: 8, 12: 8}
    if t == 8:
        read_str(f)
    elif t == 9:
        at = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if at == 8:
            for _ in range(n):
                read_str(f)
        else:
            f.read(n * scalar[at])
    else:
        f.read(scalar[t])


def tensor_bytes(dims: list[int], typ: int) -> int:
    block, size = QUANT_SIZES[typ]
    n = 1
    for d in dims:
        n *= d
    if n % block:
        raise ValueError(f"element count {n} is not divisible by block size {block}")
    return n // block * size


def parse(model: Path) -> dict:
    with model.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {model}")
        version = struct.unpack("<I", f.read(4))[0]
        nt, nkv = struct.unpack("<QQ", f.read(16))
        for _ in range(nkv):
            read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            skip_value(f, t)
        experts: dict[int, dict[str, dict]] = {}
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            typ, _offset = struct.unpack("<IQ", f.read(12))
            m = re.match(r"blk\.(\d+)\.(ffn_(?:gate|up|down)_exps)\.weight$", name)
            if not m:
                continue
            layer, part = int(m.group(1)), m.group(2)
            experts.setdefault(layer, {})[part] = {"bytes": tensor_bytes(dims, typ), "type": TYPE_NAMES.get(typ, str(typ))}
    if not experts:
        raise ValueError("no routed-expert tensors found")
    trunk = {k: v for k, v in experts.items() if k < min(k for k in experts if all(x in v for x in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")))} if False else {}
    # The main trunk is every complete layer except the highest layer, which is
    # the nextn/MTP block in Qwen4 GGUFs (40 trunk layers: 0..39).
    complete = sorted(k for k, v in experts.items()
                      if all(x in v for x in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")))
    mtp = complete[-1]
    trunk_layers = complete[:-1]
    per_layer = []
    for k in complete:
        total = sum(x["bytes"] for x in experts[k].values())
        per_layer.append({
            "layer": k,
            "bytes": total,
            "gib": round(total / GIB, 6),
            "parts": {p: {"bytes": x["bytes"], "gib": round(x["bytes"] / GIB, 6),
                          "type": x["type"]} for p, x in sorted(experts[k].items())},
        })
    trunk_rows = [x for x in per_layer if x["layer"] in trunk_layers]
    vals = [x["gib"] for x in trunk_rows]
    return {
        "model": str(model),
        "gguf_version": version,
        "tensors_total": nt,
        "expert_tensors": sum(len(v) for v in experts.values()),
        "method": "sum of blk.<N>.ffn_{gate,up,down}_exps.weight tensor byte sizes from the GGUF tensor-info header",
        "trunk_layers": trunk_layers,
        "trunk_layer_count": len(trunk_rows),
        "mtp_layer": mtp,
        "mtp_layer_gib": round(sum(x["bytes"] for x in experts[mtp].values()) / GIB, 6),
        "min_gib": min(vals),
        "max_gib": max(vals),
        "mean_gib": round(statistics.mean(vals), 6),
        "median_gib": round(statistics.median(vals), 6),
        "sum_gib": round(sum(vals), 6),
        "per_layer": per_layer,
        "notes": [
            "These are routed-expert weights only: attention, shared expert, norms, PLE and KV/workspace are excluded.",
            "The highest complete layer is treated as the MTP/nextn block and excluded from trunk statistics.",
            "A1 main shard was read from disk; no tensor data was read.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    data = parse(Path(a.model))
    Path(a.output).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    print(f"{a.output}: trunk={data['trunk_layer_count']} layers, "
          f"min={data['min_gib']:.6f} GiB, max={data['max_gib']:.6f} GiB, "
          f"mean={data['mean_gib']:.6f} GiB, median={data['median_gib']:.6f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
