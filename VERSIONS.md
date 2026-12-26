# Versions and commits

All values below were read on this machine on 2026-12-25. Measured facts are marked
only where a run exists; otherwise they come from `--version` or upstream docs.

## System
- OS: CachyOS, kernel `7.4.0-3-cachyos`, x86_64
- CPU: AMD Ryzen 7 5700X 8C/16T, governor `performance`
- RAM: 15.53 GiB RAM, 15.53 GiB zram (zstd) swap, no disk swap
- GPU: NVIDIA GeForce GTX 1650, 4096 MiB, driver 620.85.02, CUDA UMD 13.5
- Session: Hyprland/Wayland
- Python 3.14.10, git 2.98.0, cmake 4.5.2, gcc 16.2.1 (GCC), curl 8.24.0
- Node.js 26.15.0, npm 12.2.3, OpenSpec 2.4.2
- CUDA toolkit unpacked locally: 13.5, V13.5.79 (`.local/cuda-toolkit/opt/cuda`); used only for the ik_llama.cpp build

## Engines
- llama.cpp: official release `b13708`, version `1.2.0-dev (build 13708, commit 237d04487)`
  - CUDA asset `llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz` + cudart
  - Vulkan asset `llama-b13708-bin-ubuntu-vulkan-x64.tar.gz`
  - CPU asset `llama-b13708-bin-ubuntu-x64.tar.gz`
  - assets verified against `engines/llama.cpp/downloads/SHA256SUMS`; flags verified with `--help` and stored in `results/engines/`
- ik_llama.cpp: source checkout commit `0a394f92f9a8c0d73fad6e900faef6ead4791131`
  - build trees in `upstream/ik_llama.cpp/build-cpu` and `build-cuda`; CPU build completed (205/205 objects) and was measured at 4K; CUDA build was stopped at ~204/605 objects and is not measured. See NOTES.md and REPORT.md.
- Ollama 0.40.26, KoboldCpp v1.127.1, Strata 0.2.x line, PolyStrata 0.2.20-poly.18 line,
  Basalt main (Blackwell), KTransformers v0.7.3: considered but not installed; see
  `configs/engines.json` for the source-based reason.

## Upstream references
- llama.cpp: https://github.com/ggml-org/llama.cpp/releases/tag/b13708
- ik_llama.cpp: https://github.com/ikawrakow/ik_llama.cpp/commit/0a394f92f9a8c0d73fad6e900faef6ead4791131
- OpenSpec: https://github.com/Fission-AI/OpenSpec (CLI 2.4.2)
