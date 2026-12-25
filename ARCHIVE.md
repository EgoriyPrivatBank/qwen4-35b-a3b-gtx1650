# Archive ledger

Archive root: `/mnt/disk2/llm-research-archive` on the 1 TB HDD
`/dev/sdc1` (`TOSHIBA HDWD110`, 931.5 GiB, `ROTA=1`, NTFS, mounted `rw`).
The 465.8 GiB `/dev/sdb1` (`HGST HTS545050A7E680`, also `ROTA=1`) was checked
and left untouched. Only the archive root and `~/llm-research` were modified.

All moves were `rsync -a` → per-file SHA256 comparison on source and
destination → `rm -rf` of the source. Each destination has a `.sha256`
manifest next to it (or in the same directory for the model sidecars); the
manifest contains the SHA256 of every file.

| Archived item | Old path (SSD) | New path (HDD) | Files | Bytes | SHA256 / manifest | Status |
|---|---|---|---:|---:|---|---|
| CUDA toolkit 13.5.79 | `~/llm-research/.local/cuda-toolkit` | `artifacts/cuda-toolkit` | 3768 | 6,416,271,394 | `artifacts/cuda-toolkit.sha256` | moved after ENOSPC; old ik CUDA build was not finished |
| CUDA package downloads | `~/llm-research/.local/downloads` | `artifacts/cuda-downloads` | 2 | 2,770,848,455 | `artifacts/cuda-downloads.sha256` | moved after ENOSPC |
| Tested MTP/DFlash2 sidecars | `~/llm-research/models/tools_MTP_DFlash2` | `models/tools_MTP_DFlash2` | 4 | 2,009,554,594 | `models/tools_MTP_DFlash2.sha256`; MTP `7f8c0bb48b83d2cb25bc97d1106c6d751a8be588ef8dd4a109b18b15e86e33aa`; DFlash2 `641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c` | tested; can be restored if MTP/DFlash2 is revisited |
| Incomplete A2 first shard | `~/llm-research/models/A2_unsloth_UD-IQ3_XXS` | `partials/A2_unsloth_UD-IQ3_XXS` | 130 | 28,057,763,936 | `partials/A2_unsloth_UD-IQ3_XXS.sha256` | **not usable**: `.building` is 10,842,800,128 B; expected final first shard is 17,214,963,808 B, SHA256 `baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30` |
| A1 main shard | `~/llm-research/models/A1_unsloth_UD-IQ2_XS/...00001...` | `models/A1_unsloth_UD-IQ2_XS/` (HDD **copy**; live file is back on the SSD) | 2 | 12,954,108,065 | GGUF `790e2aa968be66f52fd0a0c0d34d41f7f4c1695e63bdb6e72212027076a2b155`; source and destination hashes matched | moved 2026-12-25 after A1 tests; **restored to SSD 2026-12-25 15:13 and re-hashed to the same SHA256**; launch path is the SSD file |
| A2 main shard (re-downloaded and verified) | `~/llm-research/models/A2_unsloth_UD-IQ3_XXS/...00001...` | `models/A2_unsloth_UD-IQ3_XXS/` | 2 | 17,214,963,873 | GGUF `baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30`; source and destination hashes matched | moved 2026-12-25 after A2 smoke/refusal screen |
| Incomplete C first shard | `~/llm-research/models/C_nokeepai_Unbound_IQ2_M` | `partials/C_nokeepai_Unbound_IQ2_M` | partial `.parts` + `.building` | 2.1 GB | `partials/C_nokeepai_Unbound_IQ2_M.sha256` | stopped at 2.1 GB; **not usable**; resume with `scripts/download.py C_nokeepai_Unbound_IQ2_M` |

## Kept on SSD

- `models/A1_unsloth_UD-IQ2_XS/Qwen4-...-00001-of-00002.gguf` — the A1 main shard
  was restored to the SSD at 15:13 on 2026-12-25; the HDD copy remains in the
  archive. `...00002-of-00002.gguf` (10.99 GB) is the shared PLE shard; A2 is
  still archived on the HDD. A2, B and C use the same PLE file; A3 (QUASAR)
  ships its own PLE shard.
- `models/B_SC117_abliterated_UD-IQ2_XS/` (verified B main shard, 12.95 GB) —
  kept on the SSD for the B speed/refusal screen; C is incomplete.
- Code, configs, `NOTES.md`, `openspec/`, `results/`, `prompts/`, small logs.
- Free space after restoring A1 main: **23 GB** on `/home` (15:13 on 2026-12-25;
  reserve rule: keep ≥15 GB).

## Deleted after verified copy

- The four SSD originals above. Nothing outside the workspace and the archive
  root was moved or deleted.
