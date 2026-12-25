| Condition | Prompt tokens | n | TTFT s, median (range) | Prefill tok/s | Decode tok/s | Read GB | Startup s |
|---|---:|---:|---|---:|---:|---:|---:|
| 4K final, cold file cache | 4096 | 3 | 74.67 (72.99–86.53) | 54.87 | 19.58 | 18.60, 12.73, 14.17 | 25.0 |
| 4K final, warm file cache | 4096 | 3 | 42.48 (41.78–45.72) | 96.42 | 19.79 | 1.57, 0.00, 0.00 | 11.0 |
| 4K+500, cache flags, cold file cache | 4596 | 3 | 67.77 (66.02–68.41) | 67.82 | 18.01 | 8.42, 8.03, 8.52 | 25.0 |
| 4K+500, cache flags, warm file cache | 4596 | 3 | 46.83 (46.77–47.02) | 98.15 | 19.51 | 0.00, 0.00, 0.01 | 8.0 |
| 4K+500, final flags, warm file cache | 4596 | 3 | 47.11 (46.86–61.25) | 97.57 | 19.17 | 0.01, 0.29, 6.07 | 8.0 |
| 4K, cache flags, warm file cache | 4096 | 3 | 41.70 (41.32–42.25) | 98.24 | 19.91 | 0.29, 0.00, 0.00 | 12.0 |
