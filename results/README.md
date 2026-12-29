# Results

`summary.txt` lists every number of the paper. `numbers.tex` holds the same numbers as LaTeX macros.

| Paper | Script | Data | Time |
|---|---|---|---|
| Circuit verification | `verify_circuits.py` | `verify.json` | 1 s |
| Table 1 | `run_resources.py` | `resources.json` | 2 s |
| Table 2, Gaussian and 3-regular | `run_tradeoff.py` | `tradeoff.json`, `tradeoff_regular3.json` | 5.5 h |
| Table 2, Student-t and log-uniform | `run_extended.py families` | `families.jsonl` | 1.5 h |
| 20 qubits, individually optimized | `run_extended.py n20` | `sk_n20.jsonl` | 5.5 h |
| Fig. 2, depths 4 to 6 | `run_extended.py deep` | `deep_n*.jsonl` | 12 h |
| Table 3 | `run_transfer.py` | `transfer.jsonl` | 25 min |
| Repeated optimization | `run_noise.py` | `noise_exact.json` | 40 min |
| Probability of an optimum | `run_preservation.py` | `preservation_*.json` | 30 s |

Sizes, seeds and settings are in `configs/`.

**Names in the data.** `EXACT`: original weights. `Q1`, `Q2`, `Q3`: one, two and three bits. `PRUNE_2`: pruning only.
`MAGKM_2`, `MAGKM_3`: non-uniform levels. `CLUSTER_4`, `GRID_4`: extra quantizers that the paper does not use.

**Platforms.** The data were computed on an Apple M4 with the versions in `requirements.txt`, except `sk_n20.jsonl` and
`deep_n18_part2-3.jsonl` (Windows 11). On other platforms the last digits can differ, and the optimizer may
occasionally settle in a slightly different optimum. On macOS, `brew install libomp` lets `run_transfer.py` use all cores.

**Integrity.** Run `shasum -a 256 -c SHA256SUMS` in this directory. The `script_sha256` fields refer to the script
versions that produced each file.
