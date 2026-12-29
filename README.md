# Reducing T-Count in Fault-Tolerant QAOA via Weight Quantization and Rotation Grouping

Code and data for the paper by Duc Long Do, Hong-Anh Nguyen and Van-Duy Nguyen.

On weighted problems, every term of the QAOA phase separator needs its own rotation angle, and each rotation costs tens
of T gates. We quantize the weight magnitudes to a few bits so that many terms share an angle, then apply each group with
Hamming-weight phasing. Solutions are always scored with the original weights.

Main results for two-bit magnitudes on Sherrington-Kirkpatrick (SK) instances:

- The phase-separator T-count drops by 3.29x, with a median loss of 0.71 percentage points in approximation ratio.
- Spending the saved T gates on more layers beats exact weights in all 240 comparisons (depths 2 to 6), with or
  without the mixer cost.
- With angles transferred from one 18-qubit instance, the same holds in all 600 comparisons from 20 to 28 qubits.

All numbers of the paper are in [`results/summary.txt`](results/summary.txt).

## Quick start

Python 3.14 and a C++17 compiler (on macOS, `brew install libomp` enables multithreading):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

./reproduce.sh          # tables, numbers and figures from the stored results (~10 s)
./reproduce.sh check    # recompute a sample of every experiment and compare (~1 min)
./reproduce.sh all      # rerun everything into results_new/ (about a day)
```

## Contents

| Path | Contents |
|---|---|
| `wqhwp/` | quantizers, resource counts, gate-level circuits, QAOA simulator |
| `scripts/` | one script per experiment |
| `configs/` | sizes, seeds and settings of each experiment |
| `results/` | stored results, `summary.txt`, `numbers.tex` and SHA-256 checksums |
| `figures/` | scripts for the two figures |

| Paper | Script | Results | Time |
|---|---|---|---|
| Circuit verification | `verify_circuits.py` | `verify.json` | 1 s |
| Table 1 | `run_resources.py` | `resources.json` | 2 s |
| Table 2, SK and 3-regular | `run_tradeoff.py` | `tradeoff*.json` | 5.5 h |
| Table 2, other weights | `run_extended.py families` | `families.jsonl` | 1.5 h |
| SK with 20 qubits | `run_extended.py n20` | `sk_n20.jsonl` | 5.5 h |
| Fig. 2, depths 4 to 6 | `run_extended.py deep` | `deep_n*.jsonl` | 12 h |
| Repeated optimization | `run_noise.py` | `noise_exact.json` | 40 min |
| Probability of an optimum | `run_preservation.py` | `preservation_*.json` | 30 s |
| Table 3 | `run_transfer.py` | `transfer.jsonl` | 25 min |

In the code, `Q1`, `Q2` and `Q3` are one-, two- and three-bit quantization, `EXACT` is the original weights, `PRUNE_2` is
pruning only, and `MAGKM_2` uses non-uniform levels. `CLUSTER_4` and `GRID_4` are extra quantizers not used in the paper.

## Reproducibility

All seeds are fixed. The stored results were computed with the package versions in `requirements.txt` on an Apple M4;
`sk_n20.jsonl` and `deep_n18_part2-3.jsonl` were computed on Windows 11. Other platforms can differ in the last digits,
and the optimizer may occasionally settle in a slightly different optimum. The `script_sha256` fields refer to the script
versions that produced each file. To verify the stored files, run `shasum -a 256 -c SHA256SUMS` in `results/`.

## License

MIT
