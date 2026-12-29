# Reducing T-Count in Fault-Tolerant QAOA via Weight Quantization and Rotation Grouping

**On dense weighted graphs, two-bit weights cut the T-count of the QAOA phase separator by more than 3x, and spending
the saved gates on extra layers more than recovers the lost quality.**

![Overview](figures/overview.png)

On weighted problems, every edge needs its own rotation angle, and each rotation costs tens of T gates. Rounding the
weight magnitudes to a few levels lets many edges share an angle, so Hamming-weight phasing (HWP) can apply them
together. Solutions are always scored with the original weights.

## Results

Two-bit quantization at depth p = 3, compared with exact weights:

| Weights | Fewer T gates | Loss in approximation ratio (median) |
|---|:---:|:---:|
| Gaussian (Sherrington-Kirkpatrick) | **3.29x** | 0.71 points |
| Student-t | **3.69x** | 0.83 points |
| Log-uniform | **5.03x** | 0.62 points |
| Uniform, 3-regular graphs | **2.05x** | 0.18 points |

At the same T budget, the quantized circuits run deeper and reach a higher approximation ratio:

![Approximation ratio against T-count](figures/budget.png)

With angles transferred from a single 18-qubit instance, two-bit circuits win all 600 equal-budget comparisons on 120
Sherrington-Kirkpatrick instances with 20 to 28 qubits.

## Try it

```bash
git clone https://github.com/dolong226/weight-quantized-qaoa.git && cd weight-quantized-qaoa
python -m venv .venv && source .venv/bin/activate      # Python 3.14
pip install -r requirements.txt
```

```python
from wqhwp.instances import sk_instance
from wqhwp.quantize import magnitudes
from wqhwp.resources import TROT, tcount

edges, w = sk_instance(seed=1, n=64)          # 2016 Gaussian weights
m, d = magnitudes(w, b=2)                     # |w| is approximated by d * m, with m in {0, 1, 2, 3}
groups = [int((m == k).sum()) for k in (1, 2, 3)]
T, ancillas = tcount(groups, B=16)            # Hamming-weight phasing in batches of 16

print(f"{TROT * len(w)} -> {T} T gates per layer, {ancillas} ancillas")
# 80640 -> 23488 T gates per layer, 31 ancillas
```

## Reproduce the paper

```bash
./reproduce.sh          # all tables, numbers and figures from the stored results (10 seconds)
./reproduce.sh check    # recompute a sample of every experiment and compare (1 minute, needs a C++17 compiler)
./reproduce.sh all      # rerun everything (about a day)
```

Every number is listed in [`results/summary.txt`](results/summary.txt). See [`results/README.md`](results/README.md)
for the script, data file and running time behind each result.

## Citation

```bibtex
@misc{do2026reducing,
  title  = {Reducing T-Count in Fault-Tolerant QAOA via Weight Quantization and Rotation Grouping},
  author = {Do, Duc Long and Nguyen, Hong-Anh and Nguyen, Van-Duy},
  year   = {2026},
  url    = {https://github.com/dolong226/weight-quantized-qaoa}
}
```

Released under the [MIT license](LICENSE).
