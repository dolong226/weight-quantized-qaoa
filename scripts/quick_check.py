"""Recompute a small sample of every experiment and compare it with the stored results. About one minute.

Checks: gate-level circuits, resource counts, complete optimizer runs (SK and Student-t5 at n = 14, p = 1..3, and p = 4
continued from the stored p = 3 angles), parameter transfer at n = 20, and results/numbers.tex.
Differences of about 1e-12 come from another BLAS library. Usage: python scripts/quick_check.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import run_extended as ext                                          # noqa: E402
import run_transfer as transfer                                     # noqa: E402
from _common import RESULTS, load_config                            # noqa: E402
from make_numbers import build, read, read_lines                    # noqa: E402
from wqhwp.circuits import phase_separator, predict                 # noqa: E402
from wqhwp.instances import energy, sk_instance, spins              # noqa: E402
from wqhwp.quantize import uniform_quantize                         # noqa: E402
from wqhwp.resources import constructions                           # noqa: E402

TOL = 1e-8
failed = []


def report(name, error):
    ok = error <= TOL
    print(f"{'ok  ' if ok else 'FAIL'} {name}: largest difference {error:.1e}", flush=True)
    if not ok:
        failed.append(name)


def circuits():
    n, gamma = 6, load_config("verify.json")["gamma"]
    edges, w = sk_instance(777 + 10 * n, n)
    q, _, d = uniform_quantize(w, 2)
    mag, sign = [round(abs(x) / d) for x in q], [1 if x > 0 else -1 for x in w]
    target, worst = -gamma * energy(spins(n), edges, q), 0.0
    for mode in ("value", "plane", "pg"):
        shift = []
        for z in range(2 ** n):
            bits = [(z >> (n - 1 - i)) & 1 for i in range(n)]
            phase, rot, tof, _ = phase_separator(bits, edges, mag, sign, d, 2, gamma, mode, 4)
            assert (rot, tof) == predict(mag, 2, mode, 4)[:2]
            shift.append(phase - target[z])
        worst = max(worst, max(shift) - min(shift))
    report("gate-level circuits, n = 6", worst)


def resources():
    import numpy as np
    from wqhwp.quantize import magnitudes
    error = 0.0
    for row in read("resources.json")["rows"]:
        if row["n"] <= 64 and row["b"] == 2 and row["idx"] == 0:
            n = row["n"]
            w = np.random.default_rng(20261115 + 1000 * n).normal(0, 1, n * (n - 1) // 2)
            new, _ = constructions(magnitudes(w, 2)[0].tolist(), 2, row["B"])
            error = max([error] + [abs(a - b) for k in new for a, b in zip(new[k], row["res"][k])])
    report("resource counts, n = 16..64", error)


def optimizer():
    inst = read("tradeoff.json")["instances"][0]
    t5 = {tuple(y["key"]): y for y in read_lines("families.jsonl")}
    error = 0.0
    for family, seed, stored in (("sk", inst["seed"], lambda a, p: inst["arms"][a]["p"][str(p)]["r"]),
                                 ("t5", t5["t5", 14, 0, "Q2", 1]["seed"], lambda a, p: t5["t5", 14, 0, a, p]["r"])):
        for arm in ("EXACT", "Q2"):
            prev = None
            for p in (1, 2, 3):
                run = ext.chain_task((family, 14, 0, seed, arm, p, prev))[0]
                prev = run["angles"]
                error = max(error, abs(run["r"] - stored(arm, p)))
    report("optimizer runs from scratch, n = 14, p = 1..3", error)
    deep = {tuple(y["key"]): y["r"] for y in read_lines("deep_n14.jsonl")}
    run = ext.deep_task((14, 0, inst["seed"], "Q2", 4, inst["arms"]["Q2"]["p"]["3"]["angles"]))[0]
    report("optimizer run, n = 14, p = 4", abs(run["r"] - deep[14, 0, "Q2", 4]))


def parameter_transfer():
    kernel, runs = transfer.load_kernel(os.cpu_count()), transfer.source_runs()
    stored = {tuple(y["key"]): y["r"] for y in read_lines("transfer.jsonl")}
    new = transfer.evaluate(kernel, runs, 20, 0)["r"]
    report("parameter transfer, n = 20", max(abs(a - b) for arm in new for a, b in zip(new[arm], stored[20, 0][arm])))


def numbers():
    tex, txt = build()
    same = tex == (RESULTS / "numbers.tex").read_text() and txt == (RESULTS / "summary.txt").read_text()
    report("numbers.tex and summary.txt", 0.0 if same else 1.0)


if __name__ == "__main__":
    for check in (circuits, resources, parameter_transfer, numbers, optimizer):
        check()
    print("all checks passed" if not failed else f"FAILED: {', '.join(failed)}")
    raise SystemExit(bool(failed))
