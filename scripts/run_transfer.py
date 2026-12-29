"""Parameter transfer to larger SK instances, n = 20..28 (parameters in configs/transfer.json). Resumable.

The angles of one n = 18 instance (tradeoff.json for p <= 3, deep_n18*.jsonl for p = 4..6) are evaluated on new
instances for exact and two-bit weights. The script first checks that it reproduces the stored r of the source instance.
Each finished instance is appended to transfer.jsonl; a restart skips finished instances.
Needs a C++17 compiler and uses OpenMP when available (macOS: brew install libomp). About 2 GB of RAM at n = 28.
Usage: python scripts/run_transfer.py [--sizes 20 22] [--threads 8]
"""
import argparse
import ctypes
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from _common import RESULTS, load_config
from wqhwp.instances import sk_instance
from wqhwp.quantize import magnitudes, quantize
from wqhwp.resources import TROT, tcount

CFG = load_config("transfer.json")
SOURCE = (CFG["source"]["n"], CFG["source"]["idx"])


def load_kernel(threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    src = Path(__file__).with_name("transfer_kernel.cpp")
    tmp = tempfile.TemporaryDirectory()                   # the library stays loaded after the file is removed
    lib = str(Path(tmp.name) / "transfer_kernel.so")
    base = ["c++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src), "-o", lib]
    brew = os.environ.get("OMP_PREFIX", "/opt/homebrew/opt/libomp")
    for flags in (["-fopenmp"], ["-Xpreprocessor", "-fopenmp", f"-I{brew}/include", f"-L{brew}/lib", "-lomp"], []):
        if subprocess.run(base + flags, capture_output=True).returncode == 0:
            break
    else:
        raise RuntimeError("could not compile transfer_kernel.cpp")
    print("OpenMP on" if flags else "OpenMP not found, using one thread", flush=True)
    kernel = ctypes.CDLL(lib).qaoa_ratio
    vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    kernel.argtypes, kernel.restype = [ctypes.c_int, ctypes.c_int, vec, vec, vec, vec], ctypes.c_double
    return kernel


def source_runs():
    """{(arm, p): stored run} of the source instance, p = 1..6."""
    inst = next(i for i in json.loads((RESULTS / "tradeoff.json").read_text())["instances"]
                if (i["n"], i["idx"]) == SOURCE)
    runs = {(a, p): inst["arms"][a]["p"][str(p)] for a in CFG["arms"] for p in (1, 2, 3)}
    for path in RESULTS.glob(f"deep_n{SOURCE[0]}*.jsonl"):
        for r in map(json.loads, path.read_text().splitlines()):
            n, idx, arm, p = r["key"]
            if (n, idx) == SOURCE and arm in CFG["arms"]:
                runs[arm, p] = r
    return runs


def evaluate(kernel, runs, n, idx):
    seed = CFG["seed_base"] + 1000 * n + idx
    _, w = sk_instance(seed, n)
    mag, _ = magnitudes(w, 2)
    out = {"key": [n, idx], "seed": seed, "T_exact": TROT * len(w),
           "T_Q2": tcount([int((mag == m).sum()) for m in (1, 2, 3)], 16)[0], "r": {}}
    for arm in CFG["arms"]:
        h = quantize(arm, w)
        # on a complete graph the standard deviation of H over all bit strings is the 2-norm of its weights
        scale = np.sqrt(n / SOURCE[0]) / np.linalg.norm(h)
        out["r"][arm] = []
        for p in range(1, CFG["depth"] + 1):
            angles, stats = np.array(runs[arm, p]["angles"]), np.zeros(3)
            angles[:p] *= scale
            out["r"][arm].append(kernel(n, p, w, h, angles, stats))
            assert abs(stats[0] - 1) < 1e-8
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=CFG["sizes"])
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    kernel, runs = load_kernel(a.threads), source_runs()
    src = evaluate(kernel, runs, *SOURCE)
    err = max(abs(r - runs[arm, p + 1]["r"]) for arm in CFG["arms"] for p, r in enumerate(src["r"][arm]))
    print(f"source instance reproduced, largest difference in r: {err:.1e}", flush=True)
    assert err < 1e-9
    path = RESULTS / CFG["output"]
    done = {tuple(json.loads(s)["key"]) for s in path.read_text().splitlines()} if path.exists() else set()
    for n in a.sizes:
        for idx in range(CFG["count"]):
            if (n, idx) in done:
                continue
            t0 = time.time()
            row = evaluate(kernel, runs, n, idx)
            with path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"n={n} idx={idx} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
