"""Optimum preservation: is an original optimum still a ground state of the quantized Hamiltonian?

Uses the instances of a trade-off run (run_tradeoff.py with the same config first) and relates the answer to
P_ret = P_opt(arm) / P_opt(EXACT) at p = 3. Output: results/preservation_<trade-off output name>. About 15 s.
Usage: python scripts/run_preservation.py [tradeoff.json | tradeoff_regular3.json]
"""
import json
import sys

import numpy as np

from _common import RESULTS, write_result
from wqhwp.instances import INSTANCES, spins, energy, preservation
from wqhwp.quantize import quantize
import run_tradeoff as TR


def main(cfg_name="tradeoff.json"):
    c = TR.cfg(cfg_name)
    tr = json.loads((RESULTS / c["output"]).read_text())
    arms = [a for a in c["arms"] if a != "EXACT"]
    rows = []
    for r in tr["instances"]:
        n, idx = r["n"], r["idx"]
        edges, w = INSTANCES[c["family_key"]](r["seed"], n)
        Z = spins(n)
        half = 1 << (n - 1)
        E = energy(Z, edges, w)[:half]
        iopt = int(np.argmin(E))
        for a in arms:
            q = quantize(a, w)
            assert abs(float(np.linalg.norm(w - q) / np.linalg.norm(w)) - r["arms"][a]["eps"]) < 1e-12
            rank, ties, ok = preservation(E, energy(Z, edges, q)[:half], iopt)
            rows.append({"n": n, "idx": idx, "arm": a, "rank": rank, "ties": ties, "preserved": ok,
                         "P_ret": r["arms"][a]["p"]["3"]["P_opt"] / r["arms"]["EXACT"]["p"]["3"]["P_opt"]})

    def summ(R):
        P = [x["P_ret"] for x in R if x["preserved"]]
        N = [x["P_ret"] for x in R if not x["preserved"]]
        return {"n_rows": len(R), "n_preserved": len(P), "n_not": len(N),
                "median_P_ret_preserved": float(np.median(P)) if P else None,
                "median_P_ret_not": float(np.median(N)) if N else None}

    write_result("preservation_" + c["output"], __file__, cfg_name,
                 {"pooled": summ(rows), "by_arm": {a: summ([x for x in rows if x["arm"] == a]) for a in arms},
                  "rows": rows})


if __name__ == "__main__":
    main(*sys.argv[1:])
