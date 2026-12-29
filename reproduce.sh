#!/usr/bin/env bash
# ./reproduce.sh          tables, numbers and figures of the paper from the stored results (~10 s)
# ./reproduce.sh check    recompute a sample of every experiment and compare it with the stored results (~1 min)
# ./reproduce.sh all      rerun every experiment into results_new/ (about a day on a laptop; WORKERS=8 by default)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
W=${WORKERS:-8}
export OMP_NUM_THREADS=1        # one BLAS thread per worker; run_transfer.py sets its own thread count

case "${1:-paper}" in
  paper) ;;
  check) exec "$PY" scripts/quick_check.py ;;
  all)
    export RESULTS_DIR="$PWD/results_new"
    mkdir -p "$RESULTS_DIR"
    $PY scripts/verify_circuits.py
    $PY scripts/run_resources.py
    for config in tradeoff.json tradeoff_regular3.json; do
      $PY scripts/run_tradeoff.py --config "$config" --workers "$W"
      $PY scripts/run_preservation.py "$config"
    done
    $PY scripts/run_noise.py --workers "$W"
    $PY scripts/run_extended.py all --workers "$W"
    $PY scripts/run_transfer.py ;;
  *) sed -n '2,4p' "$0"; exit 1 ;;
esac
$PY scripts/make_numbers.py
$PY figures/fig_workflow.py
$PY figures/fig_budget.py
