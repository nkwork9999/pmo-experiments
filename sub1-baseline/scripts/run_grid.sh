#!/usr/bin/env bash
# Run one method x oracle x seed per process. Existing summaries are reused by
# run_one, and a failed unit is logged without stopping the remaining grid.
set -u

cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

BUDGET="${1:-1000}"
SEEDS="${2:-0 1 2 3 4 5 6 7 8 9}"
METHODS="${3:-screening graph_ga smiles_ga gpbo sp_ga}"
ORACLES="qed drd2 gsk3b jnk3 celecoxib_rediscovery"

for oracle in $ORACLES; do
  for method in $METHODS; do
    for seed in $SEEDS; do
      summary="results/$method/$oracle/seed$seed/budget$BUDGET/summary.json"
      if [ -s "$summary" ]; then
        echo "[$(date +%H:%M:%S)] skip  $method $oracle seed$seed budget$BUDGET" | tee -a logs/grid.log
        continue
      fi
      echo "[$(date +%H:%M:%S)] start $method $oracle seed$seed budget$BUDGET" | tee -a logs/grid.log
      if .venv/bin/python -m pmo_benchmark.run \
          --methods "$method" --oracles "$oracle" \
          --seeds "$seed" --budgets "$BUDGET" >> logs/grid.log 2>&1; then
        echo "[$(date +%H:%M:%S)] ok    $method $oracle seed$seed" | tee -a logs/grid.log
      else
        echo "[$(date +%H:%M:%S)] FAIL  $method $oracle seed$seed" | tee -a logs/grid.log
      fi
    done
  done
done

echo "done. failures:" | tee -a logs/grid.log
grep -c "FAIL" logs/grid.log | tee -a logs/grid.log
