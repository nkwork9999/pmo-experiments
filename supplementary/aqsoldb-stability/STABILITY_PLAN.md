# MolLIBRA-G output-stability plan

## Why this variant exists

The completed `experiments_diversity` run must remain immutable.  Its five-seed
official score-ranked Top-10 diversity spans `0.0986–0.6109`, even though mean
AUC is `0.7974 ± 0.0434`.  The failure mode is therefore seed-dependent output
collapse, not simply low mean objective value.

The current diversity runner regularizes ordering only with candidate-pool
isolation and distance from candidates already selected in that iteration.  It
does not protect the final Top-10, does not compare candidates with prior
high-score modes, keeps lambda fixed at `0.15`, and leaves the upstream GP
weight update free to become effectively irreversible.

## Stable v1 interventions

All changes live in `run_stability.py` and write only to
`experiments_stability`; existing configurations, checkpoints and results are
not overwritten.

1. **Diverse archive:** build a score-first archive from the best 100 observed
   molecules, preferring minimum Tanimoto distance `0.35`. Candidate novelty is
   50% distance from this archive, 25% pool isolation and 25% distance from the
   current selected batch.
2. **Late diversity schedule:** lambda moves quadratically from `0.10` to
   `0.35`. This preserves early exploitation and applies the strongest pressure
   near the late-collapse period.
3. **Recoverable GP mixture:** after each upstream Bayesian weight update,
   temperature `1.5` and per-critic probability floor `0.025` are applied. With
   six critics, at least 15% total probability remains outside a collapsed
   critic.
4. **Separate final output archive:** official PMO score-ranked Top-10 and AUC
   remain untouched. A score-aware diverse Top-10 is emitted separately so an
   application can choose stable outputs without silently changing benchmark
   scoring.

CLAMP remains disabled in this variant to isolate stability changes against the
completed no-CLAMP diversity baseline. CLAMP should be tested in a separate
ablation rather than confounded with three simultaneous stability changes.

## Evaluation contract

- Start with seed 0, 12 calls, GP maxiter 1 smoke. The ten fixed initial
  molecules plus two optimizer decisions exercise every new integration hook.
- Then run seed 0 for 1,000 calls only if tests and smoke pass.
- Do not claim stability from seed 0; the formal decision requires seeds 0–4
  using the same initial ten molecules and frozen AqSolDB oracle.
- Primary gate: every seed's **official** score-ranked Top-10 diversity is at
  least `0.35`.
- Quality gate: mean Top-10 AUC must not materially decrease versus stable
  diversity v1 (`0.7974 ± 0.0434`); paired seeds and confidence intervals are
  required before choosing a final tolerance.
- Diagnostic gates: no `>0.999` early persistent GP collapse; archive Top-10
  diversity at least `0.35`; 1,000 unique canonical oracle calls; full-AD output
  contract preserved.

The final archive is an application output diagnostic. It must not be reported
as the official PMO Top-10 or used to alter the oracle-call AUC retrospectively.

## Smoke-test record

The final frozen runner passed all 18 project tests and completed the 12-call
seed-0 smoke in 35.1 seconds with 0.47 GiB peak RSS. The official score-ranked
Top-10 had AUC `0.3307`, mean score `0.6614`, and diversity `0.8425`; the
separate stability archive had mean score `0.6501` and diversity `0.8621`.
Maximum GP critic weight was `0.2281`, and the persistent-collapse diagnostic
was false. These values verify integration only, not benchmark quality.

The first sandboxed smoke attempt failed before optimization because macOS swap
telemetry was unavailable to `psutil`. A 30-call diagnostic attempt was then
interrupted while diagnosing unexpectedly slow GP garbage collection. Both
directories are preserved with `.incomplete-*` names. The accepted 12-call
smoke ran with resource telemetry enabled and has `status=complete` plus 12
unique oracle ledger records.
