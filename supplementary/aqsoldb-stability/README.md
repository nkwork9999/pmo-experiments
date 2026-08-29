# AqSolDB MolLIBRA-G stability supplement

This directory freezes the compact, machine-readable outputs used by
`articles/02_mollibra_aqsoldb_stability.md`.

- `summary_seeds_0_4.*`: completed diversity-aware MolLIBRA-G runs, five seeds,
  1,000 unique oracle calls per seed.
- `summary_seed0.*`: completed stable-v1 diagnostic run, seed 0, 1,000 calls.
- `final_diverse_archive_seed0.json`: the separate score-aware output archive.
- `STABILITY_PLAN.md`: intervention definitions and predeclared decision gates.

The stable-v1 result is intentionally labelled seed-0 diagnostic evidence. It
must not be described as a five-seed stability result until seeds 1–4 are run.
