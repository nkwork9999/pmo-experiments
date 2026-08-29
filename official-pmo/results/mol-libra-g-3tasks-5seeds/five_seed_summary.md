# MolLIBRA-G five-seed summary

Complete matrix: **True**

| Method | Task | n | Local mean ± SD | Paper mean ± SD | In paper ±1 SD? | Max RSS GiB | Wall h |
|---|---|---:|---:|---:|:---:|---:|---:|
| graph_ga_paired | jnk3 | 5 | 0.2323 ± 0.1280 | 0.301 ± 0.071 | yes | 1.35 | 0.11 |
| graph_ga_paired | gsk3b | 5 | 0.4080 ± 0.0470 | 0.523 ± 0.047 | no | 1.43 | 0.08 |
| graph_ga_paired | celecoxib_rediscovery | 5 | 0.3513 ± 0.0081 | 0.424 ± 0.049 | no | 1.34 | 0.05 |
| mol_libra_g | jnk3 | 5 | 0.4725 ± 0.1871 | 0.376 ± 0.156 | yes | 2.38 | 12.37 |
| mol_libra_g | gsk3b | 5 | 0.6198 ± 0.0925 | 0.520 ± 0.056 | no | 2.28 | 12.23 |
| mol_libra_g | celecoxib_rediscovery | 5 | 0.4288 ± 0.0508 | 0.418 ± 0.029 | yes | 2.19 | 8.85 |

## Paired MolLIBRA-G minus Graph GA

- jnk3: 0.2401 ± 0.0888; wins 5/5
- gsk3b: 0.2118 ± 0.0702; wins 5/5
- celecoxib_rediscovery: 0.0776 ± 0.0519; wins 5/5

## Caveats

- graph_ga_paired is a same-initialization fairness control, not the paper's historical Graph GA implementation
- mol_libra_g is a paper-faithful independent implementation because author-omitted settings are unavailable
- wall time reconstructed from progress segments is a lower bound when a run was interrupted between log points
