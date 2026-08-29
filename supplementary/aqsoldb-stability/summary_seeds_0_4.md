# Diversity-aware MolLIBRA-G — seeds 0–4

Complete: **True**

All runs use the same frozen AqSolDB oracle, the same initial ten molecules, 0–1 utility, full AD gate, CLAMP off, diversity lambda `0.15`, and 1,000 oracle calls.

| Seed | Top-10 AUC | Top-10 mean | Diversity | AD-in top10 | Wall (min) | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.8337 | 0.8983 | 0.0986 | 100.0% | 88.4 | 1.02 |
| 1 | 0.7977 | 0.8711 | 0.5414 | 100.0% | 62.3 | 0.96 |
| 2 | 0.8432 | 0.8952 | 0.6109 | 100.0% | 140.0 | 1.02 |
| 3 | 0.7752 | 0.8199 | 0.3633 | 100.0% | 172.8 | 0.77 |
| 4 | 0.7371 | 0.7982 | 0.4103 | 100.0% | 85.1 | 1.04 |

## Aggregate

- Top-10 AUC: `0.7974 ± 0.0434`
- Top-10 mean: `0.8566 ± 0.0453`
- Top-10 diversity: `0.4049 ± 0.1979`

The no-diversity, CLAMP-off comparator currently has only seed 0. Its difference is descriptive and is not a paired five-seed significance test.
