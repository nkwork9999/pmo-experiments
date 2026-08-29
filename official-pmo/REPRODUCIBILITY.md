# MolLIBRA-G reproducibility ledger

This directory is a paper-faithful independent reimplementation of
**MolLIBRA-G** from arXiv:2602.07002. It is not presented as the unpublished
author implementation. Every paper-omitted choice is recorded below so that a
future author configuration can replace it without silently changing the
experiment.

## Immutable source identities

- MolLIBRA paper PDF SHA-256:
  `063cd56eb98722fcb09cbec1b7efdb221f32b36b4e5f0b24ca8da31f565597d6`
- PMO / `mol_opt` commit:
  `2da631be85af8d10a2bb43f2de76a03171166190`
- Official CLAMP commit:
  `61575cb76f4079ccdee13ac8513906af23baf047`
- Local PMO experiment repository commit at implementation start:
  `8b7cb0a0af4e692d11180417b9d9395e4782007b`
- Machine: MacBook Air (M1, 8 CPU cores, 7 GPU cores, 16 GB unified memory).
- Primary execution device: CPU. MPS is not used unless a separate parity test
  proves identical rankings and scores.

## Paper-specified settings reproduced directly

| Setting | Value |
|---|---:|
| Oracle budget `N` | 1,000 unique valid molecules |
| Initial samples `N_init` | 10 |
| Elite population `N_elite` | 30 |
| Parent pairs `N_pairs` | 10 |
| Children per pair `N_siblings` | 5 |
| Oracle batch `N_batch` | 1 |
| Retained candidate pool `N_cand` | 300 |
| Acquisition | Expected Improvement |
| GP critics | ECFP, FCFP, Avalon, Pharmacophore, MAP, BoC |
| Kernel | Tanimoto |
| CLAMP gating | Spearman rho clipped to `[0, 1]` |
| GP critic update | Predictive likelihood, paper Eq. (5) |
| Initialization source | TDC ZINC / ZINC-250K |

The main loop, surrogate fitting, adaptive critic selection and candidate
ranking follow Algorithms 3, 4 and 5. Six GPs are fitted sequentially to keep
memory bounded. Sequential fitting does not change the mathematical result.

## Paper-omitted choices used by this implementation

These choices are **assumptions**, not claims about the private author code.

### Fingerprints

All structured fingerprints are generated through `scikit-fingerprints` and
folded to 2,048 dimensions so every dense GP input remains practical on the
16 GB reference machine.

| Critic | Concrete setting |
|---|---|
| ECFP | radius 2, 2,048 bits, binary, no chirality |
| FCFP | radius 2, 2,048 bits, pharmacophoric invariants, binary |
| Avalon | 2,048 bits, binary |
| Pharmacophore | folded 2D, 2- and 3-point, 2,048 bits, binary |
| MAP | radius 2, 2,048 bits, binary, no chirality |
| BoC | counts of UTF-8/ASCII code points 0..127 in canonical SMILES |

The paper gives only fingerprint families. It does not state dimensions,
radius, chirality, count/binary mode, pharmacophore factory, or the BoC
alphabet. These settings must be replaced if the authors publish theirs.

### Gaussian processes

- BoTorch `SingleTaskGP`, one model per fingerprint.
- Constant mean, `ScaleKernel(TanimotoKernel)`, Gaussian likelihood.
- Outcomes standardized independently for each GP.
- Double precision on CPU.
- Marginal log likelihood optimized with the default BoTorch SciPy fitter,
  maximum 50 iterations.
- Predictive variance is clamped to `1e-12` for numerical stability.
- GP weights are updated in log space, which is algebraically equivalent to
  Eq. (5) but avoids underflow.

The paper does not publish the mean function, output scale, noise constraint,
priors, optimizer, iteration count, stopping tolerance, dtype, jitter, or
outcome normalization.

### CLAMP

- Official `ml-jku/clamp` code and its default public pretrained checkpoint.
- CLAMP checkpoint SHA-256:
  `fc41395199dde8b7afce18a2214537c66b46602b636f27eefb22463a1e78eb2a`.
- CLAMP hyperparameter JSON SHA-256:
  `d5430190b2848a53138865bc1335581a9730a72a4debc7953fd47dfc513d02f7`.
- OpenAI CLIP commit:
  `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`.
- CLIP ViT-B/32 SHA-256:
  `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`.
- MHNreact commit:
  `a3e0cc6fe3b8715f2e9b91352a0b66893b4aa560`.
- CPU inference, evaluation mode, batches of 128.
- Raw normalized embedding dot product from `forward_dense`; no softmax.
- A constant task text embedding and molecule scores are cached.
- Undefined or constant-input Spearman correlation is treated as zero.

The paper does not identify a checkpoint checksum or CLAMP repository commit.
The local run records both downloaded-file hashes and the repository commit.

### Graph GA generation

- The official PMO Graph GA crossover and mutation operators are used.
- Mutation rate is `0.067`, the upstream Graph GA default.
- Parents are sampled with replacement from the top 30 scored molecules with
  probabilities proportional to non-negative oracle scores plus `1e-10`.
- Ten parent pairs are sampled; each pair is reused for five sibling attempts.
- Invalid, duplicate, already-scored, and already-pooled children are removed.
- Failed child attempts are replenished up to 50 valid unique children, with a
  bounded attempt count. The number actually produced is logged.

The paper does not specify parent probabilities, mutation rate, retry policy,
canonicalization, or the precise Graph GA commit.

### Initialization and seeds

- Seeds are `0, 1, 2, 3, 4` for this study. The paper says five seeds but does
  not publish their values.
- Each seed gets one persisted manifest of ten unique canonical ZINC SMILES.
- MolLIBRA-G and the paired Graph-GA control read the same manifest.
- Python `random`, NumPy and Torch are seeded. RNG states are checkpointed.
- The upstream PMO `Oracle` constructor uses a mutable `{}` default for
  `mol_buffer`. The launcher explicitly replaces it with a fresh dictionary
  before every unit; otherwise sequential methods contaminate each other's
  budgets. A run aborts if the fresh buffer is not empty.

The paired Graph-GA control is an experimental fairness control, not the
historical Graph GA number copied into the MolLIBRA paper. It uses the same
initial ten molecules and the same 10-pair x 5-sibling generator; unlike
MolLIBRA-G it evaluates generated children directly.

## Caching and resource measurements

- Fingerprints use a bounded in-memory LRU cache.
- CLAMP molecule scores use a bounded in-memory LRU cache.
- Caching is keyed by canonical SMILES and does not alter a score or ranking.
- RSS and system swap are sampled once per second in a monitor thread. Both
  absolute swap and change relative to experiment start are stored, because
  macOS can retain substantial swap from unrelated earlier processes.
- Wall time, process CPU time, peak RSS, peak system swap, oracle count,
  call-wise Top-10 AUC and upstream PMO Top-10 AUC are written to JSON.
- A resumable checkpoint stores scored molecules in call order, candidate
  pool, GP weights, and Python/NumPy/Torch RNG states.

## Claims that this project may and may not make

Allowed after tests pass:

- "Paper-faithful independent implementation of Algorithms 3-5."
- "Uses all six stated fingerprint critics and official frozen CLAMP."
- "Runs the paper's stated 1,000-call search hyperparameters."

Not allowed without author code/configuration:

- "Bitwise reproduction of the authors' implementation."
- "The exact five author seeds were used."
- "A score difference proves the paper wrong."

Numerical reproduction is assessed against the paper's mean plus or minus one
reported standard deviation, but a miss is first treated as an implementation
or configuration discrepancy because the choices above were unpublished.
