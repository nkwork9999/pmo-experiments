# Molecular optimization benchmark selection audit — 2026-08-29

## Decision

No single benchmark is simultaneously the newest, the most direct fit for the
current Graph-GA + GP-surrogate method, and the most mature submission service.
The practical choice is a two-track publication plan:

1. **Formal live-leaderboard target: SMDD-Bench.** It was released in May 2026,
   has a public leaderboard and a concrete Google Form with a stated 24–48 hour
   manual review window. The current method should be exposed as a deterministic
   optimizer tool inside an LLM agent, first for Lead Optimization and the
   Diversity subset.
2. **Direct algorithm benchmark: PMO-Dock.** Its repository was updated in
   August 2026 and its 1,000/3,000-call docking tasks are an excellent match for
   Graph GA, GP critics and diversity control. It does not currently document an
   official hosted submission form, so it is a research result target rather
   than the first formal leaderboard submission.

TDC Docking remains the quickest direct hosted submission path, but its DRD3
leaderboard visibly contains the older Graph-GA/SMILES-LSTM/GCPN/MARS/MolDQN
set. It should be treated as a compatibility submission, not evidence that the
venue is actively refreshing rankings.

## Evidence table

| Benchmark | Recent activity | Public leaderboard | Clear submission route | Fit to current method | Verdict |
|---|---|---|---|---|---|
| [SMDD-Bench](https://smddbench.com/) | Paper v2: 2026-05-24; live 2026 model table | Yes | [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfWXHpIEeUbyPLpupILjPE819zqySDITP8vSEfnE7pSjd8Auw/viewform) | Medium-high after agent-tool integration | Primary formal target |
| [PMO-Dock](https://github.com/YerevaNN/PMO-Dock) | Repository pushed 2026-08-12 | Paper/SOTA tables exist | No official hosted form found | Excellent | Primary research target; ask maintainers before claiming submission |
| [TDC Docking](https://tdcommons.ai/benchmark/docking_group/overview/) | Site and form remain online; core repo last code push 2025-07 | Yes | [TDC Docking form](https://forms.gle/HYupGaV7WDuutbr9A) | Excellent | Fast compatibility submission, maintenance caveat |
| [TOMG-Bench](https://github.com/phenixace/tomg-bench) | Repository pushed 2026-08-09 | Yes, in repository | Email/raw-file review | Medium; text-guided LogP/MR/QED | Secondary, no submission UI |
| [PMO](https://github.com/wenhao-gao/mol_opt) | Upstream contribution flow is inactive | Static tables/third-party mirrors | PR/Issue only | Excellent | Archival comparison only |

## Why SMDD-Bench can use this work

The full benchmark contains 502 tasks across pharmacophore identification,
interaction-point discovery, scaffold hopping, lead optimization and fragment
assembly. The hosted leaderboard also has a separate diversity evaluation of
20 Lead Optimization tasks × 10 submissions.

The reusable pieces are:

- Graph GA: constrained local molecular edits for Lead Optimization and
  Scaffold Hopping;
- GP ensemble: rank many cheap candidates before spending scarce Boltz/ADMET
  calls;
- diversity archive: directly optimize distinct successful outputs across the
  ten diversity rollouts;
- LLM agent: parse each task, choose hard constraints and call the optimizer as
  a tool.

The current 1,000-call implementation cannot be copied unchanged. Public
leaderboard rows use small Boltz and ADMET budgets, and a full run requires all
502 task outputs, evaluation logs and traces. The official harness requires at
least one NVIDIA GPU for agent runs. This makes SMDD-Bench a serious publication
target, not a quick CPU rerun.

## Why PMO-Dock is still worth implementing

PMO-Dock provides exactly the missing scientific stress test:

- hit generation: QED, SA and docking for PARP1, FA7, 5HT1B, BRAF and JAK2,
  3,000 calls and ten seeds;
- lead optimization: similarity, QED, SA and docking, 1,000 calls;
- specificity: target versus anti-target docking margin, 3,000 calls.

This is close to the present optimization loop and includes a genetic baseline.
The implementation can therefore produce a credible modern paper comparison
even before a hosted submission channel exists.

## Next gate

Before spending compute, contact the SMDD-Bench maintainers with one concrete
question: whether a hybrid agent whose Python tool internally runs Graph GA and
GP acquisition is eligible, provided all task files, traces and tool budgets are
reported. In parallel, open a PMO-Dock issue asking whether maintainers plan to
accept external leaderboard rows and what artifact schema they require.
