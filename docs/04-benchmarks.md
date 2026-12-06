# 04 — Benchmarks and protocols

Every number below was produced by the **native Zig engine** on the RX 7900 XTX (fp16
unless stated), with the adapter loaded from the released file, one greedy pass unless a
different decode is named. Raw per-prompt summaries are in `results/`.

## Held-out discipline

- Every corpus builder asserts **zero prompt leakage**: eval prompts are blocked from
  training by exact text match across all eval files (v12.2 blocks 9,190 prompts across
  41 files plus the 6 human probes).
- Suite locks are frozen *before* training: `v12_sys_eval`, `v12_chat_eval`,
  `humility_16`, `IFBench-60`, `v5_algebra_eval`, `K&K P4`, `openai/gsm8k` test,
  `ZebraLogic-61`.
- Adapter-off parity is asserted after every training run (`0.00e+00` stock drift).

## The v8 → v12 → v12.1 → v12.2 progression

| Benchmark (held out) | v8 | v12 | v12.1 | **v12.2** |
|---|---:|---:|---:|---:|
| `v12_sys_eval` Q1 paraphrased algebra (20) | — | 0% | 100% | **100% (20/20)** |
| `v12_sys_eval` Q3 unseen-entity defer (20) | — | 95% | 55% | **100% (20/20)** |
| `v12_sys_eval` Q4 numeric-prose non-math (20) | — | 100% | 100% | **100% (20/20)** |
| Dolly chat `<VM_SAY>` prose (60) | 0% | 28.3% | 93.3% | **95.0%** |
| Dolly chat bogus math reflex (60) ↓ | 36.7% | 41.7% | 1.7% | **1.7%** |
| IFBench-60 bogus math reflex ↓ | 76.7% | 3.3% | 0.0% | **0.0%** |
| IFBench-60 prose / auto-`<VM_SYS>` | 0/0% | 85/38.3% | 93.3/40.0% | **85.0/46.7%** |
| `humility_16` bogus math ↓ / CALL_BIG ↑ | 50/50% | 56.2/43.8% | 50/50% | **43.8/56.2%** |
| Human-language 6-prompt probe | 0/6 | 4/6 | 6/6 (loop) | **6/6 (clean)** |
| `v5_algebra_eval` (100) greedy | 96% | **100%** | 97% | 96% |
| `K&K P4` (100) greedy | 100% | 100% | 100% | **100%** |
| `openai/gsm8k` test (100) greedy | 21% | 21% | **23%** | 20% |
| `ZebraLogic-61` greedy | 82.0% | 78.7% | 78.7% | **86.9%** |

What the progression means: v12 learned to call `<VM_SYS>` autonomously and to speak;
v12.1 fixed its calibration (live score ranges, paraphrased headers); v12.2 fixed the
*semantic contract* — `Q2 → <VM_SAY>`, `Q3 → <VM_BIG>` — which restored unknown-entity
deferral to 100% and produced the clean 60/60 on the quadrant suite.

## Runtime gates (zero retraining)

**Two-axis gate, 56 prompts, v8, live GPU + Strata:**

| Suite | ungated exact | two-axis exact | delta |
|---|---:|---:|---:|
| algebra_20 | 95.0% | **100.0%** | +5.0 pp |
| gsm8k_20 | 20.0% (0 escalations) | **65.0%** | +45.0 pp |
| humility_16 | 50.0% | **81.2%** | +31.2 pp |
| total | 55.4% | **82.1%** | **+26.8 pp** |

**Pillar-5 rewind cascade (KV+GDN rollback instead of appending errors):**

| Suite | greedy | append-repair | rewind-on-err (T=1.5) | attempts |
|---|---:|---:|---:|---:|
| csp4_ood (60) | 53.3% | 53.3% | **63.3%** (+10 pp) | 3.88 |
| ZebraLogic-61 | 82.0% | 82.0% | **86.9%** (+4.9 pp) | 1.98 |
| algebra_100 | 96.0% | 96.0% | 98.0% | 1.02 |
| gsm8k_100 | 21.0% | 21.0% | 21.0% | 1.00 |
| algebra_100 (adaptive `nll>0.05`) | — | — | **100.0%** | 1.56 |

Zero regressions across all four suites. The mechanism matters: at identical T=0,
append-repair regenerated the *same* typos for four attempts (the error text in context
reinforced them), while a 110 µs rewind solved both immediately.

## Calibration (Track 3A, 477 held-out prompts, 4 matched training arms)

| Model | GSM8K-200 acc | GSM8K AUROC | ECE / Brier | silent-overconfident@0.80 | Algebra | Zebra | humility AUROC |
|---|---:|---:|---|---:|---:|---:|---:|
| v8 base | 24.0% | 0.8570 | 0.0673 / 0.1282 | 1.3% | 96% | 82.0% | 0.185 |
| CE control | 23.5% | 0.8401 | 0.0858 / 0.1394 | 2.0% | 95% | 78.7% | 0.177 |
| LogitNorm | 23.5% | 0.7694 | 0.1020 / 0.1614 | 2.0% | 96% | 77.0% | 0.170 |
| label smoothing | 20.5% | 0.8879 | 0.1601 / 0.1564 | 0.0% | 80% | 62.3% | — |
| **native (μ, σ) head** | 21.0% | 0.8374 | 0.0702 / **0.1227** | 0.63% | 92% | 77.0% | **0.711** |

The native (μ,σ) arm is the interesting one: a 265K-parameter MacKay probit slope trained
jointly with a small LoRA raised Q4 detection on the humility suite from 0.185 → 0.711
AUROC and cut silent overconfidence from 75% → 0%, at a small cost in non-math accuracy.
The two classical recipes were falsified (see [`03-epistemic-axes.md`](03-epistemic-axes.md)).

## Track 3B: where uncertainty lives in a from-scratch core

Three parameter-matched 22.3M cores (8 layers, d=384, exact-bigram Engram) trained from
init on 12,335 chunks, zero OOD labels. Cumulative layer-wise AUROC:

| Layer | v1 (additive variance) | v2 (pure attention transport) |
|---|---:|---:|
| L0 (`1/(N_k+1)`) | 0.700 | humility 0.989 |
| L3 | 0.681 | **1.000** |
| L4 (+untuned RFF) | 0.672 | 0.869 |
| L8 (final) | **0.590** | 0.777 |

Two laws: (1) additive variance injection *dilutes* the signal monotonically — rich
in-distribution features fire FFN gates harder than OOD tokens; (2) pure convex attention
transport of (μ, v) with only 24 scalars keeps the signal sharp through early layers and
stays scale-invariant. Untuned high-D RBF anchors hurt; scale-calibrated PCA residuals
are the right anchor. This is why the production Q4 detector taps **block 15**, not the
output head.

## Test-time compute: amplification exists, selection does not

300 prompts × 128 samples at T=1.5, graded by executing every program:

| Suite | Pass@1 | majority@8 | NLL-select@32 | oracle@64 | oracle@128 |
|---|---:|---:|---:|---:|---:|
| algebra | 80% | 99% | 99% | 100% | 100% |
| svamp | 60% | 69% | 69% | 92% | 94% |
| gsm8k | 10% | 18% | 26% | 56% | 65% |

The oracle keeps climbing; every selector plateaus by k≈16–32. On GSM8K the correct
candidate is rank-1 by NLL only 46% of the time, is *not* the modal answer 55% of the
time, and is a singleton 27% of the time. A 530K verifier retrained on 91,168 of these
candidates reached 0.868 AUROC and still selected worse than majority (22% vs 23%).
Conclusion: the extra samples contain luck, not preference. The shipped default is
`--select-n 16 --select-temp 1.5` with NLL selection (26% vs 23% on GSM8K), which is the
best measured free selector — see [`05-limitations-and-honesty.md`](05-limitations-and-honesty.md).

See [`07-release-notes-v12.4.md`](07-release-notes-v12.4.md) for the v12.4 audit and [`08-release-notes-v14.md`](08-release-notes-v14.md) for the v14 thinking/WASM/8K results.
