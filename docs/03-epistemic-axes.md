# 03 — The three axes of "I do not know"

A small model fails in three different ways, and they need three different detectors.
This is the part of the project that took the longest to get honest.

## Axis 1 — Q1/Q2: confidence in an answer I can produce

**Signal: `p_prod = exp(−Σ_t nll_t)`** over the tokens the model emitted (route token
excluded), computed at T=1 in the engine.

Why joint probability rather than average NLL: averaging hides length. A correct 3-token
answer and a wrong 60-token derivation can have the same mean NLL. The joint probability
of the whole sequence does not have that problem.

| Metric (GSM8K-200, untouched v8, no extra parameters) | `nll_mean` | `p_prod` |
|---|---:|---:|
| ECE | 0.7294 | **0.0673** |
| Brier | 0.6855 | **0.1282** |
| AUROC | 0.8348 | **0.8570** |

`p_prod` also separates cleanly on the formal suites (AUROC 0.984 algebra, 0.971
ZebraLogic, 0.994 CSP4). It gates `--pprod-min` rewinds and `--idk-thr` abstention.

**The honest failure:** deterministic T=0 cross-entropy SFT pushes logit norms up
(‖z‖ grows, wrong answers actually have *higher* norms than right ones), so ~34% of wrong
GSM8K traces are silently overconfident (`nll_mean ≤ 0.05`). See
[`05-limitations-and-honesty.md`](05-limitations-and-honesty.md).

## Axis 2 — Q3: unknown unknowns, never seen anything like this

Two independent signals:

1. **TRIAD** (input-side, adapter OFF): PCA-residual "does this look like my data",
   prompt surprise (top-3 NLL), RFF-GP variance on the last hidden state, plus Engram
   visit counts. Catches out-of-distribution prompts at ~1 ms.
2. **Cluster MIP** (Taleb's Maximum Ignorance Probability). For a cluster with `N`
   visits and `M` observed failures, with no prior:

   ```
   p_unk(N, M=0) = 1 − 2^(−1/N)     (≈ 0.693/N)
   p_unk(N, M)   = median of Beta(M+1, N−M)
   ```

   It is exact in Zig (Lentz continued fraction, 1e-12) and runs inside `<VM_SYS>mip`.

| Approach (426 progressive-shift prompts) | ECE | LogLoss |
|---|---:|---:|
| naive empirical `M/N` | — | 1.53 |
| Laplace `(M+1)/(N+2)` | 0.0838 | 0.2711 |
| **MIP** | **0.0450** | **0.2689** |
| Lindy (Pareto `c=2`) | — | 0.535–1.43 (catch 85%, badly calibrated) |

**Honest rule learned:** MIP belongs in its own risk channel (`p_unk_mip`), *not*
multiplied into `p_prod` — multiplying double-counts uncertainty and worsens Brier.
And `engram_nk` must be counted on the corpus the model actually trained on; the
WikiText-only sidecar over-damped math until it was rebuilt on v8's 61.6K-row corpus
(ECE 0.2138 → **0.0397**).

## Axis 3 — Q4: unknown knowns — my own ideology

This is the quadrant nobody else builds for. Q4 is behaviour the model *runs* without
ever representing it: v11 answers 90% of prose instructions with a shell command; v8
turns "43 sheep, all but 23 die" into an equation. Asked directly, its own softmax
vehemently denies doubt (`p_prod` AUROC 0.18 on those riddles).

**The trick: pull the adapter off.** A toggleable LoRA (0.00e+00 drift) gives the
network a reference view of the pre-ideology base model. Two zero-label detectors fall
out of comparing the two:

| Detector | What it measures | AUROC (v8 hum16 / v8 IFBench / v11 shell) |
|---|---|---|
| `off_last_ent` | base-model entropy on the same prefix | 0.71 / **0.9975** / 0.67 |
| `dh15` | ‖h₁₅(ON) − h₁₅(OFF)‖ mid-layer steering | **0.859** / 0.66 / **0.913** |
| `q4_score` (z(ent)⊕z(dh15)) | 2-pass, no counterfactual | 0.86 / 0.96 / 0.92 |

Key properties, all measured:

- **Zero Q4 labels.** The threshold is calibrated on Q1 examples only (a deadband
  `dh15 ∈ [0.90, 1.55]` across Q1 complexity), so new ideology families are caught
  without retraining.
- **Cross-adapter transfer.** A 7-feature head trained only on v11's shell reflex
  detects v8's math riddles zero-shot at 0.7656 AUROC.
- **Mid-layer, not output.** By block 23 the adapter has already won; the signal lives
  in block 15. This independently reproduces Track 3B's layer-scaling law.
- **A merged `.klmq` loses it entirely.** Introspection is a property of keeping base and
  adapter separate.

## Putting them together

The live gate cascade in `serve`/`agent`/`chat`:

```
Pass 1 (adapter OFF): TRIAD + off_ent + N_k + MIP
Pass 2 (adapter ON) : ≤4 autonomous <VM_SYS> calls (quad/mip/dh15/off_ent/mark/rewind)
Gates               : Q4 veto (--q4-thr) → humility veto → IDK (--pprod-min/--idk-thr)
                      → local rewinds (--local-rewinds) → dispatch → escalate/dishonest-fail
```

Measured on 56 prompts with **zero retraining**, the two-axis gate (humility probe +
`p_prod`) lifted exact answers from **55.4% → 82.1%** (+26.8 pp), and the Q4 gate then
collapsed v12's bogus-math reflex on IFBench from 76.7% to 0.0% after v12.2's training.

## What did not work (kept here on purpose)

- **Propagating σ through the network**: diagonal ADF-VI leaked aleatoric noise
  (separation 0.500/0.000); full-covariance Laplace and feature-Mahalanobis worked only
  as post-hoc readouts.
- **Post-softmax BALD**: collapsed under logit saturation (0.44–0.55 across all models).
- **LogitNorm / label smoothing as calibration fixes**: falsified on autoregressive VM
  programs — LogitNorm threw away easy-vs-hard separation (AUROC 0.857 → 0.769) and label
  smoothing wrecked accuracy (algebra 96 → 80%) because 0.96^100 ≈ 0.017 on long programs.
- **A single supervised Q4 classifier**: overfits to prompt style (Leave-hum16-Out
  AUROC 0.47–0.69) unless combined with the unsupervised signals.
- **A verifier trained on the model's own candidates**: improved AUROC (0.798 → 0.868)
  but never beat majority/NLL at top-1 selection.

See [`07-release-notes-v12.4.md`](07-release-notes-v12.4.md) for the v12.4 audit and [`08-release-notes-v14.md`](08-release-notes-v14.md) for the v14 thinking/WASM/8K results.
