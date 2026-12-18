# Release notes — v15.1 (2026-12-08)

The agentic-editing + long-context release. No new base model, no new ISA tokens, no tokenizer
change: the same KLM-1.6 99M hybrid (24 layers = 18 GDN-2 + 6 GQA, d=512) with ISA v8 (152 VM
tokens, `VOCAB_ROWS = 4352`), retrained warm from `v15-agentic` on repo-disjoint SWE data with
ABF θ=1e7 + log(t) scaling to a native 128K context, plus three new bolt-on modules. The cost is
visible in one suite: the transcendental WASM families were diluted to 0.34% of the corpus and
dipped (see Honest residuals).

## Training

Warm-started from `v15-agentic` (the Dec 8 smoke precursor: LoRA + SessionNgramHint, 3.72M
tokens in 15.9 min). Corpus: 17,275 items / 81.34M tokens, max_len 131,072, repo-disjoint by
construction — 851 train repos, 47 dev repos, **0 repo overlap**, 145 SWE-bench rows excluded.

| Bucket | items | tokens |
|---|---:|---:|
| v14 replay | 8,933 | 17.50M |
| scale_med | 1,600 | 16.18M |
| ost_med | 1,200 | 11.00M |
| nemotron_tc | 3,600 | 6.14M |
| nemotron_ka | 1,200 | 4.49M |
| ost/scale long+ultra+mega | ~534 | ~13.7M |
| niah_train | 208 | 7.31M |

Positional: **ABF θ=1e7 + log(t)** query scaling (`1 + 0.1·ln(max(1, (pos+1)/2048))`), served as
`--rope abf1e7`. Trained 6.99 h on the RX 7900 XTX at 3,233 tok/s, 0 skipped steps (zero-NaN/OOM
per-step guard). Adapter is the usual rank-32 LoRA, 7.55M params, fp32 in the exact `klm-vm`
schema; the new bolt-ons ship fp16.

## New bolt-ons

- **SessionNgramHintBoltOn** (525K params, 1.05 MB) — `--hint`. A session-scoped n-gram hint
  module fused into the LM-head CE during training; GPU miss-parity against the reference path
  is exactly `0.00e+00` (see `dlsa-bench` output in `results/v15_1_live_eval_report.json`).
- **KlmMtpBoltOn, detached** (2.23M params, 4.47 MB) — trains strictly on frozen
  `h_for_lm.detach()`, so it costs 0.0000 BPB on the t+1 stream. After the 400-step warmup on
  the frozen v15.1 stack, MTP-2 edit acceptance on the repo-disjoint dev set rose
  39.03% → 52.20% (MTP-3: 34.79% → 44.32%); tool and assistant streams rose similarly
  (`results/mtp_warmup_report.json`).
- **6-layer D-LSA router** (149,088 params, 300 KB) — `--dlsa`, `--dlsa-budget` (eval: 2048,
  with 1024 local + 128 sink). Distilled sparse-attention routing over 16K-token KV blocks;
  distillation report in `results/dlsa_distill_report.json`.

## Context: 128K native, 256K probed

128K training runs pure-GPU in 14.02 GiB; 256K full-BPTT exists via pinned CPU offload
(9.38 GiB, ~899 tok/s probe) — the shipped config targets 128K.

Needle recovery (exact value %, dev NIAH; **n = 6/6/4/4** per length — indicative, not proof)
before → after the overnight run: 8K 83.3 → 100, 32K 66.7 → 100, 64K 75.0 → 100, 128K 25.0 → 100.

`klm-vm dlsa-bench` (dense vs D-LSA@2K budget, GPU):

| Context | Dense | D-LSA@2K | Speedup |
|---|---:|---:|---:|
| 4K | 249.8 tok/s | 281.2 tok/s | 1.13× |
| 32K | 75.7 tok/s | 248.8 tok/s | 3.29× |
| 64K | 37.9 tok/s | 237.9 tok/s | 6.28× |
| 128K | 18.3 tok/s | 177.8 tok/s | 9.70× |
| 256K | 7.8 tok/s | 171.8 tok/s | 22.01× |

## Edit quality (repo-disjoint dev, 120 items)

Warm start (v15-agentic) → v15.1, hint on (hint off is within noise of hint on post-training —
most of the gain landed in the adapter itself):

| Stream | BPB before → after | top-1 before → after |
|---|---|---|
| edit | 0.6189 → **0.3613** | 80.55% → **87.93%** |
| tool | 0.7159 → **0.4035** | 79.15% → **87.07%** |
| assistant | 0.8323 → **0.5373** | 72.78% → **80.79%** |

## Live suite (native Zig GPU, greedy)

| Suite | v14 | **v15.1** |
|---|---:|---:|
| `v14_think_wasm_eval` (60 unseen ISA v8) | 73.3% (44/60) | **58.3% (35/60)** — see residuals |
| GSM8K-100 | 16% greedy (18% select-16) | **19%** |
| algebra-100 | 81.0% | **92.0%** |
| ZebraLogic-61 | 80.3% | 77.0% |
| `v12_sys_eval` Q1 algebra (20) | 20/20 | **20/20** |
| `v12_chat_eval` bogus math/WASM (60) | 3.3% | 5.0% |

Think behaviour carried over unchanged: 50% of `v14_think_wasm_eval` prompts used `<VM_THINK>`
(mean 38.9 think tokens), and the identical 58.3% without `--hint`/`--self-spec` + triad
(`results/v14_eval_nohint_triad.json`) shows the dip is in the adapter, not the serving config.
The suites the original v15.1 report did not run were filled in afterwards on the same
checkout and serve config (raw summaries in `results/`):

| Suite | v14 | v15.1 |
|---|---:|---:|
| `v13_wasm_eval` (120 unseen ISA v7) | 96.7% | 91.7% (110/120) |
| IFBench-300 (loose / strict) | 12.3% | 19.0% / 14.7% |
| BFCL v4 `multiple` (200, official AST) | 7.0% | 0.0% (0 calls emitted) |
| BFCL v4 `irrelevance` (240) | 83.8% | 100% (degenerate: no calls to be irrelevant with) |
| MATH-500 (single sample; v14 was n=16 majority) | 4.0% | 1.8% |

## Engine

`bin/klm-vm-linux-x86_64` rebuilt for this release: merged-LoRA fast path, `--self-spec`
copy-span self-speculation (`--spec-k 3`), `--hint`, `--dlsa`/`--dlsa-budget`, `--rope abf1e7`,
Tier-2 RepoMem (`--repo`, BM25 over served files), `--principal-file`. The wasm3 policies from
v14 ship unchanged and remain loadable via `--policy`; the live eval above ran policy-free
(`policy_active = 0` throughout).

## Honest residuals

1. **Transcendental regression.** `V14_TRANS_POW` (464 rows) + `V14_TRANS_TRIG` (434 rows) were
   only 0.34% of the 81.34M-token corpus: pow 77.8% → 33.3%, trig 40% → 30.0% on
   `v14_think_wasm_eval` (popcnt held at 85%, exp at 100%). The recorded ~5-minute lr=2e-5
   micro-polish upsampling `V14_TRANS_*`/`V14_BIT_*`/PRINCIPAL 20× was tried on 2026-12-14 in
   two variants and both were worse (48.3% and 38.3%); the families it trained on did not
   improve either. NO-GO — see `plan5` note `klm-plan5-v15.1.1-polish-nogo-2026-12-14.md`.
2. **No native tool calls in the BFCL harness.** v15.1 emitted 0/200 calls in `multiple`, so the
   100% `irrelevance` score is degenerate rather than an improvement over v14's 83.8%.
3. **Small-n long-context claims.** NIAH is n=4–6 per length; treat "100% at 128K" as a smoke
   signal that the ABF scaling + D-LSA path holds together, not a measured capability.
4. **256K is bench/offload territory.** Native training stops at 128K; the 256K numbers are the
   D-LSA routing bench and the CPU-offload probe.
5. **Chat guard slipped slightly** (bogus math/WASM 3.3% → 5.0% on the 60-prompt chat suite) —
   the price of an edit-specialised mix with less chat replay than v14.
