# 05 — Limitations, in plain terms

This file exists so the model card cannot oversell. Each item is a measured failure, not
a caveat.

## 1. Long-form prose and repeated lists still break

Short factual prose is good ("Gravity is the force that pulls objects toward the Earth").
But `<VM_LOCAL>` (stock base model, adapter off) asked *"The capital of Paris is"* emits
a numbered list — `1. Paris, 2. Paris, …` — until the token clamp. Two causes: the base
model's completion prior, and the absence of any repetition control in the local decode
path. It is a decoding hygiene bug, not a calibration bug, and it is the first item on the
next-version list (no-repeat n-gram + a list-repeat stop rule + a few hundred factual
`<VM_SAY>` rows).

## 2. It does not know what it is (yet)

Ask the model about its own VM and it classifies the question as Q3 (novel text),
escalates to `<VM_BIG>`, and the big model — which has never heard of plan5 — confidently
denies having a VM. Fixing it needs capability facts trained into the adapter (pillar 6
in [`01-intention-and-pillars.md`](01-intention-and-pillars.md)), plus a short system
preamble on every escalation so a big model answers in the right frame.

## 3. The oracle gap is not harvestable by a reranker

At T=1.5 the model can produce a correct GSM8K answer within 64 samples 56% of the time,
but the best selector finds it 26% of the time. The reason is measured, not mysterious:
the correct sample is usually one draw out of 64, not the modal answer (55%), and the
model does not assign it higher likelihood than its wrong favourites (NLL rank-1 only
46%). Three selector families — majority, NLL, and a verifier trained on 91k of these
candidates — all plateau at 22–26%. Converting the gap requires a judge at least as
capable as the model, or training the model to prefer what it occasionally gets right.

## 4. GSM8K is ~20–25%, and that is the prose-to-program ceiling

The solver is not the bottleneck: 100% of v12.2's GSM8K traces execute (`vm_ok = 1`),
but the equations are sometimes wrong. That is a natural-language reading problem in a
99M model, not an arithmetic one.

## 5. Q4 introspection requires the adapter to stay separate

Every Q4 detector depends on comparing adapter-ON with adapter-OFF. A permanently merged
or baked `.klmq` weight file removes that comparison and loses the entire ideology axis.
This is why the release ships base + LoRA rather than a merged model — and why the phone
lineage's baked Q8 files are not carried forward.

## 6. Confidence is sharpened away by T=0 SFT

Deterministic cross-entropy training pushes logit norms up; wrong answers have *higher*
norms than right ones (640.7 vs 621.0 on GSM8K). 34% of wrong GSM8K traces are silently
overconfident. `p_prod` mitigates this (ECE 0.067 vs 0.729 for mean NLL) but does not
remove it. The honest fixes are calibration-aware training, or the native (μ,σ) pathway
for a future from-scratch core — not another post-hoc head.

## 7. MIP is only as good as its corpus

`engram_nk` counted on WikiText over-damped mathematics (ECE 0.047 → 0.214). Rebuilt on
the adapter's own 61.6K-row training corpus it improved on every metric (ECE 0.0397,
−16.2%). Novelty is relative to what the counter saw; a sidecar from another corpus is a
liar.

## 8. Engineering ceilings

- `serve` handles one request at a time (no request queue yet).
- Context is 4K in the release command and 16K in the engine; the 128K experiments were
  never folded into the v12 lineage.
- Sampling with `--select-n 16` costs ~16 forward passes per request (batched on GPU;
  on CPU the default falls back to one pass).
- The Android/mobile lineage is preserved in git history but not maintained here while
  the desktop epistemic work is in flight.

## 9. What is *not* a limitation, to be fair

- Routing is genuinely learned: v12.2 answers prose in prose, escalates fictional
  entities 20/20, and audits itself with `<VM_SYS>` on 28/60 IFBench prompts.
- Exactness is real where the problem is formal: algebra 96–100%, K&K logic 100%,
  ZebraLogic 86.9%, with 0.00e+00 adapter-off drift and bit-exact CPU/GPU parity.
- The confidence layer is not cosmetic: on 56 prompts it moves exact answers from 55.4%
  to 82.1% without retraining, and the rewind loop turns 26 local failures into fixes in
  ~100 µs each.
