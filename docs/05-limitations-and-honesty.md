# 05 — Limitations, in plain terms

This file exists so the model card cannot oversell. Each item is a measured failure, not
a caveat. v14 residuals are summarised at the end; see
[`08-release-notes-v14.md`](08-release-notes-v14.md) for the full arms and numbers.

## 1. Long-form prose is still weak (lists are fixed)

v12.4 closes the numbered-list failure: `<VM_LOCAL>` now gets the raw prompt without a
`[TEL …]` wrapper, gets a 4-gram no-repeat guard and masked VM slots, and its output is
trimmed before any list spill. Out of sample: 9/10 factual completions answer in one
sentence, 0/10 emit numbered lists. Long-form writing remains outside a 99M model.

## 2. It knows what it is — about 60% of the time

v12.4 answers 12/20 self-knowledge questions exactly out of sample (13/20 strict), up from
1/20, and escalations now carry a system preamble so a big model answers about this system
instead of denying it. The remaining 7 misses are the real ceiling of stuffing facts into a
1-epoch 99M LoRA; the architectural answer is dynamic self-facts through `<VM_SYS>`/Principal
store rather than more memorisation.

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

## v14 additions

- **7.4K is extrapolation** (10% on needle/math) — the 8K adaptation mix only covered ~5.5K
  tokens for one epoch. 1.7K reaches 70% and 3.6K 50%.
- **Trigonometry is 40%** (vs 78–100% for popcnt/exp/log/pow): degree→radian `pi/180`
  precision, fixable with a radian curriculum.
- **Thinking rarely fires on GSM8K** (2% vs 78% on `v14_think_wasm_eval`), so phase-split
  thinking has not yet lifted GSM8K or MATH-500 (MATH-500 4.0% at n=16).
- **Five cumulative epochs** (v14 started from a 3-epoch v13.2) cost IFBench-300 4 pp
  (16.3% → 12.3%); the next pass should restart from v8.
