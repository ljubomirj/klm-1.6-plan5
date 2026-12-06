# 01 — Intention, lineage, and the five pillars

## Where this project comes from

The project began as an attempt to do **Weight Space Programming (WSP)** on a tiny
model: take a sub-100M base, modify its weights directly instead of prompting it, and
let it drive a much larger model (a local LLM or an API) as a "principal" with its own
memory. The original sketch, from the project log:

> Employ 7900XTX + Strata + QFN to work on WSP — Weight Space Programming modification
> of a tiny model (<50M params? look at the tiny model with engram + tiny model that was
> base only). Embed reasoning in it (find a reasoning RL dataset). Embed memory about
> the Principal — ID, basic info. Have the tiny model core drive the big model (API LLM,
> or local LLM). And: **Confidence. Two outputs going forward — the usual sigmoid output,
> and the slope of the sigmoid** (large = spiky, very certain; small = wide, very
> uncertain). Todo: where does the uncertainty get into the next layer, and how does it
> scale forward?

Two base models anchored the work:

- **KLM-1.6** (MinimaLabs): 99M parameters — 18 Gated DeltaNet blocks + 6 GQA blocks,
  plus a sparse exact-key **Engram n-gram memory** (125k bigrams + 38k trigrams × 32
  dimensions, ≈5.4M parameters). It is Apache-2.0, base-only (no instruction tuning),
  and it is the substrate every version here builds on.
- A 49.7M hashed-Engram GPT (nanogpt-engram-wikitext) used as a control for the memory
  design.

**WSP itself was set aside.** Once the model could execute exact code in-engine (see
pillar 3), modifying weights to store behaviour stopped being the cheapest way to get
correctness: a VM gives exactness *and* provenance (you can read the program), while a
weight edit gives neither. WSP remains a possible tool for style/behaviour changes that
cannot be written down as code.

## The five pillars, verbatim — and how each one actually turned out

### 1. Confidence from the shape of the distribution (μ and σ)

> "The 2nd pathway, σ in addition to μ; maybe handled by a complex duo of numbers that
> keep (μ, σ) close but separate."

**Status: realised, but not the way we first expected.** Propagating σ through every
layer was tested (ADF-VI, full-covariance Laplace, SNGP) and *failed* on this model:
diagonal variance leaked aleatoric noise into the epistemic term, and post-softmax
signal collapsed. What works is **reading σ out** rather than transporting it:

- exact joint sequence probability `p_prod = exp(−Σ nll)` (free, fixes the 10.8× ECE
  miscalibration of length-averaged NLL),
- adapter-OFF entropy and mid-layer ON-vs-OFF steering (the Q4 ideology detector),
- a native (μ, σ) prototype trained from init (Track 3B) that showed the mechanism
  *works* on a clean core but dilutes if variance is injected additively into every FFN.

The deepest lesson is in [`03-epistemic-axes.md`](03-epistemic-axes.md): deterministic
T=0 SFT drives logits to ±∞ and flattens the sigmoid slope, so a post-hoc head on a
sharpened adapter reads confidence about *style*, not correctness.

### 2. Language as the basic UI, with engrams to reduce parameters

> "Having language be basic UI — so use engrams to reduce parameters."

**Status: shipped.** The Engram table does the memorisation (163k exact keys, O(1)
lookup), so the dense core can stay small; the model talks to its engine in the same
token stream it uses for English. The VM vocabulary is 60 surgical rows appended to the
BPE table (4100–4159), leaving the stock 4,100 rows bit-identical (`0.00e+00` drift
when the adapter is off).

### 3. A virtual machine inside the inference engine

> "We should not need to output code externally, run it, get results, feed results
> back; we should be able to do a simplified closed loop inside the NN, the way human
> programmers simulate-run code in their head before committing."

**Status: the strongest part of the project.** `<VM_BC>`, `<VM_EQN>`, `<VM_SAT>`,
`<VM_CSP>`, `<VM_FOL>`, `<VM_PRINC>`, `<VM_ERR>`, `<VM_SH>`, `<VM_SAY>`, and the new
`<VM_SYS>` bus all execute inside the Zig engine in microseconds; results are injected
back into the live KV/GDN cache with zero re-prefill. Measured: official K&K logic
puzzles 100% on P2–P6, ZebraLogic 86.9%, algebra 96–100%, executable shell 74%.

Where it stops: this is a **one-shot closed loop** (emit → execute → read result →
emit again), not yet a general "hypothesise, simulate, check invariants, revise"
search. The pieces for the next step exist — see pillar 5.

### 3a. The VM can introspect — forward passes and LoRA toggles from inside

> "The NN has means to (A) trigger a forward pass from inside the network, (B) turn
> LoRA-s on/off in the forward pass."

**Status: (B) yes, (A) designed but not yet implemented.**

- **(B) shipped:** `adapter_enabled` is checked at every layer on CPU and GPU; toggling
  costs 0 ns and 0 VRAM, with `0.00e+00` drift on the stock rows. This is what makes
  `<VM_LOCAL>` and the whole Q4 introspection axis possible.
- **(A) partially:** the host can run multi-pass probes (adapter-off pass + adapter-on
  pass) and snapshot/rewind the KV+GDN state bit-exactly in 63/107 µs on the GPU. A
  `<VM_SYS>fwd_off …` / `<VM_SYS>fwd_on …` opcode that lets the *model* trigger such a
  probe from inside its own generation is a ~40-line extension of `sys_vm.zig`, and is
  the next item on this axis.

### 4. A tiny reasoning core — don't reinvent the calculator or the CoT

> "Don't re-invent the calculator, don't re-invent the logical CoT — use what we
> already have, a Turing-complete language — internally."

**Status: proved on formal tasks, ceiling found on messy prose.** The 99M core decides
*which* engine to invoke; the engines do the exact work. On formal suites this is
decisive (K&K 100%, algebra 100% greedy in v12). On word problems the remaining failure
is **prose→program translation** (a wrong equation that still executes), which is a
language problem, not a solver problem.

### 5. The VM as the network's access to its own internals

> "That language in turn can give the NN access to its own internals — its own context,
> KV-caching, etc."

**Status: built, and the most novel capability here.** `<VM_SYS>` (slot 4159) gives the
model a control plane with no new vocabulary:

| sub-op | reads / does |
|---|---|
| `stat`, `nll`, `nk`, `ctx` | live token statistics, engram counts, context integers |
| `off_ent` | untouched base-model (adapter-OFF) entropy and top-3 surprise |
| `dh15` | mid-layer ON-vs-OFF steering distance (the Q4 ideology signal) |
| `quad` | live 4-quadrant classification Q1/Q2/Q3/Q4 |
| `mip` | cluster survival probability `1−2^(−1/N)` |
| `mark` / `rewind` / `commit` | checkpoint and roll back the KV+GDN cache in ~100 µs |
| `check` | post-condition assertions on the previous VM result |

That is the "simulate in your head, roll back if wrong" loop, wired and measured:
rewinding instead of appending repairs lifted ZebraLogic 82.0% → 86.9% at 1.98 attempts,
and algebra 96% → 100% when the model is allowed to roll back its own hesitation.

### 6. Self-knowledge inside the adapter

> "The documentation about the klm-vm-plan5 net should go in the LoRA — document/embed
> knowledge in klm-vm-plan5 about its own capabilities."

**Status: not yet.** Today the model routes questions about its own VM to `<VM_BIG>`
(and a generic big model then denies having a VM). The fix is a v12.3 corpus of
capability facts — what `<VM_SYS>` is, what the quadrants mean, what the engine can and
cannot do — trained into the adapter with the normal zero-leakage discipline. That is
the next training milestone, and it closes the loop on pillar 5: a model that can
introspect *and* describe its introspection.

## What changed across the version line

| Lineage | Dates | Identity |
|---|---|---|
| Option (a) v1–v3 | 11-24 → 11-25 | first LoRA + inline VM, bytecode, surgical token rows |
| plan5 v3–v8 | 11-27 → 11-28 | ISA v2–v4, declarative solvers, exact algebra, self-repair, the generalist v8 |
| v9–v11 | 11-29 | CLI/shell specialist lineage, Q8 baking, Android binaries (archived) |
| v12 → v12.2 | 12-03 → 12-04 | autonomous `<VM_SYS>`, conversational `<VM_SAY>`, strict quadrant contract |
| v12.3 → v12.4 | 12-04 | self-knowledge, prose guards, list-spill trimming; v12.4 makes it leak-free and restores reasoning |
| v13 → v13.2 | 12-05/06 | `<VM_WASM>` compute sandbox (80 tokens), MCR training, BFCL tool calls |
| **v14** | 12-06 | `<VM_THINK>` + phase-split temperature, ISA v8 (152 tokens), wasm3 decoding policies, 8K YaRN |

The v9–v11 phone work is preserved in this repository's git history. It is not carried
forward because merged Q8 `.klmq` weights remove the adapter toggle that the epistemic
layer depends on.
