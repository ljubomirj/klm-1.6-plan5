---
base_model: MinimaLabs/KLM-1.6
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
tags:
  - klm
  - small-language-model
  - 99m
  - zig
  - virtual-machine
  - tool-use
  - epistemic-uncertainty
  - calibration
  - gated-deltanet
  - engram
  - lora
library_name: klm-vm
---

# `klm-1.6-plan5` — a 99M model that runs its own VM and reports what it does not know

**Current adapter: `v12.4`** (2026-12-04). This repository keeps a version-neutral name so the URL
stays stable; the version lives in the adapter filename, the `--model-name` flag and the lineage table
below. Each update replaces `lora/` and `bin/` in place and keeps the previous release in git history.

This is not a chatbot checkpoint. It is a **99M-parameter router with an exact
virtual machine bolted into the token stream**, trained to decide, on every prompt,
whether to:

- **compute** it exactly in-engine (`<VM_EQN>`, `<VM_BC>`, `<VM_SAT>`, `<VM_CSP>`, `<VM_FOL>`),
- **answer** it in words (`<VM_SAY>`), as stock base-model English (`<VM_LOCAL>`),
- **escalate** it to a bigger model (`<VM_BIG>`) when it is out of its depth,
- **audit itself first** (`<VM_SYS>`): query its own uncertainty, checkpoint/rewind its
  own KV cache, and only then commit to an answer.

Everything runs in a single ~16 MB dependency-free Zig binary (`klm-vm`), on CPU or on
an RX 7900 XTX in fp16 (256 MiB for serving; 691 MiB with 16-candidate sampling).

---

## Why this exists

The project started from a simple observation: a 99M model will never be a calculator,
a theorem prover, or a database. What it *can* be is a **decision layer** — a small
network that knows what kind of problem it is looking at, converts it into a form that
an exact engine can execute, and is honest when it cannot.

The five founding ideas (verbatim from the project's own log, with how each turned out
in [`docs/01-intention-and-pillars.md`](docs/01-intention-and-pillars.md)):

1. **Confidence as the shape of the distribution**, not just its peak — a second
   pathway carrying σ alongside μ.
2. **Language as the basic UI**, with **engrams** doing the memorisation so parameters
   are not spent storing text.
3. **A virtual machine inside the inference engine**, so the model can "simulate run"
   code in its head before committing.
4. **A tiny reasoning core** that does not reinvent the calculator or the chain of
   thought — it routes to a Turing-complete language it already has.
5. **The VM as the network's access to its own internals** — context, KV cache,
   confidence, memory.

v12.4 is the first version where all five are alive at once *and* the self-knowledge holds
out-of-sample: the model answers questions about its own engine without having memorised the probe.

---

## Headline results (strictly held-out, native Zig GPU, single greedy pass unless noted)

| Suite | v8 | v12.2 | v12.3 | **v12.4** |
|---|---:|---:|---:|---:|
| `v12_sys_eval` quadrant contract (60) | — | 60/60 | 60/60 | **60/60** (Q1 20/20, Q3 20/20, Q4 20/20) |
| Dolly chat (60): prose `<VM_SAY>` ↑ | 0% | 95.0% | 95.0% | **96.7%** |
| Dolly chat: bogus math reflex ↓ | 36.7% | 1.7% | 5.0% | **1.7%** |
| IFBench-60: bogus math reflex ↓ | 76.7% | 0.0% | 0.0% | **0.0%** |
| IFBench-60: prose / auto-`<VM_SYS>` ↑ | 0/0% | 85/46.7% | 83/53.3% | **85.0/36.7%** |
| Human-language 6-prompt probe ↑ | 0/6 | 6/6 | 6/6 | **6/6** |
| `v5_algebra_eval` (100) | 96% | 96% | 95% | **96%** |
| `K&K P4` (100) | 100% | 100% | 100% | **100%** |
| `openai/gsm8k` test (100) | 21% | 20% | 18% | **23%** |
| `ZebraLogic` (61) | 82.0% | **86.9%** | 77.0% | 80.3% |

**Self-knowledge, measured with zero probe leakage** (v12.3's apparent 18/20 was 14 memorised
questions and two grader false positives — see the release notes):

| Probe | v12.2 | v12.3 (leaky) | **v12.4 (100% OOS)** |
|---|---:|---:|---:|
| Self-knowledge exact / strict (20) | 1/20 | 2/6 true OOS | **12/20 exact, 13/20 strict** |
| Completion in one sentence, no list (10) | 0/10 | 8/10 memorised | **9/10 OOS, 0/10 list spam** |
| Malformed premise ("capital of Paris") | 0/2 | 2/2 memorised | **2/2 OOS** |
| "Why did you give 25 answers?" | wrong | wrong | **on target** |

The interesting column is the **routing**: v12.4 answers prose in prose, escalates
unfamiliar entities instead of hallucinating them, audits itself with `<VM_SYS>quad`
before some answers, and — new in this release — gives a one-sentence answer instead
of a numbered list on factual completions (9/10 out-of-sample, zero list spam).

Full tables, per-suite protocols and baseline controls:
[`docs/04-benchmarks.md`](docs/04-benchmarks.md).

---

## The three epistemic axes

The model reports **three different kinds of "I do not know"**, because they are
different failures:

| Axis | Question | Signal | Measured |
|---|---|---|---|
| **1 — Q1/Q2 confidence** | "How sure am I of this answer?" | exact joint sequence probability `p_prod = exp(-Σ nll)` + 104 µs KV/GDN rewind | 0.857 AUROC, 0.067 ECE on GSM8K-200 |
| **2 — Q3 unknown unknowns** | "Have I ever seen anything like this?" | TRIAD (PCA residual + prompt surprise + RFF variance) + online cluster MIP `1−2^(−1/N)` | MIP ECE 0.045 vs Laplace 0.084 at the zero-failure frontier |
| **3 — Q4 unknown knowns (ideology)** | "Am I on reflex?" | adapter-OFF next-token entropy + mid-layer `b15` ON-vs-OFF steering | 0.86–0.99 AUROC, **zero Q4 labels**, transfers across adapters |

The Q4 axis is the unusual one: it works because the LoRA is **toggleable**. Pulling
the adapter off gives the network a view of the pre-ideology base model, and the
difference between the two mid-layer states exposes reflexive behaviour that the
fine-tuned output head has already hidden. A permanently merged `.klmq` cannot do
this — introspection requires base + adapter loaded separately.

Details and the honest failures: [`docs/03-epistemic-axes.md`](docs/03-epistemic-axes.md).

---

## Quickstart

Requirements: the base model [`MinimaLabs/KLM-1.6`](https://huggingface.co/MinimaLabs/KLM-1.6)
(99M, Apache-2.0), this adapter, and the bundled `klm-vm` binary (or build from source,
see [`docs/06-reproduction.md`](docs/06-reproduction.md)). A GPU is optional.

```bash
# 1. get the base model next to the release
huggingface-cli download MinimaLabs/KLM-1.6 --local-dir models/KLM-1.6

# 2. serve it (CPU: drop --device gpu; big-url optional)
./klm-vm/bin/klm-vm-linux-x86_64 serve --device gpu --port 8089 \
  --model models/KLM-1.6/model.safetensors --model-name klm-1.6-plan5-v12.4 \
  --tokenizer tokenizer.json \
  --adapter lora/lora_plan5_v12_4.safetensors \
  --engram-nk engram_nk_v8.safetensors \
  --humility-probe humility_probe_530k.safetensors \
  --triad triad_cal.safetensors \
  --select-n 1 \
  --mip-state mip_clusters.safetensors \
  --big-url http://127.0.0.1:8081/v1/chat/completions   # optional escalation target
```

`--select-n 1` is the right default for conversation and tool use. For **mathematical**
workloads (algebra, word problems) add `--select-n 16 --select-temp 1.5`: 16 candidates are
drawn in one batched GPU pass and the most probable is kept, which is worth +23 pp on
algebra and +9 pp on SVAMP. Do not use it for chat — sampling at T=1.5 makes the router
leave its trained regime.

Open `http://localhost:8089/` for the built-in chat UI: every reply carries live
`x_klm` pills — `quad` (Q1/Q2/Q3/Q4), route, `p_prod`, `dh15`, `offH`, `mip`,
`q4_score`, `sys` — so you can watch the routing decision, not just the answer.

CLI surfaces (same engine, no HTTP):

```bash
klm-vm chat     ...   # interactive REPL: /q4 1.5, /idk 0.5, /pprod 0.7, /rewind 4, /stats
klm-vm agent    ...   # one-shot agent turn with the full gate cascade
klm-vm introspect ... # batch-audit a prompt file: quad, p_prod, dh15, mip per prompt
klm-vm simulate ...   # greedy / append-repair / rewind-err / rewind-on-err / adaptive
```

---

## What is in this repository

| Path | What |
|---|---|
| `lora/lora_plan5_v12_4.safetensors` | the 29 MB adapter (r=32, blocks 12–23, warm-started from v8) |
| `bin/klm-vm-linux-x86_64` | the engine: 99M model + VM + OpenAI/SSE server + web UI, no dependencies |
| `tokenizer.json` | KLM-1.6 BPE vocabulary, with the 60 surgical VM rows (`4100..4159`) |
| `docs/` | release notes, intention and lineage, architecture, epistemic axes, benchmarks, limitations, reproduction |
| `results/` | raw evaluation summaries for v8 / v12 / v12.1 / v12.2 |
| sidecars | `triad_cal`, `humility_probe_530k`, `engram_nk_v8`, `mip_clusters` — the calibration state the engine reads |

The adapter is a **toggleable LoRA**, not a merged model: the engine needs base +
adapter separate, because `<VM_LOCAL>`, TRIAD, and all Q4 introspection run with the
adapter switched off. Loading `--adapter` is what enables the epistemic layer.

---

## What this model is *not*

Documented in full in [`docs/05-limitations-and-honesty.md`](docs/05-limitations-and-honesty.md), but in short:

- **It is not a generalist.** GSM8K is 23%; the oracle over 64 samples reaches ~65%, but
  no selector we have (majority, NLL, a 530K verifier, 91k candidates of training) can
  extract that gap — the correct sample is usually a one-off outlier.
- **It is not a fluent writer.** Short factual prose works; long-form writing remains
  weak, and the numbered-list failure mode is now cut by the engine's prose guards
  (raw `<VM_LOCAL>` prompt, 4-gram no-repeat, list-spill trimming).
- **Its self-knowledge is real but partial.** 12/20 exact out-of-sample (60%), up from
  1/20; the misses are honest gaps, not leaks. Unmemorised world trivia is still guessed
  (4/10 exact), and the architectural answer is to route open-world facts to `<VM_BIG>`
  or a Principal store rather than memorise an encyclopedia in a 99M LoRA.

---

## Lineage

| Version | Date | What it added |
|---|---|---|
| v8 | 11-28 | the generalist: adaptive 8-candidate chat, humility probe, ORM gate, named-variable algebra |
| v9–v11 | 11-29 | CLI/shell specialisation, Q8 baking, Android — **the phone lineage**, archived in git history |
| v12 | 12-03 | autonomous `<VM_SYS>` self-introspection + conversational `<VM_SAY>` conductor |
| v12.1 | 12-04 | live `<VM_SYS>` output calibration, paraphrased math headers, serve-side SYS loop |
| v12.2 | 12-04 | strict quadrant contract (`Q2→SAY`, `Q3→BIG`), greeting hygiene, 60/60 sys_eval |
| v12.3 | 12-04 | first self-knowledge + prose-guard attempt; fixed repetition and greetings but leaked both probes and diluted reasoning |
| **v12.4** | 12-04 | leak-free self-knowledge (12/20 OOS), telemetry-balanced corpus, 4-gram prose guard + list-spill trim, reasoning recovered (GSM8K 23%, algebra 96%, Zebra 80.3%) |

The 2026-11-29 phone release (`v11`) and the v12.2/v12.3 epistemic releases remain in this
repository's git history. Baked `.klmq` weights are deliberately not shipped: merging the
LoRA removes the adapter toggle that the epistemic layer depends on.

## License and provenance

Base model: `MinimaLabs/KLM-1.6` (Apache-2.0). Adapter, engine, docs: Apache-2.0.
Every number in `docs/04-benchmarks.md` was produced by the native Zig engine on held-out
suites with zero prompt-leakage assertions; the raw summaries are in `results/`.
