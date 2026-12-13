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
  - wasm
  - wasm3
  - tool-use
  - epistemic-uncertainty
  - calibration
  - gated-deltanet
  - engram
  - lora
  - long-context
library_name: klm-vm
---

# `klm-1.6-plan5` — a 99M model that runs its own VM, thinks in a sandbox, and reports what it does not know

**Current adapter: `v15.1` (2026-12-08).** This repository keeps a version-neutral name so the URL is
stable across releases; the version lives in the adapter filename, `--model-name`, and the lineage
table. Each update replaces `lora/`, `bin/`, `policies/` and `docs/` in place; previous releases stay
in git history.

**Mirrors:** [HuggingFace](https://huggingface.co/ljupco/klm-1.6-plan5) · [GitHub](https://github.com/ljubomirj/klm-1.6-plan5)

v15.1 is the "agentic editing + 128K" release. Same base model, ISA v8 and tokenizer as v14; on top
of the v12 epistemic agent and v14 think/WASM stack it adds:

- **Repo-disjoint agentic-SWE training** — 81.3M tokens over 851 train repos with a 47-repo dev
  split at zero overlap (145 SWE-bench rows excluded), warm-started from `v15-agentic` with a
  50% v14 replay share. Held-out edit loss nearly halved: edit BPB 0.62 → 0.36, tool BPB
  0.72 → 0.40.
- **Native 128K context** — ABF θ=1e7 + log(t) RoPE scaling (`--rope abf1e7`) trained end-to-end
  to 131,072 tokens at 14.0 GiB pure-GPU; 256K exists via D-LSA sparse routing (22× dense speed
  in the bench) and a CPU-offload probe.
- **Three new bolt-ons** — a session n-gram hint module (`--hint`, exact GPU miss-parity), a
  strictly-detached MTP head trained on frozen hidden states (0.0 BPB tax; MTP-2 edit acceptance
  39% → 52% after warmup), and a distilled 6-layer D-LSA router (`--dlsa`, `--dlsa-budget`)
  that keeps 128K+ serving near short-context speed.
- Engine additions: merged-LoRA fast path, copy-span self-speculation (`--self-spec`), Tier-2
  RepoMem file search (`--repo`). `<VM_THINK>`, phase-split temperature and the wasm3 policies
  from v14 are unchanged.

## Headline results (held-out, native Zig GPU, greedy unless stated)

| Suite | v14 | **v15.1** |
|---|---:|---:|
| `v14_think_wasm_eval` (60 unseen ISA v8) | 73.3% (44/60) | **58.3% (35/60)** — pow/trig regression, see below |
| GSM8K-100 | 16% (18% select-16) | **19%** |
| algebra-100 | 81.0% | **92.0%** |
| ZebraLogic-61 | 80.3% | 77.0% |
| `v12_sys_eval` Q1 algebra (20) | 20/20 | **20/20** |
| `v12_chat_eval` bogus math/WASM (60) | 3.3% | 5.0% |

**Agentic editing (repo-disjoint dev, 120 items, v15 warm start → v15.1):** edit BPB
0.6189 → **0.3613** (top-1 80.6% → 87.9%), tool BPB 0.7159 → **0.4035**, assistant BPB
0.8323 → **0.5373**.

**Long context:** needle recovery exact-match (dev NIAH, n=4–6 per length) went
8K 83% → **100%**, 32K 67% → **100%**, 64K 75% → **100%**, 128K 25% → **100%** after the
overnight run. D-LSA serving speed (2K budget vs dense): 128K 18 → **178 tok/s** (9.7×),
256K 8 → **172 tok/s** (22.0×), with short-context speed essentially unchanged.

The honest reading: v15.1 trades the transcendental WASM families for agentic editing and
context. `V14_TRANS_POW`/`TRIG` were only 0.34% of the training corpus, and pow/trig on
`v14_think_wasm_eval` fell to 33%/30% (popcnt held at 85%, exp at 100%). A recorded
micro-polish upsampling those families is the known fix; it has not been run yet.
`v13_wasm_eval`, IFBench-300, BFCL v4 and MATH-500 were not re-run for v15.1.

## Quickstart

Requirements: base model [`MinimaLabs/KLM-1.6`](https://huggingface.co/MinimaLabs/KLM-1.6), the
v15.1 adapter and bolt-ons, and the bundled `klm-vm` binary (19.5 MB, no runtime dependencies
beyond glibc, wasm3 embedded).

```bash
# 1. base model
huggingface-cli download MinimaLabs/KLM-1.6 --local-dir models/KLM-1.6

# 2. serve v15.1 at up to 128K with hint + D-LSA + self-speculation
./bin/klm-vm-linux-x86_64 serve --device gpu --port 8089 \
  --model models/KLM-1.6/model.safetensors --model-name klm-1.6-plan5-v15.1 \
  --tokenizer tokenizer.json \
  --adapter lora/lora_plan5_v15_1_overnight.safetensors \
  --hint session_ngram_hint_v15_1.safetensors \
  --dlsa dlsa_router_v15_1.safetensors --dlsa-budget 2048 \
  --rope abf1e7 --self-spec --spec-k 3 \
  --max-ctx 131072 \
  --triad triad_cal.safetensors --humility-probe humility_probe_530k.safetensors \
  --engram-nk engram_nk_v8.safetensors --quad-profile v8 --q4-thr 1.50 \
  --select-n 1 --local-rewinds 4 --pprod-min 0.70 --idk-thr 0.50 \
  --mip-state mip_clusters.safetensors
```

Then `http://localhost:8089/` for the chat UI and `x_klm` telemetry on every reply:
`route`, `quad`, `p_prod`, `used_think`, `think_tokens`, `policy_active`, `rewinds_used`, `sys_calls`.
The recorded v15.1 eval suite ran this configuration at `--max-ctx 32768` (policy-free);
128K is the trained native length, 256K is D-LSA-bench territory.

The adapter is a single merged 30 MB LoRA (r=32, 7.55M params), toggleable rather than merged
into the base: `<VM_LOCAL>`, TRIAD and the Q4 introspection axis all run with the adapter
switched off, which is why base + LoRA must stay separate.

Policies from v14 still ship and load unchanged — plain WebAssembly with 40-line C sources in
`policies/`; swap them without recompiling the engine: `want_rewind(p_prod, vm_failed, step, …)`
and `temperature(inside_think, step, entropy)`. Phase-split thinking also works without a
policy via `--think-temp 0.85 --exec-temp 0.0`.

CLI: `klm-vm chat`, `agent`, `simulate`, `introspect`, `dlsa-bench`, `sample --batched`,
`parity`.

## What is in this repository

| Path | What |
|---|---|
| `lora/` | the v15.1 adapter (30 MB, r=32) |
| `bin/klm-vm-linux-x86_64` | engine: 99M model + VM + wasm3 + ABF RoPE + D-LSA/hint/MTP bolt-ons + OpenAI/SSE server + web UI |
| `policies/` | `think_split_policy` (285 B) and `adaptive_rewind_policy` (313 B) + C sources (unchanged from v14) |
| `tokenizer.json` | KLM-1.6 BPE vocabulary (the 152 surgical rows are appended by the engine), unchanged |
| `docs/` | v15.1 release notes, intention/lineage, architecture, epistemic axes, benchmarks, limitations, reproduction |
| `results/` | v15.1 training/eval summaries (incl. live suite, D-LSA bench, MTP warmup) plus the v14 suite and v12.4 baseline |
| sidecars | `triad_cal`, `humility_probe_530k`, `engram_nk_v8`, `mip_clusters` (v14 set), plus v15.1's `session_ngram_hint_v15_1`, `mtp_bolton_v15_1`, `dlsa_router_v15_1` |

## What this model is **not**

- **Not a generalist.** v15.1 is specialised for agentic code editing; the general suites
  (MATH, IFBench, BFCL) were not re-run for this release, so no numbers are claimed.
- **Not proven at 128K.** The NIAH numbers are n=4–6 per length, and 256K is a routing bench
  plus CPU-offload probe, not a trained context.
- **Regressed on pow/trig.** The transcendental WASM families sit at 33%/30% until the recorded
  TRANS/BIT upsampling polish is run; v14 remains the better adapter for those suites and stays
  in git history.
- **Not finished on trigonometry** (still, from v14): `sin/cos` work through sandboxed host
  imports, but degree→radian precision leaves trig weakest among the transcendental families.

Full details, arms and residuals: [`docs/09-release-notes-v15.1.md`](docs/09-release-notes-v15.1.md).

## Lineage

| Version | Date | What it added |
|---|---|---|
| v8 | 11-28 | generalist: adaptive chat, humility probe, ORM gate, algebra |
| v12 → v12.2 | 12-03/04 | autonomous `<VM_SYS>`, `<VM_SAY>`, strict quadrant contract |
| v12.3 → v12.4 | 12-04 | self-knowledge + prose guards; v12.4 made it leak-free and restored reasoning |
| v13 → v13.2 | 12-05/06 | `<VM_WASM>` compute sandbox (80 tokens), MCR training, BFCL tool calls |
| v14 | 12-06 | `<VM_THINK>` + phase-split temperature, ISA v8 (152 tokens), wasm3 decoding policies, 8K YaRN, loop-conditional LoRA |
| v15-agentic | 12-08 | agentic-SWE smoke run: first SessionNgramHintBoltOn (15.9 min, 3.7M tokens) |
| **v15.1** | 12-08/09 | overnight polish: ABF θ=1e7 native 128K, repo-disjoint SWE 81.3M tokens, hint + detached MTP + D-LSA router bolt-ons, self-speculation |

Base model: `MinimaLabs/KLM-1.6` (Apache-2.0). Adapter, engine, docs: Apache-2.0. Every number above
was produced by the native Zig engine or the training-side PyTorch evals on held-out,
repo-disjoint suites with zero-leakage assertions; raw JSON is in `results/`.
