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

**Current adapter: `v15.2` (2026-12-18).** This repository keeps a version-neutral name so the URL is
stable across releases; the version lives in the adapter filename, `--model-name`, and the lineage
table. Each update replaces `lora/`, `bin/`, `policies/` and `docs/` in place; previous releases stay
in git history.

**Mirrors:** [HuggingFace](https://huggingface.co/ljupco/klm-1.6-plan5) · [GitHub](https://github.com/ljubomirj/klm-1.6-plan5)

`v15.2` is the **single unified release** that brings together `v15.1`'s agentic SWE editing +
native `128K` context (`ABF θ=1e7 + log(t)`) and `v14`'s transcendental `<VM_THINK>`/`<VM_WASM>`,
epistemic guards, Ring-1 `<VM_PRINC>`, and native BFCL tool calling — without keeping two separate
adapters. Same `MinimaLabs/KLM-1.6` 99M base model, ISA v8 (`152` surgical tokens), and tokenizer:

- **Best-ever repo-disjoint agentic SWE editing** — rebuilt clean 50/50 replay + SWE corpus (fixing
  the special-token shattering and 64-char shingle bugs that affected earlier replay runs) trained
  across `71.26M` tokens from `v8` plus two targeted micro-polishes (`13.6 min` total). Held-out
  edit BPB dropped `0.6189 → 0.3613 (v15.1) → 0.3196 (v15.2)` (**89.21% top-1**; `scale-swe`
  **0.2864 / 90.12%**), tool BPB `0.4035 → 0.3520` (**88.50%**), assistant BPB `0.5373 → 0.4810`
  (**82.39%**).
- **Native `128K` context + `100%` sparse D-LSA NIAH (`21.93×` @ `256K`)** — `ABF θ=1e7 + log(t)`
  (`--rope abf1e7`) with a freshly distilled `293.6 KB` 6-layer D-LSA router hitting **100% / 100%
  / 100% / 100%** dev NIAH at `8K / 32K / 64K / 128K` at **both** `budget=4096` and `budget=2048`
  (`0.005` NLL @ `128K`, `64×` sparser far-field KV reads).
- **Transcendental WASM, chat guards, `<VM_PRINC>`, and native tool calls restored** —
  `v14_think_wasm_eval` recovered `58.3% → 71.7%` (matching `v14` on all 4 transcendental families:
  `EXP 100%`, `LOG 100%`, `POW 77.8%`, `TRIG 40.0%`, `POPCNT 85.0%`), `v12_chat` bogus math dropped
  to **1.7% (1/60)**, `MATH-500` single-sample jumped `1.8% → 4.8%` (beating `v14`'s `n=16`
  majority), and `BFCL v4 multiple` jumped `0.0% → 7.5%` official AST (`156/200` native calls
  emitted, beating `v14`'s `7.0%`).
- **Matched bolt-ons + fixed `klm-vm` server binary** — freshly warmed `SessionNgramHintBoltOn`
  (`1.05 MB`, `0.00e+00` miss parity), detached `KlmMtpBoltOn` (`4.47 MB`, `0.0000` `t+1` tax, new
  highs: **53.87%** MTP-2 edit / **55.08%** MTP-2 tool), `D-LSA` router (`293.6 KB`), and rebuilt
  `bin/klm-vm-linux-x86_64` fixing the `.vm_local` / `generateBatchGpu` adapter-state leak.

## Headline results (held-out, native Zig GPU, greedy `--select-n 1` unless stated)

| Suite | v14 | v15.1 | **v15.2** |
|---|---:|---:|---:|
| `v14_think_wasm_eval` (60 unseen ISA v8) ↑ | 73.3% (44/60) | 58.3% (35/60) | **71.7% (43/60)** — all 4 trans families restored |
| `v13_wasm_eval` (120 unseen ISA v7) ↑ | 96.7% (116/120) | 91.7% (110/120) | **86.7% (104/120)** (`21/26` families 100%, see below) |
| `GSM8K-100` (greedy) ↑ | 16.0% *(18% n=16)* | 19.0% | **19.0% (19/100)** |
| `v5_algebra_100` ↑ | 81.0% | 92.0% | **92.0% (92/100)** |
| `ZebraLogic-61` ↑ | 80.3% | 77.0% | **73.8% (45/61)** |
| `v12_sys_eval` Q1 algebra (20) ↑ | 20/20 | 20/20 | **20/20** (`18/20` Q3 defer, `22/22` Q4 SAY) |
| `v12_chat_eval` bogus math/WASM (60) ↓ | 3.3% | 5.0% | **1.7% (1/60)** (`95.0%` `<VM_SAY>`) |

**Agentic editing (repo-disjoint dev, 120 items, `v15` warm → `v15.1` → `v15.2`):**
- edit BPB: `0.6189 → 0.3613 →` **0.3196** (top-1 **89.21%**; `scale-swe` **0.2864 / 90.12%**, `open-swe-traces` **0.3722 / 87.77%**)
- tool BPB: `0.7159 → 0.4035 →` **0.3520** (top-1 **88.50%**)
- assistant BPB: `0.8323 → 0.5373 →` **0.4810** (top-1 **82.39%**)
- detached MTP (`0.0000` `t+1` BPB tax): edit **53.87% / 45.75%** (`t+2 / t+3`), tool **55.08% / 47.58%**, assistant **50.09% / 42.83%**

**Long context:** 3-needle dev NIAH (`n=6/6/4/4` per length) hits **100% / 100% / 100% / 100%**
at `8K / 32K / 64K / 128K` both dense (`0.018` NLL @ `128K`) and sparse with `D-LSA @ budget=2048`
(`0.005` NLL @ `128K`). `klm-vm dlsa-bench` (`merged_lora=true`, `1.93 GiB` total VRAM @ `256K`):
`128K` `18.3 →` **178.6 tok/s (9.77×)**, `256K` `7.9 →` **172.5 tok/s (21.93×)**, with `4K` speed
unchanged (`284.5 → 284.3 tok/s`).

**Artificial Analysis mobile set** (same GPU serve config, `--select-n 1`; raw summaries in `results/`):

| Suite | v14 | v15.1 | **v15.2** |
|---|---:|---:|---:|
| `IFBench-300` (loose / strict) ↑ | 12.3% | 19.0% / 14.7% | **13.7% / 13.7%** (`41/300`, `6` trunc, `29` `<VM_BIG>` defer) |
| `MATH-500` (single sample greedy) ↑ | 4.0% *(n=16 maj)* | 1.8% (9/500) | **4.8% (24/500)** |
| `BFCL v4 multiple` (200, official AST) ↑ | 7.0% | 0.0% (0 calls) | **7.5% (15/200 AST; 156/200 calls emitted)** |
| `BFCL v4 irrelevance` (240) ↑ | 83.8% | 100.0% *(degenerate)* | **69.6% (167/240 non-degenerate refusal)** |

## Quickstart

Requirements: base model [`MinimaLabs/KLM-1.6`](https://huggingface.co/MinimaLabs/KLM-1.6), the
`v15.2` adapter and bolt-ons, and the bundled `klm-vm` binary (`19 MB`, no runtime dependencies
beyond glibc/libm, `wasm3` embedded, HIP loaded dynamically when `--device gpu` is requested).

```bash
# 1. base model
huggingface-cli download MinimaLabs/KLM-1.6 --local-dir models/KLM-1.6

# 2. serve v15.2 at up to 128K with hint + D-LSA + self-speculation
./bin/klm-vm-linux-x86_64 serve --device gpu --port 8089 \
  --model models/KLM-1.6/model.safetensors --model-name klm-1.6-plan5-v15.2 \
  --tokenizer tokenizer.json \
  --adapter lora/lora_plan5_v15_2_unified.safetensors \
  --hint session_ngram_hint_v15_2.safetensors \
  --dlsa dlsa_router_v15_2.safetensors --dlsa-budget 2048 \
  --rope abf1e7 --self-spec --spec-k 3 \
  --max-ctx 131072 \
  --triad triad_cal.safetensors --humility-probe humility_probe_530k.safetensors \
  --engram-nk engram_nk_v8.safetensors --quad-profile v8 --q4-thr 1.50 \
  --select-n 1 --local-rewinds 4 --pprod-min 0.70 --idk-thr 0.50 \
  --mip-state mip_clusters.safetensors
```

Then `http://localhost:8089/` for the chat UI and `x_klm` telemetry on every reply:
`route`, `quad`, `p_prod`, `used_think`, `think_tokens`, `policy_active`, `rewinds_used`, `sys_calls`.
The recorded `v15.2` live + AA eval suites ran this configuration at `--max-ctx 32768 --select-n 1`
(policy-free); `128K` is the trained native length, `256K` is D-LSA-bench territory.

The adapter is a single 29 MB fp32 LoRA (`r=32`, `7.55M` params), toggleable rather than merged
into the base (`0.00e+00` stock OFF parity): `<VM_LOCAL>`, TRIAD and the Q4 introspection axis all
run with the adapter switched off, which is why base + LoRA stay separate (with merged-LoRA fast
path enabled automatically on GPU while keeping base weights untouched).

Policies from `v14` still ship and load unchanged — plain WebAssembly with 40-line C sources in
`policies/`; swap them without recompiling the engine: `want_rewind(p_prod, vm_failed, step, …)`
and `temperature(inside_think, step, entropy)`. Phase-split thinking also works without a
policy via `--think-temp 0.85 --exec-temp 0.0`.

CLI: `klm-vm chat`, `agent`, `simulate`, `introspect`, `dlsa-bench`, `sample --batched`,
`parity`.

## What is in this repository

| Path | What |
|---|---|
| `lora/` | the `v15.2` unified adapter (`29 MB`, `r=32`, fp32) |
| `bin/klm-vm-linux-x86_64` | engine: 99M model + VM + wasm3 + ABF RoPE + D-LSA/hint/MTP bolt-ons + fixed `.vm_local` adapter restore + OpenAI/SSE server + web UI |
| `policies/` | `think_split_policy` (`285 B`) and `adaptive_rewind_policy` (`313 B`) + C sources (unchanged from v14) |
| `tokenizer.json` | KLM-1.6 BPE vocabulary (the 152 surgical rows are appended by the engine), unchanged |
| `docs/` | `v15.2` & `v15.1` release notes, intention/lineage, architecture, epistemic axes, benchmarks, limitations, reproduction |
| `results/` | `v15.2` training/live/AA/D-LSA/MTP summaries plus the `v15.1`, `v14`, and `v12.4` baselines |
| sidecars | `triad_cal`, `humility_probe_530k`, `engram_nk_v8`, `mip_clusters` (v14 set), plus `v15.2`'s `session_ngram_hint_v15_2`, `mtp_bolton_v15_2`, `dlsa_router_v15_2` |

## What this model is **not**

- **Not a generalist frontier model.** It is a 99M-parameter specialist built for deterministic VM
  execution, agentic editing, epistemic abstention, and long-context retrieval; `IFBench-300`
  (13.7%) and `MATH-500` (4.8%) reflect a 99M base with zero external search.
- **Not back at `v14`'s `96.7%` on `v13_wasm_eval`.** `v15.2` holds `100%` on `21/26` ISA v7
  families (`86.7%` overall), with `8/16` misses concentrated in `wasm_arith_i64` (`2/10`) multi-term
  7-local templates; `v14` remains in git history if pure ISA v7 arithmetic is the only goal.
- **Not proven at 128K beyond smoke NIAH.** The NIAH numbers are `n=6/6/4/4` per length, and `256K`
  is a routing bench plus CPU-offload probe, not a trained context.
- **Still has BFCL irrelevance false positives (`69.6%`) and trigonometry ceiling (`40%`):**
  restoring active tool calling (`7.5%` `multiple` AST) trades some precision on `irrelevance`, and
  degree→radian precision keeps `TRIG` the hardest transcendental family.

Full details, training lineage, and residuals: [`docs/10-release-notes-v15.2.md`](docs/10-release-notes-v15.2.md).

## Lineage

| Version | Date | What it added |
|---|---|---|
| v8 | 11-28 | generalist: adaptive chat, humility probe, ORM gate, algebra |
| v12 → v12.2 | 12-03/04 | autonomous `<VM_SYS>`, `<VM_SAY>`, strict quadrant contract |
| v12.3 → v12.4 | 12-04 | self-knowledge + prose guards; v12.4 made it leak-free and restored reasoning |
| v13 → v13.2 | 12-05/06 | `<VM_WASM>` compute sandbox (80 tokens), MCR training, BFCL tool calls |
| v14 | 12-06 | `<VM_THINK>` + phase-split temperature, ISA v8 (152 tokens), wasm3 decoding policies, 8K YaRN, loop-conditional LoRA |
| v15-agentic | 12-08 | agentic-SWE smoke run: first SessionNgramHintBoltOn (15.9 min, 3.7M tokens) |
| v15.1 | 12-08/09 | overnight polish: ABF θ=1e7 native 128K, repo-disjoint SWE 81.3M tokens, hint + detached MTP + D-LSA router bolt-ons, self-speculation |
| **v15.2** | 12-18 | **unified release:** clean special-token replay + 2-epoch balanced `fresh-v8` + micro-polish (edit BPB 0.3196 / 89.2%, 100% sparse 128K D-LSA, `v14_think_wasm` 71.7%, `MATH-500` 4.8%, `BFCL multiple` 7.5% AST, chat bogus-math 1.7%), matched bolt-ons, fixed `klm-vm` `.vm_local` adapter restore |

Base model: `MinimaLabs/KLM-1.6` (Apache-2.0). Adapter, engine, docs: Apache-2.0. Every number above
was produced by the native Zig engine or the training-side PyTorch evals on held-out,
repo-disjoint suites with zero-leakage assertions; raw JSON is in `results/`.
