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

**Current adapter: `v14` (2026-12-06).** This repository keeps a version-neutral name so the URL is
stable across releases; the version lives in the adapter filename, `--model-name`, and the lineage
table. Each update replaces `lora/`, `bin/`, `policies/` and `docs/` in place; previous releases stay
in git history.

**Mirrors:** [HuggingFace](https://huggingface.co/ljupco/klm-1.6-plan5) · [GitHub](https://github.com/ljubomirj/klm-1.6-plan5)

v14 is the "think + WASM + 8K" release. On top of the v12 epistemic agent it adds:

- **`<VM_THINK>` … `</VM_THINK>`** — a private reasoning phase before any tool call, with
  **phase-split temperature** (`--think-temp 0.85`, `--exec-temp 0.0`): explore while thinking,
  snap to greedy the moment code is emitted.
- **ISA v8, 152 surgical tokens** (12 new: `<VM_THINK>`, `</VM_THINK>`, unsigned i64 compares,
  `popcnt`, and `sin/cos/log/exp/pow`), leaving 100 free additive slots in the 4,352-row table.
- **`wasm3` decoding policies** — `--policy file.wasm`: the model's own inference loop is steered by
  a tiny (285–313 B) WebAssembly module that can raise/lower temperature and request KV rewinds.
- **2K → 8K context** via YaRN/ABF RoPE, a bit-exact PyTorch/Zig RoPE match, and multi-turn
  adaptation; the server now preserves prior user/assistant/tool turns.
- **W6 loop-conditional LoRA** inside blocks 8–15 and typed `[TOOLS]` function-call headers.

## Headline results (held-out, native Zig GPU, greedy unless stated)

| Suite | v13.2 | **v14** |
|---|---:|---:|
| `v14_think_wasm_eval` (60 unseen ISA v8) | n/a | **44/60 (73.3%)** — popcnt 95%, exp 100%, log 85.7%, pow 77.8%, trig 40% |
| `v13_wasm_eval` (120 unseen ISA v7) | 118/120 (98.3%) | **116/120 (96.7%)**, 119/120 valid, 0.149 ms exec |
| `v12_sys_eval` quadrant contract (60) | 60/60 | **59/60 (98.3%)** |
| Dolly chat (60) | 96.7% SAY / 1.7% bogus | **95.0% SAY / 3.3% bogus** |
| Human 6-prompt probe | 6/6 | **6/6** |
| algebra-100 | 76.0% | **81.0%** (`vm_ok` 94%) |
| `ZebraLogic-61` | 78.7% | **80.3%** |
| `K&K P4` (100) | 100% | **99%** |
| BFCL v4 multiple (200, official AST) | 4.5% | **7.0%** (+55.6% rel.) |
| BFCL v4 irrelevance (240) | 81.7% | **83.8%** |
| IFBench-300 (AA Mobile) | **16.3%** | 12.3% (more `<VM_BIG>` deferrals) |
| MATH-500 (n=16 maj) | 6.0% | 4.0% |

**Long context, `--max-ctx 8192 --rope yarn`** (needle/math over multi-turn conversations):

| Config | ~1.7K tok | ~3.6K tok | ~7.4K tok | Short-ctx `v13_wasm_eval` |
|---|---:|---:|---:|---:|
| zero-shot v14 + `--rope stock` | 20% | 0% | 0% | 96.7% |
| zero-shot v14 + `--rope yarn` | 30% | 20% | 0% | — |
| **adapted v14-8k + `--rope yarn`** | **70%** | **50%** | **10%** | **96.7% (120/120 valid)** |

**Phase-split / policy A/B on `v14_think_wasm_eval` and GSM8K-100:**

| Arm | Config | v14 eval | GSM8K | policy | rewinds |
|---|---|---:|---:|---:|---:|
| A | greedy | **44/60** | 16% | 0 | 0 |
| B | `--think-temp 0.85` | 41/60 | 16% | 0 | 0 |
| C | `--policy think_split_policy.wasm` (285 B) | 42/60 | **17%** | 100% | 21/47 |
| D | `--policy adaptive_rewind_policy.wasm` (313 B) | 42/60 | **20%** (GSM8K-50) | 100% | 26/30 |
| E | `--select-n 16 --select-mode majority --think-temp 0.85` | **44/60** | **18%** | 0 | 0 |

The honest reading: at 99M, a single high-temperature thinking sample loses accuracy; it only pays
when coupled to a policy's `want_rewind()` or to majority voting over 16 candidates.

## Quickstart

Requirements: base model [`MinimaLabs/KLM-1.6`](https://huggingface.co/MinimaLabs/KLM-1.6), one of the
adapters, and the bundled `klm-vm` binary (18 MB, no runtime dependencies, wasm3 embedded).

```bash
# 1. base model
huggingface-cli download MinimaLabs/KLM-1.6 --local-dir models/KLM-1.6

# 2. serve the 8K adapter with a WASM policy
./bin/klm-vm-linux-x86_64 serve --device gpu --port 8089 \
  --model models/KLM-1.6/model.safetensors --model-name klm-1.6-plan5-v14 \
  --tokenizer tokenizer.json \
  --adapter lora/lora_plan5_v14_8k.safetensors \
  --max-ctx 8192 --rope yarn \
  --policy policies/think_split_policy.wasm \
  --think-temp 0.85 --exec-temp 0.0 \
  --triad triad_cal.safetensors --humility-probe humility_probe_530k.safetensors \
  --engram-nk engram_nk_v8.safetensors --quad-profile v8 --q4-thr 1.50 \
  --select-n 1 --local-rewinds 4 --pprod-min 0.70 --idk-thr 0.50 \
  --mip-state mip_clusters.safetensors
```

Then `http://localhost:8089/` for the chat UI and `x_klm` telemetry on every reply:
`route`, `quad`, `p_prod`, `used_think`, `think_tokens`, `policy_active`, `rewinds_used`, `sys_calls`.

Two adapters ship, both merged 29 MB LoRAs:

| File | Use |
|---|---|
| `lora/lora_plan5_v14_8k.safetensors` | **recommended**: v14 + 8K YaRN multi-turn adaptation; short-context behaviour preserved (96.7% on `v13_wasm_eval`) |
| `lora/lora_plan5_v14_think_wasm.safetensors` | v14 without the 8K adaptation (2K context, same tool/think behaviour) |

Policies are plain WebAssembly; `policies/*.c` are their 40-line sources. Swap them without
recompiling the engine, or write your own: `want_rewind(p_prod, vm_failed, step, …)` and
`temperature(inside_think, step, entropy)`.

CLI: `klm-vm chat`, `agent`, `simulate`, `introspect`, `sample --batched`, `parity --max-ctx 8192 --rope yarn`.

## What is in this repository

| Path | What |
|---|---|
| `lora/` | the two v14 adapters (29 MB each, r=32) |
| `bin/klm-vm-linux-x86_64` | engine: 99M model + VM + wasm3 + 8K RoPE + OpenAI/SSE server + web UI |
| `policies/` | `think_split_policy` (285 B) and `adaptive_rewind_policy` (313 B) + C sources |
| `tokenizer.json` | KLM-1.6 BPE vocabulary (the 152 surgical rows are appended by the engine) |
| `docs/` | v14 release notes, intention/lineage, architecture, epistemic axes, benchmarks, limitations, reproduction |
| `results/` | raw v14 suite/arm/long-context summaries plus the v12.4 baseline |
| sidecars | `triad_cal`, `humility_probe_530k`, `engram_nk_v8`, `mip_clusters` |

The adapter is toggleable, not merged into the base: `<VM_LOCAL>`, TRIAD and the Q4 introspection
axis all run with the adapter switched off, which is why base + LoRA must stay separate.

## What this model is **not**

- **Not a generalist.** MATH-500 is 4% at n=16 majority; IFBench-300 is 12.3%. The VM executes, the
  prose-to-program step is the bottleneck.
- **Not a long-context model yet.** 8K RoPE works, adaptation reaches 70% at 1.7K and 50% at 3.6K,
  but 7.4K is extrapolation (10%) — the adaptation mix only covered ~5.5K.
- **Not finished on trigonometry.** `sin/cos` work through sandboxed host imports, but degree→radian
  precision leaves trig at 40% while popcnt/exp/log/pow sit at 78–100%.
- **Not unchanged elsewhere.** v14 was warm-started from a 3-epoch v13.2 (5 cumulative epochs), which
  nudged IFBench-300 down (16.3% → 12.3%) by deferring more; the next major pass should restart from
  v8 for two fresh cosine epochs.

Full details, arms and residuals: [`docs/08-release-notes-v14.md`](docs/08-release-notes-v14.md).

## Lineage

| Version | Date | What it added |
|---|---|---|
| v8 | 11-28 | generalist: adaptive chat, humility probe, ORM gate, algebra |
| v12 → v12.2 | 12-03/04 | autonomous `<VM_SYS>`, `<VM_SAY>`, strict quadrant contract |
| v12.3 → v12.4 | 12-04 | self-knowledge + prose guards; v12.4 made it leak-free and restored reasoning |
| v13 → v13.2 | 12-05/06 | `<VM_WASM>` compute sandbox (80 tokens), MCR training, BFCL tool calls |
| **v14** | 12-06 | `<VM_THINK>` + phase-split temperature, ISA v8 (152 tokens), wasm3 decoding policies, 8K YaRN, loop-conditional LoRA |

Base model: `MinimaLabs/KLM-1.6` (Apache-2.0). Adapter, engine, docs: Apache-2.0. Every number above
was produced by the native Zig engine on held-out suites with zero-leakage assertions.
