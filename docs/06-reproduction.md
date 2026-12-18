# 06 — Reproduction

## What you need

| Piece | Where |
|---|---|
| base model | [`MinimaLabs/KLM-1.6`](https://huggingface.co/MinimaLabs/KLM-1.6) (99M, Apache-2.0) |
| adapter | `lora/lora_plan5_v15_2_unified.safetensors` (this repo, 29 MB, fp32) |
| engine | `bin/klm-vm-linux-x86_64` (this repo, rebuilt with `.vm_local` adapter-restore fix) or build from source |
| calibration sidecars | `triad_cal.safetensors`, `humility_probe_530k.safetensors`, `engram_nk_v8.safetensors`, `mip_clusters.safetensors` |
| v15.2 bolt-ons | `session_ngram_hint_v15_2.safetensors`, `mtp_bolton_v15_2.safetensors`, `dlsa_router_v15_2.safetensors` |

CPU works everywhere; the numbers in [`04-benchmarks.md`](04-benchmarks.md) and
[`10-release-notes-v15.2.md`](10-release-notes-v15.2.md) were taken on an RX 7900 XTX (`gfx1100`,
ROCm 7.x) in fp16.

## Serve (recommended)

```bash
./bin/klm-vm-linux-x86_64 serve --device gpu --port 8089 \
  --model models/KLM-1.6/model.safetensors --model-name klm-1.6-plan5-v15.2 \
  --tokenizer tokenizer.json \
  --adapter lora/lora_plan5_v15_2_unified.safetensors \
  --hint session_ngram_hint_v15_2.safetensors \
  --dlsa dlsa_router_v15_2.safetensors --dlsa-budget 2048 \
  --rope abf1e7 --self-spec --spec-k 3 \
  --triad triad_cal.safetensors \
  --engram-nk engram_nk_v8.safetensors \
  --humility-probe humility_probe_530k.safetensors \
  --humility-thr 0.35 --local-rewinds 4 --pprod-min 0.70 --idk-thr 0.50 \
  --quad-profile v8 --q4-thr 1.50 --mip-state mip_clusters.safetensors \
  --max-ctx 131072 --select-n 1 \
  --big-url http://127.0.0.1:8081/v1/chat/completions   # optional
```

Then `http://localhost:8089/` for the chat UI, or the OpenAI API:

```bash
curl -s localhost:8089/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"klm","messages":[{"role":"user","content":"Solve for x: 4x - 3 = 29"}]}' \
  | jq '.choices[0].message.content, .x_klm'
```

`x_klm` on every response: `quad`, `route`, `p_prod`, `dh15`, `offH`, `mip`, `q4_score`,
`q4_veto`, `idk_veto`, `humility_veto`, `rewinds_used`, `sys_calls`, `nll_mean`,
`select_n`, `selection_margin`, `finish_reason`.

`--select-n 1` = greedy single pass (chat, tools, autonomous `<VM_SYS>`). `--select-n 16 --select-temp 1.5` =
mathematical workloads only (NLL selection over 16 batched candidates; measured +23 pp
algebra, +9 pp SVAMP, and it *degrades* chat routing and skips autonomous `<VM_SYS>` because T=1.5
leaves the trained decode regime).

Typical footprint: **256 MiB VRAM** for one-pass 2K serving, **478 MiB** at 8K fp32, **691 MiB** with `--select-n 16`,
**1.93 GiB** for full `256K` D-LSA + merged-LoRA + hint cache; CPU serving runs at ~60–70 tok/s on
4 threads, GPU ~338–384 tok/s at batch 1 (merged LoRA).

## CLI

```bash
# one agent turn with the full gate cascade
klm-vm agent --model ... --adapter ... --triad ... --humility-probe ... \
  --backend strata --device gpu --prompt "43 sheep, all but 23 die. How many are left?"

# interactive REPL (/q4, /idk, /pprod, /rewind, /stats)
klm-vm chat  --model ... --adapter ... --triad ... --device gpu --debug

# GPU D-LSA 4K -> 256K throughput & SessionHint miss-parity benchmark
klm-vm dlsa-bench --model models/KLM-1.6/model.safetensors \
  --adapter lora/lora_plan5_v15_2_unified.safetensors \
  --hint session_ngram_hint_v15_2.safetensors \
  --dlsa dlsa_router_v15_2.safetensors --rope abf1e7

# batch introspection: quad / p_prod / dh15 / mip per prompt
klm-vm introspect --model ... --adapter ... --device gpu --batch-file prompts.jsonl

# local repair styles
klm-vm simulate --model ... --adapter ... --device gpu --mode rewind-on-err --n 8 --temp 1.5

# batched sampling for selection experiments
klm-vm sample --model ... --adapter ... --device gpu --n 32 --repeat 2 --temp 1.5 --batched
```

## Build from source

```bash
cd klm-vm
ZIG_GLOBAL_CACHE_DIR=$PWD/.zig-global ZIG_LOCAL_CACHE_DIR=$PWD/.zig-local \
  ~/.local/zig/zig build -Doptimize=ReleaseFast -Dcpu=native    # desktop, HIP enabled
  # add -Dcpu_only=true for a dependency-free CPU-only binary (phone)
  # -Dbionic_libc=<NDK>/libc.so for the Android Bionic target
```

`zig build test` covers the ISA, VM, logic engines, snapshots and serve paths; the
adapter-off parity assertion (`0.00e+00`) is part of the training scripts, not the engine.

## Verifying this release

```bash
sha256sum -c SHA256SUMS
```

The adapter hash, bolt-on hashes, and binary hash are in `SHA256SUMS`. `results/` contains the raw
per-suite JSON/TXT summaries (per-prompt responses are in the project's own artifact tree,
not here).

## Reproduction notes on the benchmarks

- All suites are strict held-out; corpus builders assert zero exact normalized prompt leakage
  and `max_tok_id >= 4200` (all 152 surgical VM/WASM/THINK tokens preserved).
- "Greedy" means temperature 0 argmax, one pass (`--select-n 1`); `--select-n` rows are labelled.
- The Q4 numbers require `--quad-profile v8` and, for the calibration table, the
  Track 3A arms which are not shipped here (they are research checkpoints).
- The oracle/selector table in [`04-benchmarks.md`](04-benchmarks.md) needs
  `klm-vm sample --batched --dump-taps` and the analysis scripts from the project tree;
  the summary JSONs are included so the numbers can be checked without re-running 91k
  rollouts.
