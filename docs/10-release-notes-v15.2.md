# Release notes — v15.2 (2026-12-18)

The unified agentic-editing + long-context + VM/WASM/tool-calling release. Same `KLM-1.6` 99M base
model (`18` GDN-2 + `6` GQA, `d=512`), ISA v8 (`152` VM tokens, `VOCAB_ROWS = 4352`), and
tokenizer as `v14` and `v15.1`. Where `v15.1` traded away transcendental `<VM_WASM>`, Ring-1
`<VM_PRINC>`, and native BFCL function calling to gain SWE editing and 128K context, **v15.2**
rebuilds the replay corpus cleanly, trains from `v8` across two balanced 50/50 epochs plus two
targeted micro-polishes, and ships a fixed `klm-vm` server binary — pushing agentic edit BPB,
detached MTP, sparse 128K D-LSA, `MATH-500`, and `BFCL v4 multiple` to new highs while restoring
`v14`-class transcendental WASM, chat guards, and live `<VM_PRINC>` in a single adapter.

## Root-cause fixes behind v15.2

1. **Clean special-token corpus pipeline:** An audit of the failed `v15.1.1` polish and earlier
   fresh-from-`v8` runs found two silent data bugs: (a) the unified corpus builder and polish
   script tokenized `v14_think_wasm_train.jsonl` *before* registering the 152 surgical VM/WASM/THINK
   special tokens (shattering every opcode into raw ASCII with `max_tok_id = 4095`), and (b) a
   64-char shingle leak gate dropped 4,109 valid parameterized template rows despite 0 exact leaks
   across 4,456 held-out eval prompts. Both are now fixed with hard `assert max_tok_id >= 4200`
   invariants and exact normalized prompt leak gating (`127,172` rows, `0` exact leaks, `17.81M`
   tokens, `max_tok_id = 4251`).
2. **Engine `.vm_local` adapter-state leak fix (`bin/klm-vm-linux-x86_64`):** In `klm-vm/src/serve.zig`,
   `.vm_local` toggled the LoRA adapter OFF without restoring it on exit and `generateBatchGpu()`
   did not enforce `eng.setAdapter(true)` on entry — so the first `<VM_LOCAL>` hit in a server
   session permanently disabled the adapter for subsequent requests until restart. Fixed with
   `defer eng.setAdapter(true)` in `.vm_local` and `eng.setAdapter(true)` in `generateBatchGpu`,
   rebuilt `ReleaseFast` (GPU/HIP + CPU), and verified with `zig build test`.

## Training lineage

1. **Base balanced run (`fresh-v8 R3 clean`):** 2 full 50/50 epochs from `v8` on the clean
   repo-disjoint SWE + 128K NIAH + clean `v14` replay corpus (`71.26M` tokens, `6.27 h` on RX 7900
   XTX, `0` skipped steps, `ABF θ=1e7 + log(t)` to `131,072` tokens): reached `dev_edit BPB = 0.3185`
   (`89.23%` top-1) and `100%` `8K–128K` NIAH.
2. **`R3.1` balanced-target polish (`9.76 min`, `1.99M` tokens):** Per-family weighted replay of
   `V14_TRANS_*`, `V14_BIT_*`, `V14_TYPED_FUNC`, `PRINCIPAL`/`ORCH_PRINC`, and `V13_WASM_ARITH`
   mixed 50/50 with SWE+NIAH; restored all four transcendental WASM families, live `<VM_PRINC>`,
   `GSM8K-100 = 20.0%`, and native BFCL calls while keeping `dev_edit BPB = 0.3190`.
3. **`v15.2` (`R3.2` final nudge, `3.87 min`, `774,261` tokens, `32` steps, `lr=3.0e-5`):**
   Targeted `V13_WASM_ARITH` + transcendental/principal balance nudge (`mean_ce = 0.2018`,
   `stock_off_max_diff = 0.00e+00`). Output: `lora/lora_plan5_v15_2_unified.safetensors` (`fp32`,
   rank 32, `7.55M` params, `klm-vm` drop-in).

## Matched v15.2 bolt-ons (fp16)

- **`session_ngram_hint_v15_2.safetensors`** (`525K` params, `1.05 MB`) — `--hint`. Exact GPU
  miss-parity `0.00e+00`, active hit delta `7.1817` (`results/v15_2_dlsa_bench.txt`).
- **`mtp_bolton_v15_2.safetensors`** (`2.23M` params, `4.47 MB`) — strictly detached (`0.0000`
  `t+1` BPB tax), warmed up `4,000` cached steps (`92.0 s`) on frozen `v15.2` hidden states. New
  all-time highs across every stream (`results/mtp_warmup_v15_2_report.json`):
  - `edit`: **MTP-2 53.87%**, **MTP-3 45.75%** (vs `v15.1` 52.20% / 44.32%)
  - `tool`: **MTP-2 55.08%**, **MTP-3 47.58%** (vs `v15.1` 53.41% / 45.78%)
  - `assistant`: **MTP-2 50.09%**, **MTP-3 42.83%** (vs `v15.1` 48.03% / 40.91%)
- **`dlsa_router_v15_2.safetensors`** (`149,088` params, `293.6 KB`) — `--dlsa --dlsa-budget 2048`.
  Distilled `33.7 s` over 32 `22K–128K` docs (`results/dlsa_distill_v15_2_report.json`). Achieves
  **100.0% / 100.0% / 100.0% / 100.0%** exact-value and token recovery on 3-needle dev NIAH at
  `8K / 32K / 64K / 128K` at **both** `budget=4096` (`0.010` NLL @ `128K`) and `budget=2048`
  (`0.005` NLL @ `128K` — `64×` sparser far-field KV reads, up from `v15.1`'s `75%` at `64K`).

## Agentic editing (repo-disjoint dev, 120 items)

| Stream | v15 warm | v15.1 | **v15.2** (BPB ↓ / top-1 ↑) |
|---|---:|---:|---:|
| edit | 0.6189 / 80.55% | 0.3613 / 87.93% | **0.3196 / 89.21%** (`scale` 0.2864 / 90.12%, `ost` 0.3722 / 87.77%) |
| tool | 0.7159 / 79.15% | 0.4035 / 87.07% | **0.3520 / 88.50%** |
| assistant | 0.8323 / 72.78% | 0.5373 / 80.79% | **0.4810 / 82.39%** |

## Long context & D-LSA GPU speed (`4K → 256K`)

3-needle real-code dev NIAH (`n = 6/6/4/4` per length — smoke signal, not a full benchmark):
- **Dense (`v15.2`):** `8K 100% (0.000)` / `32K 100% (0.000)` / `64K 100% (0.000)` / `128K 100% (0.018 NLL, 99.0% tok)`
- **Sparse `D-LSA @ budget=2048`:** `8K 100% (0.000)` / `32K 100% (0.000)` / `64K 100% (0.000)` / `128K 100% (0.005 NLL, 100.0% tok)`

`klm-vm dlsa-bench` on RX 7900 XTX (`merged_lora=true`, `hint=true`, `dlsa=true`, `399 MiB` weights + `1,574 MiB` 256K cache+centroids = `1.93 GiB` total VRAM; `256K` centroids built in `9.49 ms`; raw output in `results/v15_2_dlsa_bench.txt`):

| Context | Dense (tok/s ↑) | D-LSA@4K (tok/s ↑) | D-LSA@2K (tok/s ↑) | Speedup@2K ↑ |
|---|---:|---:|---:|---:|
| 4K | 284.5 | 276.6 | 284.3 | 1.00× |
| 32K | 77.5 | 230.0 | 283.6 | 3.66× |
| 64K | 38.4 | 194.2 | 241.2 | 6.28× |
| 128K | 18.3 | 141.2 | 178.6 | 9.77× |
| 256K | 7.9 | 137.6 | 172.5 | 21.93× |

## Live native GPU suite (`klm-vm serve --select-n 1 --triad --engram-nk --hint --dlsa --rope abf1e7 --self-spec`)

| Suite | v14 | v15.1 | **v15.2** |
|---|---:|---:|---:|
| `v14_think_wasm_eval` (60 unseen ISA v8) ↑ | 73.3% (44/60) | 58.3% (35/60) | **71.7% (43/60)** (`EXP 100%`, `LOG 100%`, `POW 77.8%`, `TRIG 40.0%`, `POPCNT 85.0%`, `think 78.3%`) |
| `v13_wasm_eval` (120 unseen ISA v7) ↑ | 96.7% (116/120) | 91.7% (110/120) | **86.7% (104/120)** (`21/26` families `100%`; `wasm_arith_i64` `2/10`) |
| `GSM8K-100` (greedy) ↑ | 16.0% | 19.0% | **19.0% (19/100)** |
| `v5_algebra_100` ↑ | 81.0% | 92.0% | **92.0% (92/100)** |
| `ZebraLogic-61` ↑ | 80.3% | 77.0% | **73.8% (45/61)** (`h2 85.7%`, `h3 57.7%`) |
| `v12_sys_eval` Q1 / Q3 defer / Q4 SAY ↑ | 20/20 | 20/20 | **20/20 Q1**, **18/20 Q3 defer**, **22/22 Q4 SAY** |
| `v12_chat_eval` bogus math/WASM (60) ↓ | 3.3% | 5.0% | **1.7% (1/60)** (`95.0%` `<VM_SAY>`) |
| Tier-2 `RepoMem` (`--repo`) | — | 27.7 ms | **25.5 ms** (`5` hits) |

## Artificial Analysis mobile set (same GPU serve config, `--select-n 1`)

| Suite | v14 | v15.1 | **v15.2** |
|---|---:|---:|---:|
| `IFBench-300` (loose / strict) ↑ | 12.3% | 19.0% / 14.7% | **13.7% / 13.7%** (`41/300`, `0` err, `6` trunc; `29` routed to `<VM_BIG>`) |
| `MATH-500` (single-sample greedy) ↑ | 4.0% *(n=16 maj)* | 1.8% (9/500) | **4.8% (24/500)** (`2.67×` `v15.1`, beats `v14` `n=16`!) |
| `BFCL v4 multiple` (200, official AST) ↑ | 7.0% | 0.0% (0 calls) | **7.5% (15/200 AST; 156/200 calls emitted)** |
| `BFCL v4 irrelevance` (240) ↑ | 83.8% | 100.0% *(degenerate)* | **69.6% (167/240 non-degenerate refusal; 73/240 FP calls)** |

## Honest residuals

1. **`v13_wasm_eval` `wasm_arith_i64` (`2/10`, overall `86.7%` vs `v14`'s `96.7%`):** 21 of 26 ISA v7
   families are `100%`, and `8` of the `16` misses sit in `wasm_arith_i64` (multi-term `a*b+c*d+e*f`
   7-local templates). We stopped after one 3.87-minute nudge rather than over-tuning to 10 eval
   items.
2. **`ZebraLogic-61` (`73.8%`) and `IFBench-300` (`13.7%`):** `ZebraLogic` is `-3.2 pp` vs `v15.1`
   (`-6.5 pp` vs `v14`), and `IFBench` is `-5.3 pp` loose vs `v15.1` (while `+1.4 pp` above `v14`)
   largely because `v15.2`'s restored epistemic gate deferred 29 prompts to `<VM_BIG>` (vs 2 in
   `v15.1`) when running offline without `--big-url`.
3. **Ring-1 `<VM_PRINC>` key accuracy:** Live `<VM_PRINC>` dispatch is restored (`githome →
   ~/.githome`, `gigul2 strata port → 8081 (http://127.0.0.1:8081/v1)`), but on 4 smoke probes one
   prompt deferred (`<VM_BIG>`) and one (`gigul2 GPU`) returned the LAN IP entry (`192.168.1.251`) —
   query-key matching inside `PrincipalStore` can be sharpened further.
4. **BFCL precision/recall trade-off:** Restoring native tool calling unlocked `7.5%` AST on
   `multiple` (`156/200` calls emitted, beating `v14`), at the cost of `73/240` false-positive calls
   on `irrelevance` (`69.6%` vs `v14`'s `83.8%`).
5. **Small-n NIAH & 256K caveat:** Dev NIAH is `n = 6/6/4/4` per length (smoke signal, not a broad
   long-context proof), and native training stops at `128K` (`256K` is D-LSA routing bench and
   CPU-offload probe territory).
