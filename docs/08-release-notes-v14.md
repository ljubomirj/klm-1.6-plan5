# Release notes — v14 (2026-12-06)

Four upgrades in one pass, each measured separately: loop-conditional LoRA, a real thinking
phase with phase-split temperature, `wasm3` inference-control policies, and 2K → 8K context.

## Stage 1 — W6 `LoopConditionalLoRA` in blocks 8–15

The W6 loop from the Strata lineage became a per-layer conditional LoRA: the loop runs only
inside `<VM_THINK>`, and the adapter re-weights blocks 8–15 on each iteration. Verified with
`zig build test` (35/35) and parity before/after training (`0.00e+00`).

## Stage 2 — ISA v8 (152 tokens), `<VM_THINK>`, phase-split temperature

- 12 additive tokens at rows `4240..4251` (`VmToken.COUNT = 152`), 100 slots still free inside
  `VOCAB_ROWS = 4352`; no `.hsaco` change, base rows untouched.
- `<VM_THINK> … </VM_THINK>` is a private plan before the tool call (20–80 tokens), trained on
  GSM8K/CSP and real OpenMathReasoning/OpenMathInstruct rationales.
- **Phase-split temperature** in both the single-turn and batched GPU paths: `T=0.85` inside the
  thinking block (cooling after 48 steps), `T=0.0` outside; `splitThinkPrefix()` also feeds
  `--select-n` candidate scoring, so majority voting sees only the executed part.
- **Sandboxed transcendentals**: `env.sin/cos/log/exp/pow` are linked into wasm3 through
  `m3_LinkRawFunction`, with traps on `log(x<=0)` and non-finite `pow`. The import section is
  emitted only when transcendental opcodes appear, so v13 WASM binaries stay byte-identical.
- Unsigned i64 compares (`lt_u/gt_u/le_u/ge_u`) and `popcnt` unblock more `zig cc -Os` output.
- Typed `1,800`-char `[TOOLS] fn(p:int,p2:str): desc [/TOOLS]` headers lifted BFCL v4
  multiple-choice AST accuracy 4.5% → 7.0% and irrelevance 81.7% → 83.8%.

### Corpus and training

`scripts/plan5_v14_think_wasm_corpus.py`: 12,065 blocked eval prompts (BFCL v4, MATH-500, IFBench,
v13 and v14 evals, `*_probe.jsonl`), **0 leaks**. 127,172 rows: 105,524 carried v13.2 rows,
13,596 algebra replay (1.5×), 2,007 wasm3-verified transcendental/bitwise rows, 2,106 GSM8K/CSP
thinking rows, 739 wasm3-verified OpenMath thinking+WASM rows, 3,200 typed-tool rows. That is
4,252 `<VM_THINK>` rows and 28,797 `<VM_WASM>` rows.

Trained 2 epochs cosine (`1.2e-4 → 1.2e-5`) warm-started from v13.2 (140 → 152 surgical rows),
loss 0.1838 → 0.1196, 6.49M target tokens/epoch, 14,891 MiB peak VRAM, 5,812 s, `0.00e+00` parity.

### Results (v13.2 → v14)

| Suite | v13.2 | v14 |
|---|---:|---:|
| `v14_think_wasm_eval` (60 unseen ISA v8) | n/a | **73.3%** (popcnt 95, exp 100, log 85.7, pow 77.8, trig 40) |
| `v13_wasm_eval` (120 unseen ISA v7) | 98.3% | **96.7%** |
| `v12_sys_eval` (60) | 100% | **98.3%** |
| Dolly chat (60) | 96.7% / 1.7% bogus | **95.0% / 3.3%** |
| algebra-100 | 76.0% | **81.0%** |
| ZebraLogic-61 | 78.7% | **80.3%** |
| K&K P4 | 100% | **99%** |
| MATH-500 (n=16) | 6.0% | 4.0% |
| IFBench-300 | **16.3%** | 12.3% |

## Stage 3 — `wasm3` inference-control ABI

`--policy file.wasm` loads a sandboxed module (2 MiB memory cap, 50M gas/call) that the decoder
consults per step: `want_rewind(...)` and `temperature(...)`. Two reference policies ship:

- `think_split_policy.wasm` (285 B): `T=0.85` inside think, cooling to 0.45 after 48 steps,
  `T=0` outside; rewind on VM failure or Q2/Q3 with `p_prod < 0.25`.
- `adaptive_rewind_policy.wasm` (313 B): a stateful `high_ent_streak` counter cools rambling
  thoughts to 0.25 after 8 high-entropy steps and allows up to 3 rewinds.

| Arm | Config | v14 eval | GSM8K | policy | rewinds |
|---|---|---:|---:|---:|---:|
| A | greedy | **44/60** | 16% | 0 | 0 |
| B | think-temp 0.85 | 41/60 | 16% | 0 | 0 |
| C | think_split policy | 42/60 | 17% | 100% | 21/47 |
| D | adaptive_rewind policy | 42/60 | **20%** (50) | 100% | 26/30 |
| E | select-16 majority + think 0.85 | **44/60** | 18% | 0 | 0 |

Single-sample high-temperature thinking alone loses accuracy at 99M; it pays only with a policy's
rewind or 16-way majority voting. The stateful policy trimmed thinking from 41.1 to 37.9 tokens live,
with no recompilation.

## Stage 4 — 8K context (YaRN/ABF) and multi-turn history

- CPU/GPU parity at `--max-ctx 8192`: exact `1e-5` fp32 agreement for `stock`, `ntk100k` and `yarn`
  (478 MiB fp32, 217–237 tok/s GPU).
- `serve` now preserves full prior user/assistant/tool turns (up to 22,000 chars) when
  `user_msg_count > 1`, while single-turn requests stay bit-identical.
- `klm_stage4_yarn8k_adapt.py` monkey-patches PyTorch `rope()` to match `klm.zig:setRopeMode(.yarn_8k)`
  bit-for-bit (plus O(T) causal attention), then trains 1 epoch (587.8 s, loss 0.1038, `0.00e+00`
  parity) on 1,000 disjoint 1K–5.5K-token multi-turn needle/math conversations and 2,000 v14 replay
  rows → `lora_plan5_v14_8k.safetensors`.

| Config (8K) | 1.7K | 3.6K | 7.4K | short-ctx |
|---|---:|---:|---:|---:|
| v14 + `--rope stock` | 20% | 0% | 0% | 96.7% |
| v14 + `--rope yarn` | 30% | 20% | 0% | — |
| **v14-8k + `--rope yarn`** | **70%** | **50%** | **10%** | **96.7%** |

## Honest residuals

1. **7.4K is extrapolation** (10%) — the adaptation mix stopped at ~5.5K; more 7.5K data and a
   second epoch should bring it to the 3.6K level.
2. **Trig is 40%** vs 78–100% for popcnt/exp/log/pow: degree→radian `pi/180` precision. A radian
   curriculum (and a law-of-cosines task family) is the fix.
3. **Thinking rarely fires on GSM8K** (2% vs 78% on v14_eval), so phase-split thinking has not yet
   lifted GSM8K/MATH-500.
4. **5 cumulative epochs**: v14 started from a 3-epoch v13.2, which cost IFBench-300 4 pp. The next
   major pass (v14.1) should warm-start from v8 with two fresh cosine epochs over the unified corpus.
5. MATH-500 at n=16 dropped (6.0% → 4.0%) because `exec_temp=0.0` reduces diversity when thinking
   is skipped.
