# 02 — Architecture

## The pieces

```
prompt ──► KLM-1.6 (99M) ──► one route token ──► Zig engine ──► answer
              ▲   │                                │
              │   └── 60 surgical VM rows ─────────┘  (4100..4159)
              │
       toggleable LoRA (29 MB, r=32, blocks 12..23)
              │
       adapter OFF reference ═══► Pass-1 TRIAD, Q4 introspection, <VM_LOCAL>
```

- **Base model**: `MinimaLabs/KLM-1.6`, 99M parameters: 18 Gated DeltaNet blocks, 6 GQA
  blocks, one sparse Engram n-gram memory (125k bigrams + 38k trigrams × 32 dims).
  Apache-2.0, base-only.
- **Adapter**: rank-32 LoRA over blocks 12–23 (29 MB in fp32), warm-started from v8 and
  trained for one epoch on 71,435 zero-leakage v12.4 rows (loss 0.4462, 3.62M target
  tokens, 14.54 GiB peak VRAM, `0.00e+00` pre/post adapter-OFF parity).
- **Engine**: `klm-vm`, a single Zig binary (wasm3 embedded) with no runtime dependencies. CPU (AVX2,
  `--threads`) or RX 7900 XTX via HIP (`--device gpu`, fp16 by default, `--gpu-fp32`
  opt-in). Serves OpenAI-compatible JSON/SSE, a built-in web chat UI, and the CLI
  surfaces `chat`, `agent`, `simulate`, `introspect`, `sample`, `best-of-n`.

## The ISA, v8 (152 surgical tokens)

The vocabulary is the stock 4,100 BPE rows plus 152 surgical rows used by the ISA
(`4100..4251`), inside a `VOCAB_ROWS = 4352` table (100 additive slots still free). When the adapter is off, those rows are proven
bit-identical to the stock model (`0.00e+00` drift).

| Slots | Tokens |
|---|---|
| `4100..4108` | `<VM_CALC> <VM_BC> <VM_PRINC> <VM_LOCAL> <VM_ABST> <VM_BIG> <VM_END> <VM_OUT> </VM_OUT>` |
| `4109..4131` | 23 core bytecode ops (`<VM_OP_PUSH … HALT>`) |
| `4132..4139` | 7 extended ops + `<VM_ERR>` |
| `4140..4151` | `<VM_SAT> <VM_CSP> <VM_FOL>` and their keywords |
| `4152..4156` | `<VM_EQN> <VM_LET> <VM_LOOP> <VM_BR_IF> <VM_END_BLK>` |
| `4157..4158` | `<VM_SH>` (shell action), `<VM_SAY>` (concise speech) |
| `4159` | **`<VM_SYS>`** — the self-introspection/control bus (ISA v6) |
| `4160..4239` | `<VM_WASM>` compute sandbox: 80 WebAssembly opcode tokens (v13) |
| `4240..4251` | **v14**: `<VM_THINK>`, `</VM_THINK>`, unsigned i64 compares, `popcnt`, `sin/cos/log/exp/pow` |

`<VM_SYS>` takes sub-commands rather than new tokens, so the vocabulary is full but the
capability surface is not:

```
<VM_SYS>quad<VM_END>      → <VM_OUT>Q2 0 206</VM_OUT>     (Q-quadrant, score, aux)
<VM_SYS>dh15<VM_END>      → adapter-OFF vs ON mid-layer steering distance
<VM_SYS>off_ent<VM_END>   → base-model entropy / top-3 surprise
<VM_SYS>mip<VM_END>       → 1 − 2^(−1/N) for the current cluster
<VM_SYS>mark<VM_END> / rewind / commit   → KV+GDN checkpoints
<VM_SYS>nll<VM_END> / nk / ctx / stat    → live telemetry
```

## Exactness machinery (why a 99M model can be trusted on some tasks)

| Engine | What it solves | Measured |
|---|---|---|
| `<VM_BC>` | Turing-complete stack+register bytecode, 16-bit RAM (65,536 cells), structured loops | `fib(30)` in microseconds, 295M VM steps/s |
| `<VM_EQN>` | exact rational algebra (i128 ℚ, Gauss–Jordan), named variables | algebra 96–100% greedy |
| `<VM_SAT>` / `<VM_CSP>` / `<VM_FOL>` | declarative logic, constraint satisfaction, Horn-clause closure | K&K P2–P6 100%, ZebraLogic 86.9% |
| `<VM_SH>` | shell command as a real tool call (guarded against destructive commands) | 74% executable sandbox pass@1 in the v11 lineage |

The symbolic coprocessors are the reason small-model accuracy is possible at all: the
model transcribes the problem, the engine searches. The failure mode moves to
transcription, which is exactly where the calibration work applies.

## Checkpointing: the 104 µs "simulate, then roll back"

`SnapshotStack` stores the 18 GDN-2 recurrent states, short-conv windows, n-gram history
and logits (≈4.82 MiB) — not the KV bytes — so save/restore is O(1):

| Backend | Save | Restore | Logit drift | Token mismatches |
|---|---:|---:|---:|---:|
| CPU 4T (fp32) | 406 µs | 836 µs | 0.00e+00 | 0/16 |
| RX 7900 XTX (fp16) | **63 µs** | **107 µs** | 0.00e+00 | 0/16 |

With `--local-rewinds k --pprod-min 0.70`, a turn that trips a VM error or drops below
the confidence threshold is rewound and regenerated cleanly, locally, before anything is
escalated. That replaced "append the error and try again" — which measurably did not
work, because the model kept reproducing its own typos from the polluted context.

## Serving pipeline

`klm-vm serve` exposes `POST /v1/chat/completions` (JSON and SSE), `GET /health`,
`GET /v1/models`, and a zero-dependency chat UI at `GET /` and `GET /chat`. Per request:

1. **Pass 1** (adapter OFF): TRIAD telemetry, adapter-OFF entropy, `N_k`, cluster MIP.
2. **Pass 2** (adapter ON): the model emits one route token, optionally after a bounded
   (≤4) autonomous `<VM_SYS>` loop whose results are injected into the live cache.
3. **Gates**: prose guards on `<VM_LOCAL>`/`<VM_SAY>` (4-gram no-repeat, slot masking, list-spill trim), Q4 ideology veto (`--q4-thr`), humility veto (`--humility-probe`), IDK
   (`--pprod-min` / `--idk-thr`), local rewinds, then dispatch.
4. **Dispatch** to the coprocessor; on failure a clean `DISPATCH_FAIL` (never a raw
   program dump), then escalation via `--big-url` or an honest abstention.

Every response carries `x_klm`: `quad`, `route`, `p_prod`, `dh15`, `offH`, `mip`,
`q4_score`, `sys_calls`, `rewinds_used`, `idk_veto`, `q4_veto`, `humility_veto`,
`used_think`, `think_tokens`, `policy_active`, `nll_mean`, `finish_reason`.

### Thinking and policies (v14)

`<VM_THINK> … </VM_THINK>` gives the model a private plan before it emits code, decoded at
`--think-temp` (exploration) while everything after the closing tag is decoded at
`--exec-temp` (usually 0). A `--policy file.wasm` module is consulted every step: it may
change the temperature or request a KV rewind. Two reference policies (285 B / 313 B) ship
in `policies/`; they are plain WebAssembly and need no engine rebuild.

### Context (v14)

`--max-ctx 8192 --rope yarn` enables the 8K YaRN/ABF RoPE path, bit-exact between the
PyTorch training code and the Zig engine. The server preserves prior user/assistant/tool
turns when a request has more than one user message.

## Sampling defaults

Two operating points, because they answer different questions:

- **Conversation / tool use:** `--select-n 1` (greedy). This is the regime the adapter was
  trained in; sampling it at T=1.5 makes the router leave its trained distribution.
- **Mathematical work:** `--select-n 16 --select-temp 1.5` with **NLL selection**. draw 16 candidates in one batched GPU pass,
keep the one the model found most probable. On the 7900 XTX this costs 0.43–0.64 s per
request and 691 MiB VRAM. It improves single-sample accuracy by +45 pp on algebra and
+33 pp on SVAMP at T=2.0, and by +23/+9 pp at the default T=1.5; beyond 16 samples the
selectors saturate (see [`05-limitations-and-honesty.md`](05-limitations-and-honesty.md)).
