# Release notes — v12.4 (2026-12-04)

`v12.4` is a forensic fix pass over `v12.3`. It recovers the reasoning that `v12.3`
diluted, and it measures self-knowledge honestly: the previous `18/20` was 14 memorised
probe questions plus two grader false positives, not generalisation.

## What v12.3 got wrong — six defects, all fixed

1. **Probe leakage.** The blocklist only globbed `*eval*/*test*/*val*` files and only read
   the `prompt`/`question` keys. The new probes were `*_probe.jsonl` with key `q`, so
   **14/20 self-probes and 10/10 completion probes appeared verbatim in training**.
   Fixed: the blocklist now covers `*_probe.jsonl` and key `q` (9,220 prompts, 43 files),
   and the corpus builder asserts `probe_leakage_self == 0` and `probe_leakage_rep == 0`.
2. **Two grader false positives.** A bare substring match passed "escalate to the police"
   for the escalation question and a garbage loop for the quadrants question. Fixed: the
   grader rejects 4-gram loops, `<VM_SAY>` leaks and off-topic escalation collisions, and
   reports `strict` and `raw` separately.
3. **Hardcoded `[TEL alarm=0 H=LOW]` on every new row.** 4,180 rows (5.7% of the corpus,
   five times the whole ZebraLogic training set) all arrived with one telemetry header,
   which both diluted reasoning and left the model unable to route prompts arriving with
   `alarm=1`/`H=HIGH`. Fixed: 984 lean rows spread over all four headers
   `(alarm, H) ∈ {0,1}×{LOW,HIGH}`, ~30% wrapped in `<VM_SYS>quad → Q2 → <VM_SAY>`, and
   full replay retention for the ZebraLogic and GSM8K families.
4. **Rotating answers survived in the limit prompts**, so "why did you give 25 answers?"
   was trained on four unrelated answers. Fixed: a 1-to-1 mapping; the live answer is now
   on target.
5. **Three engine routing/decoding gaps:** `<VM_LOCAL>` still received a synthetic `[TEL]`
   header the stock base model was never trained on; the flat −0.5 penalty could not stop
   distinct-token numbered lists; and the escalation preamble hardcoded the version string.
   Fixed: raw prompt for LOCAL + `trimLocalListSpill`, `applyProseGuards` (frequency
   penalty, exact 4-gram no-repeat, masking of `>= 4100` slots except `<VM_END>`), and a
   dynamic `formatEscalationPrompt(…, cfg.model_name, …)`. Unit-tested.
6. **Report drift:** the saved checkpoint's loss was 0.4509, not the 0.4543 quoted. Fixed
   by a single clean run recorded in one summary.

## Results

| Suite | v12.2 | v12.3 | **v12.4** |
|---|---:|---:|---:|
| `v12_sys_eval` (60) | 60/60 | 60/60 | **60/60** |
| Dolly `<VM_SAY>` | 95.0% | 95.0% | **96.7%** |
| Dolly bogus math | 1.7% | 5.0% | **1.7%** |
| IFBench bogus math | 0.0% | 0.0% | **0.0%** |
| algebra-100 | 96% | 95% | **96%** |
| K&K P4 | 100% | 100% | **100%** |
| GSM8K-100 | 20% | 18% | **23%** |
| ZebraLogic-61 | **86.9%** | 77.0% | 80.3% |

| Probe (100% out-of-sample) | v12.2 | v12.3 | **v12.4** |
|---|---:|---:|---:|
| Self-knowledge exact / strict (20) | 1/20 | 2/6 true | **12/20 / 13/20** |
| Completion in one sentence (10) | 0/10 | 8/10 memorised | **9/10** |
| Numbered-list spam (10) | — | — | **0/10** |
| Malformed premise fixed (2) | 0/2 | 2/2 memorised | **2/2** |

## Engine behaviour worth knowing

- `<VM_LOCAL>` now receives the **raw user text** (no `[TEL …]` wrapper) and its output is
  trimmed before any `\n2.` / `\nB:` / `\nQ:` spill. Tested on v12.2 and v12.3 before
  training: this alone turned "1. Rome 2. Milan …" into "Rome. …" and Japanese quiz
  garbage into "Tokyo, Japan. …".
- Prose guards apply **only** to `<VM_LOCAL>`/`<VM_SAY>`; maths and logic decoding is
  untouched.
- Escalations carry a short system context naming the active model, so a big model answers
  about this system instead of denying it exists.

## Honest residuals

- **7/20 self-knowledge misses** (`<VM_SYS>` bus, mobile, uncertainty axes, Q4, author,
  sonnet, binary size). A 1-epoch 99M LoRA at 1.38% corpus weight has a real ceiling; the
  architectural fix is dynamic self-facts via `<VM_SYS>`/Principal store, not more
  memorisation.
- **World trivia is not memorised** (4/10 exact on unseen capitals/planets/elements). The
  right behaviour for a 99M model is to route cleanly and defer, which v12.4 now does.
- **ZebraLogic is still below v12.2** (80.3% vs 86.9%). v12.2 remains the reasoning best;
  v12.4 is the balanced release (self-knowledge + reasoning + chat).

## Reproduce

```bash
~/python3-venv/torch313-rocm/bin/python -u scripts/plan5_v12_4_corpus.py
~/python3-venv/torch313-rocm/bin/python -u scripts/klm_plan5_v4_train.py \
  --data data/v12_4_introspective_chat_train.jsonl \
  --init-adapter artifacts/2026-11-28-klm-plan5-v8/lora_plan5_v8.safetensors \
  --out-dir artifacts/2026-12-04-klm-plan5-v12.4 --out-name lora_plan5_v12_4.safetensors \
  --model-tag klm-1.6-plan5-v12.4 --epochs 1 --lr 1.6e-4 --max-vram-frac 0.80
```

Full internal report: `docs/klm-plan5-v12.4-2026-12-04.md` in the project tree.
