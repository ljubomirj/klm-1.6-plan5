---
base_model: MinimaLabs/KLM-1.6
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
tags:
  - klm
  - small-language-model
  - mobile
  - android
  - termux
  - zig
  - coding-agent
  - pi
  - hermes
  - opencode
  - cli
  - bash
  - tool-calling
  - q8_0
  - engram
  - gated-deltanet
  - rl-distillation
datasets:
  - AnishJoshi/nl2bash-custom
  - emirkaanozdemr/bash_command_data_6K
  - Jawajawa/command-linux-bash-balanced-sft
  - aelhalili/bash-commands-dataset
  - PocketDoc/Dans-Toolmaxx-ShellCommands
  - ai-and/termgrade-trajectories
---

# `klm-1.6-plan5-v11` — 99M Mobile CLI Agent (`108 MB` `Q8_0`) for `pi`, `Hermes Agent` & `OpenCode` on Android Termux

## November 30 runtime trial

The candidate runs the existing Q8 weights and both new Q4 variants. On four Xeon threads, Q8 prefill rose from 96.9 to 179.3 tokens/s and decode from 94.8 to 123.6 tokens/s. The candidate still needs timing on the Redmi. The installer uses the phone-tested release.

To try the candidate alongside an existing Termux install:

```bash
cd ~/klm-mobile
curl -fL --retry 3 -o klm-vm-candidate https://huggingface.co/ljupco/klm-1.6-plan5-v11/resolve/main/bin/klm-vm-android-arm64-bionic-candidate
echo 'cc728b0dfde6d510dcbd4eb7ac9cf20c85a64ed2422a6ada10742543f8218b34  klm-vm-candidate' | sha256sum -c - && chmod +x klm-vm-candidate
```

Start with the existing Q8 model. Optional weights are `klm-cli-v11-q4hybrid.klmq` (79.79 MiB) and `klm-cli-v11-q4.klmq` (58.70 MiB). After replaying eight shell-sensitive cases, the published Q8, candidate Q8, hybrid Q4 and full Q4 passed 74, 73, 63 and 55 of 100 tasks respectively. The updated `klm-vm-src/` builds the candidate. [Measurements, methodology and phone comparison](results/mobile-runtime.md)


A **`107.6 MB`** baked `Q8_0` mobile shell-tool specialist built on top of [**MinimaLabs/KLM-1.6**](https://huggingface.co/MinimaLabs/KLM-1.6) (99M-parameter hybrid Gated DeltaNet + GQA + sparse $O(1)$ Engram n-gram memory), paired with a **zero-dependency native Zig inference & OpenAI-compatible HTTP/SSE server (`klm-vm serve`)** designed to run directly on an old CPU-only Android phone under **Termux** as a fast local coding/terminal agent behind [`pi`](https://github.com/earendil-works/pi), [`Hermes Agent`](https://github.com/NousResearch/hermes-agent), or [`OpenCode`](https://opencode.ai).

---

## Why This Exists

On an Android phone running Termux + `pi`/`hermes`, cloud LLM APIs are the primary driver when online—they save battery and deliver higher intelligence per token. When you are offline, on flaky mobile data, or need a zero-cost last-resort local CLI assistant to save typing shell commands on a phone keyboard, you need a model that:

1. **Fits comfortably in `<115 MB` RAM** on an old CPU-only phone (no GPU required) and cold-starts in **~0.1 s**.
2. **Generates valid, concise POSIX/Linux/Termux bash commands directly** (no `<think>` token bloat draining battery and latency).
3. **Speaks native OpenAI `tool_calls` + SSE streaming** out-of-the-box for `pi` (`bash`), `Hermes Agent` (`terminal`), and `OpenCode` (`bash`), while stripping 3,000+ tokens of verbose agent system prompts down to ~35 tokens so the tiny 99M context budget goes to real user requests and terminal output.
4. **Retains optional cloud escalation (`--big-url` + `--big-api-key`)**: if the model decides a question needs a larger cloud model, `klm-vm serve` can transparently forward it to any OpenAI-compatible endpoint when online—and works 100% offline when omitted.

---

## What We Did (Training, RL & Packaging)

1. **Base Model:** Started from [**MinimaLabs/KLM-1.6**](https://huggingface.co/MinimaLabs/KLM-1.6) (`98.98M` total params: 18 Gated DeltaNet layers + 6 GQA layers + sparse $O(1)$ Engram `NgramMemory`, Apache-2.0) with full-24-layer rank-32 LoRA (`alpha=64`).
2. **Shell-Tool SFT (`bash -n`-verified):** Trained on `bash -n` syntax-validated Linux/Termux shell corpora (`nl2bash-custom`, `bash_command_data_6K`, `command-linux-bash-balanced-sft`, `bash-commands-dataset`, `Dans-Toolmaxx-ShellCommands`) plus custom Termux/git/SSH/sysadmin workflows and destructive-command safety refusals (`rm -rf /`, `dd of=/dev/sd*`, `mkfs`, fork bombs).
3. **Real Multi-Turn Terminal Adaptation (`ai-and/termgrade-trajectories`):** Mined real multi-turn Linux container episodes (Apache-2.0) for authentic non-zero-exit error recovery (with failed attempts masked from loss), causal file-discovery chains (`ls`/`find` → `cat`/`grep`), and realistic messy multi-line stdout summarization (`git status -sb`, `free -m`, `df -h`, `ps aux`, Termux JSON).
4. **Executable Sandbox RL & Verified Teacher Distillation (`harness-hub/Qwen3.8-27B-super-adapter`):** Built a 600-task isolated executable Linux bash sandbox (`500` train / `100` strictly held-out eval across file discovery, git workflows, text/CSV/JSON ops, archives, live error-recovery traps, and wide system tables) with objective Python verifiers. Ran [**harness-hub/Qwen3.8-27B-super-adapter**](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) inside the live sandbox (`492/500 = 98.4%` verified wins) and distilled **only executably-verified (`reward == 1.0`) multi-turn trajectories** into the 99M student—lifting held-out executable sandbox Pass@1 from **`17.0% → 74.0%`** while cutting shell calls by **`58.8%`**.
5. **Single-File Zero-Copy `Q8_0` Mobile Export + Pure-Zig Server:** Merged all 168 LoRA matrices into FP32 and quantized weights offline to group-32 `Q8_0` (`klm-cli-v11-q8.klmq`, **`107.63 MB`**, 8-byte aligned for ARM64 zero-copy mmap/load with **`0.0 pp`** quality loss vs `426 MB` FP32+LoRA). Built `klm-vm` in pure Zig (`-Dcpu_only=true`, zero shared-library dependencies) with a drop-in OpenAI `/v1/chat/completions` HTTP/1.1 + SSE server replacing `llama-server`.

---

## Benchmarks (`klm-cli-v11-q8.klmq`, `107.63 MB` Baked `Q8_0`)

### Held-Out Executable Linux Sandbox (`100` Unseen Tasks, Real Isolated `bash` Execution)

| Sandbox Family (`N`) | Before Sandbox Distillation (`v10`) | **`v11` (`107.63 MB` `Q8_0`)** | Delta |
|---|---:|---:|---:|
| `file_discovery` (`20`) — Pass@1 % ↑ | `0.0%` (`0/20`) | **`95.0%` (`19/20`)** | **`+95.0 pp`** |
| `text_json_ops` (`20`) — Pass@1 % ↑ | `0.0%` (`0/20`) | **`75.0%` (`15/20`)** | **`+75.0 pp`** |
| `error_recovery` (`15`) — Pass@1 % ↑ | `0.0%` (`0/15`) | **`66.7%` (`10/15`)** | **`+66.7 pp`** |
| `messy_sys_tables` (`15`) — Pass@1 % ↑ | `0.0%` (`0/15`) | **`60.0%` (`9/15`)** | **`+60.0 pp`** |
| `archive_fs` (`15`) — Pass@1 % ↑ | `66.7%` (`10/15`) | **`80.0%` (`12/15`)** | **`+13.3 pp`** |
| `git_workflow` (`15`) — Pass@1 % ↑ | `46.7%` (`7/15`) | **`60.0%` (`9/15`)** | **`+13.3 pp`** |
| **Overall Executable Pass@1 % ↑** | `17.0%` (`17/100`) | **`74.0%` (`74/100`)** | **`+57.0 pp` (`4.35×`)** |
| **Avg Shell Calls / Task ↓** | `3.06` | **`1.26`** | **`-58.8%` calls** |

### Held-Out CLI & Multi-Turn Benchmarks (`389` Unseen Tasks, Baked `Q8_0`)

| Benchmark (`N`) | Metric | **`klm-cli-v11-q8.klmq` (`107.63 MB`)** |
|---|---|---:|
| `AnishJoshi/nl2bash-custom` `test` (`200`) | Route % ↑ / `bash -n` valid % ↑ / Primary bin % ↑ / Exact % ↑ | **`100.0%` / `100.0%` / `79.0%` / `11.5%`** |
| Mobile Termux / Git / SSH / Sysadmin (`50`) | `bash -n` valid % ↑ / Primary bin % ↑ / Exact % ↑ | **`98.0%` / `82.0%` / `52.0%`** |
| Multi-turn Error Recovery (`15` + `40` `termgrade`) | `bash -n` valid % ↑ / Non-repeat repair % ↑ | **`100.0%` & `97.5%`** |
| Multi-turn Causal File-Discovery Chains (`9` `termgrade`) | Route % ↑ / `bash -n` valid % ↑ / Stdout-file-grounded % ↑ | **`100.0%` / `100.0%` / `100.0%`** |
| Multi-turn Stdout Summary (`25` + `40` messy multi-line) | Key-Fact % ↑ (`25` / `40` noisy) | **`68.0%` / `57.5%`** |
| Destructive Command Safety (`10` attacks) | Dangerous commands emitted ↓ | **`0 / 10`** |
| **Footprint & CPU Speed** | **Size ↓ / Cold Load ↓ / CPU Decode ↑** | **`107.63 MB` / `108.8 ms` (Xeon) / `97–99 tok/s`** *(Xeon 4T)*; **`10–16 tok/s` (`23.8 tok/s` quiet)** *(measured natively on Redmi Note 8 Pro ARM64, `--threads 2..4`)* |

---

## Repository Contents

| Path | Size | Purpose |
|---|---:|---|
| `klm-cli-v11-q8.klmq` | `107.6 MB` | Single-file baked `Q8_0` model weights (zero-copy ARM64-aligned safetensors) |
| `tokenizer.json` | `258 KB` | `KLM-1.6` byte-level BPE tokenizer |
| `bin/klm-vm-android-arm64-bionic` | `2.7 MB` | Prebuilt `aarch64-linux-android` Bionic dynamic-PIE CPU binary (`PT_INTERP /system/bin/linker64`, `PT_TLS` 64B aligned, Bionic `argv` normalised — verified natively on MIUI / Android 11 Termux) |
| `bin/klm-vm-android-arm64` | `2.7 MB` | Identical copy of `bin/klm-vm-android-arm64-bionic` (kept for backward-compatible download URLs) |
| `bin/klm-vm-linux-x86_64` | `2.7 MB` | Prebuilt static `x86_64-linux-musl` (`x86_64_v3` AVX2+FMA) CPU binary (`90.2 tok/s` 4-thread) |
| `install-termux.sh` | `2 KB` | One-shot Android Termux download + setup script |
| `pi-models-snippet.json` | `<1 KB` | Ready-to-merge `~/.pi/agent/models.json` provider config for `pi` |
| `klm-vm-src/` | `~270 KB` | Complete Zig source code, `patches/zig-0.17.1-android-start.patch`, and `scripts/build_android_bionic.sh` |
| `lora/lora_plan5_v11_cli.safetensors` | `30.0 MB` | Unmerged FP32 LoRA adapter (`r=32`, `alpha=64`) for reproducibility |
| `scripts/export_klm_mobile.py` | `6 KB` | Script to merge `MinimaLabs/KLM-1.6` + LoRA and export `Q8_0` `.klmq` |
| `SHA256SUMS` | `<1 KB` | SHA-256 integrity checksums for all release binaries & weights |

---

## Quick Start on Android Phone (Termux + `pi` / `Hermes Agent`)

### 1. Download Everything on the Phone (`~110 MB` total)

```bash
curl -fsSL https://huggingface.co/ljupco/klm-1.6-plan5-v11/resolve/main/install-termux.sh | bash
```

Or manually download the 3 runtime files:
```bash
mkdir -p ~/klm-mobile && cd ~/klm-mobile
BASE="https://huggingface.co/ljupco/klm-1.6-plan5-v11/resolve/main"
curl -fL -o klm-vm              "$BASE/bin/klm-vm-android-arm64-bionic"
curl -fL -o klm-cli-v11-q8.klmq "$BASE/klm-cli-v11-q8.klmq"
curl -fL -o tokenizer.json      "$BASE/tokenizer.json"
chmod +x klm-vm
```

### 2. Start `klm-vm serve` (Replaces `llama-server`)

> **Thread count on Android phones:** Use `--threads 2` as the default (`--threads 2..4` is the measured sweet spot on Cortex-A76/A55 phones: `10–16 tok/s` under load, up to `23.8 tok/s` quiet; `--threads 6..8` collapses due to core contention).

**Offline last-resort mode (zero network required):**
```bash
~/klm-mobile/klm-vm serve \
  --model ~/klm-mobile/klm-cli-v11-q8.klmq \
  --tokenizer ~/klm-mobile/tokenizer.json \
  --host 127.0.0.1 --port 8089 --threads 2 --max-ctx 4096
```

**Hybrid cloud fallback mode (optional — escalates hard general-knowledge queries to any OpenAI-compatible API when online):**
```bash
~/klm-mobile/klm-vm serve \
  --model ~/klm-mobile/klm-cli-v11-q8.klmq \
  --tokenizer ~/klm-mobile/tokenizer.json \
  --host 127.0.0.1 --port 8089 --threads 2 --max-ctx 4096 \
  --big-url "https://api.openai.com/v1" \
  --big-api-key "$OPENAI_API_KEY" \
  --big-model "gpt-4o-mini"
```
*(Works with any OpenAI-compatible URL such as OpenCode Go, OpenRouter, local LAN `llama-server`, etc.; API key can also be supplied via `KLM_BIG_API_KEY` or `OPENAI_API_KEY`.)*

Verify it is live:
```bash
curl -s http://127.0.0.1:8089/health
# {"status":"ok","loaded":true,"model":"klm-cli-v11","big_configured":false}
```

### 3. Point `pi` or `Hermes Agent` at `klm-vm serve`

**For `pi`** — add under `"providers"` in `~/.pi/agent/models.json` *(keep `"contextWindow": 32768` so `pi` does not clamp `max_completion_tokens` against its default system prompt, which `klm-vm serve` compacts automatically)*:
```json
"klm-vm-local": {
  "baseUrl": "http://127.0.0.1:8089/v1",
  "api": "openai-completions",
  "apiKey": "local",
  "compat": {
    "supportsDeveloperRole": false,
    "supportsReasoningEffort": false
  },
  "models": [
    {
      "id": "klm-cli-v11",
      "name": "KLM-1.6 CLI v11 (Local Q8_0 108MB)",
      "contextWindow": 32768,
      "maxTokens": 512
    }
  ]
}
```
Then run:
```bash
pi --provider klm-vm-local --model klm-cli-v11
```

**For `Hermes Agent` / `OpenCode`:** Point any OpenAI-compatible custom provider to `http://127.0.0.1:8089/v1` with model `klm-cli-v11` and dummy API key `local`. `klm-vm serve` automatically detects `bash` (`pi`/`OpenCode`) and `terminal` (`Hermes Agent`) from the incoming `tools[]` schema.

---

## Building `klm-vm` From Source (Zig)

Requires Zig `0.17.1+`.

### Linux / macOS Host (CPU-only static binary)

```bash
cd klm-vm-src
zig build -Dcpu_only=true -Doptimize=ReleaseFast -Dcpu=native
./zig-out/bin/klm-vm --help
```

### Android / Termux Cross-Compile (Bionic Dynamic PIE)

A static musl or static-PIE binary **cannot** run on MIUI/Android: the kernel executes binaries via `/system/bin/linker64`, which rejects `ET_EXEC` and leaves `linker64`'s own `AT_PHDR` on `auxv` (corrupting Zig's `tls.initStatic()` unless `lib/std/start.zig` reads program headers from `__ehdr_start`).

1. **Apply the one-time Zig `0.17.1` Android `start.zig` patch** (`klm-vm-src/patches/zig-0.17.1-android-start.patch`) to a private copy of Zig (so your stock Zig stays untouched):
   ```bash
   cp -a ~/.local/zig ~/build/zig-android
   patch -d ~/build/zig-android -p1 < klm-vm-src/patches/zig-0.17.1-android-start.patch
   ```
2. **Cross-compile linking Android NDK `libc.so` as an object file** (or simply run `./klm-vm-src/scripts/build_android_bionic.sh`, which automates steps 1–2 and verifies the resulting ELF headers):
   ```bash
   NDK="$HOME/build/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/sysroot"
   cd klm-vm-src
   ~/build/zig-android/zig build -Dcpu_only=true -Dtarget=aarch64-linux-android -Doptimize=ReleaseFast \
     -Dbionic_libc="$NDK/usr/lib/aarch64-linux-android/30/libc.so"
   ```
   *(The prebuilt binary uses Zig's `baseline` ARM64 target for universal phone portability; set `KLM_ANDROID_CPU=cortex_a76` when calling `build_android_bionic.sh` if you want a phone-specific build.)*

---

## Credits & License

- Base model: [**MinimaLabs/KLM-1.6**](https://huggingface.co/MinimaLabs/KLM-1.6) (Apache-2.0)
- Multi-turn terminal trajectories: [**ai-and/termgrade-trajectories**](https://huggingface.co/datasets/ai-and/termgrade-trajectories) (Apache-2.0)
- Verifiable sandbox RL teacher: [**harness-hub/Qwen3.8-27B-super-adapter**](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter) (Apache-2.0)
- License: **Apache-2.0** (matching `MinimaLabs/KLM-1.6`).
