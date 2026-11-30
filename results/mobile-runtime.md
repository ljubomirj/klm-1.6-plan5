# v11 mobile runtime follow-up, 30 November 2026

The existing 107.63 MiB v11 Q8 weights work with the candidate binary. The candidate adds integer dot products, grouped projections, a dynamic worker pool, GDN changes and eight-token prefill. Hybrid Q4 quantizes the feed-forward matrices. Full Q4 extends quantization to the other eligible linear projections. Both retain Q8 embeddings.

## Executable holdouts

Each runtime ran all 100 deterministic held-out Linux tasks. Each generated shell command executed inside bubblewrap with a writable fixture directory. The release control used four threads and the three candidates used three. An eight-task replay used four threads for all four models and invoked Bash by its original name so that stderr had the historical spelling. The eight included every trace containing the shell-name difference and the remaining Q8 regression. The final column substitutes those eight results into each 100-task run.

| Model | Size (MiB) | Full run | With eight replayed |
|---|---:|---:|---:|
| Published Q8 | 107.63 | 73/100 | 74/100 |
| Candidate Q8 | 107.63 | 71/100 | 73/100 |
| Hybrid Q4 | 79.79 | 61/100 | 63/100 |
| Full Q4 | 58.70 | 53/100 | 55/100 |

The control reproduces the published 74/100 with historical shell wording. In the replay, both Q8 builds recovered on all five permission-error tasks. Candidate Q8 still missed sb_sys_057, a system-table task the control passed. The extra compression in either Q4 variant carries a larger accuracy cost on this suite.

## Xeon CPU throughput

Both CPU-only executables were built with the same Zig toolchain and ReleaseFast settings. The baseline source is commit 6d8e74f. Each cell gives median prefill / decode tokens per second over three interleaved runs with pinned cores, 107 input tokens and 32 generated tokens. No other project evaluations or compilations ran during this sweep.

| Threads | Previous Q8 | Candidate Q8 | Hybrid Q4 | Full Q4 |
|---:|---:|---:|---:|---:|
| 1 | 47.6 / 46.5 | 63.6 / 50.2 | 66.1 / 55.8 | 67.1 / 59.9 |
| 2 | 70.7 / 70.1 | 110.7 / 79.0 | 113.3 / 82.8 | 113.4 / 91.9 |
| 4 | 96.9 / 94.8 | 179.3 / 123.6 | 182.8 / 131.5 | 184.9 / 135.7 |
| 8 | 117.8 / 115.4 | 229.5 / 146.6 | 224.4 / 145.2 | 221.8 / 160.3 |

## Verification

The native ReleaseFast CPU suite passed 25/25 tests with the Q8 model present. An additional full-model test compared all 4,160 logits from batched prefill against sequential steps, across an existing prefix, a full chunk, an EOS reset, a partial chunk and the next decode token. Q8, hybrid Q4 and Q4 each passed bit-for-bit on x86 and under AArch64 Linux user-mode emulation. This checks consistency within each new model/runtime combination. Quantizing activations and changing the GDN/activation arithmetic can change greedy output from the previous release.

On ARM64, the full application cross-build exposed invalid pointer arguments from both the Q8 and Q4 matrices to their SDOT kernels. Both now pass the start of a slice. Runtime feature detection uses the process-wide hardware-capability flag, and pool initialization releases any workers it started if a later thread creation fails. A scalar integer oracle checked the dot kernels under AArch64 emulation with and without dot-product support.

The Bionic executable was cross-built with the patched Zig 0.17.1 and NDK r27c, API 30, baseline ARM64. ELF checks passed for PIE, /system/bin/linker64, NOW PIE and 64-byte TLS alignment. Inspection of both this binary and the phone-tested release (SHA-256 beginning 98968496) found no DT_NEEDED entry for libc.so, despite the earlier report. The actual Redmi remains the required test for startup, throughput and thermal behavior.

## Reproducing a phone comparison

Keep both executables beside the existing Q8 model and tokenizer. From that directory run the same prompt with each binary, with the same phone load and thermal state. Record prefill and decode separately. This example assumes the candidate was copied as klm-vm-candidate.

```bash
for bin in ./klm-vm ./klm-vm-candidate; do
    for threads in 1 2 4 8; do
        "$bin" run --model klm-cli-v11-q8.klmq --tokenizer tokenizer.json \
            --q8 --threads "$threads" --max-ctx 512 --max-tokens 32 \
            --prompt 'The following is a list of cities and countries around the world: 1.'
    done
done
```
