/*
 * Stage 3 Example Decoding Policy 2: Entropy-Adaptive Rewind & Exploration Policy
 * Compile with:
 *   ~/.local/zig/zig cc -target wasm32-freestanding -Os -nostdlib \
 *     -Wl,--no-entry -Wl,--export=on_step -Wl,--export=want_rewind -Wl,--export=reset \
 *     -o klm-vm/policies/adaptive_rewind_policy.wasm klm-vm/policies/adaptive_rewind_policy.c
 *
 * Stateful policy using WASM linear memory / globals: tracks cumulative high-entropy steps
 * across a turn, caps thinking temperature dynamically, and asks for a rewind if confidence drops.
 */
#include <stdint.h>

static int32_t high_ent_streak = 0;

void reset(void) {
    high_ent_streak = 0;
}

double on_step(int32_t quad, int32_t in_think, int32_t step_idx, double entropy, double pprod) {
    (void)step_idx;
    if (!in_think) {
        return 0.0;
    }
    if (entropy > 1.5) {
        high_ent_streak += 1;
    } else if (high_ent_streak > 0) {
        high_ent_streak -= 1;
    }
    /* If stuck in sustained uncertainty, cool down to force convergence to </VM_THINK> */
    if (high_ent_streak >= 8 || pprod < 0.05) {
        return 0.25;
    }
    return (quad >= 2) ? 0.90 : 0.70;
}

int32_t want_rewind(int32_t quad, double pprod, int32_t vm_ok, int32_t rewinds_used) {
    (void)quad;
    if (rewinds_used >= 3) return 0;
    if (!vm_ok) return 1;
    return (pprod < 0.15) ? 1 : 0;
}
