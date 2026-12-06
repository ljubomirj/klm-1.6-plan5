/*
 * Stage 3 Example Decoding Policy 1: Phase-Split Thinking Policy
 * Compile with:
 *   ~/.local/zig/zig cc -target wasm32-freestanding -Os -nostdlib \
 *     -Wl,--no-entry -Wl,--export=on_step -Wl,--export=want_rewind -Wl,--export=want_loops \
 *     -o klm-vm/policies/think_split_policy.wasm klm-vm/policies/think_split_policy.c
 *
 * Behavior:
 *   - Inside `<VM_THINK>...</VM_THINK>`: explore at T = 0.85 (slightly cooler after 48 steps)
 *   - Outside `<VM_THINK>` (e.g. `<VM_WASM>`, `<VM_EQN>`, `<VM_CSP>`, `<VM_SAY>`): exploit at T = 0.0
 *   - On failed VM execution (`vm_ok == 0`) or low-confidence Q2/Q3 (`pprod < 0.25`): allow up to 2 rewinds
 */
#include <stdint.h>

double on_step(int32_t quad, int32_t in_think, int32_t step_idx, double entropy, double pprod) {
    (void)quad;
    (void)pprod;
    if (in_think) {
        /* Encourage exploration early in thinking, gently cool down if rambling */
        if (step_idx > 48) return 0.45;
        if (entropy > 2.2) return 0.90;
        return 0.85;
    }
    /* Crisp deterministic execution once </VM_THINK> closes */
    return 0.0;
}

int32_t want_rewind(int32_t quad, double pprod, int32_t vm_ok, int32_t rewinds_used) {
    if (rewinds_used >= 2) return 0;
    if (!vm_ok) return 1;
    if (quad >= 2 && pprod < 0.25) return 1;
    return 0;
}

int32_t want_loops(int32_t quad, int32_t alarm, double entropy) {
    if (alarm != 0 || quad >= 3 || entropy > 1.8) return 3;
    if (quad == 2 || entropy > 1.0) return 2;
    return 1;
}
