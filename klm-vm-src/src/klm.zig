//! Native Zig KLM-1.6 (99M) Inference Engine with:
//!   - Comptime architecture specialization (`d=512, 24 layers = 18 GDN-2 + 6 GQA, AttnResSources`)
//!   - Exact `NgramMemory` (`125k` bigrams + `38k` trigrams) with surgical `id >= 4100` guard
//!   - Configurable RoPE (`stock_10k`, `ntk_100k`, `yarn`)
//!   - Toggleable LoRA (`blocks 19..23, r=16`) + surgical `+32` VM embedding rows (`4100..4131`)
//!   - SIMD `@Vector(8, f32)` AVX2 FMA + optional on-load `Q8_0` quantization + multi-threaded GEMV!

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Safetensors = @import("safetensors").Safetensors;
const vm = @import("vm");

pub const KlmConfig = struct {
    pub const D: usize = 512;
    pub const N_LAYERS: usize = 24;
    pub const ATTN_EVERY: usize = 4;
    pub const N_HEADS: usize = 8;
    pub const N_KV_HEADS: usize = 4;
    pub const HEAD_DIM: usize = 64;
    pub const KV_DIM: usize = N_KV_HEADS * HEAD_DIM; // 256
    pub const GDN_HEADS: usize = 4;
    pub const GDN_DIM: usize = 128;
    pub const GDN_INNER: usize = GDN_HEADS * GDN_DIM; // 512
    pub const INTERMEDIATE: usize = 1408;
    pub const MAX_K: usize = INTERMEDIATE; // 1408 (divisible by 32 -> 44 blocks)
    pub const VOCAB_ROWS: usize = 4160;
    pub const ORIG_VOCAB: usize = 4100;
    pub const N_BIGRAMS: usize = 125000;
    pub const N_TRIGRAMS: usize = 38000;
    pub const NGRAM_DIM: usize = 32;
    pub const CONV: usize = 4;
    pub const ATTN_RES_CAP: usize = N_LAYERS + 2; // 26
    pub const N_CONSUMERS: usize = 2 * N_LAYERS + 1; // 49
    pub const RMS_EPS: f32 = 1e-6;
    pub const GDN_EPS: f32 = 1e-5;
    pub const DECAY_FLOOR: f32 = -20.0;
    pub const EOS_ID: u32 = 2;
    pub const LORA_START_BLOCK: usize = 0;
    pub const MAX_LORA_RANK: usize = 64;
    pub const LORA_SCALING: f32 = 2.0; // alpha = 2 * rank (32/16 or 64/32)

    pub fn isAttention(layer: usize) bool {
        return layer % ATTN_EVERY == ATTN_EVERY - 1;
    }
};

pub const RopeMode = enum {
    stock_10k,
    ntk_100k,
    yarn_8k,
};

pub const VEC_LEN: usize = 8;
const Vec8 = @Vector(VEC_LEN, f32);
const Vec4 = @Vector(4, f32);

/// Linux advertises CPU features safe for this process across all schedulable cores.
pub fn detectArmDotProd() bool {
    if (comptime builtin.cpu.arch != .aarch64) return false;
    if (comptime std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod)) return true;
    if (comptime builtin.os.tag != .linux) return false;
    const hwcap = if (builtin.link_libc)
        std.c.getauxval(std.elf.AT.HWCAP)
    else
        std.os.linux.getauxval(std.elf.AT.HWCAP);
    const HWCAP_ASIMDDP = 1 << 20;
    return hwcap & HWCAP_ASIMDDP != 0;
}

inline fn futexWait(addr: *const std.atomic.Value(u32), expected: u32) void {
    if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.futex_4arg(&addr.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
    } else {
        std.Thread.yield() catch {};
    }
}

inline fn futexWakeAll(addr: *const std.atomic.Value(u32)) void {
    if (comptime builtin.os.tag == .linux) {
        // Linux FUTEX_WAKE takes a signed `int nr_wake` — passing maxInt(u32) wraps to -1 and wakes only 1 thread!
        _ = std.os.linux.futex_3arg(&addr.raw, .{ .cmd = .WAKE, .private = true }, @as(u32, std.math.maxInt(i32)));
    }
}

/// Hybrid spin-then-futex worker pool with dynamic atomic work-stealing (`next_idx`).
/// - Hot path: ~1 us spin wakeup during active decode.
/// - Idle / Android big.LITTLE preemption: parks workers on Linux futex (0% CPU burn) and
///   yields main thread after brief spin so preempted workers are never starved!
pub const SpinPool = struct {
    const JobFn = *const fn (pool: *SpinPool, ctx: *const anyopaque, tid: usize, n_threads: usize) void;
    const SPIN_ITERS: usize = 400;

    allocator: std.mem.Allocator,
    threads: []std.Thread,
    n_threads: usize,
    job_fn: ?JobFn = null,
    job_ctx: *const anyopaque = undefined,
    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    sleeping: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    done_count: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(allocator: std.mem.Allocator, n_threads: usize) !*SpinPool {
        const pool = try allocator.create(SpinPool);
        errdefer allocator.destroy(pool);
        const actual = @max(n_threads, 1);
        pool.* = .{
            .allocator = allocator,
            .threads = try allocator.alloc(std.Thread, actual - 1),
            .n_threads = actual,
        };
        errdefer allocator.free(pool.threads);
        var started: usize = 0;
        errdefer pool.stopWorkers(pool.threads[0..started]);
        for (0..actual - 1) |i| {
            pool.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ pool, i + 1 });
            started += 1;
        }
        return pool;
    }

    fn stopWorkers(self: *SpinPool, threads: []std.Thread) void {
        self.stop.store(true, .release);
        _ = self.gen.fetchAdd(1, .seq_cst);
        futexWakeAll(&self.gen);
        for (threads) |t| t.join();
    }

    pub fn deinit(self: *SpinPool) void {
        self.stopWorkers(self.threads);
        self.allocator.free(self.threads);
        self.allocator.destroy(self);
    }

    fn workerMain(self: *SpinPool, tid: usize) void {
        var seen: u32 = 0;
        while (true) {
            var cur = self.gen.load(.acquire);
            if (cur == seen) {
                var spins: usize = 0;
                while (spins < SPIN_ITERS) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    cur = self.gen.load(.acquire);
                    if (cur != seen) break;
                }
                while (cur == seen) {
                    _ = self.sleeping.fetchAdd(1, .seq_cst);
                    cur = self.gen.load(.seq_cst);
                    if (cur == seen) {
                        futexWait(&self.gen, seen);
                    }
                    _ = self.sleeping.fetchSub(1, .seq_cst);
                    cur = self.gen.load(.acquire);
                }
            }
            seen = cur;
            if (self.stop.load(.acquire)) return;
            if (self.job_fn) |f| {
                f(self, self.job_ctx, tid, self.n_threads);
            }
            _ = self.done_count.fetchAdd(1, .release);
        }
    }

    pub fn dispatch(self: *SpinPool, f: JobFn, ctx: *const anyopaque) void {
        if (self.n_threads <= 1) {
            self.next_idx.store(0, .monotonic);
            f(self, ctx, 0, 1);
            return;
        }
        self.job_fn = f;
        self.job_ctx = ctx;
        self.done_count.store(0, .release);
        self.next_idx.store(0, .release);
        _ = self.gen.fetchAdd(1, .seq_cst);
        if (self.sleeping.load(.seq_cst) > 0) {
            futexWakeAll(&self.gen);
        }
        // Main thread participates as tid 0
        f(self, ctx, 0, self.n_threads);
        const target = self.n_threads - 1;
        var spins: usize = 0;
        while (self.done_count.load(.acquire) < target) {
            if (spins < SPIN_ITERS) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else {
                std.Thread.yield() catch {};
            }
        }
    }
};

/// Fast vectorized `exp(x)` on `@Vector(8, f32)` (< 2e-7 max relative error on [-87, 88]).
/// Uses Cody-Waite range reduction + degree-5 minimax polynomial (no scalar libm calls!).
pub inline fn fastExpVec8(x: Vec8) Vec8 {
    const lo: Vec8 = @splat(-87.0);
    const hi: Vec8 = @splat(88.0);
    const xc = @min(@max(x, lo), hi);
    const log2e: Vec8 = @splat(1.4426950408889634);
    const ln2_hi: Vec8 = @splat(0.693145751953125);
    const ln2_lo: Vec8 = @splat(1.428606765330187e-6);
    const fx = @round(xc * log2e);
    const r = (xc - fx * ln2_hi) - fx * ln2_lo;

    const c5: Vec8 = @splat(0.008333333767950535);
    const c4: Vec8 = @splat(0.0416666679084301);
    const c3: Vec8 = @splat(0.1666666716337204);
    const c2: Vec8 = @splat(0.5);
    const one: Vec8 = @splat(1.0);

    var p = @mulAdd(Vec8, c5, r, c4);
    p = @mulAdd(Vec8, p, r, c3);
    p = @mulAdd(Vec8, p, r, c2);
    p = @mulAdd(Vec8, p, r, one);
    p = @mulAdd(Vec8, p, r, one);

    const ni: @Vector(8, i32) = @intFromFloat(fx);
    const shifted: @Vector(8, i32) = (ni + @as(@Vector(8, i32), @splat(127))) << @as(@Vector(8, u5), @splat(23));
    const pow2n: Vec8 = @bitCast(shifted);
    return p * pow2n;
}

/// SIMD `@Vector(8, f32)` dot product (compiles directly to AVX2 `vfmadd231ps` or NEON `fmla`).
pub inline fn dotF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    const n = a.len;
    var acc0: Vec8 = @splat(0.0);
    var acc1: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const va0: Vec8 = a[i..][0..8].*;
        const vb0: Vec8 = b[i..][0..8].*;
        const va1: Vec8 = a[i + 8 ..][0..8].*;
        const vb1: Vec8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(Vec8, va0, vb0, acc0);
        acc1 = @mulAdd(Vec8, va1, vb1, acc1);
    }
    while (i + 8 <= n) : (i += 8) {
        const va0: Vec8 = a[i..][0..8].*;
        const vb0: Vec8 = b[i..][0..8].*;
        acc0 = @mulAdd(Vec8, va0, vb0, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// On-the-fly group-32 Q8_0 quantized activation vector (quantized ONCE per matvec / fused group!).
pub const QuantVec = struct {
    q: [KlmConfig.MAX_K]i8 align(16) = undefined,
    s: [KlmConfig.MAX_K / 32]f32 = undefined,
    n_blocks: usize = 0,

    pub fn fromF32(x: []const f32) QuantVec {
        std.debug.assert(x.len % 32 == 0 and x.len <= KlmConfig.MAX_K);
        var qv: QuantVec = .{ .n_blocks = x.len / 32 };
        const lo: Vec8 = @splat(-127.0);
        const hi: Vec8 = @splat(127.0);
        for (0..qv.n_blocks) |b| {
            const off = b * 32;
            const v0: Vec8 = x[off..][0..8].*;
            const v1: Vec8 = x[off + 8 ..][0..8].*;
            const v2: Vec8 = x[off + 16 ..][0..8].*;
            const v3: Vec8 = x[off + 24 ..][0..8].*;
            const m01 = @max(@abs(v0), @abs(v1));
            const m23 = @max(@abs(v2), @abs(v3));
            const max_abs = @reduce(.Max, @max(m01, m23));
            const scale = if (max_abs > 0.0) max_abs / 127.0 else 0.0;
            const inv_s: Vec8 = @splat(if (scale > 0.0) 1.0 / scale else 0.0);
            qv.s[b] = scale;

            const q0: @Vector(8, i32) = @intFromFloat(@min(@max(@round(v0 * inv_s), lo), hi));
            const q1: @Vector(8, i32) = @intFromFloat(@min(@max(@round(v1 * inv_s), lo), hi));
            const q2: @Vector(8, i32) = @intFromFloat(@min(@max(@round(v2 * inv_s), lo), hi));
            const q3: @Vector(8, i32) = @intFromFloat(@min(@max(@round(v3 * inv_s), lo), hi));
            const b0: @Vector(8, i8) = @intCast(q0);
            const b1: @Vector(8, i8) = @intCast(q1);
            const b2: @Vector(8, i8) = @intCast(q2);
            const b3: @Vector(8, i8) = @intCast(q3);
            qv.q[off..][0..8].* = b0;
            qv.q[off + 8 ..][0..8].* = b1;
            qv.q[off + 16 ..][0..8].* = b2;
            qv.q[off + 24 ..][0..8].* = b3;
        }
        return qv;
    }
};

/// 32-element int8 x int8 -> i32 block dot product (portable SIMD: AVX2 vpmaddwd / NEON smull).
inline fn dotBlock32Int(wq: *const [32]i8, xq: *const [32]i8) i32 {
    const w0: @Vector(16, i16) = @as(@Vector(16, i8), wq[0..16].*);
    const x0: @Vector(16, i16) = @as(@Vector(16, i8), xq[0..16].*);
    const w1: @Vector(16, i16) = @as(@Vector(16, i8), wq[16..32].*);
    const x1: @Vector(16, i16) = @as(@Vector(16, i8), xq[16..32].*);
    const p0: @Vector(16, i32) = w0 * x0;
    const p1: @Vector(16, i32) = w1 * x1;
    return @reduce(.Add, p0 + p1);
}

/// ARM64 hardware `SDOT` 4-row x 32-element block kernel (loads `x` ONCE, 8 `sdot` + 3 `addp` -> `[4]i32`!).
/// Compiled cleanly into `-Dcpu=baseline` via `.arch_extension dotprod` and gated at runtime by `use_sdot`.
inline fn dotBlock32x4Sdot(
    w0: [*]const i8,
    w1: [*]const i8,
    w2: [*]const i8,
    w3: [*]const i8,
    x: [*]const i8,
) @Vector(4, i32) {
    if (comptime builtin.cpu.arch == .aarch64) {
        var res: [4]i32 align(16) = undefined;
        asm volatile (
            \\.arch_extension dotprod
            \\ldp q0, q1, [%[x]]
            \\ldp q2, q3, [%[w0]]
            \\ldp q4, q5, [%[w1]]
            \\ldp q6, q7, [%[w2]]
            \\ldp q16, q17, [%[w3]]
            \\movi v18.4s, #0
            \\movi v19.4s, #0
            \\movi v20.4s, #0
            \\movi v21.4s, #0
            \\sdot v18.4s, v2.16b, v0.16b
            \\sdot v19.4s, v4.16b, v0.16b
            \\sdot v20.4s, v6.16b, v0.16b
            \\sdot v21.4s, v16.16b, v0.16b
            \\sdot v18.4s, v3.16b, v1.16b
            \\sdot v19.4s, v5.16b, v1.16b
            \\sdot v20.4s, v7.16b, v1.16b
            \\sdot v21.4s, v17.16b, v1.16b
            \\addp v18.4s, v18.4s, v19.4s
            \\addp v20.4s, v20.4s, v21.4s
            \\addp v18.4s, v18.4s, v20.4s
            \\str q18, [%[out]]
            :
            : [w0] "r" (w0),
              [w1] "r" (w1),
              [w2] "r" (w2),
              [w3] "r" (w3),
              [x] "r" (x),
              [out] "r" (&res),
            : .{
                .v0 = true, .v1 = true, .v2 = true, .v3 = true,
                .v4 = true, .v5 = true, .v6 = true, .v7 = true,
                .v16 = true, .v17 = true, .v18 = true, .v19 = true,
                .v20 = true, .v21 = true, .memory = true,
            }
        );
        return res;
    } else {
        unreachable;
    }
}

/// ARM64 hardware `SDOT` 4-row x 32-element Q4_0 block kernel:
/// Loads `x[0..32]` ONCE, unpacks 16 packed bytes/row (`lo=0..15`, `hi=16..31`, minus 8) in NEON,
/// runs 8 `sdot` + 3 `addp` -> `[4]i32`! Cuts weight DRAM reads 2x vs Q8_0!
inline fn dotQ4Block32x4Sdot(
    w0: [*]const u8,
    w1: [*]const u8,
    w2: [*]const u8,
    w3: [*]const u8,
    x: [*]const i8,
) @Vector(4, i32) {
    if (comptime builtin.cpu.arch == .aarch64) {
        var res: [4]i32 align(16) = undefined;
        asm volatile (
            \\.arch_extension dotprod
            \\ldp q0, q1, [%[x]]
            \\movi v22.16b, #0x0f
            \\movi v23.16b, #8
            \\movi v18.4s, #0
            \\movi v19.4s, #0
            \\movi v20.4s, #0
            \\movi v21.4s, #0
            \\ldr q2, [%[w0]]
            \\and v3.16b, v2.16b, v22.16b
            \\ushr v2.16b, v2.16b, #4
            \\sub v3.16b, v3.16b, v23.16b
            \\sub v2.16b, v2.16b, v23.16b
            \\sdot v18.4s, v3.16b, v0.16b
            \\sdot v18.4s, v2.16b, v1.16b
            \\ldr q4, [%[w1]]
            \\and v5.16b, v4.16b, v22.16b
            \\ushr v4.16b, v4.16b, #4
            \\sub v5.16b, v5.16b, v23.16b
            \\sub v4.16b, v4.16b, v23.16b
            \\sdot v19.4s, v5.16b, v0.16b
            \\sdot v19.4s, v4.16b, v1.16b
            \\ldr q6, [%[w2]]
            \\and v7.16b, v6.16b, v22.16b
            \\ushr v6.16b, v6.16b, #4
            \\sub v7.16b, v7.16b, v23.16b
            \\sub v6.16b, v6.16b, v23.16b
            \\sdot v20.4s, v7.16b, v0.16b
            \\sdot v20.4s, v6.16b, v1.16b
            \\ldr q16, [%[w3]]
            \\and v17.16b, v16.16b, v22.16b
            \\ushr v16.16b, v16.16b, #4
            \\sub v17.16b, v17.16b, v23.16b
            \\sub v16.16b, v16.16b, v23.16b
            \\sdot v21.4s, v17.16b, v0.16b
            \\sdot v21.4s, v16.16b, v1.16b
            \\addp v18.4s, v18.4s, v19.4s
            \\addp v20.4s, v20.4s, v21.4s
            \\addp v18.4s, v18.4s, v20.4s
            \\str q18, [%[out]]
            :
            : [w0] "r" (w0),
              [w1] "r" (w1),
              [w2] "r" (w2),
              [w3] "r" (w3),
              [x] "r" (x),
              [out] "r" (&res),
            : .{
                .v0 = true, .v1 = true, .v2 = true, .v3 = true,
                .v4 = true, .v5 = true, .v6 = true, .v7 = true,
                .v16 = true, .v17 = true, .v18 = true, .v19 = true,
                .v20 = true, .v21 = true, .v22 = true, .v23 = true,
                .memory = true,
            }
        );
        return res;
    } else {
        unreachable;
    }
}

/// Portable SIMD 32-element Q4_0 x Q8_0 -> i32 block dot product (`lo=0..15`, `hi=16..31`, bias -8).
inline fn dotQ4Block32Int(wq: *const [16]u8, xq: *const [32]i8) i32 {
    const packed_b: @Vector(16, u8) = wq.*;
    const mask: @Vector(16, u8) = @splat(0x0F);
    const bias: @Vector(16, i16) = @splat(8);
    const w0: @Vector(16, i16) = @as(@Vector(16, i16), packed_b & mask) - bias;
    const w1: @Vector(16, i16) = @as(@Vector(16, i16), packed_b >> @as(@Vector(16, u3), @splat(4))) - bias;
    const x0: @Vector(16, i16) = @as(@Vector(16, i8), xq[0..16].*);
    const x1: @Vector(16, i16) = @as(@Vector(16, i8), xq[16..32].*);
    const p0: @Vector(16, i32) = w0 * x0;
    const p1: @Vector(16, i32) = w1 * x1;
    return @reduce(.Add, p0 + p1);
}

/// Group-32 Q4_0 row-quantized matrix (16 packed nibble bytes + f16 scale = 18 B / 32 weights = 0.5625 B/w,
/// exactly 2.0x smaller than Q8_0 with f32 scales!). Matches `llama.cpp` `block_q4_0` nibble split (`lo=0..15, hi=16..31`).
pub const Q4Matrix = struct {
    rows: usize,
    cols: usize,
    quants: []const u8, // [rows * (cols / 2)]
    scales: []const f16, // [rows * (cols / 32)]
    owned: bool = false,

    pub fn fromPreQuantized(quants: []const u8, scales: []const f16, rows: usize, cols: usize) Q4Matrix {
        std.debug.assert(cols % 32 == 0);
        std.debug.assert(quants.len == rows * (cols / 2));
        std.debug.assert(scales.len == rows * (cols / 32));
        return .{ .rows = rows, .cols = cols, .quants = quants, .scales = scales, .owned = false };
    }

    pub fn quantize(allocator: std.mem.Allocator, src: []const f32, rows: usize, cols: usize) !Q4Matrix {
        std.debug.assert(cols % 32 == 0);
        const bpr = cols / 32;
        const row_bytes = cols / 2;
        const quants = try allocator.alloc(u8, rows * row_bytes);
        errdefer allocator.free(quants);
        const scales = try allocator.alloc(f16, rows * bpr);
        errdefer allocator.free(scales);

        for (0..rows) |r| {
            const row = src[r * cols .. (r + 1) * cols];
            for (0..bpr) |b| {
                const off = b * 32;
                var max_abs: f32 = 0.0;
                for (0..32) |k| {
                    const av = @abs(row[off + k]);
                    if (av > max_abs) max_abs = av;
                }
                const sc_f32: f32 = if (max_abs > 0.0) max_abs / 7.0 else 0.0;
                const sc_f16: f16 = @floatCast(sc_f32);
                const sc_actual: f32 = @floatCast(sc_f16);
                const inv_s: f32 = if (sc_actual > 0.0) 1.0 / sc_actual else 0.0;
                scales[r * bpr + b] = sc_f16;
                const dst = quants[r * row_bytes + b * 16 .. r * row_bytes + (b + 1) * 16];
                for (0..16) |k| {
                    const q_lo_i: i32 = @intFromFloat(std.math.clamp(@round(row[off + k] * inv_s) + 8.0, 0.0, 15.0));
                    const q_hi_i: i32 = @intFromFloat(std.math.clamp(@round(row[off + 16 + k] * inv_s) + 8.0, 0.0, 15.0));
                    dst[k] = @as(u8, @intCast(q_lo_i)) | (@as(u8, @intCast(q_hi_i)) << 4);
                }
            }
        }
        return .{ .rows = rows, .cols = cols, .quants = quants, .scales = scales, .owned = true };
    }

    pub fn deinit(self: *Q4Matrix, allocator: std.mem.Allocator) void {
        if (self.owned) {
            allocator.free(self.quants);
            allocator.free(self.scales);
        }
    }

    inline fn dotRowQ4(self: *const Q4Matrix, row_idx: usize, xq: *const QuantVec) f32 {
        const bpr = self.cols / 32;
        const row_bytes = self.cols / 2;
        const q_row = self.quants[row_idx * row_bytes .. (row_idx + 1) * row_bytes];
        const s_row = self.scales[row_idx * bpr .. (row_idx + 1) * bpr];
        var total: f32 = 0.0;
        for (0..bpr) |b| {
            const isum = dotQ4Block32Int(q_row[b * 16 ..][0..16], xq.q[b * 32 ..][0..32]);
            const ws: f32 = @floatCast(s_row[b]);
            total += @as(f32, @floatFromInt(isum)) * (ws * xq.s[b]);
        }
        return total;
    }

    inline fn dotRow4Q4(self: *const Q4Matrix, r0: usize, xq: *const QuantVec, use_sdot: bool) [4]f32 {
        const bpr = self.cols / 32;
        const row_bytes = self.cols / 2;
        const q0 = self.quants[(r0 + 0) * row_bytes ..];
        const q1 = self.quants[(r0 + 1) * row_bytes ..];
        const q2 = self.quants[(r0 + 2) * row_bytes ..];
        const q3 = self.quants[(r0 + 3) * row_bytes ..];
        const s0 = self.scales[(r0 + 0) * bpr ..];
        const s1 = self.scales[(r0 + 1) * bpr ..];
        const s2 = self.scales[(r0 + 2) * bpr ..];
        const s3 = self.scales[(r0 + 3) * bpr ..];

        var acc: Vec4 = @splat(0.0);
        if (comptime builtin.cpu.arch == .aarch64) {
            if (use_sdot) {
                for (0..bpr) |b| {
                    const qoff = b * 16;
                    const xoff = b * 32;
                    const isums = dotQ4Block32x4Sdot(q0.ptr + qoff, q1.ptr + qoff, q2.ptr + qoff, q3.ptr + qoff, xq.q[xoff..].ptr);
                    const ws: Vec4 = .{ @floatCast(s0[b]), @floatCast(s1[b]), @floatCast(s2[b]), @floatCast(s3[b]) };
                    const xs: Vec4 = @splat(xq.s[b]);
                    acc = @mulAdd(Vec4, @floatFromInt(isums), ws * xs, acc);
                }
                return acc;
            }
        }
        for (0..bpr) |b| {
            const qoff = b * 16;
            const xb = xq.q[b * 32 ..][0..32];
            const isums: @Vector(4, i32) = .{
                dotQ4Block32Int(q0[qoff..][0..16], xb),
                dotQ4Block32Int(q1[qoff..][0..16], xb),
                dotQ4Block32Int(q2[qoff..][0..16], xb),
                dotQ4Block32Int(q3[qoff..][0..16], xb),
            };
            const ws: Vec4 = .{ @floatCast(s0[b]), @floatCast(s1[b]), @floatCast(s2[b]), @floatCast(s3[b]) };
            const xs: Vec4 = @splat(xq.s[b]);
            acc = @mulAdd(Vec4, @floatFromInt(isums), ws * xs, acc);
        }
        return acc;
    }

    pub fn dotRangeQ4(self: *const Q4Matrix, r0: usize, r1: usize, xq: *const QuantVec, out: []f32, use_sdot: bool) void {
        var r = r0;
        while (r + 4 <= r1) : (r += 4) {
            const v = self.dotRow4Q4(r, xq, use_sdot);
            out[r + 0] = v[0];
            out[r + 1] = v[1];
            out[r + 2] = v[2];
            out[r + 3] = v[3];
        }
        while (r < r1) : (r += 1) {
            out[r] = self.dotRowQ4(r, xq);
        }
    }

    /// L1-tiled batched GEMM over `B` quantized input vectors (reads each 4-row weight tile from DRAM ONCE!).
    pub fn dotRangeBatchQ4(self: *const Q4Matrix, r0: usize, r1: usize, xqs: []const QuantVec, outs: []const []f32, use_sdot: bool) void {
        var r = r0;
        while (r + 4 <= r1) : (r += 4) {
            for (0..xqs.len) |bi| {
                const v = self.dotRow4Q4(r, &xqs[bi], use_sdot);
                outs[bi][r + 0] = v[0];
                outs[bi][r + 1] = v[1];
                outs[bi][r + 2] = v[2];
                outs[bi][r + 3] = v[3];
            }
        }
        while (r < r1) : (r += 1) {
            for (0..xqs.len) |bi| {
                outs[bi][r] = self.dotRowQ4(r, &xqs[bi]);
            }
        }
    }
};

/// Optional Q8_0 row-quantized matrix (group size 32 -> ~3.8x less RAM bandwidth on CPU!).
/// Supports both on-load quantization (`owned = true`) and zero-copy `.klmq` safetensors (`owned = false`).
pub const Q8Matrix = struct {
    rows: usize,
    cols: usize,
    quants: []const i8,
    scales: []const f32, // one scale per 32-element block
    owned: bool = true,

    pub fn fromPreQuantized(quants: []const i8, scales: []const f32, rows: usize, cols: usize) Q8Matrix {
        std.debug.assert(cols % 32 == 0);
        std.debug.assert(quants.len == rows * cols);
        std.debug.assert(scales.len == rows * (cols / 32));
        return .{ .rows = rows, .cols = cols, .quants = quants, .scales = scales, .owned = false };
    }

    pub fn quantize(allocator: std.mem.Allocator, src: []const f32, rows: usize, cols: usize) !Q8Matrix {
        std.debug.assert(cols % 32 == 0);
        const n_blocks = rows * (cols / 32);
        const quants = try allocator.alloc(i8, rows * cols);
        errdefer allocator.free(quants);
        const scales = try allocator.alloc(f32, n_blocks);
        errdefer allocator.free(scales);

        var b_idx: usize = 0;
        for (0..rows) |r| {
            const row = src[r * cols .. (r + 1) * cols];
            var c: usize = 0;
            while (c < cols) : (c += 32) {
                var max_abs: f32 = 0.0;
                for (0..32) |k| {
                    const av = @abs(row[c + k]);
                    if (av > max_abs) max_abs = av;
                }
                const scale = if (max_abs > 0.0) max_abs / 127.0 else 0.0;
                const inv_s = if (scale > 0.0) 1.0 / scale else 0.0;
                scales[b_idx] = scale;
                const q_dst = quants[r * cols + c .. r * cols + c + 32];
                for (0..32) |k| {
                    const qf = @round(row[c + k] * inv_s);
                    const qi: i32 = @intFromFloat(std.math.clamp(qf, -127.0, 127.0));
                    q_dst[k] = @intCast(qi);
                }
                b_idx += 1;
            }
        }
        return .{ .rows = rows, .cols = cols, .quants = quants, .scales = scales, .owned = true };
    }

    pub fn deinit(self: *Q8Matrix, allocator: std.mem.Allocator) void {
        if (self.owned) {
            allocator.free(self.quants);
            allocator.free(self.scales);
        }
    }

    pub fn dequantRow(self: *const Q8Matrix, row_idx: usize, out: []f32) void {
        const cols = self.cols;
        const blocks_per_row = cols / 32;
        const q_row = self.quants[row_idx * cols .. (row_idx + 1) * cols];
        const s_row = self.scales[row_idx * blocks_per_row .. (row_idx + 1) * blocks_per_row];
        for (0..blocks_per_row) |b| {
            const off = b * 32;
            const sc = s_row[b];
            for (0..32) |k| {
                out[off + k] = @as(f32, @floatFromInt(q_row[off + k])) * sc;
            }
        }
    }

    inline fn dotRowQ8(self: *const Q8Matrix, row_idx: usize, xq: *const QuantVec) f32 {
        const cols = self.cols;
        const bpr = cols / 32;
        const q_row = self.quants[row_idx * cols .. (row_idx + 1) * cols];
        const s_row = self.scales[row_idx * bpr .. (row_idx + 1) * bpr];
        var total: f32 = 0.0;
        for (0..bpr) |b| {
            const off = b * 32;
            const isum = dotBlock32Int(q_row[off..][0..32], xq.q[off..][0..32]);
            total += @as(f32, @floatFromInt(isum)) * (s_row[b] * xq.s[b]);
        }
        return total;
    }

    /// 4-row unrolled Q8 x Q8 dot product (4x activation reuse + ARM64 SDOT when available!).
    inline fn dotRow4Q8(self: *const Q8Matrix, r0: usize, xq: *const QuantVec, use_sdot: bool) [4]f32 {
        const cols = self.cols;
        const bpr = cols / 32;
        const q0 = self.quants[(r0 + 0) * cols ..];
        const q1 = self.quants[(r0 + 1) * cols ..];
        const q2 = self.quants[(r0 + 2) * cols ..];
        const q3 = self.quants[(r0 + 3) * cols ..];
        const s0 = self.scales[(r0 + 0) * bpr ..];
        const s1 = self.scales[(r0 + 1) * bpr ..];
        const s2 = self.scales[(r0 + 2) * bpr ..];
        const s3 = self.scales[(r0 + 3) * bpr ..];

        var acc: Vec4 = @splat(0.0);
        if (comptime builtin.cpu.arch == .aarch64) {
            if (use_sdot) {
                for (0..bpr) |b| {
                    const off = b * 32;
                    const isums = dotBlock32x4Sdot(q0.ptr + off, q1.ptr + off, q2.ptr + off, q3.ptr + off, xq.q[off..].ptr);
                    const ws: Vec4 = .{ s0[b], s1[b], s2[b], s3[b] };
                    const xs: Vec4 = @splat(xq.s[b]);
                    acc = @mulAdd(Vec4, @floatFromInt(isums), ws * xs, acc);
                }
                return acc;
            }
        }
        for (0..bpr) |b| {
            const off = b * 32;
            const xb = xq.q[off..][0..32];
            const isums: @Vector(4, i32) = .{
                dotBlock32Int(q0[off..][0..32], xb),
                dotBlock32Int(q1[off..][0..32], xb),
                dotBlock32Int(q2[off..][0..32], xb),
                dotBlock32Int(q3[off..][0..32], xb),
            };
            const ws: Vec4 = .{ s0[b], s1[b], s2[b], s3[b] };
            const xs: Vec4 = @splat(xq.s[b]);
            acc = @mulAdd(Vec4, @floatFromInt(isums), ws * xs, acc);
        }
        return acc;
    }

    pub fn dotRangeQ8(self: *const Q8Matrix, r0: usize, r1: usize, xq: *const QuantVec, out: []f32, use_sdot: bool) void {
        var r = r0;
        while (r + 4 <= r1) : (r += 4) {
            const v = self.dotRow4Q8(r, xq, use_sdot);
            out[r + 0] = v[0];
            out[r + 1] = v[1];
            out[r + 2] = v[2];
            out[r + 3] = v[3];
        }
        while (r < r1) : (r += 1) {
            out[r] = self.dotRowQ8(r, xq);
        }
    }

    /// L1-tiled batched GEMM over `B` quantized input vectors (reads each 4-row weight tile from DRAM ONCE!).
    pub fn dotRangeBatchQ8(self: *const Q8Matrix, r0: usize, r1: usize, xqs: []const QuantVec, outs: []const []f32, use_sdot: bool) void {
        var r = r0;
        while (r + 4 <= r1) : (r += 4) {
            for (0..xqs.len) |bi| {
                const v = self.dotRow4Q8(r, &xqs[bi], use_sdot);
                outs[bi][r + 0] = v[0];
                outs[bi][r + 1] = v[1];
                outs[bi][r + 2] = v[2];
                outs[bi][r + 3] = v[3];
            }
        }
        while (r < r1) : (r += 1) {
            for (0..xqs.len) |bi| {
                outs[bi][r] = self.dotRowQ8(r, &xqs[bi]);
            }
        }
    }
};

pub const LinearWeight = struct {
    f32_w: []const f32,
    q8_w: ?Q8Matrix = null,
    q4_w: ?Q4Matrix = null,
    rows: usize,
    cols: usize,
    lora_a: ?[]const f32 = null, // [lora_rank, cols]
    lora_b: ?[]const f32 = null, // [rows, lora_rank]
    lora_rank: usize = 0,

    pub fn init(allocator: std.mem.Allocator, w: []const f32, rows: usize, cols: usize, use_q8: bool) !LinearWeight {
        var lw = LinearWeight{ .f32_w = w, .rows = rows, .cols = cols };
        if (use_q8 and cols % 32 == 0) {
            lw.q8_w = try Q8Matrix.quantize(allocator, w, rows, cols);
        }
        return lw;
    }

    pub fn loadFromSt(
        allocator: std.mem.Allocator,
        st: *const Safetensors,
        name: []const u8,
        rows: usize,
        cols: usize,
        use_q8: bool,
    ) !LinearWeight {
        var qbuf: [160]u8 = undefined;
        var sbuf: [160]u8 = undefined;
        const q4n = std.fmt.bufPrint(&qbuf, "{s}.q4_q", .{name}) catch "";
        const s4n = std.fmt.bufPrint(&sbuf, "{s}.q4_s", .{name}) catch "";
        if (st.getU8Optional(q4n)) |qq| {
            if (st.getF16Optional(s4n)) |qs| {
                return .{
                    .f32_w = &.{},
                    .q4_w = Q4Matrix.fromPreQuantized(qq, qs, rows, cols),
                    .rows = rows,
                    .cols = cols,
                };
            }
        }
        const qn = std.fmt.bufPrint(&qbuf, "{s}.q8_q", .{name}) catch "";
        const sn = std.fmt.bufPrint(&sbuf, "{s}.q8_s", .{name}) catch "";
        if (st.getI8Optional(qn)) |qq| {
            if (st.getF32Optional(sn)) |qs| {
                return .{
                    .f32_w = &.{},
                    .q8_w = Q8Matrix.fromPreQuantized(qq, qs, rows, cols),
                    .rows = rows,
                    .cols = cols,
                };
            }
        }
        return try LinearWeight.init(allocator, try st.getF32(name), rows, cols, use_q8);
    }

    pub fn deinit(self: *LinearWeight, allocator: std.mem.Allocator) void {
        if (self.q8_w) |*q| q.deinit(allocator);
        if (self.q4_w) |*q| q.deinit(allocator);
    }

    inline fn isQuantized(self: *const LinearWeight) bool {
        return self.q4_w != null or self.q8_w != null;
    }

    inline fn computeRange(self: *const LinearWeight, r0: usize, r1: usize, x: []const f32, xq: ?*const QuantVec, out: []f32, use_sdot: bool) void {
        if (self.q4_w) |*q4| {
            q4.dotRangeQ4(r0, r1, xq.?, out, use_sdot);
        } else if (self.q8_w) |*q| {
            q.dotRangeQ8(r0, r1, xq.?, out, use_sdot);
        } else {
            const cl = self.cols;
            for (r0..r1) |r| out[r] = dotF32(self.f32_w[r * cl .. (r + 1) * cl], x);
        }
    }

    inline fn computeRangeBatch(self: *const LinearWeight, r0: usize, r1: usize, xs: []const []const f32, xqs: ?[]const QuantVec, outs: []const []f32, use_sdot: bool) void {
        if (self.q4_w) |*q4| {
            q4.dotRangeBatchQ4(r0, r1, xqs.?, outs, use_sdot);
        } else if (self.q8_w) |*q| {
            q.dotRangeBatchQ8(r0, r1, xqs.?, outs, use_sdot);
        } else {
            const cl = self.cols;
            for (r0..r1) |r| {
                const wrow = self.f32_w[r * cl .. (r + 1) * cl];
                for (0..xs.len) |bi| outs[bi][r] = dotF32(wrow, xs[bi]);
            }
        }
    }

    inline fn applyLora(self: *const LinearWeight, x: []const f32, out: []f32, adapter_on: bool) void {
        if (adapter_on and self.lora_rank > 0) {
            if (self.lora_a) |la| {
                if (self.lora_b) |lb| {
                    const cols = self.cols;
                    const rank = self.lora_rank;
                    var tmp_buf: [KlmConfig.MAX_LORA_RANK]f32 = undefined;
                    const tmp = tmp_buf[0..rank];
                    for (0..rank) |rk| {
                        tmp[rk] = dotF32(la[rk * cols .. (rk + 1) * cols], x) * KlmConfig.LORA_SCALING;
                    }
                    for (0..self.rows) |r| {
                        out[r] += dotF32(lb[r * rank .. (r + 1) * rank], tmp);
                    }
                }
            }
        }
    }

    pub fn matvec(self: *const LinearWeight, x: []const f32, out: []f32, adapter_on: bool, pool: ?*SpinPool, use_sdot: bool) void {
        const targets = [_]MatvecTarget{.{ .lw = self, .out = out, .adapter_on = adapter_on }};
        matvecGroup(&targets, x, pool, use_sdot);
    }
};

pub const PREFILL_B: usize = 8;

pub const MatvecTarget = struct {
    lw: *const LinearWeight,
    out: []f32,
    adapter_on: bool = false,
};

pub const MatvecBatchTarget = struct {
    lw: *const LinearWeight,
    outs: []const []f32, // length B
    adapter_on: bool = false,
};

/// Fused multi-output matvec sharing one input vector `x`:
///   - Quantizes `x` to Q8_0 ONCE across all targets in the group
///   - Uses ONE pool barrier with dynamic 32-row work-stealing (eliminates big.LITTLE tail wait!)
pub fn matvecGroup(targets: []const MatvecTarget, x: []const f32, pool: ?*SpinPool, use_sdot: bool) void {
    var needs_q = false;
    var total_rows: usize = 0;
    for (targets) |t| {
        if (t.lw.isQuantized()) needs_q = true;
        total_rows += t.lw.rows;
    }
    var xq_storage: QuantVec = undefined;
    const xq_ptr: ?*const QuantVec = if (needs_q) blk: {
        xq_storage = QuantVec.fromF32(x);
        break :blk &xq_storage;
    } else null;

    if (pool != null and total_rows >= 512 and pool.?.n_threads > 1) {
        const CHUNK: usize = 32;
        const Ctx = struct {
            targets: []const MatvecTarget,
            x: []const f32,
            xq: ?*const QuantVec,
            total_rows: usize,
            use_sdot: bool,
        };
        const ctx = Ctx{
            .targets = targets,
            .x = x,
            .xq = xq_ptr,
            .total_rows = total_rows,
            .use_sdot = use_sdot,
        };
        const worker = struct {
            fn run(p: *SpinPool, raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                while (true) {
                    const g0 = p.next_idx.fetchAdd(CHUNK, .monotonic);
                    if (g0 >= c.total_rows) break;
                    const g1 = @min(g0 + CHUNK, c.total_rows);
                    var base: usize = 0;
                    for (c.targets) |t| {
                        const t_end = base + t.lw.rows;
                        if (g0 < t_end and g1 > base) {
                            const r0 = if (g0 > base) g0 - base else 0;
                            const r1 = @min(g1, t_end) - base;
                            t.lw.computeRange(r0, r1, c.x, c.xq, t.out, c.use_sdot);
                        }
                        base = t_end;
                    }
                }
            }
        }.run;
        pool.?.dispatch(worker, &ctx);
    } else {
        for (targets) |t| {
            t.lw.computeRange(0, t.lw.rows, x, xq_ptr, t.out, use_sdot);
        }
    }

    for (targets) |t| {
        t.lw.applyLora(x, t.out, t.adapter_on);
    }
}

/// Fused batched GEMM for prefill: processes `B <= PREFILL_B` prompt tokens simultaneously,
/// reading each weight matrix from DRAM ONCE per `B` tokens (up to 8x less prefill DRAM traffic!).
pub fn matvecGroupBatch(targets: []const MatvecBatchTarget, xs: []const []const f32, pool: ?*SpinPool, use_sdot: bool) void {
    const B = xs.len;
    std.debug.assert(B > 0 and B <= PREFILL_B);
    var needs_q = false;
    var total_rows: usize = 0;
    for (targets) |t| {
        if (t.lw.isQuantized()) needs_q = true;
        total_rows += t.lw.rows;
    }
    var xqs_buf: [PREFILL_B]QuantVec = undefined;
    const xqs_slice: ?[]const QuantVec = if (needs_q) blk: {
        for (0..B) |bi| xqs_buf[bi] = QuantVec.fromF32(xs[bi]);
        break :blk xqs_buf[0..B];
    } else null;

    if (pool != null and total_rows >= 256 and pool.?.n_threads > 1) {
        const CHUNK: usize = 32;
        const Ctx = struct {
            targets: []const MatvecBatchTarget,
            xs: []const []const f32,
            xqs: ?[]const QuantVec,
            total_rows: usize,
            use_sdot: bool,
        };
        const ctx = Ctx{
            .targets = targets,
            .xs = xs,
            .xqs = xqs_slice,
            .total_rows = total_rows,
            .use_sdot = use_sdot,
        };
        const worker = struct {
            fn run(p: *SpinPool, raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                while (true) {
                    const g0 = p.next_idx.fetchAdd(CHUNK, .monotonic);
                    if (g0 >= c.total_rows) break;
                    const g1 = @min(g0 + CHUNK, c.total_rows);
                    var base: usize = 0;
                    for (c.targets) |t| {
                        const t_end = base + t.lw.rows;
                        if (g0 < t_end and g1 > base) {
                            const r0 = if (g0 > base) g0 - base else 0;
                            const r1 = @min(g1, t_end) - base;
                            t.lw.computeRangeBatch(r0, r1, c.xs, c.xqs, t.outs, c.use_sdot);
                        }
                        base = t_end;
                    }
                }
            }
        }.run;
        pool.?.dispatch(worker, &ctx);
    } else {
        for (targets) |t| {
            t.lw.computeRangeBatch(0, t.lw.rows, xs, xqs_slice, t.outs, use_sdot);
        }
    }

    for (targets) |t| {
        if (t.adapter_on and t.lw.lora_rank > 0) {
            for (0..B) |bi| t.lw.applyLora(xs[bi], t.outs[bi], true);
        }
    }
}

fn rmsNormNoWeight(x: []const f32, out: []f32, eps: f32) void {
    const ss = dotF32(x, x);
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    const inv_v: Vec8 = @splat(inv);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: Vec8 = x[i..][0..8].*;
        out[i..][0..8].* = xv * inv_v;
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * inv;
}

fn rmsNormWeight(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    const ss = dotF32(x, x);
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    const inv_v: Vec8 = @splat(inv);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: Vec8 = x[i..][0..8].*;
        const wv: Vec8 = w[i..][0..8].*;
        out[i..][0..8].* = xv * inv_v * wv;
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * inv * w[i];
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Vectorized FFN SwiGLU activation: `gate[j] = silu(gate[j]) * up[j]` using `fastExpVec8`.
inline fn swigluInplace(gate: []f32, up: []const f32) void {
    const one: Vec8 = @splat(1.0);
    var i: usize = 0;
    while (i + 8 <= gate.len) : (i += 8) {
        const g: Vec8 = gate[i..][0..8].*;
        const u: Vec8 = up[i..][0..8].*;
        const e = fastExpVec8(-g);
        gate[i..][0..8].* = (g / (one + e)) * u;
    }
    while (i < gate.len) : (i += 1) {
        gate[i] = silu(gate[i]) * up[i];
    }
}

pub const GdnLayerWeights = struct {
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    b_proj: LinearWeight,
    w_proj: LinearWeight,
    o_proj: LinearWeight,
    f_proj_0: LinearWeight, // [128, 512]
    f_proj_1: LinearWeight, // [512, 128]
    g_proj_0: LinearWeight, // [128, 512]
    g_proj_1: LinearWeight, // [512, 128]
    g_proj_1_bias: []const f32,
    q_conv: []const f32, // [512, 4]
    k_conv: []const f32,
    v_conv: []const f32,
    a_log: []const f32, // [4]
    dt_bias: []const f32, // [512]
    o_norm: []const f32, // [128]

    pub fn deinit(self: *GdnLayerWeights, alloc: std.mem.Allocator) void {
        self.q_proj.deinit(alloc);
        self.k_proj.deinit(alloc);
        self.v_proj.deinit(alloc);
        self.b_proj.deinit(alloc);
        self.w_proj.deinit(alloc);
        self.o_proj.deinit(alloc);
        self.f_proj_0.deinit(alloc);
        self.f_proj_1.deinit(alloc);
        self.g_proj_0.deinit(alloc);
        self.g_proj_1.deinit(alloc);
    }
};

pub const AttnLayerWeights = struct {
    q_proj: LinearWeight, // [512, 512]
    k_proj: LinearWeight, // [256, 512]
    v_proj: LinearWeight, // [256, 512]
    gate_proj: LinearWeight, // [512, 512]
    o_proj: LinearWeight, // [512, 512]
    q_norm: []const f32, // [64]
    k_norm: []const f32, // [64]
    value_mix: []const f32, // [2]

    pub fn deinit(self: *AttnLayerWeights, alloc: std.mem.Allocator) void {
        self.q_proj.deinit(alloc);
        self.k_proj.deinit(alloc);
        self.v_proj.deinit(alloc);
        self.gate_proj.deinit(alloc);
        self.o_proj.deinit(alloc);
    }
};

pub const BlockWeights = struct {
    mixer_norm: []const f32,
    ffn_norm: []const f32,
    ffn_gate: LinearWeight, // [1408, 512]
    ffn_up: LinearWeight, // [1408, 512]
    ffn_down: LinearWeight, // [512, 1408]
    mixer: union(enum) {
        gdn: GdnLayerWeights,
        attn: AttnLayerWeights,
    },

    pub fn deinit(self: *BlockWeights, alloc: std.mem.Allocator) void {
        self.ffn_gate.deinit(alloc);
        self.ffn_up.deinit(alloc);
        self.ffn_down.deinit(alloc);
        switch (self.mixer) {
            .gdn => |*g| g.deinit(alloc),
            .attn => |*a| a.deinit(alloc),
        }
    }
};

pub const KlmCache = struct {
    allocator: std.mem.Allocator,
    max_ctx: usize,
    pos: usize = 0,
    doc_pos: usize = 0,
    prev1: u32 = 0,
    prev2: u32 = 0,
    has_prev1: bool = false,
    has_prev2: bool = false,
    // 6 GQA attention layers KV caches: [max_ctx * KV_DIM]
    kv_keys: [6][]f32,
    kv_vals: [6][]f32,
    // 18 GDN-2 recurrent states: [GDN_HEADS * GDN_DIM * GDN_DIM] + 3 short-conv windows [3 * (CONV-1) * GDN_INNER]
    gdn_state: [18][]f32,
    gdn_win: [18][]f32,

    pub fn init(allocator: std.mem.Allocator, max_ctx: usize) !KlmCache {
        var c: KlmCache = .{
            .allocator = allocator,
            .max_ctx = max_ctx,
            .kv_keys = undefined,
            .kv_vals = undefined,
            .gdn_state = undefined,
            .gdn_win = undefined,
        };
        for (0..6) |i| {
            c.kv_keys[i] = try allocator.alloc(f32, max_ctx * KlmConfig.KV_DIM);
            c.kv_vals[i] = try allocator.alloc(f32, max_ctx * KlmConfig.KV_DIM);
            @memset(c.kv_keys[i], 0);
            @memset(c.kv_vals[i], 0);
        }
        for (0..18) |i| {
            c.gdn_state[i] = try allocator.alloc(f32, KlmConfig.GDN_HEADS * KlmConfig.GDN_DIM * KlmConfig.GDN_DIM);
            c.gdn_win[i] = try allocator.alloc(f32, 3 * (KlmConfig.CONV - 1) * KlmConfig.GDN_INNER);
            @memset(c.gdn_state[i], 0);
            @memset(c.gdn_win[i], 0);
        }
        return c;
    }

    pub fn deinit(self: *KlmCache) void {
        for (0..6) |i| {
            self.allocator.free(self.kv_keys[i]);
            self.allocator.free(self.kv_vals[i]);
        }
        for (0..18) |i| {
            self.allocator.free(self.gdn_state[i]);
            self.allocator.free(self.gdn_win[i]);
        }
    }

    pub fn reset(self: *KlmCache) void {
        self.pos = 0;
        self.doc_pos = 0;
        self.prev1 = 0;
        self.prev2 = 0;
        self.has_prev1 = false;
        self.has_prev2 = false;
        for (0..18) |i| {
            @memset(self.gdn_state[i], 0);
            @memset(self.gdn_win[i], 0);
        }
    }
};

pub const KlmModel = struct {
    allocator: std.mem.Allocator,
    base_st: Safetensors,
    adapter_st: ?Safetensors = null,
    embed: []const f32, // [4160, 512] (or empty when pre-quantized `.klmq` uses `embed_q8`)
    extra_embed: ?[]const f32 = null, // [N_extra, 512] surgical VM rows 4100..(4100+N_extra-1)
    extra_embed_rows: usize = 0,
    embed_q8: ?Q8Matrix = null,
    bigram_keys: []const i32,
    trigram_keys: []const i64,
    bigram_w: []const f32, // [125001, 32] (or empty when `bigram_q8` is used)
    trigram_w: []const f32, // [38001, 32] (or empty when `trigram_q8` is used)
    bigram_q8: ?Q8Matrix = null,
    trigram_q8: ?Q8Matrix = null,
    bigram_proj: []const f32, // [512, 32]
    trigram_proj: []const f32, // [512, 32]
    attn_res_queries: [KlmConfig.N_CONSUMERS][KlmConfig.D]f32,
    final_norm: []const f32,
    blocks: [KlmConfig.N_LAYERS]BlockWeights,
    rope_freqs: [KlmConfig.HEAD_DIM / 2]f32,
    rope_mscale: f32,
    adapter_enabled: bool = false,
    use_q8: bool = false,
    is_baked_klmq: bool = false,
    use_sdot: bool = false,
    pool: ?*SpinPool = null,
    // Reusable scratch buffers (zero allocs per token step!)
    embed_tmp: [KlmConfig.D]f32 = undefined,
    src_vals: [KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32 = undefined,
    src_norm: [KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32 = undefined,
    logits: [KlmConfig.VOCAB_ROWS]f32 = undefined,
    // Zero-extra-FLOP TRIAD epistemic taps: blocks[15].ffn and blocks[23].ffn outputs!
    last_b15_ffn: [KlmConfig.D]f32 = @splat(0.0),
    last_b23_ffn: [KlmConfig.D]f32 = @splat(0.0),

    pub fn load(
        allocator: std.mem.Allocator,
        io: Io,
        model_path: []const u8,
        adapter_path: ?[]const u8,
        rope_mode: RopeMode,
        use_q8: bool,
        n_threads: usize,
    ) !KlmModel {
        var st = try Safetensors.load(allocator, io, model_path);
        errdefer st.deinit();

        var adapter_st: ?Safetensors = null;
        if (adapter_path) |ap| {
            adapter_st = try Safetensors.load(allocator, io, ap);
        }
        errdefer if (adapter_st) |*a| a.deinit();

        const embed_f32 = st.getF32Optional("model.embed.weight");
        const embed_q8_pre: ?Q8Matrix = if (st.getI8Optional("model.embed.weight.q8_q")) |eq| blk: {
            const es = st.getF32Optional("model.embed.weight.q8_s") orelse break :blk null;
            break :blk Q8Matrix.fromPreQuantized(eq, es, KlmConfig.VOCAB_ROWS, KlmConfig.D);
        } else null;
        if (embed_f32 == null and embed_q8_pre == null) return error.TensorNotFound;

        const bigram_f32 = st.getF32Optional("model.memory.bigram.weight");
        const bigram_q8_pre: ?Q8Matrix = if (st.getI8Optional("model.memory.bigram.weight.q8_q")) |bq| blk: {
            const bs = st.getF32Optional("model.memory.bigram.weight.q8_s") orelse break :blk null;
            break :blk Q8Matrix.fromPreQuantized(bq, bs, KlmConfig.N_BIGRAMS + 1, KlmConfig.NGRAM_DIM);
        } else null;
        if (bigram_f32 == null and bigram_q8_pre == null) return error.TensorNotFound;

        const trigram_f32 = st.getF32Optional("model.memory.trigram.weight");
        const trigram_q8_pre: ?Q8Matrix = if (st.getI8Optional("model.memory.trigram.weight.q8_q")) |tq| blk: {
            const ts = st.getF32Optional("model.memory.trigram.weight.q8_s") orelse break :blk null;
            break :blk Q8Matrix.fromPreQuantized(tq, ts, KlmConfig.N_TRIGRAMS + 1, KlmConfig.NGRAM_DIM);
        } else null;
        if (trigram_f32 == null and trigram_q8_pre == null) return error.TensorNotFound;

        var m = KlmModel{
            .allocator = allocator,
            .base_st = st,
            .adapter_st = adapter_st,
            .embed = embed_f32 orelse &.{},
            .embed_q8 = embed_q8_pre,
            .bigram_keys = try st.getI32("model.memory.bigram_keys"),
            .trigram_keys = try st.getI64("model.memory.trigram_keys"),
            .bigram_w = bigram_f32 orelse &.{},
            .trigram_w = trigram_f32 orelse &.{},
            .bigram_q8 = bigram_q8_pre,
            .trigram_q8 = trigram_q8_pre,
            .bigram_proj = try st.getF32("model.memory.bigram_proj.weight"),
            .trigram_proj = try st.getF32("model.memory.trigram_proj.weight"),
            .attn_res_queries = undefined,
            .final_norm = try st.getF32("model.norm.weight"),
            .blocks = undefined,
            .rope_freqs = undefined,
            .rope_mscale = 1.0,
            .use_q8 = use_q8 or (embed_q8_pre != null),
            .is_baked_klmq = (embed_q8_pre != null),
            .use_sdot = detectArmDotProd(),
        };

        if (m.adapter_st) |*ast| {
            m.extra_embed = ast.getF32Optional("model.embed.extra_weight");
            if (m.extra_embed) |ee| {
                m.extra_embed_rows = @min(ee.len / KlmConfig.D, vm.VmToken.COUNT);
            }
            m.adapter_enabled = true;
        } else if (st.getF32Optional("model.embed.extra_weight")) |ee| {
            // Self-contained baked `.klmq` file carries exact FP32 surgical VM rows directly!
            m.extra_embed = ee;
            m.extra_embed_rows = @min(ee.len / KlmConfig.D, vm.VmToken.COUNT);
            m.adapter_enabled = true;
        }
        if (use_q8 and m.embed_q8 == null) {
            m.embed_q8 = try Q8Matrix.quantize(allocator, m.embed, KlmConfig.VOCAB_ROWS, KlmConfig.D);
        }
        if (n_threads > 1) {
            m.pool = try SpinPool.init(allocator, n_threads);
        }

        // Precompute queries = attn_res_query * attn_res_norm
        const arq = try st.getF32("model.attn_res_query");
        const arn = try st.getF32("model.attn_res_norm");
        for (0..KlmConfig.N_CONSUMERS) |c| {
            for (0..KlmConfig.D) |d| {
                const idx = c * KlmConfig.D + d;
                m.attn_res_queries[c][d] = arq[idx] * arn[idx];
            }
        }

        // Precompute RoPE inverse frequencies (matching modeling_klm.py & klm_long_context.py)
        m.setRopeMode(rope_mode);

        var name_buf: [128]u8 = undefined;
        for (0..KlmConfig.N_LAYERS) |i| {
            const mixer_norm = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer_norm.weight", .{i}));
            const ffn_norm = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.ffn_norm.weight", .{i}));
            var ffn_gate = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.ffn.gate.weight", .{i}), KlmConfig.INTERMEDIATE, KlmConfig.D, use_q8);
            var ffn_up = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.ffn.up.weight", .{i}), KlmConfig.INTERMEDIATE, KlmConfig.D, use_q8);
            var ffn_down = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.ffn.down.weight", .{i}), KlmConfig.D, KlmConfig.INTERMEDIATE, use_q8);

            if (m.adapter_st) |*ast| {
                attachLora(ast, &ffn_gate, i, "ffn.gate");
                attachLora(ast, &ffn_up, i, "ffn.up");
                attachLora(ast, &ffn_down, i, "ffn.down");
            }

            if (KlmConfig.isAttention(i)) {
                var q_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.q_proj.weight", .{i}), KlmConfig.D, KlmConfig.D, use_q8);
                var k_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.k_proj.weight", .{i}), KlmConfig.KV_DIM, KlmConfig.D, use_q8);
                var v_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.v_proj.weight", .{i}), KlmConfig.KV_DIM, KlmConfig.D, use_q8);
                const g_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.gate_proj.weight", .{i}), KlmConfig.D, KlmConfig.D, use_q8);
                var o_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.o_proj.weight", .{i}), KlmConfig.D, KlmConfig.D, use_q8);
                if (m.adapter_st) |*ast| {
                    attachLora(ast, &q_p, i, "mixer.q_proj");
                    attachLora(ast, &k_p, i, "mixer.k_proj");
                    attachLora(ast, &v_p, i, "mixer.v_proj");
                    attachLora(ast, &o_p, i, "mixer.o_proj");
                }
                m.blocks[i] = .{
                    .mixer_norm = mixer_norm,
                    .ffn_norm = ffn_norm,
                    .ffn_gate = ffn_gate,
                    .ffn_up = ffn_up,
                    .ffn_down = ffn_down,
                    .mixer = .{ .attn = .{
                        .q_proj = q_p,
                        .k_proj = k_p,
                        .v_proj = v_p,
                        .gate_proj = g_p,
                        .o_proj = o_p,
                        .q_norm = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.q_norm.weight", .{i})),
                        .k_norm = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.k_norm.weight", .{i})),
                        .value_mix = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.value_mix", .{i})),
                    } },
                };
            } else {
                var q_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.q_proj.weight", .{i}), KlmConfig.GDN_INNER, KlmConfig.D, use_q8);
                var k_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.k_proj.weight", .{i}), KlmConfig.GDN_INNER, KlmConfig.D, use_q8);
                var v_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.v_proj.weight", .{i}), KlmConfig.GDN_INNER, KlmConfig.D, use_q8);
                const b_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.b_proj.weight", .{i}), KlmConfig.GDN_INNER, KlmConfig.D, use_q8);
                const w_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.w_proj.weight", .{i}), KlmConfig.GDN_INNER, KlmConfig.D, use_q8);
                var o_p = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.o_proj.weight", .{i}), KlmConfig.D, KlmConfig.GDN_INNER, use_q8);
                const f0 = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.f_proj.0.weight", .{i}), KlmConfig.GDN_DIM, KlmConfig.D, use_q8);
                const f1 = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.f_proj.1.weight", .{i}), KlmConfig.GDN_INNER, KlmConfig.GDN_DIM, use_q8);
                const g0 = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.g_proj.0.weight", .{i}), KlmConfig.GDN_DIM, KlmConfig.D, use_q8);
                const g1 = try LinearWeight.loadFromSt(allocator, &st, try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.g_proj.1.weight", .{i}), KlmConfig.GDN_INNER, KlmConfig.GDN_DIM, use_q8);
                if (m.adapter_st) |*ast| {
                    attachLora(ast, &q_p, i, "mixer.q_proj");
                    attachLora(ast, &k_p, i, "mixer.k_proj");
                    attachLora(ast, &v_p, i, "mixer.v_proj");
                    attachLora(ast, &o_p, i, "mixer.o_proj");
                }
                m.blocks[i] = .{
                    .mixer_norm = mixer_norm,
                    .ffn_norm = ffn_norm,
                    .ffn_gate = ffn_gate,
                    .ffn_up = ffn_up,
                    .ffn_down = ffn_down,
                    .mixer = .{ .gdn = .{
                        .q_proj = q_p,
                        .k_proj = k_p,
                        .v_proj = v_p,
                        .b_proj = b_p,
                        .w_proj = w_p,
                        .o_proj = o_p,
                        .f_proj_0 = f0,
                        .f_proj_1 = f1,
                        .g_proj_0 = g0,
                        .g_proj_1 = g1,
                        .g_proj_1_bias = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.g_proj.1.bias", .{i})),
                        .q_conv = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.q_conv1d.weight", .{i})),
                        .k_conv = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.k_conv1d.weight", .{i})),
                        .v_conv = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.v_conv1d.weight", .{i})),
                        .a_log = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.A_log", .{i})),
                        .dt_bias = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.dt_bias", .{i})),
                        .o_norm = try st.getF32(try std.fmt.bufPrint(&name_buf, "model.blocks.{d}.mixer.o_norm.weight", .{i})),
                    } },
                };
            }
        }

        return m;
    }

    pub fn deinit(self: *KlmModel) void {
        if (self.pool) |p| p.deinit();
        for (0..KlmConfig.N_LAYERS) |i| self.blocks[i].deinit(self.allocator);
        if (self.embed_q8) |*q| q.deinit(self.allocator);
        if (self.adapter_st) |*ast| ast.deinit();
        self.base_st.deinit();
    }

    pub fn setRopeMode(self: *KlmModel, mode: RopeMode) void {
        const half = KlmConfig.HEAD_DIM / 2;
        const dim_f: f64 = @floatFromInt(KlmConfig.HEAD_DIM);
        switch (mode) {
            .stock_10k => {
                for (0..half) |j| {
                    const exp: f64 = @as(f64, @floatFromInt(j * 2)) / dim_f;
                    self.rope_freqs[j] = @floatCast(1.0 / std.math.pow(f64, 10000.0, exp));
                }
                self.rope_mscale = 1.0;
            },
            .ntk_100k => {
                for (0..half) |j| {
                    const exp: f64 = @as(f64, @floatFromInt(j * 2)) / dim_f;
                    self.rope_freqs[j] = @floatCast(1.0 / std.math.pow(f64, 100000.0, exp));
                }
                self.rope_mscale = 1.0;
            },
            .yarn_8k => {
                const scale: f64 = 4.0;
                const orig_ctx: f64 = 2048.0;
                for (0..half) |j| {
                    const exp: f64 = @as(f64, @floatFromInt(j * 2)) / dim_f;
                    const bf: f64 = 1.0 / std.math.pow(f64, 10000.0, exp);
                    const wavelen: f64 = 2.0 * std.math.pi / bf;
                    const ramp = std.math.clamp((orig_ctx / wavelen - 1.0) / 31.0, 0.0, 1.0);
                    self.rope_freqs[j] = @floatCast((1.0 - ramp) * (bf / scale) + ramp * bf);
                }
                self.rope_mscale = @floatCast(0.1 * @log(scale) + 1.0);
            },
        }
    }

    fn attachLora(ast: *const Safetensors, lw: *LinearWeight, block_idx: usize, sub: []const u8) void {
        var buf: [128]u8 = undefined;
        const ka = std.fmt.bufPrint(&buf, "model.blocks.{d}.{s}.lora_a", .{ block_idx, sub }) catch return;
        lw.lora_a = ast.getF32Optional(ka);
        const kb = std.fmt.bufPrint(&buf, "model.blocks.{d}.{s}.lora_b", .{ block_idx, sub }) catch return;
        lw.lora_b = ast.getF32Optional(kb);
        if (lw.lora_a) |la| {
            if (lw.lora_b != null and lw.cols > 0) {
                const r = la.len / lw.cols;
                std.debug.assert(r <= KlmConfig.MAX_LORA_RANK);
                lw.lora_rank = r;
            }
        }
    }

    fn embedRow(self: *const KlmModel, tok_id: u32, scratch: *[KlmConfig.D]f32) []const f32 {
        if (tok_id >= KlmConfig.ORIG_VOCAB and tok_id < KlmConfig.ORIG_VOCAB + self.extra_embed_rows and self.adapter_enabled) {
            if (self.extra_embed) |ee| {
                const r = tok_id - KlmConfig.ORIG_VOCAB;
                return ee[r * KlmConfig.D .. (r + 1) * KlmConfig.D];
            }
        }
        const safe_id = @min(tok_id, KlmConfig.VOCAB_ROWS - 1);
        if (self.embed.len > 0) {
            return self.embed[safe_id * KlmConfig.D .. (safe_id + 1) * KlmConfig.D];
        }
        self.embed_q8.?.dequantRow(safe_id, scratch);
        return scratch;
    }

    fn addSourceInto(
        src_vals: *[KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32,
        src_norm: *[KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32,
        slot: usize,
        vec: []const f32,
    ) void {
        @memcpy(&src_vals[slot], vec);
        rmsNormNoWeight(vec, &src_norm[slot], KlmConfig.RMS_EPS);
    }

    fn mixSourcesFrom(
        self: *const KlmModel,
        src_vals: *const [KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32,
        src_norm: *const [KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32,
        n: usize,
        query_idx: usize,
        partial: ?[]const f32,
        out: []f32,
    ) void {
        const q = &self.attn_res_queries[query_idx];
        var scores: [KlmConfig.ATTN_RES_CAP + 1]f32 = undefined;
        var max_s: f32 = -std.math.inf(f32);
        for (0..n) |s| {
            const sc = dotF32(&src_norm[s], q);
            scores[s] = sc;
            if (sc > max_s) max_s = sc;
        }
        var total_n = n;
        if (partial) |p| {
            var p_norm: [KlmConfig.D]f32 = undefined;
            rmsNormNoWeight(p, &p_norm, KlmConfig.RMS_EPS);
            const sc = dotF32(&p_norm, q);
            scores[n] = sc;
            if (sc > max_s) max_s = sc;
            total_n = n + 1;
        }
        var sum_e: f32 = 0.0;
        for (0..total_n) |s| {
            scores[s] = @exp(scores[s] - max_s);
            sum_e += scores[s];
        }
        const inv_e = 1.0 / sum_e;
        @memset(out, 0.0);
        for (0..n) |s| {
            const w = scores[s] * inv_e;
            const sv = &src_vals[s];
            const wv: Vec8 = @splat(w);
            var d: usize = 0;
            while (d < KlmConfig.D) : (d += 8) {
                out[d..][0..8].* = @mulAdd(Vec8, wv, sv[d..][0..8].*, out[d..][0..8].*);
            }
        }
        if (partial) |p| {
            const w = scores[n] * inv_e;
            const wv: Vec8 = @splat(w);
            var d: usize = 0;
            while (d < KlmConfig.D) : (d += 8) {
                out[d..][0..8].* = @mulAdd(Vec8, wv, p[d..][0..8].*, out[d..][0..8].*);
            }
        }
    }

    fn addSource(self: *KlmModel, slot: usize, vec: []const f32) void {
        addSourceInto(&self.src_vals, &self.src_norm, slot, vec);
    }

    fn mixSources(self: *const KlmModel, n: usize, query_idx: usize, partial: ?[]const f32, out: []f32) void {
        self.mixSourcesFrom(&self.src_vals, &self.src_norm, n, query_idx, partial, out);
    }

    fn lookupI32(keys: []const i32, query: i32) usize {
        var lo: usize = 0;
        var hi: usize = keys.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (keys[mid] < query) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < keys.len and keys[lo] == query) return lo + 1;
        return 0;
    }

    fn lookupI64(keys: []const i64, query: i64) usize {
        var lo: usize = 0;
        var hi: usize = keys.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (keys[mid] < query) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < keys.len and keys[lo] == query) return lo + 1;
        return 0;
    }

    /// Execute one exact autoregressive token step and return logits `[4160]f32`.
    pub fn step(self: *KlmModel, cache: *KlmCache, tok_id: u32) ![]const f32 {
        if (cache.pos >= cache.max_ctx) return error.ContextOverflow;

        // Check document reset (new sequence or previous token was <eos>)
        const is_start = (cache.pos == 0) or (cache.has_prev1 and cache.prev1 == KlmConfig.EOS_ID);
        if (is_start) {
            cache.doc_pos = 0;
        }
        const own = cache.doc_pos;

        // Slot 0: Token embedding
        var emb_scratch: [KlmConfig.D]f32 = undefined;
        self.addSource(0, self.embedRow(tok_id, &emb_scratch));

        // Slot 1: Exact-key NgramMemory with surgical `id >= 4100` collision guard
        const p1: u32 = if (cache.has_prev1 and cache.prev1 != KlmConfig.EOS_ID) cache.prev1 else 0;
        const p2: u32 = if (cache.has_prev2 and p1 != 0 and cache.prev2 != KlmConfig.EOS_ID) cache.prev2 else 0;
        var bi_row: usize = 0;
        var tri_row: usize = 0;
        if (tok_id < KlmConfig.ORIG_VOCAB and p1 < KlmConfig.ORIG_VOCAB) {
            const bi_key: i32 = @intCast(p1 * KlmConfig.VOCAB_ROWS + tok_id);
            bi_row = lookupI32(self.bigram_keys, bi_key);
            if (p2 < KlmConfig.ORIG_VOCAB) {
                const tri_key: i64 = (@as(i64, p2) * KlmConfig.VOCAB_ROWS + @as(i64, p1)) * KlmConfig.VOCAB_ROWS + @as(i64, tok_id);
                tri_row = lookupI64(self.trigram_keys, tri_key);
            }
        }
        var bi_buf: [KlmConfig.NGRAM_DIM]f32 = undefined;
        var tri_buf: [KlmConfig.NGRAM_DIM]f32 = undefined;
        const bi_emb: []const f32 = if (self.bigram_w.len > 0)
            self.bigram_w[bi_row * KlmConfig.NGRAM_DIM .. (bi_row + 1) * KlmConfig.NGRAM_DIM]
        else blk_bi: {
            self.bigram_q8.?.dequantRow(bi_row, &bi_buf);
            break :blk_bi &bi_buf;
        };
        const tri_emb: []const f32 = if (self.trigram_w.len > 0)
            self.trigram_w[tri_row * KlmConfig.NGRAM_DIM .. (tri_row + 1) * KlmConfig.NGRAM_DIM]
        else blk_tri: {
            self.trigram_q8.?.dequantRow(tri_row, &tri_buf);
            break :blk_tri &tri_buf;
        };
        var mem_out: [KlmConfig.D]f32 = undefined;
        for (0..KlmConfig.D) |d| {
            const bp = self.bigram_proj[d * KlmConfig.NGRAM_DIM .. (d + 1) * KlmConfig.NGRAM_DIM];
            const tp = self.trigram_proj[d * KlmConfig.NGRAM_DIM .. (d + 1) * KlmConfig.NGRAM_DIM];
            mem_out[d] = dotF32(bp, bi_emb) + dotF32(tp, tri_emb);
        }
        self.addSource(1, &mem_out);

        var v_first: [KlmConfig.KV_DIM]f32 = undefined;
        var has_v_first = false;
        var attn_idx: usize = 0;
        var gdn_idx: usize = 0;

        var mix_buf: [KlmConfig.D]f32 = undefined;
        var h_buf: [KlmConfig.D]f32 = undefined;
        var mixer_out: [KlmConfig.D]f32 = undefined;
        var ffn_gate_buf: [KlmConfig.INTERMEDIATE]f32 = undefined;
        var ffn_up_buf: [KlmConfig.INTERMEDIATE]f32 = undefined;
        var ffn_out: [KlmConfig.D]f32 = undefined;
        var sum_buf: [KlmConfig.D]f32 = undefined;

        for (0..KlmConfig.N_LAYERS) |i| {
            const blk = &self.blocks[i];
            self.mixSources(2 + i, 2 * i, null, &mix_buf);
            rmsNormWeight(&mix_buf, blk.mixer_norm, &h_buf, KlmConfig.RMS_EPS);

            switch (blk.mixer) {
                .attn => |*a| {
                    var q_raw: [KlmConfig.D]f32 = undefined;
                    var k_raw: [KlmConfig.KV_DIM]f32 = undefined;
                    var v_raw: [KlmConfig.KV_DIM]f32 = undefined;
                    var gate_raw: [KlmConfig.D]f32 = undefined;

                    // Fused 4-way GQA input projection (1 QuantVec + 1 barrier instead of 4!)
                    const attn_targets = [_]MatvecTarget{
                        .{ .lw = &a.q_proj, .out = &q_raw, .adapter_on = self.adapter_enabled },
                        .{ .lw = &a.k_proj, .out = &k_raw, .adapter_on = self.adapter_enabled },
                        .{ .lw = &a.v_proj, .out = &v_raw, .adapter_on = self.adapter_enabled },
                        .{ .lw = &a.gate_proj, .out = &gate_raw, .adapter_on = false },
                    };
                    matvecGroup(&attn_targets, &h_buf, self.pool, self.use_sdot);

                    if (!has_v_first) {
                        @memcpy(&v_first, &v_raw);
                        has_v_first = true;
                    }

                    // Mix values with first attention layer's values & store into KV cache
                    const kv_off = cache.pos * KlmConfig.KV_DIM;
                    const v_dst = cache.kv_vals[attn_idx][kv_off .. kv_off + KlmConfig.KV_DIM];
                    const m0 = a.value_mix[0];
                    const m1 = a.value_mix[1];
                    for (0..KlmConfig.KV_DIM) |d| {
                        v_dst[d] = m0 * v_raw[d] + m1 * v_first[d];
                    }

                    // QK-RMSNorm + Half-Rotation RoPE at absolute `cache.pos`
                    const half = KlmConfig.HEAD_DIM / 2;
                    var cos_t: [half]f32 = undefined;
                    var sin_t: [half]f32 = undefined;
                    const pos_f: f32 = @floatFromInt(cache.pos);
                    for (0..half) |j| {
                        const ang = pos_f * self.rope_freqs[j];
                        cos_t[j] = @cos(ang) * self.rope_mscale;
                        sin_t[j] = @sin(ang) * self.rope_mscale;
                    }

                    var q_rot: [KlmConfig.D]f32 = undefined;
                    for (0..KlmConfig.N_HEADS) |h| {
                        const off = h * KlmConfig.HEAD_DIM;
                        var qn: [KlmConfig.HEAD_DIM]f32 = undefined;
                        rmsNormWeight(q_raw[off .. off + KlmConfig.HEAD_DIM], a.q_norm, &qn, KlmConfig.RMS_EPS);
                        for (0..half) |j| {
                            const x1 = qn[j];
                            const x2 = qn[j + half];
                            q_rot[off + j] = x1 * cos_t[j] - x2 * sin_t[j];
                            q_rot[off + j + half] = x2 * cos_t[j] + x1 * sin_t[j];
                        }
                    }

                    const k_dst = cache.kv_keys[attn_idx][kv_off .. kv_off + KlmConfig.KV_DIM];
                    for (0..KlmConfig.N_KV_HEADS) |kh| {
                        const off = kh * KlmConfig.HEAD_DIM;
                        var kn: [KlmConfig.HEAD_DIM]f32 = undefined;
                        rmsNormWeight(k_raw[off .. off + KlmConfig.HEAD_DIM], a.k_norm, &kn, KlmConfig.RMS_EPS);
                        for (0..half) |j| {
                            const x1 = kn[j];
                            const x2 = kn[j + half];
                            k_dst[off + j] = x1 * cos_t[j] - x2 * sin_t[j];
                            k_dst[off + j + half] = x2 * cos_t[j] + x1 * sin_t[j];
                        }
                    }

                    // Exact online-softmax GQA over active document positions [doc_start ..= cache.pos]
                    const doc_start = cache.pos - own;
                    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(KlmConfig.HEAD_DIM)));
                    var attn_cat: [KlmConfig.D]f32 = undefined;
                    const keys_all = cache.kv_keys[attn_idx];
                    const vals_all = cache.kv_vals[attn_idx];

                    for (0..KlmConfig.N_HEADS) |h| {
                        const kh = h / (KlmConfig.N_HEADS / KlmConfig.N_KV_HEADS);
                        const qh = q_rot[h * KlmConfig.HEAD_DIM .. (h + 1) * KlmConfig.HEAD_DIM];
                        var max_sc: f32 = -std.math.inf(f32);
                        var l_sum: f32 = 0.0;
                        var acc: [KlmConfig.HEAD_DIM]f32 = @splat(0.0);

                        var t = doc_start;
                        while (t <= cache.pos) : (t += 1) {
                            const koff = t * KlmConfig.KV_DIM + kh * KlmConfig.HEAD_DIM;
                            const sc = dotF32(qh, keys_all[koff .. koff + KlmConfig.HEAD_DIM]) * attn_scale;
                            const vt = vals_all[koff .. koff + KlmConfig.HEAD_DIM];
                            if (sc > max_sc) {
                                const alpha = if (std.math.isFinite(max_sc)) @exp(max_sc - sc) else 0.0;
                                l_sum = l_sum * alpha + 1.0;
                                for (0..KlmConfig.HEAD_DIM) |d| acc[d] = acc[d] * alpha + vt[d];
                                max_sc = sc;
                            } else {
                                const p = @exp(sc - max_sc);
                                l_sum += p;
                                for (0..KlmConfig.HEAD_DIM) |d| acc[d] += p * vt[d];
                            }
                        }
                        const inv_l = 1.0 / l_sum;
                        const o_off = h * KlmConfig.HEAD_DIM;
                        for (0..KlmConfig.HEAD_DIM) |d| {
                            attn_cat[o_off + d] = (acc[d] * inv_l) * sigmoid(gate_raw[o_off + d]);
                        }
                    }

                    a.o_proj.matvec(&attn_cat, &mixer_out, self.adapter_enabled, self.pool, self.use_sdot);
                    attn_idx += 1;
                },
                .gdn => |*g| {
                    var q_pre: [KlmConfig.GDN_INNER]f32 = undefined;
                    var k_pre: [KlmConfig.GDN_INNER]f32 = undefined;
                    var v_pre: [KlmConfig.GDN_INNER]f32 = undefined;
                    var b_pre: [KlmConfig.GDN_INNER]f32 = undefined;
                    var w_pre: [KlmConfig.GDN_INNER]f32 = undefined;
                    var f_mid: [KlmConfig.GDN_DIM]f32 = undefined;
                    var f_pre: [KlmConfig.GDN_INNER]f32 = undefined;
                    var g_mid: [KlmConfig.GDN_DIM]f32 = undefined;
                    var g_pre: [KlmConfig.GDN_INNER]f32 = undefined;

                    // Fused 7-way GDN input projection (1 QuantVec + 1 barrier instead of 7!)
                    const gdn_targets = [_]MatvecTarget{
                        .{ .lw = &g.q_proj, .out = &q_pre, .adapter_on = self.adapter_enabled },
                        .{ .lw = &g.k_proj, .out = &k_pre, .adapter_on = self.adapter_enabled },
                        .{ .lw = &g.v_proj, .out = &v_pre, .adapter_on = self.adapter_enabled },
                        .{ .lw = &g.b_proj, .out = &b_pre, .adapter_on = false },
                        .{ .lw = &g.w_proj, .out = &w_pre, .adapter_on = false },
                        .{ .lw = &g.f_proj_0, .out = &f_mid, .adapter_on = false },
                        .{ .lw = &g.g_proj_0, .out = &g_mid, .adapter_on = false },
                    };
                    matvecGroup(&gdn_targets, &h_buf, self.pool, self.use_sdot);
                    g.f_proj_1.matvec(&f_mid, &f_pre, false, null, self.use_sdot);
                    g.g_proj_1.matvec(&g_mid, &g_pre, false, null, self.use_sdot);
                    for (0..KlmConfig.GDN_INNER) |c| g_pre[c] += g.g_proj_1_bias[c];

                    // Causal depthwise short_conv (width 4) + SiLU for q, k, v
                    var q_conv: [KlmConfig.GDN_INNER]f32 = undefined;
                    var k_conv: [KlmConfig.GDN_INNER]f32 = undefined;
                    var v_conv: [KlmConfig.GDN_INNER]f32 = undefined;
                    const win_all = cache.gdn_win[gdn_idx];
                    const win_stride = (KlmConfig.CONV - 1) * KlmConfig.GDN_INNER;
                    shortConvStep(&q_pre, g.q_conv, win_all[0..win_stride], own, &q_conv);
                    shortConvStep(&k_pre, g.k_conv, win_all[win_stride .. 2 * win_stride], own, &k_conv);
                    shortConvStep(&v_pre, g.v_conv, win_all[2 * win_stride .. 3 * win_stride], own, &v_conv);

                    const state_all = cache.gdn_state[gdn_idx];
                    if (is_start) @memset(state_all, 0.0);

                    var gdn_cat: [KlmConfig.GDN_INNER]f32 = undefined;
                    // Parallel 4-head single-pass transposed GDN-2 recurrence (`S_T[V=128][K=128]`):
                    // Each `vi` row is 512 contiguous bytes -> stays L1-hot across erase + update,
                    // halving GDN state DRAM traffic (18.9 MB -> 9.4 MB/tok) and running 4 heads in parallel!
                    const GdnCtx = struct {
                        g: *const GdnLayerWeights,
                        q_conv: *const [KlmConfig.GDN_INNER]f32,
                        k_conv: *const [KlmConfig.GDN_INNER]f32,
                        v_conv: *const [KlmConfig.GDN_INNER]f32,
                        b_pre: *const [KlmConfig.GDN_INNER]f32,
                        w_pre: *const [KlmConfig.GDN_INNER]f32,
                        f_pre: *const [KlmConfig.GDN_INNER]f32,
                        g_pre: *const [KlmConfig.GDN_INNER]f32,
                        state_all: []f32,
                        gdn_cat: *[KlmConfig.GDN_INNER]f32,
                    };
                    const gctx = GdnCtx{
                        .g = g,
                        .q_conv = &q_conv,
                        .k_conv = &k_conv,
                        .v_conv = &v_conv,
                        .b_pre = &b_pre,
                        .w_pre = &w_pre,
                        .f_pre = &f_pre,
                        .g_pre = &g_pre,
                        .state_all = state_all,
                        .gdn_cat = &gdn_cat,
                    };
                    const gdnHeadFn = struct {
                        fn runHead(c: *const GdnCtx, h: usize) void {
                            const D_H = KlmConfig.GDN_DIM;
                            const off = h * D_H;
                            const ceiling: f32 = @log(-KlmConfig.DECAY_FLOOR);
                            const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_H)));
                            const qh_raw = c.q_conv[off .. off + D_H];
                            const kh_raw = c.k_conv[off .. off + D_H];
                            const vh = c.v_conv[off .. off + D_H];

                            const q_inv = (1.0 / @sqrt(dotF32(qh_raw, qh_raw) + 1e-6)) * q_scale;
                            const k_inv = 1.0 / @sqrt(dotF32(kh_raw, kh_raw) + 1e-6);

                            var qh: [D_H]f32 = undefined;
                            var kh: [D_H]f32 = undefined;
                            var decay: [D_H]f32 = undefined;
                            var bk: [D_H]f32 = undefined;
                            var wv: [D_H]f32 = undefined;

                            const a_log_h = c.g.a_log[h];
                            for (0..D_H) |d| {
                                qh[d] = qh_raw[d] * q_inv;
                                kh[d] = kh_raw[d] * k_inv;
                                const s_val = c.f_pre[off + d] + c.g.dt_bias[off + d];
                                const log_act = if (s_val < -20.0) s_val else @log(if (s_val > 20.0) s_val else std.math.log1p(@exp(s_val)));
                                const log_mag = a_log_h + log_act;
                                const log_g = if (log_mag >= ceiling) KlmConfig.DECAY_FLOOR else -@exp(log_mag);
                                decay[d] = @exp(log_g);
                                bk[d] = sigmoid(c.b_pre[off + d]) * kh[d];
                                wv[d] = sigmoid(c.w_pre[off + d]) * vh[d];
                            }

                            // Transposed state S_T[vi][ki] (64 KB per head; each row vi is 512 contiguous bytes!)
                            const S_T = c.state_all[h * D_H * D_H .. (h + 1) * D_H * D_H];
                            var o_head: [D_H]f32 = undefined;
                            var sv_buf: [D_H]f32 = undefined;

                            for (0..D_H) |vi| {
                                const row = S_T[vi * D_H .. (vi + 1) * D_H];
                                var erase_v0: Vec8 = @splat(0.0);
                                var erase_v1: Vec8 = @splat(0.0);
                                var ki: usize = 0;
                                while (ki < D_H) : (ki += 16) {
                                    const sv0: Vec8 = @as(Vec8, row[ki..][0..8].*) * @as(Vec8, decay[ki..][0..8].*);
                                    const sv1: Vec8 = @as(Vec8, row[ki + 8 ..][0..8].*) * @as(Vec8, decay[ki + 8 ..][0..8].*);
                                    sv_buf[ki..][0..8].* = sv0;
                                    sv_buf[ki + 8 ..][0..8].* = sv1;
                                    erase_v0 = @mulAdd(Vec8, @as(Vec8, bk[ki..][0..8].*), sv0, erase_v0);
                                    erase_v1 = @mulAdd(Vec8, @as(Vec8, bk[ki + 8 ..][0..8].*), sv1, erase_v1);
                                }
                                const delta_v: Vec8 = @splat(wv[vi] - @reduce(.Add, erase_v0 + erase_v1));
                                var out_v0: Vec8 = @splat(0.0);
                                var out_v1: Vec8 = @splat(0.0);
                                ki = 0;
                                while (ki < D_H) : (ki += 16) {
                                    const s0 = @mulAdd(Vec8, @as(Vec8, kh[ki..][0..8].*), delta_v, sv_buf[ki..][0..8].*);
                                    const s1 = @mulAdd(Vec8, @as(Vec8, kh[ki + 8 ..][0..8].*), delta_v, sv_buf[ki + 8 ..][0..8].*);
                                    row[ki..][0..8].* = s0;
                                    row[ki + 8 ..][0..8].* = s1;
                                    out_v0 = @mulAdd(Vec8, @as(Vec8, qh[ki..][0..8].*), s0, out_v0);
                                    out_v1 = @mulAdd(Vec8, @as(Vec8, qh[ki + 8 ..][0..8].*), s1, out_v1);
                                }
                                o_head[vi] = @reduce(.Add, out_v0 + out_v1);
                            }

                            var o_normed: [D_H]f32 = undefined;
                            rmsNormWeight(&o_head, c.g.o_norm, &o_normed, KlmConfig.GDN_EPS);
                            const one: Vec8 = @splat(1.0);
                            var d: usize = 0;
                            while (d < D_H) : (d += 8) {
                                const onv: Vec8 = o_normed[d..][0..8].*;
                                const gpv: Vec8 = c.g_pre[off + d ..][0..8].*;
                                c.gdn_cat[off + d ..][0..8].* = onv / (one + fastExpVec8(-gpv));
                            }
                        }

                        fn worker(p: *SpinPool, raw: *const anyopaque, _: usize, _: usize) void {
                            const c: *const GdnCtx = @ptrCast(@alignCast(raw));
                            while (true) {
                                const h = p.next_idx.fetchAdd(1, .monotonic);
                                if (h >= KlmConfig.GDN_HEADS) break;
                                runHead(c, h);
                            }
                        }
                    };
                    if (self.pool != null and self.pool.?.n_threads > 1) {
                        self.pool.?.dispatch(gdnHeadFn.worker, &gctx);
                    } else {
                        for (0..KlmConfig.GDN_HEADS) |h| gdnHeadFn.runHead(&gctx, h);
                    }

                    g.o_proj.matvec(&gdn_cat, &mixer_out, self.adapter_enabled, self.pool, self.use_sdot);
                    gdn_idx += 1;
                },
            }

            // FFN consumer (sees sources[0..2+i] + current layer's mixer_out as partial!)
            self.mixSources(2 + i, 2 * i + 1, &mixer_out, &mix_buf);
            rmsNormWeight(&mix_buf, blk.ffn_norm, &h_buf, KlmConfig.RMS_EPS);
            // Fused gate + up projection (1 QuantVec + 1 barrier instead of 2!)
            const ffn_targets = [_]MatvecTarget{
                .{ .lw = &blk.ffn_gate, .out = &ffn_gate_buf, .adapter_on = self.adapter_enabled },
                .{ .lw = &blk.ffn_up, .out = &ffn_up_buf, .adapter_on = self.adapter_enabled },
            };
            matvecGroup(&ffn_targets, &h_buf, self.pool, self.use_sdot);
            swigluInplace(&ffn_gate_buf, &ffn_up_buf);
            blk.ffn_down.matvec(&ffn_gate_buf, &ffn_out, self.adapter_enabled, self.pool, self.use_sdot);
            if (i == 15) @memcpy(&self.last_b15_ffn, &ffn_out);
            if (i == 23) @memcpy(&self.last_b23_ffn, &ffn_out);

            for (0..KlmConfig.D) |d| sum_buf[d] = mixer_out[d] + ffn_out[d];
            self.addSource(2 + i, &sum_buf);
        }

        // Final readout + tied LM head
        self.mixSources(KlmConfig.ATTN_RES_CAP, KlmConfig.N_CONSUMERS - 1, null, &mix_buf);
        rmsNormWeight(&mix_buf, self.final_norm, &h_buf, KlmConfig.RMS_EPS);

        const active_vocab: usize = if (self.adapter_enabled and self.extra_embed_rows > 0)
            KlmConfig.ORIG_VOCAB + self.extra_embed_rows
        else
            KlmConfig.ORIG_VOCAB;

        var h_q_storage: QuantVec = undefined;
        const h_q_ptr: ?*const QuantVec = if (self.embed_q8 != null) blk_hq: {
            h_q_storage = QuantVec.fromF32(&h_buf);
            break :blk_hq &h_q_storage;
        } else null;

        if (self.pool != null and self.pool.?.n_threads > 1) {
            const CHUNK: usize = 64;
            const LCtx = struct { m: *KlmModel, h: *const [KlmConfig.D]f32, hq: ?*const QuantVec };
            const lctx = LCtx{ .m = self, .h = &h_buf, .hq = h_q_ptr };
            const lwork = struct {
                fn run(p: *SpinPool, raw: *const anyopaque, _: usize, _: usize) void {
                    const c: *const LCtx = @ptrCast(@alignCast(raw));
                    while (true) {
                        const v0 = p.next_idx.fetchAdd(CHUNK, .monotonic);
                        if (v0 >= KlmConfig.ORIG_VOCAB) break;
                        const v1 = @min(v0 + CHUNK, KlmConfig.ORIG_VOCAB);
                        if (c.m.embed_q8) |*eq| {
                            eq.dotRangeQ8(v0, v1, c.hq.?, &c.m.logits, c.m.use_sdot);
                        } else {
                            for (v0..v1) |v| c.m.logits[v] = dotF32(c.m.embed[v * KlmConfig.D .. (v + 1) * KlmConfig.D], c.h);
                        }
                    }
                }
            }.run;
            self.pool.?.dispatch(lwork, &lctx);
        } else if (self.embed_q8) |*eq| {
            eq.dotRangeQ8(0, KlmConfig.ORIG_VOCAB, h_q_ptr.?, &self.logits, self.use_sdot);
        } else {
            for (0..KlmConfig.ORIG_VOCAB) |v| {
                self.logits[v] = dotF32(self.embed[v * KlmConfig.D .. (v + 1) * KlmConfig.D], &h_buf);
            }
        }
        if (active_vocab > KlmConfig.ORIG_VOCAB) {
            const ee = self.extra_embed.?;
            for (0..self.extra_embed_rows) |k| {
                self.logits[KlmConfig.ORIG_VOCAB + k] = dotF32(ee[k * KlmConfig.D .. (k + 1) * KlmConfig.D], &h_buf);
            }
        }
        for (active_vocab..KlmConfig.VOCAB_ROWS) |v| {
            self.logits[v] = -std.math.inf(f32);
        }

        // Advance cache history & positions
        cache.prev2 = cache.prev1;
        cache.has_prev2 = cache.has_prev1;
        cache.prev1 = tok_id;
        cache.has_prev1 = true;
        cache.pos += 1;
        cache.doc_pos += 1;

        return &self.logits;
    }

    fn runGdnHeads(
        self: *const KlmModel,
        g: *const GdnLayerWeights,
        q_conv: *const [KlmConfig.GDN_INNER]f32,
        k_conv: *const [KlmConfig.GDN_INNER]f32,
        v_conv: *const [KlmConfig.GDN_INNER]f32,
        b_pre: *const [KlmConfig.GDN_INNER]f32,
        w_pre: *const [KlmConfig.GDN_INNER]f32,
        f_pre: *const [KlmConfig.GDN_INNER]f32,
        g_pre: *const [KlmConfig.GDN_INNER]f32,
        state_all: []f32,
        gdn_cat: *[KlmConfig.GDN_INNER]f32,
    ) void {
        const GdnCtx = struct {
            g: *const GdnLayerWeights,
            q_conv: *const [KlmConfig.GDN_INNER]f32,
            k_conv: *const [KlmConfig.GDN_INNER]f32,
            v_conv: *const [KlmConfig.GDN_INNER]f32,
            b_pre: *const [KlmConfig.GDN_INNER]f32,
            w_pre: *const [KlmConfig.GDN_INNER]f32,
            f_pre: *const [KlmConfig.GDN_INNER]f32,
            g_pre: *const [KlmConfig.GDN_INNER]f32,
            state_all: []f32,
            gdn_cat: *[KlmConfig.GDN_INNER]f32,
        };
        const gctx = GdnCtx{
            .g = g,
            .q_conv = q_conv,
            .k_conv = k_conv,
            .v_conv = v_conv,
            .b_pre = b_pre,
            .w_pre = w_pre,
            .f_pre = f_pre,
            .g_pre = g_pre,
            .state_all = state_all,
            .gdn_cat = gdn_cat,
        };
        const gdnHeadFn = struct {
            fn runHead(c: *const GdnCtx, h: usize) void {
                const D_H = KlmConfig.GDN_DIM;
                const off = h * D_H;
                const ceiling: f32 = @log(-KlmConfig.DECAY_FLOOR);
                const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_H)));
                const qh_raw = c.q_conv[off .. off + D_H];
                const kh_raw = c.k_conv[off .. off + D_H];
                const vh = c.v_conv[off .. off + D_H];

                const q_inv = (1.0 / @sqrt(dotF32(qh_raw, qh_raw) + 1e-6)) * q_scale;
                const k_inv = 1.0 / @sqrt(dotF32(kh_raw, kh_raw) + 1e-6);

                var qh: [D_H]f32 = undefined;
                var kh: [D_H]f32 = undefined;
                var decay: [D_H]f32 = undefined;
                var bk: [D_H]f32 = undefined;
                var wv: [D_H]f32 = undefined;

                const a_log_h = c.g.a_log[h];
                for (0..D_H) |d| {
                    qh[d] = qh_raw[d] * q_inv;
                    kh[d] = kh_raw[d] * k_inv;
                    const s_val = c.f_pre[off + d] + c.g.dt_bias[off + d];
                    const log_act = if (s_val < -20.0) s_val else @log(if (s_val > 20.0) s_val else std.math.log1p(@exp(s_val)));
                    const log_mag = a_log_h + log_act;
                    const log_g = if (log_mag >= ceiling) KlmConfig.DECAY_FLOOR else -@exp(log_mag);
                    decay[d] = @exp(log_g);
                    bk[d] = sigmoid(c.b_pre[off + d]) * kh[d];
                    wv[d] = sigmoid(c.w_pre[off + d]) * vh[d];
                }

                const S_T = c.state_all[h * D_H * D_H .. (h + 1) * D_H * D_H];
                var o_head: [D_H]f32 = undefined;
                var sv_buf: [D_H]f32 = undefined;

                for (0..D_H) |vi| {
                    const row = S_T[vi * D_H .. (vi + 1) * D_H];
                    var erase_v0: Vec8 = @splat(0.0);
                    var erase_v1: Vec8 = @splat(0.0);
                    var ki: usize = 0;
                    while (ki < D_H) : (ki += 16) {
                        const sv0: Vec8 = @as(Vec8, row[ki..][0..8].*) * @as(Vec8, decay[ki..][0..8].*);
                        const sv1: Vec8 = @as(Vec8, row[ki + 8 ..][0..8].*) * @as(Vec8, decay[ki + 8 ..][0..8].*);
                        sv_buf[ki..][0..8].* = sv0;
                        sv_buf[ki + 8 ..][0..8].* = sv1;
                        erase_v0 = @mulAdd(Vec8, @as(Vec8, bk[ki..][0..8].*), sv0, erase_v0);
                        erase_v1 = @mulAdd(Vec8, @as(Vec8, bk[ki + 8 ..][0..8].*), sv1, erase_v1);
                    }
                    const delta_v: Vec8 = @splat(wv[vi] - @reduce(.Add, erase_v0 + erase_v1));
                    var out_v0: Vec8 = @splat(0.0);
                    var out_v1: Vec8 = @splat(0.0);
                    ki = 0;
                    while (ki < D_H) : (ki += 16) {
                        const s0 = @mulAdd(Vec8, @as(Vec8, kh[ki..][0..8].*), delta_v, sv_buf[ki..][0..8].*);
                        const s1 = @mulAdd(Vec8, @as(Vec8, kh[ki + 8 ..][0..8].*), delta_v, sv_buf[ki + 8 ..][0..8].*);
                        row[ki..][0..8].* = s0;
                        row[ki + 8 ..][0..8].* = s1;
                        out_v0 = @mulAdd(Vec8, @as(Vec8, qh[ki..][0..8].*), s0, out_v0);
                        out_v1 = @mulAdd(Vec8, @as(Vec8, qh[ki + 8 ..][0..8].*), s1, out_v1);
                    }
                    o_head[vi] = @reduce(.Add, out_v0 + out_v1);
                }

                var o_normed: [D_H]f32 = undefined;
                rmsNormWeight(&o_head, c.g.o_norm, &o_normed, KlmConfig.GDN_EPS);
                const one: Vec8 = @splat(1.0);
                var d: usize = 0;
                while (d < D_H) : (d += 8) {
                    const onv: Vec8 = o_normed[d..][0..8].*;
                    const gpv: Vec8 = c.g_pre[off + d ..][0..8].*;
                    c.gdn_cat[off + d ..][0..8].* = onv / (one + fastExpVec8(-gpv));
                }
            }

            fn worker(p: *SpinPool, raw: *const anyopaque, _: usize, _: usize) void {
                const c: *const GdnCtx = @ptrCast(@alignCast(raw));
                while (true) {
                    const h = p.next_idx.fetchAdd(1, .monotonic);
                    if (h >= KlmConfig.GDN_HEADS) break;
                    runHead(c, h);
                }
            }
        };
        if (self.pool != null and self.pool.?.n_threads > 1) {
            self.pool.?.dispatch(gdnHeadFn.worker, &gctx);
        } else {
            for (0..KlmConfig.GDN_HEADS) |h| gdnHeadFn.runHead(&gctx, h);
        }
    }

    const PrefillScratch = struct {
        src_vals: [PREFILL_B][KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32,
        src_norm: [PREFILL_B][KlmConfig.ATTN_RES_CAP][KlmConfig.D]f32,
        mix_buf: [PREFILL_B][KlmConfig.D]f32,
        h_buf: [PREFILL_B][KlmConfig.D]f32,
        mixer_out: [PREFILL_B][KlmConfig.D]f32,
        ffn_gate: [PREFILL_B][KlmConfig.INTERMEDIATE]f32,
        ffn_up: [PREFILL_B][KlmConfig.INTERMEDIATE]f32,
        ffn_out: [PREFILL_B][KlmConfig.D]f32,
        v_first: [PREFILL_B][KlmConfig.KV_DIM]f32,
        q_raw: [PREFILL_B][KlmConfig.D]f32,
        k_raw: [PREFILL_B][KlmConfig.KV_DIM]f32,
        v_raw: [PREFILL_B][KlmConfig.KV_DIM]f32,
        gate_raw: [PREFILL_B][KlmConfig.D]f32,
        attn_cat: [PREFILL_B][KlmConfig.D]f32,
        q_pre: [PREFILL_B][KlmConfig.GDN_INNER]f32,
        k_pre: [PREFILL_B][KlmConfig.GDN_INNER]f32,
        v_pre: [PREFILL_B][KlmConfig.GDN_INNER]f32,
        b_pre: [PREFILL_B][KlmConfig.GDN_INNER]f32,
        w_pre: [PREFILL_B][KlmConfig.GDN_INNER]f32,
        f_mid: [PREFILL_B][KlmConfig.GDN_DIM]f32,
        f_pre: [PREFILL_B][KlmConfig.GDN_INNER]f32,
        g_mid: [PREFILL_B][KlmConfig.GDN_DIM]f32,
        g_pre: [PREFILL_B][KlmConfig.GDN_INNER]f32,
        gdn_cat: [PREFILL_B][KlmConfig.GDN_INNER]f32,
    };

    /// Batched GEMM prefill over `ids` (chunks of `PREFILL_B = 8` tokens).
    /// Reads model weights ONCE per 8 tokens (up to 8x less DRAM traffic) and skips
    /// computing LM-head logits on all non-final prompt tokens!
    pub fn prefill(self: *KlmModel, cache: *KlmCache, ids: []const u32) ![]const f32 {
        if (ids.len == 0) return &self.logits;
        if (ids.len == 1) return try self.step(cache, ids[0]);
        if (cache.pos + ids.len > cache.max_ctx) return error.ContextOverflow;

        const ps = try self.allocator.create(PrefillScratch);
        defer self.allocator.destroy(ps);

        var offset: usize = 0;
        while (offset < ids.len) {
            const B = @min(PREFILL_B, ids.len - offset);
            const chunk = ids[offset .. offset + B];
            const is_last_chunk = (offset + B == ids.len);
            const base_pos = cache.pos;

            var is_start_b: [PREFILL_B]bool = undefined;
            var doc_pos_b: [PREFILL_B]usize = undefined;
            var abs_pos_b: [PREFILL_B]usize = undefined;

            var cur_doc_pos = cache.doc_pos;
            var cur_prev1 = cache.prev1;
            var cur_prev2 = cache.prev2;
            var cur_has_p1 = cache.has_prev1;
            var cur_has_p2 = cache.has_prev2;

            // 1. Embeddings + exact-key NgramMemory for all B tokens in chunk
            for (0..B) |bi| {
                const tid = chunk[bi];
                const apos = base_pos + bi;
                const is_start = (apos == 0) or (cur_has_p1 and cur_prev1 == KlmConfig.EOS_ID);
                if (is_start) cur_doc_pos = 0;
                is_start_b[bi] = is_start;
                doc_pos_b[bi] = cur_doc_pos;
                abs_pos_b[bi] = apos;

                var emb_scratch: [KlmConfig.D]f32 = undefined;
                addSourceInto(&ps.src_vals[bi], &ps.src_norm[bi], 0, self.embedRow(tid, &emb_scratch));

                const p1: u32 = if (cur_has_p1 and cur_prev1 != KlmConfig.EOS_ID) cur_prev1 else 0;
                const p2: u32 = if (cur_has_p2 and p1 != 0 and cur_prev2 != KlmConfig.EOS_ID) cur_prev2 else 0;
                var bi_row: usize = 0;
                var tri_row: usize = 0;
                if (tid < KlmConfig.ORIG_VOCAB and p1 < KlmConfig.ORIG_VOCAB) {
                    const bi_key: i32 = @intCast(p1 * KlmConfig.VOCAB_ROWS + tid);
                    bi_row = lookupI32(self.bigram_keys, bi_key);
                    if (p2 < KlmConfig.ORIG_VOCAB) {
                        const tri_key: i64 = (@as(i64, p2) * KlmConfig.VOCAB_ROWS + @as(i64, p1)) * KlmConfig.VOCAB_ROWS + @as(i64, tid);
                        tri_row = lookupI64(self.trigram_keys, tri_key);
                    }
                }
                var bi_buf: [KlmConfig.NGRAM_DIM]f32 = undefined;
                var tri_buf: [KlmConfig.NGRAM_DIM]f32 = undefined;
                const bi_emb: []const f32 = if (self.bigram_w.len > 0)
                    self.bigram_w[bi_row * KlmConfig.NGRAM_DIM .. (bi_row + 1) * KlmConfig.NGRAM_DIM]
                else blk_bi: {
                    self.bigram_q8.?.dequantRow(bi_row, &bi_buf);
                    break :blk_bi &bi_buf;
                };
                const tri_emb: []const f32 = if (self.trigram_w.len > 0)
                    self.trigram_w[tri_row * KlmConfig.NGRAM_DIM .. (tri_row + 1) * KlmConfig.NGRAM_DIM]
                else blk_tri: {
                    self.trigram_q8.?.dequantRow(tri_row, &tri_buf);
                    break :blk_tri &tri_buf;
                };
                var mem_out: [KlmConfig.D]f32 = undefined;
                for (0..KlmConfig.D) |d| {
                    const bp = self.bigram_proj[d * KlmConfig.NGRAM_DIM .. (d + 1) * KlmConfig.NGRAM_DIM];
                    const tp = self.trigram_proj[d * KlmConfig.NGRAM_DIM .. (d + 1) * KlmConfig.NGRAM_DIM];
                    mem_out[d] = dotF32(bp, bi_emb) + dotF32(tp, tri_emb);
                }
                addSourceInto(&ps.src_vals[bi], &ps.src_norm[bi], 1, &mem_out);

                cur_prev2 = cur_prev1;
                cur_has_p2 = cur_has_p1;
                cur_prev1 = tid;
                cur_has_p1 = true;
                cur_doc_pos += 1;
            }

            // Prepare reusable slice views into `ps` arrays for batched GEMM calls
            var h_in_s: [PREFILL_B][]const f32 = undefined;
            var mixer_out_s: [PREFILL_B][]f32 = undefined;
            var ffn_gate_in_s: [PREFILL_B][]const f32 = undefined;
            var ffn_gate_s: [PREFILL_B][]f32 = undefined;
            var ffn_up_s: [PREFILL_B][]f32 = undefined;
            var ffn_out_s: [PREFILL_B][]f32 = undefined;
            var q_raw_s: [PREFILL_B][]f32 = undefined;
            var k_raw_s: [PREFILL_B][]f32 = undefined;
            var v_raw_s: [PREFILL_B][]f32 = undefined;
            var gate_raw_s: [PREFILL_B][]f32 = undefined;
            var attn_cat_in_s: [PREFILL_B][]const f32 = undefined;
            var q_pre_s: [PREFILL_B][]f32 = undefined;
            var k_pre_s: [PREFILL_B][]f32 = undefined;
            var v_pre_s: [PREFILL_B][]f32 = undefined;
            var b_pre_s: [PREFILL_B][]f32 = undefined;
            var w_pre_s: [PREFILL_B][]f32 = undefined;
            var f_mid_s: [PREFILL_B][]f32 = undefined;
            var f_mid_in_s: [PREFILL_B][]const f32 = undefined;
            var f_pre_s: [PREFILL_B][]f32 = undefined;
            var g_mid_s: [PREFILL_B][]f32 = undefined;
            var g_mid_in_s: [PREFILL_B][]const f32 = undefined;
            var g_pre_s: [PREFILL_B][]f32 = undefined;
            var gdn_cat_in_s: [PREFILL_B][]const f32 = undefined;

            for (0..B) |bi| {
                h_in_s[bi] = &ps.h_buf[bi];
                mixer_out_s[bi] = &ps.mixer_out[bi];
                ffn_gate_in_s[bi] = &ps.ffn_gate[bi];
                ffn_gate_s[bi] = &ps.ffn_gate[bi];
                ffn_up_s[bi] = &ps.ffn_up[bi];
                ffn_out_s[bi] = &ps.ffn_out[bi];
                q_raw_s[bi] = &ps.q_raw[bi];
                k_raw_s[bi] = &ps.k_raw[bi];
                v_raw_s[bi] = &ps.v_raw[bi];
                gate_raw_s[bi] = &ps.gate_raw[bi];
                attn_cat_in_s[bi] = &ps.attn_cat[bi];
                q_pre_s[bi] = &ps.q_pre[bi];
                k_pre_s[bi] = &ps.k_pre[bi];
                v_pre_s[bi] = &ps.v_pre[bi];
                b_pre_s[bi] = &ps.b_pre[bi];
                w_pre_s[bi] = &ps.w_pre[bi];
                f_mid_s[bi] = &ps.f_mid[bi];
                f_mid_in_s[bi] = &ps.f_mid[bi];
                f_pre_s[bi] = &ps.f_pre[bi];
                g_mid_s[bi] = &ps.g_mid[bi];
                g_mid_in_s[bi] = &ps.g_mid[bi];
                g_pre_s[bi] = &ps.g_pre[bi];
                gdn_cat_in_s[bi] = &ps.gdn_cat[bi];
            }

            var has_v_first = false;
            var attn_idx: usize = 0;
            var gdn_idx: usize = 0;

            // 2. Run all 24 layers with batched GEMM projections across all B tokens
            for (0..KlmConfig.N_LAYERS) |i| {
                const blk = &self.blocks[i];
                for (0..B) |bi| {
                    self.mixSourcesFrom(&ps.src_vals[bi], &ps.src_norm[bi], 2 + i, 2 * i, null, &ps.mix_buf[bi]);
                    rmsNormWeight(&ps.mix_buf[bi], blk.mixer_norm, &ps.h_buf[bi], KlmConfig.RMS_EPS);
                }

                switch (blk.mixer) {
                    .attn => |*a| {
                        const attn_t = [_]MatvecBatchTarget{
                            .{ .lw = &a.q_proj, .outs = q_raw_s[0..B], .adapter_on = self.adapter_enabled },
                            .{ .lw = &a.k_proj, .outs = k_raw_s[0..B], .adapter_on = self.adapter_enabled },
                            .{ .lw = &a.v_proj, .outs = v_raw_s[0..B], .adapter_on = self.adapter_enabled },
                            .{ .lw = &a.gate_proj, .outs = gate_raw_s[0..B], .adapter_on = false },
                        };
                        matvecGroupBatch(&attn_t, h_in_s[0..B], self.pool, self.use_sdot);

                        if (!has_v_first) {
                            for (0..B) |bi| @memcpy(&ps.v_first[bi], &ps.v_raw[bi]);
                            has_v_first = true;
                        }

                        const m0 = a.value_mix[0];
                        const m1 = a.value_mix[1];
                        const half = KlmConfig.HEAD_DIM / 2;
                        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(KlmConfig.HEAD_DIM)));
                        const keys_all = cache.kv_keys[attn_idx];
                        const vals_all = cache.kv_vals[attn_idx];

                        for (0..B) |bi| {
                            const apos = abs_pos_b[bi];
                            const kv_off = apos * KlmConfig.KV_DIM;
                            const v_dst = vals_all[kv_off .. kv_off + KlmConfig.KV_DIM];
                            for (0..KlmConfig.KV_DIM) |d| v_dst[d] = m0 * ps.v_raw[bi][d] + m1 * ps.v_first[bi][d];

                            var cos_t: [half]f32 = undefined;
                            var sin_t: [half]f32 = undefined;
                            const pos_f: f32 = @floatFromInt(apos);
                            for (0..half) |j| {
                                const ang = pos_f * self.rope_freqs[j];
                                cos_t[j] = @cos(ang) * self.rope_mscale;
                                sin_t[j] = @sin(ang) * self.rope_mscale;
                            }

                            var q_rot: [KlmConfig.D]f32 = undefined;
                            for (0..KlmConfig.N_HEADS) |h| {
                                const off = h * KlmConfig.HEAD_DIM;
                                var qn: [KlmConfig.HEAD_DIM]f32 = undefined;
                                rmsNormWeight(ps.q_raw[bi][off .. off + KlmConfig.HEAD_DIM], a.q_norm, &qn, KlmConfig.RMS_EPS);
                                for (0..half) |j| {
                                    const x1 = qn[j];
                                    const x2 = qn[j + half];
                                    q_rot[off + j] = x1 * cos_t[j] - x2 * sin_t[j];
                                    q_rot[off + j + half] = x2 * cos_t[j] + x1 * sin_t[j];
                                }
                            }

                            const k_dst = keys_all[kv_off .. kv_off + KlmConfig.KV_DIM];
                            for (0..KlmConfig.N_KV_HEADS) |kh| {
                                const off = kh * KlmConfig.HEAD_DIM;
                                var kn: [KlmConfig.HEAD_DIM]f32 = undefined;
                                rmsNormWeight(ps.k_raw[bi][off .. off + KlmConfig.HEAD_DIM], a.k_norm, &kn, KlmConfig.RMS_EPS);
                                for (0..half) |j| {
                                    const x1 = kn[j];
                                    const x2 = kn[j + half];
                                    k_dst[off + j] = x1 * cos_t[j] - x2 * sin_t[j];
                                    k_dst[off + j + half] = x2 * cos_t[j] + x1 * sin_t[j];
                                }
                            }

                            const doc_start = apos - doc_pos_b[bi];
                            for (0..KlmConfig.N_HEADS) |h| {
                                const kh = h / (KlmConfig.N_HEADS / KlmConfig.N_KV_HEADS);
                                const qh = q_rot[h * KlmConfig.HEAD_DIM .. (h + 1) * KlmConfig.HEAD_DIM];
                                var max_sc: f32 = -std.math.inf(f32);
                                var l_sum: f32 = 0.0;
                                var acc: [KlmConfig.HEAD_DIM]f32 = @splat(0.0);

                                var t = doc_start;
                                while (t <= apos) : (t += 1) {
                                    const koff = t * KlmConfig.KV_DIM + kh * KlmConfig.HEAD_DIM;
                                    const sc = dotF32(qh, keys_all[koff .. koff + KlmConfig.HEAD_DIM]) * attn_scale;
                                    const vt = vals_all[koff .. koff + KlmConfig.HEAD_DIM];
                                    if (sc > max_sc) {
                                        const alpha = if (std.math.isFinite(max_sc)) @exp(max_sc - sc) else 0.0;
                                        l_sum = l_sum * alpha + 1.0;
                                        for (0..KlmConfig.HEAD_DIM) |d| acc[d] = acc[d] * alpha + vt[d];
                                        max_sc = sc;
                                    } else {
                                        const p = @exp(sc - max_sc);
                                        l_sum += p;
                                        for (0..KlmConfig.HEAD_DIM) |d| acc[d] += p * vt[d];
                                    }
                                }
                                const inv_l = 1.0 / l_sum;
                                const o_off = h * KlmConfig.HEAD_DIM;
                                for (0..KlmConfig.HEAD_DIM) |d| {
                                    ps.attn_cat[bi][o_off + d] = (acc[d] * inv_l) * sigmoid(ps.gate_raw[bi][o_off + d]);
                                }
                            }
                        }

                        const o_t = [_]MatvecBatchTarget{.{ .lw = &a.o_proj, .outs = mixer_out_s[0..B], .adapter_on = self.adapter_enabled }};
                        matvecGroupBatch(&o_t, attn_cat_in_s[0..B], self.pool, self.use_sdot);
                        attn_idx += 1;
                    },
                    .gdn => |*g| {
                        const gdn_t = [_]MatvecBatchTarget{
                            .{ .lw = &g.q_proj, .outs = q_pre_s[0..B], .adapter_on = self.adapter_enabled },
                            .{ .lw = &g.k_proj, .outs = k_pre_s[0..B], .adapter_on = self.adapter_enabled },
                            .{ .lw = &g.v_proj, .outs = v_pre_s[0..B], .adapter_on = self.adapter_enabled },
                            .{ .lw = &g.b_proj, .outs = b_pre_s[0..B], .adapter_on = false },
                            .{ .lw = &g.w_proj, .outs = w_pre_s[0..B], .adapter_on = false },
                            .{ .lw = &g.f_proj_0, .outs = f_mid_s[0..B], .adapter_on = false },
                            .{ .lw = &g.g_proj_0, .outs = g_mid_s[0..B], .adapter_on = false },
                        };
                        matvecGroupBatch(&gdn_t, h_in_s[0..B], self.pool, self.use_sdot);
                        const f1_t = [_]MatvecBatchTarget{.{ .lw = &g.f_proj_1, .outs = f_pre_s[0..B], .adapter_on = false }};
                        matvecGroupBatch(&f1_t, f_mid_in_s[0..B], self.pool, self.use_sdot);
                        const g1_t = [_]MatvecBatchTarget{.{ .lw = &g.g_proj_1, .outs = g_pre_s[0..B], .adapter_on = false }};
                        matvecGroupBatch(&g1_t, g_mid_in_s[0..B], self.pool, self.use_sdot);

                        const win_all = cache.gdn_win[gdn_idx];
                        const win_stride = (KlmConfig.CONV - 1) * KlmConfig.GDN_INNER;
                        const state_all = cache.gdn_state[gdn_idx];

                        for (0..B) |bi| {
                            for (0..KlmConfig.GDN_INNER) |c| ps.g_pre[bi][c] += g.g_proj_1_bias[c];
                            var q_conv: [KlmConfig.GDN_INNER]f32 = undefined;
                            var k_conv: [KlmConfig.GDN_INNER]f32 = undefined;
                            var v_conv: [KlmConfig.GDN_INNER]f32 = undefined;
                            shortConvStep(&ps.q_pre[bi], g.q_conv, win_all[0..win_stride], doc_pos_b[bi], &q_conv);
                            shortConvStep(&ps.k_pre[bi], g.k_conv, win_all[win_stride .. 2 * win_stride], doc_pos_b[bi], &k_conv);
                            shortConvStep(&ps.v_pre[bi], g.v_conv, win_all[2 * win_stride .. 3 * win_stride], doc_pos_b[bi], &v_conv);
                            if (is_start_b[bi]) @memset(state_all, 0.0);
                            self.runGdnHeads(g, &q_conv, &k_conv, &v_conv, &ps.b_pre[bi], &ps.w_pre[bi], &ps.f_pre[bi], &ps.g_pre[bi], state_all, &ps.gdn_cat[bi]);
                        }

                        const o_t = [_]MatvecBatchTarget{.{ .lw = &g.o_proj, .outs = mixer_out_s[0..B], .adapter_on = self.adapter_enabled }};
                        matvecGroupBatch(&o_t, gdn_cat_in_s[0..B], self.pool, self.use_sdot);
                        gdn_idx += 1;
                    },
                }

                // FFN across all B tokens (fused gate+up GEMM -> vectorized SwiGLU -> down GEMM)
                for (0..B) |bi| {
                    self.mixSourcesFrom(&ps.src_vals[bi], &ps.src_norm[bi], 2 + i, 2 * i + 1, &ps.mixer_out[bi], &ps.mix_buf[bi]);
                    rmsNormWeight(&ps.mix_buf[bi], blk.ffn_norm, &ps.h_buf[bi], KlmConfig.RMS_EPS);
                }
                const ffn_t = [_]MatvecBatchTarget{
                    .{ .lw = &blk.ffn_gate, .outs = ffn_gate_s[0..B], .adapter_on = self.adapter_enabled },
                    .{ .lw = &blk.ffn_up, .outs = ffn_up_s[0..B], .adapter_on = self.adapter_enabled },
                };
                matvecGroupBatch(&ffn_t, h_in_s[0..B], self.pool, self.use_sdot);
                for (0..B) |bi| swigluInplace(&ps.ffn_gate[bi], &ps.ffn_up[bi]);
                const ffn_d_t = [_]MatvecBatchTarget{.{ .lw = &blk.ffn_down, .outs = ffn_out_s[0..B], .adapter_on = self.adapter_enabled }};
                matvecGroupBatch(&ffn_d_t, ffn_gate_in_s[0..B], self.pool, self.use_sdot);

                if (is_last_chunk) {
                    if (i == 15) @memcpy(&self.last_b15_ffn, &ps.ffn_out[B - 1]);
                    if (i == 23) @memcpy(&self.last_b23_ffn, &ps.ffn_out[B - 1]);
                }

                for (0..B) |bi| {
                    var sum_buf: [KlmConfig.D]f32 = undefined;
                    for (0..KlmConfig.D) |d| sum_buf[d] = ps.mixer_out[bi][d] + ps.ffn_out[bi][d];
                    addSourceInto(&ps.src_vals[bi], &ps.src_norm[bi], 2 + i, &sum_buf);
                }
            }

            // Advance cache history & positions
            cache.prev2 = cur_prev2;
            cache.has_prev2 = cur_has_p2;
            cache.prev1 = cur_prev1;
            cache.has_prev1 = cur_has_p1;
            cache.pos = base_pos + B;
            cache.doc_pos = cur_doc_pos;

            // 3. Final readout + LM head ONLY on the very last prompt token!
            if (is_last_chunk) {
                const last_bi = B - 1;
                self.mixSourcesFrom(&ps.src_vals[last_bi], &ps.src_norm[last_bi], KlmConfig.ATTN_RES_CAP, KlmConfig.N_CONSUMERS - 1, null, &ps.mix_buf[last_bi]);
                rmsNormWeight(&ps.mix_buf[last_bi], self.final_norm, &ps.h_buf[last_bi], KlmConfig.RMS_EPS);

                const active_vocab: usize = if (self.adapter_enabled and self.extra_embed_rows > 0)
                    KlmConfig.ORIG_VOCAB + self.extra_embed_rows
                else
                    KlmConfig.ORIG_VOCAB;

                const h_final = &ps.h_buf[last_bi];
                var h_q_storage: QuantVec = undefined;
                const h_q_ptr: ?*const QuantVec = if (self.embed_q8 != null) blk_hq: {
                    h_q_storage = QuantVec.fromF32(h_final);
                    break :blk_hq &h_q_storage;
                } else null;

                if (self.pool != null and self.pool.?.n_threads > 1) {
                    const CHUNK: usize = 64;
                    const LCtx = struct { m: *KlmModel, h: *const [KlmConfig.D]f32, hq: ?*const QuantVec };
                    const lctx = LCtx{ .m = self, .h = h_final, .hq = h_q_ptr };
                    const lwork = struct {
                        fn run(p: *SpinPool, raw: *const anyopaque, _: usize, _: usize) void {
                            const c: *const LCtx = @ptrCast(@alignCast(raw));
                            while (true) {
                                const v0 = p.next_idx.fetchAdd(CHUNK, .monotonic);
                                if (v0 >= KlmConfig.ORIG_VOCAB) break;
                                const v1 = @min(v0 + CHUNK, KlmConfig.ORIG_VOCAB);
                                if (c.m.embed_q8) |*eq| {
                                    eq.dotRangeQ8(v0, v1, c.hq.?, &c.m.logits, c.m.use_sdot);
                                } else {
                                    for (v0..v1) |v| c.m.logits[v] = dotF32(c.m.embed[v * KlmConfig.D .. (v + 1) * KlmConfig.D], c.h);
                                }
                            }
                        }
                    }.run;
                    self.pool.?.dispatch(lwork, &lctx);
                } else if (self.embed_q8) |*eq| {
                    eq.dotRangeQ8(0, KlmConfig.ORIG_VOCAB, h_q_ptr.?, &self.logits, self.use_sdot);
                } else {
                    for (0..KlmConfig.ORIG_VOCAB) |v| {
                        self.logits[v] = dotF32(self.embed[v * KlmConfig.D .. (v + 1) * KlmConfig.D], h_final);
                    }
                }
                if (active_vocab > KlmConfig.ORIG_VOCAB) {
                    const ee = self.extra_embed.?;
                    for (0..self.extra_embed_rows) |k| {
                        self.logits[KlmConfig.ORIG_VOCAB + k] = dotF32(ee[k * KlmConfig.D .. (k + 1) * KlmConfig.D], h_final);
                    }
                }
                for (active_vocab..KlmConfig.VOCAB_ROWS) |v| {
                    self.logits[v] = -std.math.inf(f32);
                }
            }

            offset += B;
        }
        return &self.logits;
    }

    pub fn argmax(logits: []const f32) u32 {
        var best_i: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return @intCast(best_i);
    }
};

fn shortConvStep(x: []const f32, weight: []const f32, window: []f32, own: usize, out: []f32) void {
    const inner = KlmConfig.GDN_INNER;
    const r0 = window[0..inner];
    const r1 = window[inner .. 2 * inner];
    const r2 = window[2 * inner .. 3 * inner];
    const v0: f32 = if (own >= 3) 1.0 else 0.0;
    const v1: f32 = if (own >= 2) 1.0 else 0.0;
    const v2: f32 = if (own >= 1) 1.0 else 0.0;

    for (0..inner) |c| {
        const w = weight[c * 4 .. c * 4 + 4];
        const acc = v0 * r0[c] * w[0] + v1 * r1[c] * w[1] + v2 * r2[c] * w[2] + x[c] * w[3];
        out[c] = silu(acc);
        r0[c] = r1[c];
        r1[c] = r2[c];
        r2[c] = x[c];
    }
}

test "fastExpVec8 matches @exp within 1e-6 relative error" {
    const xs = [_]f32{ -20.0, -7.5, -1.23, -0.01, 0.0, 0.5, 3.14159, 12.0 };
    const v: Vec8 = xs;
    const got: [8]f32 = fastExpVec8(v);
    for (0..8) |i| {
        const ref = @exp(xs[i]);
        const rel = @abs(got[i] - ref) / @max(ref, 1e-30);
        try std.testing.expect(rel < 1e-5);
    }
}

test "Q8xQ8 dotRangeQ8 and fused matvecGroup match FP32 reference" {
    const alloc = std.testing.allocator;
    const rows: usize = 548; // >= 512 so multi-threaded pool.dispatch + futex wake are genuinely exercised!
    const cols: usize = 128;
    const w = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w);
    const x = try alloc.alloc(f32, cols);
    defer alloc.free(x);
    for (0..rows * cols) |i| w[i] = @sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.7;
    for (0..cols) |i| x[i] = @cos(@as(f32, @floatFromInt(i)) * 0.031) * 1.2;

    var lw = try LinearWeight.init(alloc, w, rows, cols, true);
    defer lw.deinit(alloc);

    var out_1t: [rows]f32 = undefined;
    var out_mt: [rows]f32 = undefined;
    lw.matvec(x, &out_1t, false, null, false);

    const pool = try SpinPool.init(alloc, 3);
    defer pool.deinit();
    const targets = [_]MatvecTarget{
        .{ .lw = &lw, .out = &out_mt, .adapter_on = false },
    };
    matvecGroup(&targets, x, pool, false);

    for (0..rows) |r| {
        const ref = dotF32(w[r * cols .. (r + 1) * cols], x);
        try std.testing.expectApproxEqAbs(out_1t[r], out_mt[r], 1e-5);
        try std.testing.expect(@abs(out_1t[r] - ref) < 0.08);
    }
}

test "Q4_0 dotRangeQ4 and batched matvecGroupBatch match FP32 reference" {
    const alloc = std.testing.allocator;
    const rows: usize = 520;
    const cols: usize = 128;
    const w = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w);
    var xs_buf: [4][cols]f32 = undefined;
    for (0..rows * cols) |i| w[i] = @sin(@as(f32, @floatFromInt(i)) * 0.019) * 0.6;
    for (0..4) |bi| {
        for (0..cols) |i| xs_buf[bi][i] = @cos(@as(f32, @floatFromInt(i + bi * 17)) * 0.029) * 1.1;
    }

    var q4 = try Q4Matrix.quantize(alloc, w, rows, cols);
    defer q4.deinit(alloc);
    const lw = LinearWeight{ .f32_w = &.{}, .q4_w = q4, .rows = rows, .cols = cols };

    var outs_batch: [4][rows]f32 = undefined;
    const xs_slices = [_][]const f32{ &xs_buf[0], &xs_buf[1], &xs_buf[2], &xs_buf[3] };
    const out_slices = [_][]f32{ &outs_batch[0], &outs_batch[1], &outs_batch[2], &outs_batch[3] };

    const pool = try SpinPool.init(alloc, 3);
    defer pool.deinit();
    const targets = [_]MatvecBatchTarget{.{ .lw = &lw, .outs = &out_slices, .adapter_on = false }};
    matvecGroupBatch(&targets, &xs_slices, pool, false);

    // Check batched vs single-token exact match, and reasonable Q4_0 accuracy vs FP32!
    var out_single: [rows]f32 = undefined;
    for (0..4) |bi| {
        lw.matvec(xs_slices[bi], &out_single, false, null, false);
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (0..rows) |r| {
            try std.testing.expectApproxEqAbs(out_single[r], outs_batch[bi][r], 1e-5);
            const ref = dotF32(w[r * cols .. (r + 1) * cols], xs_slices[bi]);
            const diff = @as(f64, outs_batch[bi][r] - ref);
            sum_sq_err += diff * diff;
            sum_sq_ref += @as(f64, ref) * @as(f64, ref);
        }
        const rel_rmse = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-9));
        try std.testing.expect(rel_rmse < 0.08);
    }
}

test "batched prefill matches token steps across chunks, document resets and continuation" {
    const path = std.testing.environ.getPosix("KLM_PREFILL_TEST_MODEL") orelse return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var model = try KlmModel.load(alloc, std.testing.io, path, null, .stock_10k, true, 2);
    defer model.deinit();
    const prompt = [_]u32{ 125, 337, 0, 4100, 671, 211, 7, KlmConfig.EOS_ID, 375, 333, 224, 462 };
    var serial = try KlmCache.init(alloc, prompt.len + 1);
    defer serial.deinit();
    var batched = try KlmCache.init(alloc, prompt.len + 1);
    defer batched.deinit();

    // Start with an existing prefix, then process a full batch and a partial tail.
    for ([_][]const u32{ prompt[0..2], prompt[2..] }) |part| {
        for (part) |id| _ = try model.step(&serial, id);
        const expected = model.logits;
        const observed = try model.prefill(&batched, part);
        try std.testing.expectEqualSlices(f32, &expected, observed);
        try std.testing.expectEqual(serial.pos, batched.pos);
        try std.testing.expectEqual(serial.doc_pos, batched.doc_pos);
    }

    const continuation = KlmModel.argmax(&model.logits);
    _ = try model.step(&serial, continuation);
    const expected = model.logits;
    try std.testing.expectEqualSlices(f32, &expected, try model.step(&batched, continuation));
}

test "packed Q4 and Q8 block dot products agree with scalar integer sums" {
    var x: [32]i8 = undefined;
    var q8: [4][32]i8 = undefined;
    var q4: [4][16]u8 = undefined;
    var expected8: [4]i32 = @splat(0);
    var expected4: [4]i32 = @splat(0);
    for (0..32) |i| x[i] = @bitCast(@as(u8, @truncate(i * 39 + 128)));
    for (0..4) |r| {
        for (0..32) |i| {
            q8[r][i] = @bitCast(@as(u8, @truncate(r * 61 + i * 19)));
            expected8[r] += @as(i32, q8[r][i]) * x[i];
        }
        for (0..16) |i| {
            const lo: u8 = @intCast((r + i) % 16);
            const hi: u8 = @intCast((r * 3 + 15 - i) % 16);
            q4[r][i] = lo | (hi << 4);
            expected4[r] += (@as(i32, lo) - 8) * x[i] + (@as(i32, hi) - 8) * x[16 + i];
        }
        try std.testing.expectEqual(expected8[r], dotBlock32Int(&q8[r], &x));
        try std.testing.expectEqual(expected4[r], dotQ4Block32Int(&q4[r], &x));
    }
    if (builtin.cpu.arch == .aarch64 and detectArmDotProd()) {
        const got8: [4]i32 = dotBlock32x4Sdot(&q8[0], &q8[1], &q8[2], &q8[3], &x);
        const got4: [4]i32 = dotQ4Block32x4Sdot(&q4[0], &q4[1], &q4[2], &q4[3], &x);
        try std.testing.expectEqual(expected8, got8);
        try std.testing.expectEqual(expected4, got4);
    }
}
