//! Native Zig KLM-1.6 (99M) Inference Engine with:
//!   - Comptime architecture specialization (`d=512, 24 layers = 18 GDN-2 + 6 GQA, AttnResSources`)
//!   - Exact `NgramMemory` (`125k` bigrams + `38k` trigrams) with surgical `id >= 4100` guard
//!   - Configurable RoPE (`stock_10k`, `ntk_100k`, `yarn`)
//!   - Toggleable LoRA (`blocks 19..23, r=16`) + surgical `+32` VM embedding rows (`4100..4131`)
//!   - SIMD `@Vector(8, f32)` AVX2 FMA + optional on-load `Q8_0` quantization + multi-threaded GEMV!

const std = @import("std");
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

/// Lightweight persistent spin-barrier worker pool for parallel row-wise GEMV on multi-core CPUs.
/// Avoids OS thread spawn/futex overhead (~1-2 us dispatch vs ~50 us per-call spawn).
pub const SpinPool = struct {
    const JobFn = *const fn (ctx: *const anyopaque, tid: usize, n_threads: usize) void;

    allocator: std.mem.Allocator,
    threads: []std.Thread,
    n_threads: usize,
    job_fn: ?JobFn = null,
    job_ctx: *const anyopaque = undefined,
    gen: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    done_count: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(allocator: std.mem.Allocator, n_threads: usize) !*SpinPool {
        const pool = try allocator.create(SpinPool);
        const actual = @max(n_threads, 1);
        pool.* = .{
            .allocator = allocator,
            .threads = try allocator.alloc(std.Thread, actual - 1),
            .n_threads = actual,
        };
        for (0..actual - 1) |i| {
            pool.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ pool, i + 1 });
        }
        return pool;
    }

    pub fn deinit(self: *SpinPool) void {
        self.stop.store(true, .release);
        _ = self.gen.fetchAdd(1, .release);
        for (self.threads) |t| t.join();
        self.allocator.free(self.threads);
        self.allocator.destroy(self);
    }

    fn workerMain(self: *SpinPool, tid: usize) void {
        var seen: u64 = 0;
        while (true) {
            while (self.gen.load(.acquire) == seen) {
                std.atomic.spinLoopHint();
            }
            seen = self.gen.load(.acquire);
            if (self.stop.load(.acquire)) return;
            if (self.job_fn) |f| {
                f(self.job_ctx, tid, self.n_threads);
            }
            _ = self.done_count.fetchAdd(1, .release);
        }
    }

    pub fn dispatch(self: *SpinPool, f: JobFn, ctx: *const anyopaque) void {
        if (self.n_threads <= 1) {
            f(ctx, 0, 1);
            return;
        }
        self.job_fn = f;
        self.job_ctx = ctx;
        self.done_count.store(0, .release);
        _ = self.gen.fetchAdd(1, .release);
        // Main thread runs slice 0
        f(ctx, 0, self.n_threads);
        const target = self.n_threads - 1;
        while (self.done_count.load(.acquire) < target) {
            std.atomic.spinLoopHint();
        }
    }
};

/// SIMD `@Vector(8, f32)` dot product (compiles directly to AVX2 `vfmadd231ps` on gigul2 Xeon!).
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

    inline fn dotRow(self: *const Q8Matrix, row_idx: usize, x: []const f32) f32 {
        const cols = self.cols;
        const blocks_per_row = cols / 32;
        const q_row = self.quants[row_idx * cols .. (row_idx + 1) * cols];
        const s_row = self.scales[row_idx * blocks_per_row .. (row_idx + 1) * blocks_per_row];
        var total: f32 = 0.0;
        for (0..blocks_per_row) |b| {
            const off = b * 32;
            const qb = q_row[off .. off + 32];
            const xb = x[off .. off + 32];
            var acc0: Vec8 = @splat(0.0);
            var acc1: Vec8 = @splat(0.0);
            inline for (0..4) |g| {
                const go = g * 8;
                const qi: @Vector(8, i8) = qb[go..][0..8].*;
                const qf: Vec8 = @floatFromInt(qi);
                const xv: Vec8 = xb[go..][0..8].*;
                if (g % 2 == 0) {
                    acc0 = @mulAdd(Vec8, qf, xv, acc0);
                } else {
                    acc1 = @mulAdd(Vec8, qf, xv, acc1);
                }
            }
            total += @reduce(.Add, acc0 + acc1) * s_row[b];
        }
        return total;
    }
};

pub const LinearWeight = struct {
    f32_w: []const f32,
    q8_w: ?Q8Matrix = null,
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
    }

    pub fn matvec(self: *const LinearWeight, x: []const f32, out: []f32, adapter_on: bool, pool: ?*SpinPool) void {
        const cols = self.cols;
        if (pool != null and self.rows >= 512 and pool.?.n_threads > 1) {
            const Ctx = struct {
                lw: *const LinearWeight,
                x: []const f32,
                out: []f32,
            };
            const ctx = Ctx{ .lw = self, .x = x, .out = out };
            const worker = struct {
                fn run(raw: *const anyopaque, tid: usize, nt: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    const rows = c.lw.rows;
                    const r0 = (rows * tid) / nt;
                    const r1 = (rows * (tid + 1)) / nt;
                    if (c.lw.q8_w) |*q| {
                        for (r0..r1) |r| c.out[r] = q.dotRow(r, c.x);
                    } else {
                        const cl = c.lw.cols;
                        for (r0..r1) |r| c.out[r] = dotF32(c.lw.f32_w[r * cl .. (r + 1) * cl], c.x);
                    }
                }
            }.run;
            pool.?.dispatch(worker, &ctx);
        } else if (self.q8_w) |*q| {
            for (0..self.rows) |r| {
                out[r] = q.dotRow(r, x);
            }
        } else {
            for (0..self.rows) |r| {
                out[r] = dotF32(self.f32_w[r * cols .. (r + 1) * cols], x);
            }
        }
        if (adapter_on and self.lora_rank > 0) {
            if (self.lora_a) |la| {
                if (self.lora_b) |lb| {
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
};

fn rmsNormNoWeight(x: []const f32, out: []f32, eps: f32) void {
    const ss = dotF32(x, x);
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| out[i] = x[i] * inv;
}

fn rmsNormWeight(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    const ss = dotF32(x, x);
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| out[i] = x[i] * inv * w[i];
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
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

    fn addSource(self: *KlmModel, slot: usize, vec: []const f32) void {
        @memcpy(&self.src_vals[slot], vec);
        rmsNormNoWeight(vec, &self.src_norm[slot], KlmConfig.RMS_EPS);
    }

    fn mixSources(self: *const KlmModel, n: usize, query_idx: usize, partial: ?[]const f32, out: []f32) void {
        const q = &self.attn_res_queries[query_idx];
        var scores: [KlmConfig.ATTN_RES_CAP + 1]f32 = undefined;
        var max_s: f32 = -std.math.inf(f32);
        for (0..n) |s| {
            const sc = dotF32(&self.src_norm[s], q);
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
            const sv = &self.src_vals[s];
            for (0..KlmConfig.D) |d| out[d] += w * sv[d];
        }
        if (partial) |p| {
            const w = scores[n] * inv_e;
            for (0..KlmConfig.D) |d| out[d] += w * p[d];
        }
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

                    a.q_proj.matvec(&h_buf, &q_raw, self.adapter_enabled, self.pool);
                    a.k_proj.matvec(&h_buf, &k_raw, self.adapter_enabled, self.pool);
                    a.v_proj.matvec(&h_buf, &v_raw, self.adapter_enabled, self.pool);
                    a.gate_proj.matvec(&h_buf, &gate_raw, self.adapter_enabled, self.pool);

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

                    a.o_proj.matvec(&attn_cat, &mixer_out, self.adapter_enabled, self.pool);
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

                    g.q_proj.matvec(&h_buf, &q_pre, self.adapter_enabled, self.pool);
                    g.k_proj.matvec(&h_buf, &k_pre, self.adapter_enabled, self.pool);
                    g.v_proj.matvec(&h_buf, &v_pre, self.adapter_enabled, self.pool);
                    g.b_proj.matvec(&h_buf, &b_pre, false, self.pool);
                    g.w_proj.matvec(&h_buf, &w_pre, false, self.pool);
                    g.f_proj_0.matvec(&h_buf, &f_mid, false, null);
                    g.f_proj_1.matvec(&f_mid, &f_pre, false, null);
                    g.g_proj_0.matvec(&h_buf, &g_mid, false, null);
                    g.g_proj_1.matvec(&g_mid, &g_pre, false, null);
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

                    const ceiling: f32 = @log(-KlmConfig.DECAY_FLOOR);
                    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(KlmConfig.GDN_DIM)));
                    var gdn_cat: [KlmConfig.GDN_INNER]f32 = undefined;

                    for (0..KlmConfig.GDN_HEADS) |h| {
                        const off = h * KlmConfig.GDN_DIM;
                        const qh_raw = q_conv[off .. off + KlmConfig.GDN_DIM];
                        const kh_raw = k_conv[off .. off + KlmConfig.GDN_DIM];
                        const vh = v_conv[off .. off + KlmConfig.GDN_DIM];

                        // L2 norm on q and k
                        const q_inv = (1.0 / @sqrt(dotF32(qh_raw, qh_raw) + 1e-6)) * q_scale;
                        const k_inv = 1.0 / @sqrt(dotF32(kh_raw, kh_raw) + 1e-6);

                        var qh: [KlmConfig.GDN_DIM]f32 = undefined;
                        var kh: [KlmConfig.GDN_DIM]f32 = undefined;
                        var decay: [KlmConfig.GDN_DIM]f32 = undefined;
                        var bk: [KlmConfig.GDN_DIM]f32 = undefined;
                        var wv: [KlmConfig.GDN_DIM]f32 = undefined;

                        const a_log_h = g.a_log[h];
                        for (0..KlmConfig.GDN_DIM) |d| {
                            qh[d] = qh_raw[d] * q_inv;
                            kh[d] = kh_raw[d] * k_inv;
                            const s_val = f_pre[off + d] + g.dt_bias[off + d];
                            const log_act = if (s_val < -20.0) s_val else @log(if (s_val > 20.0) s_val else std.math.log1p(@exp(s_val)));
                            const log_mag = a_log_h + log_act;
                            const log_g = if (log_mag >= ceiling) KlmConfig.DECAY_FLOOR else -@exp(log_mag);
                            decay[d] = @exp(log_g);
                            bk[d] = sigmoid(b_pre[off + d]) * kh[d];
                            wv[d] = sigmoid(w_pre[off + d]) * vh[d];
                        }

                        // Exact SIMD fp32 state update: S[K, V] (128x128)
                        const S = state_all[h * KlmConfig.GDN_DIM * KlmConfig.GDN_DIM .. (h + 1) * KlmConfig.GDN_DIM * KlmConfig.GDN_DIM];
                        var erase: [KlmConfig.GDN_DIM]f32 = @splat(0.0);
                        for (0..KlmConfig.GDN_DIM) |ki| {
                            const row = S[ki * KlmConfig.GDN_DIM .. (ki + 1) * KlmConfig.GDN_DIM];
                            const dec_v: Vec8 = @splat(decay[ki]);
                            const bk_v: Vec8 = @splat(bk[ki]);
                            var vi: usize = 0;
                            while (vi < KlmConfig.GDN_DIM) : (vi += 8) {
                                var sv: Vec8 = row[vi..][0..8].*;
                                sv *= dec_v;
                                row[vi..][0..8].* = sv;
                                var ev: Vec8 = erase[vi..][0..8].*;
                                ev = @mulAdd(Vec8, bk_v, sv, ev);
                                erase[vi..][0..8].* = ev;
                            }
                        }

                        var delta: [KlmConfig.GDN_DIM]f32 = undefined;
                        for (0..KlmConfig.GDN_DIM) |vi| delta[vi] = wv[vi] - erase[vi];

                        var o_head: [KlmConfig.GDN_DIM]f32 = @splat(0.0);
                        for (0..KlmConfig.GDN_DIM) |ki| {
                            const row = S[ki * KlmConfig.GDN_DIM .. (ki + 1) * KlmConfig.GDN_DIM];
                            const k_v: Vec8 = @splat(kh[ki]);
                            const q_v: Vec8 = @splat(qh[ki]);
                            var vi: usize = 0;
                            while (vi < KlmConfig.GDN_DIM) : (vi += 8) {
                                const dv: Vec8 = delta[vi..][0..8].*;
                                var sv: Vec8 = row[vi..][0..8].*;
                                sv = @mulAdd(Vec8, k_v, dv, sv);
                                row[vi..][0..8].* = sv;
                                var ov: Vec8 = o_head[vi..][0..8].*;
                                ov = @mulAdd(Vec8, q_v, sv, ov);
                                o_head[vi..][0..8].* = ov;
                            }
                        }

                        var o_normed: [KlmConfig.GDN_DIM]f32 = undefined;
                        rmsNormWeight(&o_head, g.o_norm, &o_normed, KlmConfig.GDN_EPS);
                        for (0..KlmConfig.GDN_DIM) |d| {
                            gdn_cat[off + d] = o_normed[d] * sigmoid(g_pre[off + d]);
                        }
                    }

                    g.o_proj.matvec(&gdn_cat, &mixer_out, self.adapter_enabled, self.pool);
                    gdn_idx += 1;
                },
            }

            // FFN consumer (sees sources[0..2+i] + current layer's mixer_out as partial!)
            self.mixSources(2 + i, 2 * i + 1, &mixer_out, &mix_buf);
            rmsNormWeight(&mix_buf, blk.ffn_norm, &h_buf, KlmConfig.RMS_EPS);
            blk.ffn_gate.matvec(&h_buf, &ffn_gate_buf, self.adapter_enabled, self.pool);
            blk.ffn_up.matvec(&h_buf, &ffn_up_buf, self.adapter_enabled, self.pool);
            for (0..KlmConfig.INTERMEDIATE) |j| {
                ffn_gate_buf[j] = silu(ffn_gate_buf[j]) * ffn_up_buf[j];
            }
            blk.ffn_down.matvec(&ffn_gate_buf, &ffn_out, self.adapter_enabled, self.pool);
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

        if (self.pool != null and self.pool.?.n_threads > 1) {
            const LCtx = struct { m: *KlmModel, h: *const [KlmConfig.D]f32 };
            const lctx = LCtx{ .m = self, .h = &h_buf };
            const lwork = struct {
                fn run(raw: *const anyopaque, tid: usize, nt: usize) void {
                    const c: *const LCtx = @ptrCast(@alignCast(raw));
                    const v0 = (KlmConfig.ORIG_VOCAB * tid) / nt;
                    const v1 = (KlmConfig.ORIG_VOCAB * (tid + 1)) / nt;
                    if (c.m.embed_q8) |*eq| {
                        for (v0..v1) |v| c.m.logits[v] = eq.dotRow(v, c.h);
                    } else {
                        for (v0..v1) |v| c.m.logits[v] = dotF32(c.m.embed[v * KlmConfig.D .. (v + 1) * KlmConfig.D], c.h);
                    }
                }
            }.run;
            self.pool.?.dispatch(lwork, &lctx);
        } else if (self.embed_q8) |*eq| {
            for (0..KlmConfig.ORIG_VOCAB) |v| {
                self.logits[v] = eq.dotRow(v, &h_buf);
            }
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
