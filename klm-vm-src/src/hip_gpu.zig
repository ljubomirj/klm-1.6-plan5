//! Zero-Link-Dependency Native Zig + HIP (`gfx1100`) GPU Backend for `KLM-1.6` (99M).
//!
//! - Dynamically opens `/opt/rocm/lib/libamdhip64.so` at runtime via `std.DynLib` so CPU builds
//!   remain 100% standalone with zero ROCm headers/libraries required.
//! - Loads the embedded 58 KB `gfx1100` Wave32 `.hsaco` code object via `hipModuleLoadData`.
//! - Enforces a strict free-VRAM guard (`>= 750 MiB` free before alloc) so co-resident Strata `:8081`
//!   is never starved or disrupted.
//! - Supports `fp16` base weights (~270 MiB total VRAM at `B=1, max_ctx=8192`) AND `--gpu-fp32`
//!   (~490 MiB VRAM) for exact `< 1e-4` numerical parity verification vs CPU `KlmModel`.
//! - Supports batched GPU decode (`B = 1..32`) + `cloneFromSlot0` for VM-verified Best-of-N search!

const std = @import("std");
const klm = @import("klm");
const KlmConfig = klm.KlmConfig;
const hsaco_bytes = @embedFile("klm_gfx1100_hsaco");

pub const HIP_MEMCPY_H2D: c_int = 1;
pub const HIP_MEMCPY_D2H: c_int = 2;
pub const HIP_MEMCPY_D2D: c_int = 3;

pub const MIN_FREE_VRAM_BYTES: usize = 750 * 1024 * 1024;
pub const MAX_BATCH: usize = 32;

pub const StepMeta = extern struct {
    tok_id: u32,
    bi_row: u32,
    tri_row: u32,
    pos: u32,
    own: u32,
    is_start: u32,
};

inline fn devOffset(base: ?*anyopaque, byte_off: usize) ?*anyopaque {
    return @ptrFromInt(@intFromPtr(base.?) + byte_off);
}

pub const HipApi = struct {
    lib: std.DynLib,
    hipInit: *const fn (u32) callconv(.c) c_int,
    hipSetDevice: *const fn (c_int) callconv(.c) c_int,
    hipMemGetInfo: *const fn (*usize, *usize) callconv(.c) c_int,
    hipMalloc: *const fn (*?*anyopaque, usize) callconv(.c) c_int,
    hipFree: *const fn (?*anyopaque) callconv(.c) c_int,
    hipMemsetAsync: *const fn (?*anyopaque, c_int, usize, ?*anyopaque) callconv(.c) c_int,
    hipMemcpy: *const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) c_int,
    hipMemcpyAsync: *const fn (?*anyopaque, ?*const anyopaque, usize, c_int, ?*anyopaque) callconv(.c) c_int,
    hipStreamCreate: *const fn (*?*anyopaque) callconv(.c) c_int,
    hipStreamDestroy: *const fn (?*anyopaque) callconv(.c) c_int,
    hipStreamSynchronize: *const fn (?*anyopaque) callconv(.c) c_int,
    hipModuleLoadData: *const fn (*?*anyopaque, *const anyopaque) callconv(.c) c_int,
    hipModuleUnload: *const fn (?*anyopaque) callconv(.c) c_int,
    hipModuleGetFunction: *const fn (*?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) c_int,
    hipModuleLaunchKernel: *const fn (
        ?*anyopaque,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        ?*anyopaque,
        ?[*]?*anyopaque,
        ?[*]?*anyopaque,
    ) callconv(.c) c_int,

    pub fn open() !HipApi {
        const paths = [_][]const u8{
            "/opt/rocm/lib/libamdhip64.so",
            "libamdhip64.so",
            "libamdhip64.so.6",
            "libamdhip64.so.7",
        };
        var lib_opt: ?std.DynLib = null;
        for (paths) |p| {
            if (std.DynLib.open(p)) |l| {
                lib_opt = l;
                break;
            } else |_| {}
        }
        var lib = lib_opt orelse return error.HipLibraryNotFound;
        errdefer lib.close();

        return .{
            .lib = lib,
            .hipInit = lib.lookup(*const fn (u32) callconv(.c) c_int, "hipInit") orelse return error.HipSymbolMissing,
            .hipSetDevice = lib.lookup(*const fn (c_int) callconv(.c) c_int, "hipSetDevice") orelse return error.HipSymbolMissing,
            .hipMemGetInfo = lib.lookup(*const fn (*usize, *usize) callconv(.c) c_int, "hipMemGetInfo") orelse return error.HipSymbolMissing,
            .hipMalloc = lib.lookup(*const fn (*?*anyopaque, usize) callconv(.c) c_int, "hipMalloc") orelse return error.HipSymbolMissing,
            .hipFree = lib.lookup(*const fn (?*anyopaque) callconv(.c) c_int, "hipFree") orelse return error.HipSymbolMissing,
            .hipMemsetAsync = lib.lookup(*const fn (?*anyopaque, c_int, usize, ?*anyopaque) callconv(.c) c_int, "hipMemsetAsync") orelse return error.HipSymbolMissing,
            .hipMemcpy = lib.lookup(*const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) c_int, "hipMemcpy") orelse return error.HipSymbolMissing,
            .hipMemcpyAsync = lib.lookup(*const fn (?*anyopaque, ?*const anyopaque, usize, c_int, ?*anyopaque) callconv(.c) c_int, "hipMemcpyAsync") orelse return error.HipSymbolMissing,
            .hipStreamCreate = lib.lookup(*const fn (*?*anyopaque) callconv(.c) c_int, "hipStreamCreate") orelse return error.HipSymbolMissing,
            .hipStreamDestroy = lib.lookup(*const fn (?*anyopaque) callconv(.c) c_int, "hipStreamDestroy") orelse return error.HipSymbolMissing,
            .hipStreamSynchronize = lib.lookup(*const fn (?*anyopaque) callconv(.c) c_int, "hipStreamSynchronize") orelse return error.HipSymbolMissing,
            .hipModuleLoadData = lib.lookup(*const fn (*?*anyopaque, *const anyopaque) callconv(.c) c_int, "hipModuleLoadData") orelse return error.HipSymbolMissing,
            .hipModuleUnload = lib.lookup(*const fn (?*anyopaque) callconv(.c) c_int, "hipModuleUnload") orelse return error.HipSymbolMissing,
            .hipModuleGetFunction = lib.lookup(*const fn (*?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) c_int, "hipModuleGetFunction") orelse return error.HipSymbolMissing,
            .hipModuleLaunchKernel = lib.lookup(
                *const fn (?*anyopaque, u32, u32, u32, u32, u32, u32, u32, ?*anyopaque, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) c_int,
                "hipModuleLaunchKernel",
            ) orelse return error.HipSymbolMissing,
        };
    }

    pub fn close(self: *HipApi) void {
        self.lib.close();
    }

    pub fn check(err: c_int) !void {
        if (err != 0) return error.HipRuntimeError;
    }

    pub fn allocBytes(self: *const HipApi, n_bytes: usize, track: *usize) !?*anyopaque {
        var ptr: ?*anyopaque = null;
        try check(self.hipMalloc(&ptr, @max(n_bytes, 16)));
        track.* += n_bytes;
        return ptr;
    }

    pub fn freePtr(self: *const HipApi, ptr: ?*anyopaque) void {
        if (ptr) |p| _ = self.hipFree(p);
    }

    pub fn uploadF32(self: *const HipApi, src: []const f32, track: *usize) !?*anyopaque {
        const bytes = std.mem.sliceAsBytes(src);
        const dst = try self.allocBytes(bytes.len, track);
        errdefer self.freePtr(dst);
        try check(self.hipMemcpy(dst, bytes.ptr, bytes.len, HIP_MEMCPY_H2D));
        return dst;
    }

    pub fn uploadWeight(
        self: *const HipApi,
        allocator: std.mem.Allocator,
        slices: []const []const f32,
        use_f32: bool,
        track: *usize,
    ) !?*anyopaque {
        var total_elems: usize = 0;
        for (slices) |s| total_elems += s.len;
        if (use_f32) {
            const tmp = try allocator.alloc(f32, total_elems);
            defer allocator.free(tmp);
            var off: usize = 0;
            for (slices) |s| {
                @memcpy(tmp[off .. off + s.len], s);
                off += s.len;
            }
            return try self.uploadF32(tmp, track);
        } else {
            const tmp = try allocator.alloc(f16, total_elems);
            defer allocator.free(tmp);
            var off: usize = 0;
            for (slices) |s| {
                for (s, 0..) |v, i| tmp[off + i] = @floatCast(v);
                off += s.len;
            }
            const bytes = std.mem.sliceAsBytes(tmp);
            const dst = try self.allocBytes(bytes.len, track);
            errdefer self.freePtr(dst);
            try check(self.hipMemcpy(dst, bytes.ptr, bytes.len, HIP_MEMCPY_H2D));
            return dst;
        }
    }
};

const GpuLora = struct {
    a: ?*anyopaque = null,
    b: ?*anyopaque = null,
    rank: i32 = 0,
    rows: i32 = 0,
    cols: i32 = 0,

    fn upload(hip: *const HipApi, lw: *const klm.LinearWeight, track: *usize) !GpuLora {
        if (lw.lora_rank == 0 or lw.lora_a == null or lw.lora_b == null) return .{};
        return .{
            .a = try hip.uploadF32(lw.lora_a.?, track),
            .b = try hip.uploadF32(lw.lora_b.?, track),
            .rank = @intCast(lw.lora_rank),
            .rows = @intCast(lw.rows),
            .cols = @intCast(lw.cols),
        };
    }

    fn deinit(self: *GpuLora, hip: *const HipApi) void {
        hip.freePtr(self.a);
        hip.freePtr(self.b);
    }
};

const GpuGdnWeights = struct {
    in_proj: ?*anyopaque, // packed [2816, 512]: q,k,v,b,w,f0,g0
    f_proj_1: ?*anyopaque, // [512, 128]
    g_proj_1: ?*anyopaque, // [512, 128]
    g_proj_1_bias: ?*anyopaque, // [512] f32
    o_proj: ?*anyopaque, // [512, 512]
    q_conv: ?*anyopaque,
    k_conv: ?*anyopaque,
    v_conv: ?*anyopaque,
    a_log: ?*anyopaque,
    dt_bias: ?*anyopaque,
    o_norm: ?*anyopaque,
    q_lora: GpuLora,
    k_lora: GpuLora,
    v_lora: GpuLora,
    o_lora: GpuLora,

    fn deinit(self: *GpuGdnWeights, hip: *const HipApi) void {
        hip.freePtr(self.in_proj);
        hip.freePtr(self.f_proj_1);
        hip.freePtr(self.g_proj_1);
        hip.freePtr(self.g_proj_1_bias);
        hip.freePtr(self.o_proj);
        hip.freePtr(self.q_conv);
        hip.freePtr(self.k_conv);
        hip.freePtr(self.v_conv);
        hip.freePtr(self.a_log);
        hip.freePtr(self.dt_bias);
        hip.freePtr(self.o_norm);
        self.q_lora.deinit(hip);
        self.k_lora.deinit(hip);
        self.v_lora.deinit(hip);
        self.o_lora.deinit(hip);
    }
};

const GpuAttnWeights = struct {
    in_proj: ?*anyopaque, // packed [1536, 512]: q(512),k(256),v(256),gate(512)
    o_proj: ?*anyopaque, // [512, 512]
    q_norm: ?*anyopaque,
    k_norm: ?*anyopaque,
    value_mix: ?*anyopaque,
    q_lora: GpuLora,
    k_lora: GpuLora,
    v_lora: GpuLora,
    o_lora: GpuLora,

    fn deinit(self: *GpuAttnWeights, hip: *const HipApi) void {
        hip.freePtr(self.in_proj);
        hip.freePtr(self.o_proj);
        hip.freePtr(self.q_norm);
        hip.freePtr(self.k_norm);
        hip.freePtr(self.value_mix);
        self.q_lora.deinit(hip);
        self.k_lora.deinit(hip);
        self.v_lora.deinit(hip);
        self.o_lora.deinit(hip);
    }
};

const GpuBlockWeights = struct {
    mixer_norm: ?*anyopaque,
    ffn_norm: ?*anyopaque,
    ffn_gate_up: ?*anyopaque, // packed [2816, 512]: gate(1408), up(1408)
    ffn_down: ?*anyopaque, // [512, 1408]
    ffn_gate_lora: GpuLora,
    ffn_up_lora: GpuLora,
    ffn_down_lora: GpuLora,
    mixer: union(enum) {
        gdn: GpuGdnWeights,
        attn: GpuAttnWeights,
    },

    fn deinit(self: *GpuBlockWeights, hip: *const HipApi) void {
        hip.freePtr(self.mixer_norm);
        hip.freePtr(self.ffn_norm);
        hip.freePtr(self.ffn_gate_up);
        hip.freePtr(self.ffn_down);
        self.ffn_gate_lora.deinit(hip);
        self.ffn_up_lora.deinit(hip);
        self.ffn_down_lora.deinit(hip);
        switch (self.mixer) {
            .gdn => |*g| g.deinit(hip),
            .attn => |*a| a.deinit(hip),
        }
    }
};

pub const GpuKlmCache = struct {
    max_ctx: usize,
    batch_size: usize,
    use_f32: bool,
    vram_bytes: usize = 0,
    pos: [MAX_BATCH]usize = @splat(0),
    doc_pos: [MAX_BATCH]usize = @splat(0),
    prev1: [MAX_BATCH]u32 = @splat(0),
    prev2: [MAX_BATCH]u32 = @splat(0),
    has_prev1: [MAX_BATCH]bool = @splat(false),
    has_prev2: [MAX_BATCH]bool = @splat(false),
    d_meta: ?*anyopaque,
    kv_keys: [6]?*anyopaque,
    kv_vals: [6]?*anyopaque,
    gdn_state: [18]?*anyopaque,
    gdn_win: [18]?*anyopaque,
    d_src_vals: ?*anyopaque,
    d_src_norm: ?*anyopaque,
    d_h_buf: ?*anyopaque,
    d_in_buf: ?*anyopaque,
    d_f_pre: ?*anyopaque,
    d_g_pre: ?*anyopaque,
    d_mixer_cat: ?*anyopaque,
    d_mixer_out: ?*anyopaque,
    d_v_first: ?*anyopaque,
    d_ffn_mid: ?*anyopaque,
    d_ffn_out: ?*anyopaque,
    d_b15_ffn: ?*anyopaque,
    d_lora_tmp: ?*anyopaque,
    d_logits: ?*anyopaque,

    pub fn init(gpu: *const GpuKlmModel, max_ctx: usize, batch_size: usize) !GpuKlmCache {
        if (batch_size == 0 or batch_size > MAX_BATCH) return error.InvalidBatchSize;
        const hip = &gpu.hip;
        const elem_b: usize = if (gpu.use_f32) 4 else 2;
        var track: usize = 0;

        var c = GpuKlmCache{
            .max_ctx = max_ctx,
            .batch_size = batch_size,
            .use_f32 = gpu.use_f32,
            .d_meta = try hip.allocBytes(@max(batch_size, max_ctx) * @sizeOf(StepMeta), &track),
            .kv_keys = undefined,
            .kv_vals = undefined,
            .gdn_state = undefined,
            .gdn_win = undefined,
            .d_src_vals = try hip.allocBytes(batch_size * KlmConfig.ATTN_RES_CAP * KlmConfig.D * 4, &track),
            .d_src_norm = try hip.allocBytes(batch_size * KlmConfig.ATTN_RES_CAP * KlmConfig.D * 4, &track),
            .d_h_buf = try hip.allocBytes(batch_size * KlmConfig.D * 4, &track),
            .d_in_buf = try hip.allocBytes(batch_size * 2816 * 4, &track),
            .d_f_pre = try hip.allocBytes(batch_size * KlmConfig.GDN_INNER * 4, &track),
            .d_g_pre = try hip.allocBytes(batch_size * KlmConfig.GDN_INNER * 4, &track),
            .d_mixer_cat = try hip.allocBytes(batch_size * KlmConfig.D * 4, &track),
            .d_mixer_out = try hip.allocBytes(batch_size * KlmConfig.D * 4, &track),
            .d_v_first = try hip.allocBytes(batch_size * KlmConfig.KV_DIM * 4, &track),
            .d_ffn_mid = try hip.allocBytes(batch_size * KlmConfig.INTERMEDIATE * 4, &track),
            .d_ffn_out = try hip.allocBytes(batch_size * KlmConfig.D * 4, &track),
            .d_b15_ffn = try hip.allocBytes(batch_size * KlmConfig.D * 4, &track),
            .d_lora_tmp = try hip.allocBytes(batch_size * 64 * 4, &track),
            .d_logits = try hip.allocBytes(batch_size * KlmConfig.VOCAB_ROWS * 4, &track),
        };

        const kv_bytes = batch_size * max_ctx * KlmConfig.KV_DIM * elem_b;
        for (0..6) |i| {
            c.kv_keys[i] = try hip.allocBytes(kv_bytes, &track);
            c.kv_vals[i] = try hip.allocBytes(kv_bytes, &track);
        }
        const gdn_s_bytes = batch_size * KlmConfig.GDN_HEADS * KlmConfig.GDN_DIM * KlmConfig.GDN_DIM * 4;
        const gdn_w_bytes = batch_size * 3 * (KlmConfig.CONV - 1) * KlmConfig.GDN_INNER * 4;
        for (0..18) |i| {
            c.gdn_state[i] = try hip.allocBytes(gdn_s_bytes, &track);
            c.gdn_win[i] = try hip.allocBytes(gdn_w_bytes, &track);
        }
        c.vram_bytes = track;
        try c.reset(gpu);
        return c;
    }

    pub fn deinit(self: *GpuKlmCache, gpu: *const GpuKlmModel) void {
        const hip = &gpu.hip;
        hip.freePtr(self.d_meta);
        hip.freePtr(self.d_src_vals);
        hip.freePtr(self.d_src_norm);
        hip.freePtr(self.d_h_buf);
        hip.freePtr(self.d_in_buf);
        hip.freePtr(self.d_f_pre);
        hip.freePtr(self.d_g_pre);
        hip.freePtr(self.d_mixer_cat);
        hip.freePtr(self.d_mixer_out);
        hip.freePtr(self.d_v_first);
        hip.freePtr(self.d_ffn_mid);
        hip.freePtr(self.d_ffn_out);
        hip.freePtr(self.d_b15_ffn);
        hip.freePtr(self.d_lora_tmp);
        hip.freePtr(self.d_logits);
        for (0..6) |i| {
            hip.freePtr(self.kv_keys[i]);
            hip.freePtr(self.kv_vals[i]);
        }
        for (0..18) |i| {
            hip.freePtr(self.gdn_state[i]);
            hip.freePtr(self.gdn_win[i]);
        }
    }

    pub fn reset(self: *GpuKlmCache, gpu: *const GpuKlmModel) !void {
        self.pos = @splat(0);
        self.doc_pos = @splat(0);
        self.prev1 = @splat(0);
        self.prev2 = @splat(0);
        self.has_prev1 = @splat(false);
        self.has_prev2 = @splat(false);
        const gdn_s_bytes = self.batch_size * KlmConfig.GDN_HEADS * KlmConfig.GDN_DIM * KlmConfig.GDN_DIM * 4;
        const gdn_w_bytes = self.batch_size * 3 * (KlmConfig.CONV - 1) * KlmConfig.GDN_INNER * 4;
        for (0..18) |i| {
            try HipApi.check(gpu.hip.hipMemsetAsync(self.gdn_state[i], 0, gdn_s_bytes, gpu.stream));
            try HipApi.check(gpu.hip.hipMemsetAsync(self.gdn_win[i], 0, gdn_w_bytes, gpu.stream));
        }
    }

    /// Broadcast slot 0's live KV + GDN recurrent cache to slots `1..n_slots-1` purely on-GPU!
    pub fn cloneFromSlot0(self: *GpuKlmCache, gpu: *const GpuKlmModel, n_slots: usize) !void {
        if (n_slots > self.batch_size) return error.InvalidBatchSize;
        if (n_slots <= 1) return;

        const elem_b: usize = if (self.use_f32) 4 else 2;
        const kv_slot_stride = self.max_ctx * KlmConfig.KV_DIM * elem_b;
        const kv_active_bytes = self.pos[0] * KlmConfig.KV_DIM * elem_b;
        const gdn_s_slot = KlmConfig.GDN_HEADS * KlmConfig.GDN_DIM * KlmConfig.GDN_DIM * 4;
        const gdn_w_slot = 3 * (KlmConfig.CONV - 1) * KlmConfig.GDN_INNER * 4;

        for (1..n_slots) |b| {
            self.pos[b] = self.pos[0];
            self.doc_pos[b] = self.doc_pos[0];
            self.prev1[b] = self.prev1[0];
            self.prev2[b] = self.prev2[0];
            self.has_prev1[b] = self.has_prev1[0];
            self.has_prev2[b] = self.has_prev2[0];

            if (kv_active_bytes > 0) {
                for (0..6) |i| {
                    const k_base: [*]u8 = @ptrCast(self.kv_keys[i].?);
                    const v_base: [*]u8 = @ptrCast(self.kv_vals[i].?);
                    try HipApi.check(gpu.hip.hipMemcpyAsync(k_base + b * kv_slot_stride, k_base, kv_active_bytes, HIP_MEMCPY_D2D, gpu.stream));
                    try HipApi.check(gpu.hip.hipMemcpyAsync(v_base + b * kv_slot_stride, v_base, kv_active_bytes, HIP_MEMCPY_D2D, gpu.stream));
                }
            }
            for (0..18) |i| {
                const s_base: [*]u8 = @ptrCast(self.gdn_state[i].?);
                const w_base: [*]u8 = @ptrCast(self.gdn_win[i].?);
                try HipApi.check(gpu.hip.hipMemcpyAsync(s_base + b * gdn_s_slot, s_base, gdn_s_slot, HIP_MEMCPY_D2D, gpu.stream));
                try HipApi.check(gpu.hip.hipMemcpyAsync(w_base + b * gdn_w_slot, w_base, gdn_w_slot, HIP_MEMCPY_D2D, gpu.stream));
            }
        }
    }
};

pub const GpuKlmModel = struct {
    allocator: std.mem.Allocator,
    hip: HipApi,
    stream: ?*anyopaque,
    module: ?*anyopaque,
    fn_embed_ngram: ?*anyopaque,
    fn_attn_res_mix: ?*anyopaque,
    fn_linear_f16: ?*anyopaque,
    fn_linear_f32: ?*anyopaque,
    fn_lora_a: ?*anyopaque,
    fn_lora_b_add: ?*anyopaque,
    fn_gdn2_step: ?*anyopaque,
    fn_gqa_kv_prep: ?*anyopaque,
    fn_gqa_attn: ?*anyopaque,
    fn_swiglu: ?*anyopaque,
    fn_add_source: ?*anyopaque,
    fn_lm_head: ?*anyopaque,
    bigram_keys: []const i32,
    trigram_keys: []const i64,
    d_embed_f16: ?*anyopaque = null,
    d_embed_f32: ?*anyopaque = null,
    d_extra_embed: ?*anyopaque = null,
    extra_embed_rows: i32 = 0,
    d_bigram_w: ?*anyopaque,
    d_trigram_w: ?*anyopaque,
    d_bigram_proj: ?*anyopaque,
    d_trigram_proj: ?*anyopaque,
    d_attn_res_queries: ?*anyopaque,
    d_final_norm: ?*anyopaque,
    d_rope_freqs: ?*anyopaque,
    rope_mscale: f32,
    blocks: [KlmConfig.N_LAYERS]GpuBlockWeights,
    use_f32: bool,
    adapter_enabled: bool,
    weight_vram_bytes: usize = 0,
    free_vram_before_mib: usize = 0,
    free_vram_after_mib: usize = 0,
    logits_host: []f32,
    b15_host: []f32,
    b23_host: []f32,
    last_b15_ffn: [KlmConfig.D]f32 = @splat(0.0),
    last_b23_ffn: [KlmConfig.D]f32 = @splat(0.0),

    pub fn initFromCpu(allocator: std.mem.Allocator, cpu: *const klm.KlmModel, use_f32: bool) !GpuKlmModel {
        var hip = try HipApi.open();
        errdefer hip.close();
        try HipApi.check(hip.hipInit(0));
        try HipApi.check(hip.hipSetDevice(0));

        var free_b: usize = 0;
        var total_b: usize = 0;
        try HipApi.check(hip.hipMemGetInfo(&free_b, &total_b));
        if (free_b < MIN_FREE_VRAM_BYTES) {
            return error.InsufficientFreeVram;
        }

        var stream: ?*anyopaque = null;
        try HipApi.check(hip.hipStreamCreate(&stream));
        errdefer _ = hip.hipStreamDestroy(stream);

        var module: ?*anyopaque = null;
        try HipApi.check(hip.hipModuleLoadData(&module, hsaco_bytes.ptr));
        errdefer _ = hip.hipModuleUnload(module);

        var track: usize = 0;
        const queries_flat: []const f32 = @as([*]const f32, @ptrCast(&cpu.attn_res_queries))[0 .. KlmConfig.N_CONSUMERS * KlmConfig.D];

        var g = GpuKlmModel{
            .allocator = allocator,
            .hip = hip,
            .stream = stream,
            .module = module,
            .fn_embed_ngram = try getFn(&hip, module, "embed_ngram_kernel"),
            .fn_attn_res_mix = try getFn(&hip, module, "attn_res_mix_rmsnorm_kernel"),
            .fn_linear_f16 = try getFn(&hip, module, "linear_f16_kernel"),
            .fn_linear_f32 = try getFn(&hip, module, "linear_f32_kernel"),
            .fn_lora_a = try getFn(&hip, module, "lora_a_kernel"),
            .fn_lora_b_add = try getFn(&hip, module, "lora_b_add_kernel"),
            .fn_gdn2_step = try getFn(&hip, module, "gdn2_step_kernel"),
            .fn_gqa_kv_prep = try getFn(&hip, module, "gqa_kv_prep_kernel"),
            .fn_gqa_attn = try getFn(&hip, module, "gqa_attn_kernel"),
            .fn_swiglu = try getFn(&hip, module, "swiglu_kernel"),
            .fn_add_source = try getFn(&hip, module, "add_source_kernel"),
            .fn_lm_head = try getFn(&hip, module, "lm_head_kernel"),
            .bigram_keys = cpu.bigram_keys,
            .trigram_keys = cpu.trigram_keys,
            .d_bigram_w = try hip.uploadF32(cpu.bigram_w, &track),
            .d_trigram_w = try hip.uploadF32(cpu.trigram_w, &track),
            .d_bigram_proj = try hip.uploadF32(cpu.bigram_proj, &track),
            .d_trigram_proj = try hip.uploadF32(cpu.trigram_proj, &track),
            .d_attn_res_queries = try hip.uploadF32(queries_flat, &track),
            .d_final_norm = try hip.uploadF32(cpu.final_norm, &track),
            .d_rope_freqs = try hip.uploadF32(&cpu.rope_freqs, &track),
            .rope_mscale = cpu.rope_mscale,
            .blocks = undefined,
            .use_f32 = use_f32,
            .adapter_enabled = cpu.adapter_enabled,
            .free_vram_before_mib = free_b / (1024 * 1024),
            .logits_host = try allocator.alloc(f32, MAX_BATCH * KlmConfig.VOCAB_ROWS),
            .b15_host = try allocator.alloc(f32, MAX_BATCH * KlmConfig.D),
            .b23_host = try allocator.alloc(f32, MAX_BATCH * KlmConfig.D),
        };

        const emb_ptr = try hip.uploadWeight(allocator, &.{cpu.embed}, use_f32, &track);
        if (use_f32) g.d_embed_f32 = emb_ptr else g.d_embed_f16 = emb_ptr;

        if (cpu.extra_embed) |ee| {
            if (cpu.extra_embed_rows > 0) {
                g.d_extra_embed = try hip.uploadF32(ee[0 .. cpu.extra_embed_rows * KlmConfig.D], &track);
                g.extra_embed_rows = @intCast(cpu.extra_embed_rows);
            }
        }

        for (0..KlmConfig.N_LAYERS) |i| {
            const cb = &cpu.blocks[i];
            const ffn_gu = try hip.uploadWeight(allocator, &.{ cb.ffn_gate.f32_w, cb.ffn_up.f32_w }, use_f32, &track);
            const ffn_dn = try hip.uploadWeight(allocator, &.{cb.ffn_down.f32_w}, use_f32, &track);

            g.blocks[i] = .{
                .mixer_norm = try hip.uploadF32(cb.mixer_norm, &track),
                .ffn_norm = try hip.uploadF32(cb.ffn_norm, &track),
                .ffn_gate_up = ffn_gu,
                .ffn_down = ffn_dn,
                .ffn_gate_lora = try GpuLora.upload(&hip, &cb.ffn_gate, &track),
                .ffn_up_lora = try GpuLora.upload(&hip, &cb.ffn_up, &track),
                .ffn_down_lora = try GpuLora.upload(&hip, &cb.ffn_down, &track),
                .mixer = switch (cb.mixer) {
                    .gdn => |*gd| .{ .gdn = .{
                        .in_proj = try hip.uploadWeight(allocator, &.{
                            gd.q_proj.f32_w,
                            gd.k_proj.f32_w,
                            gd.v_proj.f32_w,
                            gd.b_proj.f32_w,
                            gd.w_proj.f32_w,
                            gd.f_proj_0.f32_w,
                            gd.g_proj_0.f32_w,
                        }, use_f32, &track),
                        .f_proj_1 = try hip.uploadWeight(allocator, &.{gd.f_proj_1.f32_w}, use_f32, &track),
                        .g_proj_1 = try hip.uploadWeight(allocator, &.{gd.g_proj_1.f32_w}, use_f32, &track),
                        .g_proj_1_bias = try hip.uploadF32(gd.g_proj_1_bias, &track),
                        .o_proj = try hip.uploadWeight(allocator, &.{gd.o_proj.f32_w}, use_f32, &track),
                        .q_conv = try hip.uploadF32(gd.q_conv, &track),
                        .k_conv = try hip.uploadF32(gd.k_conv, &track),
                        .v_conv = try hip.uploadF32(gd.v_conv, &track),
                        .a_log = try hip.uploadF32(gd.a_log, &track),
                        .dt_bias = try hip.uploadF32(gd.dt_bias, &track),
                        .o_norm = try hip.uploadF32(gd.o_norm, &track),
                        .q_lora = try GpuLora.upload(&hip, &gd.q_proj, &track),
                        .k_lora = try GpuLora.upload(&hip, &gd.k_proj, &track),
                        .v_lora = try GpuLora.upload(&hip, &gd.v_proj, &track),
                        .o_lora = try GpuLora.upload(&hip, &gd.o_proj, &track),
                    } },
                    .attn => |*at| .{ .attn = .{
                        .in_proj = try hip.uploadWeight(allocator, &.{
                            at.q_proj.f32_w,
                            at.k_proj.f32_w,
                            at.v_proj.f32_w,
                            at.gate_proj.f32_w,
                        }, use_f32, &track),
                        .o_proj = try hip.uploadWeight(allocator, &.{at.o_proj.f32_w}, use_f32, &track),
                        .q_norm = try hip.uploadF32(at.q_norm, &track),
                        .k_norm = try hip.uploadF32(at.k_norm, &track),
                        .value_mix = try hip.uploadF32(at.value_mix, &track),
                        .q_lora = try GpuLora.upload(&hip, &at.q_proj, &track),
                        .k_lora = try GpuLora.upload(&hip, &at.k_proj, &track),
                        .v_lora = try GpuLora.upload(&hip, &at.v_proj, &track),
                        .o_lora = try GpuLora.upload(&hip, &at.o_proj, &track),
                    } },
                },
            };
        }

        g.weight_vram_bytes = track;
        var free_after: usize = 0;
        _ = hip.hipMemGetInfo(&free_after, &total_b);
        g.free_vram_after_mib = free_after / (1024 * 1024);
        return g;
    }

    pub fn deinit(self: *GpuKlmModel) void {
        self.allocator.free(self.logits_host);
        self.allocator.free(self.b15_host);
        self.allocator.free(self.b23_host);
        for (0..KlmConfig.N_LAYERS) |i| self.blocks[i].deinit(&self.hip);
        self.hip.freePtr(self.d_embed_f16);
        self.hip.freePtr(self.d_embed_f32);
        self.hip.freePtr(self.d_extra_embed);
        self.hip.freePtr(self.d_bigram_w);
        self.hip.freePtr(self.d_trigram_w);
        self.hip.freePtr(self.d_bigram_proj);
        self.hip.freePtr(self.d_trigram_proj);
        self.hip.freePtr(self.d_attn_res_queries);
        self.hip.freePtr(self.d_final_norm);
        self.hip.freePtr(self.d_rope_freqs);
        _ = self.hip.hipModuleUnload(self.module);
        _ = self.hip.hipStreamDestroy(self.stream);
        self.hip.close();
    }

    fn launch(
        self: *const GpuKlmModel,
        func: ?*anyopaque,
        gx: u32,
        gy: u32,
        bx: u32,
        params: []?*anyopaque,
    ) !void {
        try HipApi.check(self.hip.hipModuleLaunchKernel(
            func,
            gx,
            gy,
            1,
            bx,
            1,
            1,
            0,
            self.stream,
            params.ptr,
            null,
        ));
    }

    fn launchLinear(
        self: *const GpuKlmModel,
        w_ptr: ?*anyopaque,
        x_ptr: ?*anyopaque,
        bias_ptr: ?*anyopaque,
        y_ptr: ?*anyopaque,
        m_rows: i32,
        k_cols: i32,
        b_size: i32,
        x_stride: i32,
        x_offset: i32,
        y_stride: i32,
        y_offset: i32,
    ) !void {
        var w = w_ptr;
        var x = x_ptr;
        var bias = bias_ptr;
        var y = y_ptr;
        var m = m_rows;
        var k = k_cols;
        var b = b_size;
        var xs = x_stride;
        var xo = x_offset;
        var ys = y_stride;
        var yo = y_offset;
        var params = [_]?*anyopaque{
            @ptrCast(&w),  @ptrCast(&x),  @ptrCast(&bias), @ptrCast(&y),
            @ptrCast(&m),  @ptrCast(&k),  @ptrCast(&b),    @ptrCast(&xs),
            @ptrCast(&xo), @ptrCast(&ys), @ptrCast(&yo),
        };
        const f = if (self.use_f32) self.fn_linear_f32 else self.fn_linear_f16;
        const gx: u32 = @intCast(@divTrunc(m_rows + 3, 4));
        const gy: u32 = @intCast(@divTrunc(b_size + 3, 4));
        try self.launch(f, gx, gy, 128, &params);
    }

    fn launchLoraAdd(
        self: *const GpuKlmModel,
        lora: *const GpuLora,
        x_ptr: ?*anyopaque,
        tmp_ptr: ?*anyopaque,
        y_ptr: ?*anyopaque,
        b_size: i32,
        x_stride: i32,
        y_stride: i32,
        y_offset: i32,
    ) !void {
        if (!self.adapter_enabled or lora.rank == 0) return;
        var a = lora.a;
        var x = x_ptr;
        var tmp = tmp_ptr;
        var r = lora.rank;
        var k = lora.cols;
        var xs = x_stride;
        var sc: f32 = KlmConfig.LORA_SCALING;
        var p_a = [_]?*anyopaque{
            @ptrCast(&a), @ptrCast(&x),  @ptrCast(&tmp), @ptrCast(&r),
            @ptrCast(&k), @ptrCast(&xs), @ptrCast(&sc),
        };
        try self.launch(self.fn_lora_a, @intCast(@divTrunc(r + 3, 4)), @intCast(b_size), 128, &p_a);

        var bmat = lora.b;
        var y = y_ptr;
        var m = lora.rows;
        var ys = y_stride;
        var yo = y_offset;
        var p_b = [_]?*anyopaque{
            @ptrCast(&bmat), @ptrCast(&tmp), @ptrCast(&y), @ptrCast(&m),
            @ptrCast(&r),    @ptrCast(&ys),  @ptrCast(&yo),
        };
        try self.launch(self.fn_lora_b_add, @intCast(@divTrunc(m + 127, 128)), @intCast(b_size), 128, &p_b);
    }

    fn buildMetaForSlot(self: *const GpuKlmModel, cache: *GpuKlmCache, slot: usize, tok_id: u32) !StepMeta {
        if (cache.pos[slot] >= cache.max_ctx) return error.ContextOverflow;
        const is_start = (cache.pos[slot] == 0) or (cache.has_prev1[slot] and cache.prev1[slot] == KlmConfig.EOS_ID);
        if (is_start) cache.doc_pos[slot] = 0;
        const own = cache.doc_pos[slot];

        const p1: u32 = if (cache.has_prev1[slot] and cache.prev1[slot] != KlmConfig.EOS_ID) cache.prev1[slot] else 0;
        const p2: u32 = if (cache.has_prev2[slot] and p1 != 0 and cache.prev2[slot] != KlmConfig.EOS_ID) cache.prev2[slot] else 0;
        var bi_row: u32 = 0;
        var tri_row: u32 = 0;
        if (tok_id < KlmConfig.ORIG_VOCAB and p1 < KlmConfig.ORIG_VOCAB) {
            const bi_key: i32 = @intCast(p1 * KlmConfig.VOCAB_ROWS + tok_id);
            bi_row = @intCast(lookupI32(self.bigram_keys, bi_key));
            if (p2 < KlmConfig.ORIG_VOCAB) {
                const tri_key: i64 = (@as(i64, p2) * KlmConfig.VOCAB_ROWS + @as(i64, p1)) * KlmConfig.VOCAB_ROWS + @as(i64, tok_id);
                tri_row = @intCast(lookupI64(self.trigram_keys, tri_key));
            }
        }

        const meta = StepMeta{
            .tok_id = tok_id,
            .bi_row = bi_row,
            .tri_row = tri_row,
            .pos = @intCast(cache.pos[slot]),
            .own = @intCast(own),
            .is_start = if (is_start) 1 else 0,
        };

        cache.prev2[slot] = cache.prev1[slot];
        cache.has_prev2[slot] = cache.has_prev1[slot];
        cache.prev1[slot] = tok_id;
        cache.has_prev1[slot] = true;
        cache.pos[slot] += 1;
        cache.doc_pos[slot] += 1;
        return meta;
    }

    fn enqueueForward(
        self: *const GpuKlmModel,
        cache: *GpuKlmCache,
        d_meta_ptr: ?*anyopaque,
        b_size: usize,
        compute_logits: bool,
        capture_taps: bool,
    ) !void {
        const bi: i32 = @intCast(b_size);
        const bu: u32 = @intCast(b_size);
        const adap_i: i32 = if (self.adapter_enabled) 1 else 0;
        const f32_i: i32 = if (self.use_f32) 1 else 0;

        // 1. Embed + Ngram -> src_vals[0..1], src_norm[0..1]
        {
            var meta = d_meta_ptr;
            var ef16 = self.d_embed_f16;
            var ef32 = self.d_embed_f32;
            var ee = self.d_extra_embed;
            var bw = self.d_bigram_w;
            var tw = self.d_trigram_w;
            var bp = self.d_bigram_proj;
            var tp = self.d_trigram_proj;
            var sv = cache.d_src_vals;
            var sn = cache.d_src_norm;
            var er = self.extra_embed_rows;
            var ad = adap_i;
            var uf = f32_i;
            var p = [_]?*anyopaque{
                @ptrCast(&meta), @ptrCast(&ef16), @ptrCast(&ef32), @ptrCast(&ee),
                @ptrCast(&bw),   @ptrCast(&tw),   @ptrCast(&bp),   @ptrCast(&tp),
                @ptrCast(&sv),   @ptrCast(&sn),   @ptrCast(&er),   @ptrCast(&ad),
                @ptrCast(&uf),
            };
            try self.launch(self.fn_embed_ngram, 1, bu, 256, &p);
        }

        var attn_idx: usize = 0;
        var gdn_idx: usize = 0;
        const max_ctx_i: i32 = @intCast(cache.max_ctx);

        for (0..KlmConfig.N_LAYERS) |i| {
            const blk = &self.blocks[i];

            // Mixer AttnRes + RMSNorm -> d_h_buf
            {
                var sv = cache.d_src_vals;
                var sn = cache.d_src_norm;
                var q = devOffset(self.d_attn_res_queries, (2 * i) * KlmConfig.D * 4);
                var partial: ?*anyopaque = null;
                var nw = blk.mixer_norm;
                var hout = cache.d_h_buf;
                var n_src: i32 = @intCast(2 + i);
                var p = [_]?*anyopaque{
                    @ptrCast(&sv), @ptrCast(&sn),   @ptrCast(&q), @ptrCast(&partial),
                    @ptrCast(&nw), @ptrCast(&hout), @ptrCast(&n_src),
                };
                try self.launch(self.fn_attn_res_mix, 1, bu, 256, &p);
            }

            switch (blk.mixer) {
                .attn => |*a| {
                    // Packed Q/K/V/Gate projection [1536, 512]
                    try self.launchLinear(a.in_proj, cache.d_h_buf, null, cache.d_in_buf, 1536, 512, bi, 512, 0, 1536, 0);
                    if (self.adapter_enabled) {
                        try self.launchLoraAdd(&a.q_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 1536, 0);
                        try self.launchLoraAdd(&a.k_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 1536, 512);
                        try self.launchLoraAdd(&a.v_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 1536, 768);
                    }

                    // GQA KV Prep
                    {
                        var meta = d_meta_ptr;
                        var ib = cache.d_in_buf;
                        var kn = a.k_norm;
                        var vm = a.value_mix;
                        var rf = self.d_rope_freqs;
                        var rm = self.rope_mscale;
                        var vf = cache.d_v_first;
                        var kk16: ?*anyopaque = if (self.use_f32) null else cache.kv_keys[attn_idx];
                        var kv16: ?*anyopaque = if (self.use_f32) null else cache.kv_vals[attn_idx];
                        var kk32: ?*anyopaque = if (self.use_f32) cache.kv_keys[attn_idx] else null;
                        var kv32: ?*anyopaque = if (self.use_f32) cache.kv_vals[attn_idx] else null;
                        var mc = max_ctx_i;
                        var is_first: i32 = if (attn_idx == 0) 1 else 0;
                        var uf = f32_i;
                        var p = [_]?*anyopaque{
                            @ptrCast(&meta), @ptrCast(&ib),   @ptrCast(&kn),   @ptrCast(&vm),
                            @ptrCast(&rf),   @ptrCast(&rm),   @ptrCast(&vf),   @ptrCast(&kk16),
                            @ptrCast(&kv16), @ptrCast(&kk32), @ptrCast(&kv32), @ptrCast(&mc),
                            @ptrCast(&is_first), @ptrCast(&uf),
                        };
                        try self.launch(self.fn_gqa_kv_prep, 4, bu, 64, &p);
                    }

                    // GQA Attention + Gate -> d_mixer_cat
                    {
                        var meta = d_meta_ptr;
                        var ib = cache.d_in_buf;
                        var qn = a.q_norm;
                        var rf = self.d_rope_freqs;
                        var rm = self.rope_mscale;
                        var kk16: ?*anyopaque = if (self.use_f32) null else cache.kv_keys[attn_idx];
                        var kv16: ?*anyopaque = if (self.use_f32) null else cache.kv_vals[attn_idx];
                        var kk32: ?*anyopaque = if (self.use_f32) cache.kv_keys[attn_idx] else null;
                        var kv32: ?*anyopaque = if (self.use_f32) cache.kv_vals[attn_idx] else null;
                        var cat = cache.d_mixer_cat;
                        var mc = max_ctx_i;
                        var uf = f32_i;
                        var p = [_]?*anyopaque{
                            @ptrCast(&meta), @ptrCast(&ib),   @ptrCast(&qn),   @ptrCast(&rf),
                            @ptrCast(&rm),   @ptrCast(&kk16), @ptrCast(&kv16), @ptrCast(&kk32),
                            @ptrCast(&kv32), @ptrCast(&cat),  @ptrCast(&mc),   @ptrCast(&uf),
                        };
                        try self.launch(self.fn_gqa_attn, 8, bu, 256, &p);
                    }

                    // Output projection -> d_mixer_out
                    try self.launchLinear(a.o_proj, cache.d_mixer_cat, null, cache.d_mixer_out, 512, 512, bi, 512, 0, 512, 0);
                    if (self.adapter_enabled) {
                        try self.launchLoraAdd(&a.o_lora, cache.d_mixer_cat, cache.d_lora_tmp, cache.d_mixer_out, bi, 512, 512, 0);
                    }
                    attn_idx += 1;
                },
                .gdn => |*g| {
                    // Packed q,k,v,b,w,f0,g0 [2816, 512]
                    try self.launchLinear(g.in_proj, cache.d_h_buf, null, cache.d_in_buf, 2816, 512, bi, 512, 0, 2816, 0);
                    if (self.adapter_enabled) {
                        try self.launchLoraAdd(&g.q_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 2816, 0);
                        try self.launchLoraAdd(&g.k_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 2816, 512);
                        try self.launchLoraAdd(&g.v_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 2816, 1024);
                    }
                    // f1 [512, 128] & g1 [512, 128] + bias
                    try self.launchLinear(g.f_proj_1, cache.d_in_buf, null, cache.d_f_pre, 512, 128, bi, 2816, 2560, 512, 0);
                    try self.launchLinear(g.g_proj_1, cache.d_in_buf, g.g_proj_1_bias, cache.d_g_pre, 512, 128, bi, 2816, 2688, 512, 0);

                    // Fused GDN-2 Recurrent Step -> d_mixer_cat
                    {
                        var meta = d_meta_ptr;
                        var ib = cache.d_in_buf;
                        var fp = cache.d_f_pre;
                        var gp = cache.d_g_pre;
                        var qc = g.q_conv;
                        var kc = g.k_conv;
                        var vc = g.v_conv;
                        var al = g.a_log;
                        var dt = g.dt_bias;
                        var on = g.o_norm;
                        var gw = cache.gdn_win[gdn_idx];
                        var gs = cache.gdn_state[gdn_idx];
                        var cat = cache.d_mixer_cat;
                        var p = [_]?*anyopaque{
                            @ptrCast(&meta), @ptrCast(&ib), @ptrCast(&fp), @ptrCast(&gp),
                            @ptrCast(&qc),   @ptrCast(&kc), @ptrCast(&vc), @ptrCast(&al),
                            @ptrCast(&dt),   @ptrCast(&on), @ptrCast(&gw), @ptrCast(&gs),
                            @ptrCast(&cat),
                        };
                        try self.launch(self.fn_gdn2_step, 4, bu, 128, &p);
                    }

                    // Output projection -> d_mixer_out
                    try self.launchLinear(g.o_proj, cache.d_mixer_cat, null, cache.d_mixer_out, 512, 512, bi, 512, 0, 512, 0);
                    if (self.adapter_enabled) {
                        try self.launchLoraAdd(&g.o_lora, cache.d_mixer_cat, cache.d_lora_tmp, cache.d_mixer_out, bi, 512, 512, 0);
                    }
                    gdn_idx += 1;
                },
            }

            // FFN AttnRes (with mixer_out as partial!) + RMSNorm -> d_h_buf
            {
                var sv = cache.d_src_vals;
                var sn = cache.d_src_norm;
                var q = devOffset(self.d_attn_res_queries, (2 * i + 1) * KlmConfig.D * 4);
                var partial = cache.d_mixer_out;
                var nw = blk.ffn_norm;
                var hout = cache.d_h_buf;
                var n_src: i32 = @intCast(2 + i);
                var p = [_]?*anyopaque{
                    @ptrCast(&sv), @ptrCast(&sn),   @ptrCast(&q), @ptrCast(&partial),
                    @ptrCast(&nw), @ptrCast(&hout), @ptrCast(&n_src),
                };
                try self.launch(self.fn_attn_res_mix, 1, bu, 256, &p);
            }

            // Packed FFN Gate+Up [2816, 512] + optional LoRA + SwiGLU -> d_ffn_mid
            try self.launchLinear(blk.ffn_gate_up, cache.d_h_buf, null, cache.d_in_buf, 2816, 512, bi, 512, 0, 2816, 0);
            if (self.adapter_enabled) {
                try self.launchLoraAdd(&blk.ffn_gate_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 2816, 0);
                try self.launchLoraAdd(&blk.ffn_up_lora, cache.d_h_buf, cache.d_lora_tmp, cache.d_in_buf, bi, 512, 2816, 1408);
            }
            {
                var gu = cache.d_in_buf;
                var mid = cache.d_ffn_mid;
                var b_i = bi;
                var p = [_]?*anyopaque{ @ptrCast(&gu), @ptrCast(&mid), @ptrCast(&b_i) };
                try self.launch(self.fn_swiglu, (KlmConfig.INTERMEDIATE + 255) / 256, bu, 256, &p);
            }

            // FFN Down [512, 1408] + optional LoRA -> d_ffn_out
            try self.launchLinear(blk.ffn_down, cache.d_ffn_mid, null, cache.d_ffn_out, 512, 1408, bi, 1408, 0, 512, 0);
            if (self.adapter_enabled) {
                try self.launchLoraAdd(&blk.ffn_down_lora, cache.d_ffn_mid, cache.d_lora_tmp, cache.d_ffn_out, bi, 1408, 512, 0);
            }

            // Capture TRIAD / Verifier tap at block 15 across ALL active batch slots!
            if (capture_taps and i == 15) {
                try HipApi.check(self.hip.hipMemcpyAsync(cache.d_b15_ffn, cache.d_ffn_out, b_size * KlmConfig.D * 4, HIP_MEMCPY_D2D, self.stream));
            }

            // AddSource (mixer_out + ffn_out) -> src_vals[2+i], src_norm[2+i]
            {
                var mo = cache.d_mixer_out;
                var fo = cache.d_ffn_out;
                var sv = cache.d_src_vals;
                var sn = cache.d_src_norm;
                var slot_i: i32 = @intCast(2 + i);
                var p = [_]?*anyopaque{
                    @ptrCast(&mo), @ptrCast(&fo), @ptrCast(&sv), @ptrCast(&sn), @ptrCast(&slot_i),
                };
                try self.launch(self.fn_add_source, 1, bu, 256, &p);
            }
        }

        if (!compute_logits) return;

        // Final AttnRes readout + RMSNorm -> d_h_buf
        {
            var sv = cache.d_src_vals;
            var sn = cache.d_src_norm;
            var q = devOffset(self.d_attn_res_queries, (KlmConfig.N_CONSUMERS - 1) * KlmConfig.D * 4);
            var partial: ?*anyopaque = null;
            var nw = self.d_final_norm;
            var hout = cache.d_h_buf;
            var n_src: i32 = KlmConfig.ATTN_RES_CAP;
            var p = [_]?*anyopaque{
                @ptrCast(&sv), @ptrCast(&sn),   @ptrCast(&q), @ptrCast(&partial),
                @ptrCast(&nw), @ptrCast(&hout), @ptrCast(&n_src),
            };
            try self.launch(self.fn_attn_res_mix, 1, bu, 256, &p);
        }

        // Tied LM Head -> d_logits[B, 4160]
        {
            var ef16 = self.d_embed_f16;
            var ef32 = self.d_embed_f32;
            var ee = self.d_extra_embed;
            var hin = cache.d_h_buf;
            var lgt = cache.d_logits;
            var er = self.extra_embed_rows;
            var ad = adap_i;
            var uf = f32_i;
            var b_i = bi;
            var p = [_]?*anyopaque{
                @ptrCast(&ef16), @ptrCast(&ef32), @ptrCast(&ee), @ptrCast(&hin),
                @ptrCast(&lgt),  @ptrCast(&er),   @ptrCast(&ad), @ptrCast(&uf),
                @ptrCast(&b_i),
            };
            const gx: u32 = (KlmConfig.VOCAB_ROWS + 3) / 4;
            const gy: u32 = @intCast(@divTrunc(bi + 3, 4));
            try self.launch(self.fn_lm_head, gx, gy, 128, &p);
        }
    }

    /// Execute one B=1 token step on GPU and return logits `[4160]f32` (optionally copying TRIAD taps).
    pub fn step(self: *GpuKlmModel, cache: *GpuKlmCache, tok_id: u32) ![]const f32 {
        return try self.stepWithTaps(cache, tok_id, false);
    }

    pub fn stepWithTaps(self: *GpuKlmModel, cache: *GpuKlmCache, tok_id: u32, capture_taps: bool) ![]const f32 {
        const meta = try self.buildMetaForSlot(cache, 0, tok_id);
        try HipApi.check(self.hip.hipMemcpyAsync(cache.d_meta, &meta, @sizeOf(StepMeta), HIP_MEMCPY_H2D, self.stream));
        try self.enqueueForward(cache, cache.d_meta, 1, true, capture_taps);

        try HipApi.check(self.hip.hipMemcpyAsync(
            self.logits_host.ptr,
            cache.d_logits,
            KlmConfig.VOCAB_ROWS * 4,
            HIP_MEMCPY_D2H,
            self.stream,
        ));
        if (capture_taps) {
            try HipApi.check(self.hip.hipMemcpyAsync(&self.last_b15_ffn, cache.d_b15_ffn, KlmConfig.D * 4, HIP_MEMCPY_D2H, self.stream));
            try HipApi.check(self.hip.hipMemcpyAsync(&self.last_b23_ffn, cache.d_ffn_out, KlmConfig.D * 4, HIP_MEMCPY_D2H, self.stream));
        }
        try HipApi.check(self.hip.hipStreamSynchronize(self.stream));
        return self.logits_host[0..KlmConfig.VOCAB_ROWS];
    }

    /// Fast asynchronous prompt prefill on GPU: queues all `L` tokens with ZERO intermediate host syncs
    /// and skips LM-head matmul on tokens `0..L-2`, returning final logits `[4160]f32`!
    pub fn prefill(self: *GpuKlmModel, cache: *GpuKlmCache, prompt_ids: []const u32) ![]const f32 {
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        const L = prompt_ids.len;
        if (cache.pos[0] + L > cache.max_ctx) return error.ContextOverflow;

        const metas = try self.allocator.alloc(StepMeta, L);
        defer self.allocator.free(metas);
        for (prompt_ids, 0..) |tid, t| {
            metas[t] = try self.buildMetaForSlot(cache, 0, tid);
        }
        try HipApi.check(self.hip.hipMemcpyAsync(
            cache.d_meta,
            metas.ptr,
            L * @sizeOf(StepMeta),
            HIP_MEMCPY_H2D,
            self.stream,
        ));
        for (0..L) |t| {
            const is_last = (t + 1 == L);
            const m_ptr = devOffset(cache.d_meta, t * @sizeOf(StepMeta));
            try self.enqueueForward(cache, m_ptr, 1, is_last, false);
        }
        try HipApi.check(self.hip.hipMemcpyAsync(
            self.logits_host.ptr,
            cache.d_logits,
            KlmConfig.VOCAB_ROWS * 4,
            HIP_MEMCPY_D2H,
            self.stream,
        ));
        try HipApi.check(self.hip.hipStreamSynchronize(self.stream));
        return self.logits_host[0..KlmConfig.VOCAB_ROWS];
    }

    /// Parallel batched GPU decode (`B = tok_ids.len <= cache.batch_size`) for Best-of-N search!
    /// Returns flat slice `[B * VOCAB_ROWS]f32` where slot `b` logits are `[b*4160 .. (b+1)*4160]`.
    pub fn stepBatch(self: *GpuKlmModel, cache: *GpuKlmCache, tok_ids: []const u32) ![]const f32 {
        return try self.stepBatchWithTaps(cache, tok_ids, false);
    }

    /// Parallel batched GPU decode that also reads back `[b15_ffn, b23_ffn]` (`B * 512` each) for zero-FLOP ORM verification!
    pub fn stepBatchWithTaps(self: *GpuKlmModel, cache: *GpuKlmCache, tok_ids: []const u32, capture_taps: bool) ![]const f32 {
        const B = tok_ids.len;
        if (B == 0 or B > cache.batch_size) return error.InvalidBatchSize;
        var metas: [MAX_BATCH]StepMeta = undefined;
        for (0..B) |b| {
            metas[b] = try self.buildMetaForSlot(cache, b, tok_ids[b]);
        }
        try HipApi.check(self.hip.hipMemcpyAsync(
            cache.d_meta,
            &metas,
            B * @sizeOf(StepMeta),
            HIP_MEMCPY_H2D,
            self.stream,
        ));
        try self.enqueueForward(cache, cache.d_meta, B, true, capture_taps);
        try HipApi.check(self.hip.hipMemcpyAsync(
            self.logits_host.ptr,
            cache.d_logits,
            B * KlmConfig.VOCAB_ROWS * 4,
            HIP_MEMCPY_D2H,
            self.stream,
        ));
        if (capture_taps) {
            try HipApi.check(self.hip.hipMemcpyAsync(self.b15_host.ptr, cache.d_b15_ffn, B * KlmConfig.D * 4, HIP_MEMCPY_D2H, self.stream));
            try HipApi.check(self.hip.hipMemcpyAsync(self.b23_host.ptr, cache.d_ffn_out, B * KlmConfig.D * 4, HIP_MEMCPY_D2H, self.stream));
        }
        try HipApi.check(self.hip.hipStreamSynchronize(self.stream));
        return self.logits_host[0 .. B * KlmConfig.VOCAB_ROWS];
    }
};

fn getFn(hip: *const HipApi, module: ?*anyopaque, name: [*:0]const u8) !?*anyopaque {
    var f: ?*anyopaque = null;
    try HipApi.check(hip.hipModuleGetFunction(&f, module, name));
    return f;
}

fn lookupI32(keys: []const i32, query: i32) usize {
    var lo: usize = 0;
    var hi: usize = keys.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (keys[mid] < query) lo = mid + 1 else hi = mid;
    }
    return if (lo < keys.len and keys[lo] == query) lo + 1 else 0;
}

fn lookupI64(keys: []const i64, query: i64) usize {
    var lo: usize = 0;
    var hi: usize = keys.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (keys[mid] < query) lo = mid + 1 else hi = mid;
    }
    return if (lo < keys.len and keys[lo] == query) lo + 1 else 0;
}

/// Fast stochastic temperature + top-p nucleus sampler for Best-of-N search (zero heap allocs!).
pub fn sampleTopP(logits: []const f32, temp: f32, top_p: f32, rng: std.Random) u32 {
    if (temp <= 1e-4) return klm.KlmModel.argmax(logits);
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (std.math.isFinite(v) and v > max_v) max_v = v;
    }
    // Keep top-64 candidates (covers >99.99% mass on 4140 vocab with O(V) single pass!)
    const K: usize = 64;
    var cand_id: [K]u32 = @splat(0);
    var cand_val: [K]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |v, idx| {
        if (!std.math.isFinite(v)) continue;
        if (v > cand_val[K - 1]) {
            var pos: usize = K - 1;
            while (pos > 0 and v > cand_val[pos - 1]) : (pos -= 1) {
                cand_val[pos] = cand_val[pos - 1];
                cand_id[pos] = cand_id[pos - 1];
            }
            cand_val[pos] = v;
            cand_id[pos] = @intCast(idx);
        }
    }
    var probs: [K]f32 = undefined;
    var sum_p: f32 = 0.0;
    const inv_t = 1.0 / temp;
    for (0..K) |k| {
        if (!std.math.isFinite(cand_val[k])) {
            probs[k] = 0.0;
            continue;
        }
        const p = @exp((cand_val[k] - max_v) * inv_t);
        probs[k] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return cand_id[0];
    // Apply top-p cutoff
    var cut_sum: f32 = 0.0;
    var cut_k: usize = K;
    const thresh = sum_p * std.math.clamp(top_p, 0.05, 1.0);
    for (0..K) |k| {
        cut_sum += probs[k];
        if (cut_sum >= thresh) {
            cut_k = k + 1;
            break;
        }
    }
    var r = rng.float(f32) * cut_sum;
    for (0..cut_k) |k| {
        r -= probs[k];
        if (r <= 0.0) return cand_id[k];
    }
    return cand_id[0];
}

test "StepMeta ABI size is 24 bytes" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(StepMeta));
}

test "sampleTopP respects greedy and stochastic modes" {
    var logits: [16]f32 = @splat(-10.0);
    logits[7] = 5.0;
    logits[3] = 4.5;
    var prng = std.Random.DefaultPrng.init(42);
    try std.testing.expectEqual(@as(u32, 7), sampleTopP(&logits, 0.0, 0.9, prng.random()));
    const s = sampleTopP(&logits, 0.8, 0.95, prng.random());
    try std.testing.expect(s == 7 or s == 3);
}
