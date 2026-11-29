//! Native Zig TRIAD Epistemic Sensor (PCA-Residual k=256 + Prompt-NLL + RFF-GP M=256 + Entropy).
//! Zero extra FLOPs on KLM-1.6: reads `last_b15_ffn` and `last_b23_ffn` directly during Pass-1!

const std = @import("std");
const Io = std.Io;
const Safetensors = @import("safetensors").Safetensors;
const klm = @import("klm");
const hip_gpu = @import("hip_gpu");

pub const FEAT_DIM: usize = klm.KlmConfig.D * 2; // 1024 = [block_15.ffn || block_23.ffn]
pub const PCA_K: usize = 256;
pub const RFF_M: usize = 256;

pub const TriadResult = struct {
    triad_score: f32,
    alarm: u8,
    entropy: f32,
    h_high: bool,
    pca_val: f32,
    nll_val: f32,
    rff_val: f32,
    nk_uncert: f32 = 0.0, // Horizon C: smooth Bayesian 1/(N_k + 1) Engram visit-count uncertainty
    // Writing Solid Code Pass-1 `/debug` diagnostics (per-channel z-scores + top-3 surprise token positions)
    z_pca: f32 = 0.0,
    z_nll: f32 = 0.0,
    z_rff: f32 = 0.0,
    triad_thr: f32 = 0.0,
    top_nll_pos: [3]usize = .{ 0, 0, 0 },
    top_nll_val: [3]f32 = .{ 0.0, 0.0, 0.0 },
    top_nll_count: usize = 0,
    // Zero-extra-FLOP Pass-1 hidden taps `[b15 || b23]` exposed for Pre-Execution Humility Probe!
    last_b15: [klm.KlmConfig.D]f32 = @splat(0.0),
    last_b23: [klm.KlmConfig.D]f32 = @splat(0.0),

    pub fn hBucket(self: TriadResult) []const u8 {
        return if (self.h_high) "HIGH" else "LOW";
    }

    pub fn humilityStats(self: TriadResult, prompt_len: usize) [6]f32 {
        const len_f: f32 = @floatFromInt(@max(prompt_len, 1));
        return .{
            std.math.clamp(self.z_pca, -10.0, 10.0) / 5.0,
            std.math.clamp(self.z_nll, -10.0, 10.0) / 5.0,
            std.math.clamp(self.z_rff, -10.0, 10.0) / 5.0,
            std.math.clamp(self.entropy, 0.0, 10.0) / 5.0,
            std.math.clamp(self.nk_uncert, 0.0, 1.0),
            @log(len_f) / 6.0,
        };
    }
};

pub const TriadSensor = struct {
    st: Safetensors,
    nk_st: ?Safetensors = null,
    nk_bigram_counts: ?[]const i32 = null, // [125001]
    nk_trigram_counts: ?[]const i32 = null, // [38001]
    pca_mean: []const f32, // [1024]
    pca_std: []const f32, // [1024]
    pca_basis_t: []const f32, // [256, 1024]
    rff_mean: []const f32, // [1024]
    rff_std: []const f32, // [1024]
    rff_w: []const f32, // [256, 1024]
    rff_b: []const f32, // [256]
    rff_cov: []const f32, // [256, 256]
    rff_lengthscale: f32,
    pca_med: f32,
    pca_iqr: f32,
    nll_med: f32,
    nll_iqr: f32,
    rff_med: f32,
    rff_iqr: f32,
    triad_thr: f32,
    q2_entropy_cutoff: f32,

    pub fn load(allocator: std.mem.Allocator, io: Io, path: []const u8) !TriadSensor {
        var st = try Safetensors.load(allocator, io, path);
        errdefer st.deinit();

        const sc = try st.getF32("scalars");
        if (sc.len < 9) return error.InvalidTriadScalars;

        return .{
            .st = st,
            .pca_mean = try st.getF32("pca_mean"),
            .pca_std = try st.getF32("pca_std"),
            .pca_basis_t = try st.getF32("pca_basis_t"),
            .rff_mean = try st.getF32("rff_mean"),
            .rff_std = try st.getF32("rff_std"),
            .rff_w = try st.getF32("rff_w"),
            .rff_b = try st.getF32("rff_b"),
            .rff_cov = try st.getF32("rff_cov"),
            .rff_lengthscale = @max(sc[0], 1e-4),
            .pca_med = sc[1],
            .pca_iqr = sc[2],
            .nll_med = sc[3],
            .nll_iqr = sc[4],
            .rff_med = sc[5],
            .rff_iqr = sc[6],
            .triad_thr = sc[7],
            .q2_entropy_cutoff = sc[8],
        };
    }

    pub fn loadEngramNk(self: *TriadSensor, allocator: std.mem.Allocator, io: Io, path: []const u8) !void {
        var nk = try Safetensors.load(allocator, io, path);
        errdefer nk.deinit();
        self.nk_bigram_counts = try nk.getI32("bigram_counts");
        self.nk_trigram_counts = try nk.getI32("trigram_counts");
        self.nk_st = nk;
    }

    pub fn deinit(self: *TriadSensor) void {
        if (self.nk_st) |*nk| nk.deinit();
        self.st.deinit();
    }

    /// Horizon C: exact smooth Bayesian `mean(1 / (N_k + 1.0))` over prompt n-grams (`652 KB` sidecar).
    pub fn computeNkUncertainty(self: *const TriadSensor, model: *const klm.KlmModel, prompt_ids: []const u32) f32 {
        return self.computeNkUncertaintyKeys(model.bigram_keys, model.trigram_keys, prompt_ids);
    }

    pub fn computeNkUncertaintyKeys(
        self: *const TriadSensor,
        bigram_keys: []const i32,
        trigram_keys: []const i64,
        prompt_ids: []const u32,
    ) f32 {
        const bi_c = self.nk_bigram_counts orelse return 0.0;
        const tri_c = self.nk_trigram_counts orelse return 0.0;
        if (prompt_ids.len < 2) return 1.0;

        const stride: i64 = klm.KlmConfig.VOCAB_ROWS;
        var prev1: i64 = 0;
        var prev2: i64 = 0;
        var has1 = false;
        var has2 = false;
        var sum_u: f64 = 0.0;
        var cnt: usize = 0;

        for (prompt_ids) |tid| {
            if (tid == klm.KlmConfig.EOS_ID or tid >= klm.KlmConfig.ORIG_VOCAB) {
                prev1 = 0;
                prev2 = 0;
                has1 = false;
                has2 = false;
                continue;
            }
            const t: i64 = @intCast(tid);
            if (has1) {
                const bk: i32 = @intCast(prev1 * stride + t);
                const idx = bsearchI32(bigram_keys, bk);
                const nk: f64 = if (idx > 0 and idx < bi_c.len) @floatFromInt(@max(bi_c[idx], 0)) else 0.0;
                sum_u += 1.0 / (nk + 1.0);
                cnt += 1;
            }
            if (has2) {
                const tk: i64 = (prev2 * stride + prev1) * stride + t;
                const idx = bsearchI64(trigram_keys, tk);
                const nk: f64 = if (idx > 0 and idx < tri_c.len) @floatFromInt(@max(tri_c[idx], 0)) else 0.0;
                sum_u += 1.0 / (nk + 1.0);
                cnt += 1;
            }
            prev2 = prev1;
            has2 = has1;
            prev1 = t;
            has1 = true;
        }
        if (cnt == 0) return 1.0;
        return @floatCast(sum_u / @as(f64, @floatFromInt(cnt)));
    }

    /// Exact orthogonal PCA residual energy `||z - P P^T z||^2 = ||z||^2 - ||P^T z||^2`.
    pub fn tokenPcaResidual(self: *const TriadSensor, h: *const [FEAT_DIM]f32) f32 {
        var z: [FEAT_DIM]f32 = undefined;
        for (0..FEAT_DIM) |i| {
            z[i] = (h[i] - self.pca_mean[i]) / self.pca_std[i];
        }
        const z_norm2 = klm.dotF32(&z, &z);
        var proj_norm2: f32 = 0.0;
        for (0..PCA_K) |k| {
            const c = klm.dotF32(self.pca_basis_t[k * FEAT_DIM .. (k + 1) * FEAT_DIM], &z);
            proj_norm2 += c * c;
        }
        return @max(0.0, z_norm2 - proj_norm2);
    }

    /// Exact RFF-GP epistemic variance `psi^T Sigma psi`.
    pub fn rffEpistemicVar(self: *const TriadSensor, h: *const [FEAT_DIM]f32) f32 {
        var z: [FEAT_DIM]f32 = undefined;
        const inv_ls = 1.0 / self.rff_lengthscale;
        for (0..FEAT_DIM) |i| {
            z[i] = ((h[i] - self.rff_mean[i]) / self.rff_std[i]) * inv_ls;
        }
        const scale = @sqrt(2.0 / @as(f32, @floatFromInt(RFF_M)));
        var psi: [RFF_M]f32 = undefined;
        for (0..RFF_M) |m| {
            const p = klm.dotF32(self.rff_w[m * FEAT_DIM .. (m + 1) * FEAT_DIM], &z) + self.rff_b[m];
            psi[m] = scale * @cos(p);
        }
        var total: f32 = 0.0;
        for (0..RFF_M) |m| {
            const cov_psi = klm.dotF32(self.rff_cov[m * RFF_M .. (m + 1) * RFF_M], &psi);
            total += cov_psi * psi[m];
        }
        return @max(total, 1e-6);
    }

    /// Execute Pass-1 stock `KLM-1.6` forward on `prompt_ids` and compute exact live TRIAD telemetry!
    pub fn sense(
        self: *const TriadSensor,
        allocator: std.mem.Allocator,
        model: *klm.KlmModel,
        cache: *klm.KlmCache,
        prompt_ids: []const u32,
    ) !TriadResult {
        const saved_adapter = model.adapter_enabled;
        model.adapter_enabled = false;
        defer model.adapter_enabled = saved_adapter;

        cache.reset();
        const L = prompt_ids.len;
        if (L == 0) return error.EmptyPrompt;

        var pca_vals = try allocator.alloc(f32, L);
        defer allocator.free(pca_vals);
        var nll_vals = try allocator.alloc(f32, if (L > 1) L - 1 else 1);
        defer allocator.free(nll_vals);

        var last_h: [FEAT_DIM]f32 = undefined;
        var prev_logits: [klm.KlmConfig.ORIG_VOCAB]f32 = undefined;
        var last_logits_slice: []const f32 = &.{};

        for (prompt_ids, 0..) |tid, t| {
            if (t >= 1) {
                nll_vals[t - 1] = tokenNll(&prev_logits, tid);
            }
            last_logits_slice = try model.step(cache, tid);
            @memcpy(&prev_logits, last_logits_slice[0..klm.KlmConfig.ORIG_VOCAB]);

            @memcpy(last_h[0..klm.KlmConfig.D], &model.last_b15_ffn);
            @memcpy(last_h[klm.KlmConfig.D..FEAT_DIM], &model.last_b23_ffn);
            pca_vals[t] = self.tokenPcaResidual(&last_h);
        }

        return self.finalizeTriad(pca_vals, nll_vals, L, &last_h, last_logits_slice, model.bigram_keys, model.trigram_keys, prompt_ids);
    }

    /// Execute Pass-1 stock `KLM-1.6` forward on RX 7900 XTX GPU (`adapter_enabled = false`) and compute exact TRIAD!
    pub fn senseGpu(
        self: *const TriadSensor,
        allocator: std.mem.Allocator,
        gpu: *hip_gpu.GpuKlmModel,
        cache: *hip_gpu.GpuKlmCache,
        prompt_ids: []const u32,
    ) !TriadResult {
        const saved_adapter = gpu.adapter_enabled;
        gpu.adapter_enabled = false;
        defer gpu.adapter_enabled = saved_adapter;

        try cache.reset(gpu);
        const L = prompt_ids.len;
        if (L == 0) return error.EmptyPrompt;

        var pca_vals = try allocator.alloc(f32, L);
        defer allocator.free(pca_vals);
        var nll_vals = try allocator.alloc(f32, if (L > 1) L - 1 else 1);
        defer allocator.free(nll_vals);

        var last_h: [FEAT_DIM]f32 = undefined;
        var prev_logits: [klm.KlmConfig.ORIG_VOCAB]f32 = undefined;
        var last_logits_slice: []const f32 = &.{};

        for (prompt_ids, 0..) |tid, t| {
            if (t >= 1) {
                nll_vals[t - 1] = tokenNll(&prev_logits, tid);
            }
            last_logits_slice = try gpu.stepWithTaps(cache, tid, true);
            @memcpy(&prev_logits, last_logits_slice[0..klm.KlmConfig.ORIG_VOCAB]);

            @memcpy(last_h[0..klm.KlmConfig.D], &gpu.last_b15_ffn);
            @memcpy(last_h[klm.KlmConfig.D..FEAT_DIM], &gpu.last_b23_ffn);
            pca_vals[t] = self.tokenPcaResidual(&last_h);
        }

        return self.finalizeTriad(pca_vals, nll_vals, L, &last_h, last_logits_slice, gpu.bigram_keys, gpu.trigram_keys, prompt_ids);
    }

    fn finalizeTriad(
        self: *const TriadSensor,
        pca_vals: []const f32,
        nll_vals: []const f32,
        L: usize,
        last_h: *const [FEAT_DIM]f32,
        last_logits_slice: []const f32,
        bigram_keys: []const i32,
        trigram_keys: []const i64,
        prompt_ids: []const u32,
    ) TriadResult {
        // Top-3 PCA residual skipping first 2 tokens (matches ManifoldSubspaceHead.sequence_top_k_residual)
        const pca_slice = if (L > 3) pca_vals[2..L] else pca_vals[L - 1 .. L];
        const pca_val = topKMean(pca_slice, 3);

        // Top-3 Prompt-NLL skipping first transition when len > 2 (matches LiveTriadSensor.sense)
        var nll_val: f32 = 0.0;
        var top_pos: [3]usize = .{ 0, 0, 0 };
        var top_val: [3]f32 = .{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
        var top_cnt: usize = 0;
        if (L > 2) {
            const nll_all = nll_vals[0 .. L - 1];
            const start_off: usize = if (nll_all.len > 2) 1 else 0;
            const sub = nll_all[start_off..];
            nll_val = topKMean(sub, 3);
            top_cnt = @min(3, sub.len);
            for (sub, 0..) |v, si| {
                const tok_idx = si + start_off + 1;
                for (0..top_cnt) |slot| {
                    if (v > top_val[slot]) {
                        var j = top_cnt - 1;
                        while (j > slot) : (j -= 1) {
                            top_val[j] = top_val[j - 1];
                            top_pos[j] = top_pos[j - 1];
                        }
                        top_val[slot] = v;
                        top_pos[slot] = tok_idx;
                        break;
                    }
                }
            }
        }

        const rff_val = self.rffEpistemicVar(last_h);
        const ent = softmaxEntropy(last_logits_slice[0..klm.KlmConfig.ORIG_VOCAB]);

        const z_pca = (pca_val - self.pca_med) / self.pca_iqr;
        const z_nll = (nll_val - self.nll_med) / self.nll_iqr;
        const z_rff = (rff_val - self.rff_med) / self.rff_iqr;
        const score = z_pca + z_nll + z_rff;
        const nk_u = self.computeNkUncertaintyKeys(bigram_keys, trigram_keys, prompt_ids);

        var res = TriadResult{
            .triad_score = score,
            .alarm = if (score > self.triad_thr) 1 else 0,
            .entropy = ent,
            .h_high = ent >= self.q2_entropy_cutoff,
            .pca_val = pca_val,
            .nll_val = nll_val,
            .rff_val = rff_val,
            .nk_uncert = nk_u,
            .z_pca = z_pca,
            .z_nll = z_nll,
            .z_rff = z_rff,
            .triad_thr = self.triad_thr,
            .top_nll_pos = top_pos,
            .top_nll_val = top_val,
            .top_nll_count = top_cnt,
        };
        @memcpy(&res.last_b15, last_h[0..klm.KlmConfig.D]);
        @memcpy(&res.last_b23, last_h[klm.KlmConfig.D..FEAT_DIM]);
        return res;
    }
};

fn bsearchI32(keys: []const i32, target: i32) usize {
    var lo: usize = 0;
    var hi: usize = keys.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (keys[mid] < target) lo = mid + 1 else hi = mid;
    }
    return if (lo < keys.len and keys[lo] == target) lo + 1 else 0;
}

fn bsearchI64(keys: []const i64, target: i64) usize {
    var lo: usize = 0;
    var hi: usize = keys.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (keys[mid] < target) lo = mid + 1 else hi = mid;
    }
    return if (lo < keys.len and keys[lo] == target) lo + 1 else 0;
}

fn tokenNll(logits: []const f32, target: u32) f32 {
    if (target >= logits.len) return 20.0;
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (v > max_v) max_v = v;
    }
    var sum_e: f64 = 0.0;
    for (logits) |v| {
        sum_e += @exp(@as(f64, v - max_v));
    }
    const log_z = @as(f64, max_v) + @log(sum_e);
    return @floatCast(log_z - @as(f64, logits[target]));
}

fn softmaxEntropy(logits: []const f32) f32 {
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (v > max_v) max_v = v;
    }
    var sum_e: f64 = 0.0;
    for (logits) |v| {
        sum_e += @exp(@as(f64, v - max_v));
    }
    const log_z = @as(f64, max_v) + @log(sum_e);
    var h: f64 = 0.0;
    for (logits) |v| {
        const lp = @as(f64, v) - log_z;
        const p = @exp(lp);
        if (p > 0.0) h -= p * lp;
    }
    return @floatCast(h);
}

fn topKMean(vals: []const f32, k: usize) f32 {
    var top: [8]f32 = @splat(-std.math.inf(f32));
    const actual_k = @min(k, @min(vals.len, top.len));
    if (actual_k == 0) return 0.0;
    for (vals) |v| {
        for (0..actual_k) |i| {
            if (v > top[i]) {
                var j = actual_k - 1;
                while (j > i) : (j -= 1) top[j] = top[j - 1];
                top[i] = v;
                break;
            }
        }
    }
    var s: f32 = 0.0;
    for (0..actual_k) |i| s += top[i];
    return s / @as(f32, @floatFromInt(actual_k));
}

test "topKMean and softmaxEntropy exactness" {
    const arr = [_]f32{ 1.0, 9.0, 3.0, 6.0, 12.0 };
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), topKMean(&arr, 3), 1e-5);
    const uniform = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    try std.testing.expectApproxEqAbs(@as(f32, @log(4.0)), softmaxEntropy(&uniform), 1e-5);
}
