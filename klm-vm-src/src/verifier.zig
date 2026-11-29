//! Native Zig 530K-Param Zero-Extra-FLOP Outcome/Process Reward Verifier Head (`orm_head_530k.safetensors`).
//!
//! Reads `[block_15.ffn_last (512) || block_23.ffn_last (512) || trace_stats (6)]` (1030 floats)
//! directly from the generator's existing forward pass (`0.0 ms` extra backbone compute!), runs
//! `LayerNorm(1030, eps=1e-5) -> Linear(1030, 512) -> SiLU -> Linear(512, 1)` via AVX2 `dotF32`,
//! and outputs a calibrated correctness logit (< 30 us per candidate!).

const std = @import("std");
const Io = std.Io;
const Safetensors = @import("safetensors").Safetensors;
const klm = @import("klm");

pub const HIDDEN_DIM: usize = klm.KlmConfig.D * 2; // 1024 = [b15 || b23]
pub const STAT_DIM: usize = 6;
pub const IN_DIM: usize = HIDDEN_DIM + STAT_DIM; // 1030
pub const MLP_DIM: usize = 512;
pub const LN_EPS: f32 = 1e-5;

pub const TraceStats = struct {
    turns: u32,
    total_len: usize,
    mean_logp: f32,
    min_logp: f32,
    clean_stop: bool,
    vm_ok: bool,

    pub fn toVec(self: TraceStats) [STAT_DIM]f32 {
        const len_f: f32 = @floatFromInt(@max(self.total_len, 1));
        return .{
            @as(f32, @floatFromInt(self.turns)) / 6.0,
            @log(len_f) / 6.0,
            std.math.clamp(self.mean_logp, -10.0, 0.0) / 5.0,
            std.math.clamp(self.min_logp, -15.0, 0.0) / 10.0,
            if (self.clean_stop) 1.0 else 0.0,
            if (self.vm_ok) 1.0 else 0.0,
        };
    }
};

pub const OrmVerifier = struct {
    st: Safetensors,
    ln_w: []const f32, // [1030]
    ln_b: []const f32, // [1030]
    fc1_w: []const f32, // [512, 1030]
    fc1_b: []const f32, // [512]
    fc2_w: []const f32, // [1, 512]
    fc2_b: []const f32, // [1]

    pub fn load(allocator: std.mem.Allocator, io: Io, path: []const u8) !OrmVerifier {
        var st = try Safetensors.load(allocator, io, path);
        errdefer st.deinit();

        const ln_w = try st.getF32("net.0.weight");
        const ln_b = try st.getF32("net.0.bias");
        const fc1_w = try st.getF32("net.1.weight");
        const fc1_b = try st.getF32("net.1.bias");
        const fc2_w = try st.getF32("net.4.weight");
        const fc2_b = try st.getF32("net.4.bias");

        if (ln_w.len != IN_DIM or ln_b.len != IN_DIM or fc1_w.len != MLP_DIM * IN_DIM or
            fc1_b.len != MLP_DIM or fc2_w.len != MLP_DIM or fc2_b.len != 1)
        {
            return error.InvalidVerifierShape;
        }
        return .{
            .st = st,
            .ln_w = ln_w,
            .ln_b = ln_b,
            .fc1_w = fc1_w,
            .fc1_b = fc1_b,
            .fc2_w = fc2_w,
            .fc2_b = fc2_b,
        };
    }

    pub fn deinit(self: *OrmVerifier) void {
        self.st.deinit();
    }

    /// Return scalar logit from arbitrary `[b15 || b23 || feat6]` (reused by BOTH ORM Verifier & Humility Probe!).
    pub fn scoreRaw(
        self: *const OrmVerifier,
        b15_ffn: *const [klm.KlmConfig.D]f32,
        b23_ffn: *const [klm.KlmConfig.D]f32,
        feat6: *const [STAT_DIM]f32,
    ) f32 {
        var x: [IN_DIM]f32 = undefined;
        @memcpy(x[0..klm.KlmConfig.D], b15_ffn);
        @memcpy(x[klm.KlmConfig.D..HIDDEN_DIM], b23_ffn);
        @memcpy(x[HIDDEN_DIM..IN_DIM], feat6);

        // Exact LayerNorm(eps=1e-5)
        var mean: f64 = 0.0;
        for (x) |v| mean += v;
        mean /= @as(f64, @floatFromInt(IN_DIM));
        var var_s: f64 = 0.0;
        for (x) |v| {
            const d = @as(f64, v) - mean;
            var_s += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(var_s / @as(f64, @floatFromInt(IN_DIM)) + @as(f64, LN_EPS)));
        const mean_f: f32 = @floatCast(mean);

        var xn: [IN_DIM]f32 = undefined;
        for (0..IN_DIM) |i| {
            xn[i] = (x[i] - mean_f) * inv_std * self.ln_w[i] + self.ln_b[i];
        }

        // Linear(1030 -> 512) + SiLU
        var h: [MLP_DIM]f32 = undefined;
        for (0..MLP_DIM) |r| {
            const row = self.fc1_w[r * IN_DIM .. (r + 1) * IN_DIM];
            const z = klm.dotF32(row, &xn) + self.fc1_b[r];
            h[r] = z / (1.0 + @exp(-z));
        }

        // Linear(512 -> 1)
        return klm.dotF32(self.fc2_w, &h) + self.fc2_b[0];
    }

    /// Return scalar correctness logit matching PyTorch `OrmVerifierHead.forward` to `< 1e-5`.
    pub fn score(
        self: *const OrmVerifier,
        b15_ffn: *const [klm.KlmConfig.D]f32,
        b23_ffn: *const [klm.KlmConfig.D]f32,
        stats: TraceStats,
    ) f32 {
        const sv = stats.toVec();
        return self.scoreRaw(b15_ffn, b23_ffn, &sv);
    }

    pub inline fn prob(logit: f32) f32 {
        const c = std.math.clamp(logit, -15.0, 15.0);
        return 1.0 / (1.0 + @exp(-c));
    }
};

pub const ScoreLabel = struct { score: f32, label: u8 };

pub fn computeAuroc(allocator: std.mem.Allocator, items: []const ScoreLabel) !f64 {
    if (items.len == 0) return 0.5;
    const sorted = try allocator.dupe(ScoreLabel, items);
    defer allocator.free(sorted);
    std.mem.sort(ScoreLabel, sorted, {}, struct {
        fn lessThan(_: void, a: ScoreLabel, b: ScoreLabel) bool {
            return a.score < b.score;
        }
    }.lessThan);

    var n_pos: usize = 0;
    for (sorted) |it| n_pos += it.label;
    const n_neg = sorted.len - n_pos;
    if (n_pos == 0 or n_neg == 0) return 0.5;

    var rank_sum: f64 = 0.0;
    var i: usize = 0;
    while (i < sorted.len) {
        var j = i;
        while (j + 1 < sorted.len and sorted[j + 1].score == sorted[i].score) : (j += 1) {}
        const avg_rank = 0.5 * @as(f64, @floatFromInt(i + j)) + 1.0;
        var pos_tie: usize = 0;
        for (i..j + 1) |k| pos_tie += sorted[k].label;
        rank_sum += @as(f64, @floatFromInt(pos_tie)) * avg_rank;
        i = j + 1;
    }
    const np: f64 = @floatFromInt(n_pos);
    const nn: f64 = @floatFromInt(n_neg);
    return (rank_sum - np * (np + 1.0) * 0.5) / (np * nn);
}

test "TraceStats normalization and AUROC exactness" {
    const st = TraceStats{ .turns = 3, .total_len = 64, .mean_logp = -2.5, .min_logp = -5.0, .clean_stop = true, .vm_ok = true };
    const v = st.toVec();
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), v[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), v[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), v[3], 1e-6);
    try std.testing.expectEqual(@as(f32, 1.0), v[4]);

    const items = [_]ScoreLabel{
        .{ .score = 0.1, .label = 0 },
        .{ .score = 0.9, .label = 1 },
        .{ .score = 0.2, .label = 0 },
        .{ .score = 0.8, .label = 1 },
    };
    const auc = try computeAuroc(std.testing.allocator, &items);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), auc, 1e-6);
}
