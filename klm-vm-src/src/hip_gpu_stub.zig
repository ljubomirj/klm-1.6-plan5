//! CPU-only compile-time stub for `hip_gpu` (`zig build -Dcpu_only=true`).
//! Omits `libamdhip64.so` (`std.DynLib`) and the `klm_gfx1100.hsaco` binary blob so
//! `klm-vm` compiles cleanly as a tiny zero-dependency binary for Android/Termux ARM64 or x86_64 CPUs.

const std = @import("std");
const klm = @import("klm");

pub const MAX_BATCH: usize = 32;

pub const GpuKlmCache = struct {
    max_ctx: usize = 0,
    batch_size: usize = 1,
    vram_bytes: usize = 0,
    pos: [MAX_BATCH]usize = @splat(0),

    pub fn init(_: *const GpuKlmModel, _: usize, _: usize) !GpuKlmCache {
        return error.GpuDisabledInCpuOnlyBuild;
    }

    pub fn deinit(_: *GpuKlmCache, _: *const GpuKlmModel) void {}

    pub fn reset(_: *GpuKlmCache, _: *const GpuKlmModel) !void {
        return error.GpuDisabledInCpuOnlyBuild;
    }

    pub fn cloneFromSlot0(_: *GpuKlmCache, _: *const GpuKlmModel, _: usize) !void {
        return error.GpuDisabledInCpuOnlyBuild;
    }
};

pub const GpuKlmModel = struct {
    adapter_enabled: bool = false,
    weight_vram_bytes: usize = 0,
    free_vram_before_mib: usize = 0,
    free_vram_after_mib: usize = 0,
    extra_embed_rows: i32 = 0,
    bigram_keys: []const i32 = &.{},
    trigram_keys: []const i64 = &.{},
    logits_host: []f32 = &.{},
    b15_host: []f32 = &.{},
    b23_host: []f32 = &.{},
    last_b15_ffn: [klm.KlmConfig.D]f32 = @splat(0.0),
    last_b23_ffn: [klm.KlmConfig.D]f32 = @splat(0.0),

    pub fn initFromCpu(_: std.mem.Allocator, _: *const klm.KlmModel, _: bool) !GpuKlmModel {
        return error.GpuDisabledInCpuOnlyBuild;
    }

    pub fn deinit(_: *GpuKlmModel) void {}

    pub fn step(_: *GpuKlmModel, _: *GpuKlmCache, _: u32) ![]const f32 {
        return error.GpuDisabledInCpuOnlyBuild;
    }

    pub fn stepWithTaps(_: *GpuKlmModel, _: *GpuKlmCache, _: u32, _: bool) ![]const f32 {
        return error.GpuDisabledInCpuOnlyBuild;
    }

    pub fn prefill(_: *GpuKlmModel, _: *GpuKlmCache, _: []const u32) ![]const f32 {
        return error.GpuDisabledInCpuOnlyBuild;
    }

    pub fn stepBatch(_: *GpuKlmModel, _: *GpuKlmCache, _: []const u32) ![]const f32 {
        return error.GpuDisabledInCpuOnlyBuild;
    }

    pub fn stepBatchWithTaps(_: *GpuKlmModel, _: *GpuKlmCache, _: []const u32, _: bool) ![]const f32 {
        return error.GpuDisabledInCpuOnlyBuild;
    }
};

pub fn sampleTopP(logits: []const f32, temp: f32, top_p: f32, rng: std.Random) u32 {
    _ = top_p;
    _ = rng;
    _ = temp;
    return klm.KlmModel.argmax(logits);
}
