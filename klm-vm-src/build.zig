const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const cpu_only = b.option(bool, "cpu_only", "Build CPU-only binary without HIP/ROCm or gfx1100 hsaco (default true for mobile/portable release)") orelse true;
    const pie = b.option(bool, "pie", "Build Position-Independent Executable (required on Android Bionic / MIUI)") orelse cpu_only;
    const bionic_libc = b.option([]const u8, "bionic_libc", "Path to Android NDK libc.so to force Bionic dynamic PIE linking (PT_INTERP /system/bin/linker64)");

    const vm_mod = b.addModule("vm", .{
        .root_source_file = b.path("src/vm.zig"),
        .target = target,
        .optimize = optimize,
    });

    const st_mod = b.addModule("safetensors", .{
        .root_source_file = b.path("src/safetensors.zig"),
        .target = target,
        .optimize = optimize,
    });

    const tok_mod = b.addModule("tokenizer", .{
        .root_source_file = b.path("src/tokenizer.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "vm", .module = vm_mod },
        },
    });

    const klm_mod = b.addModule("klm", .{
        .root_source_file = b.path("src/klm.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "safetensors", .module = st_mod },
            .{ .name = "vm", .module = vm_mod },
        },
    });

    const hip_gpu_mod = b.addModule("hip_gpu", .{
        .root_source_file = b.path(if (cpu_only) "src/hip_gpu_stub.zig" else "src/hip_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = !cpu_only,
        .imports = &.{
            .{ .name = "klm", .module = klm_mod },
        },
    });
    if (!cpu_only) {
        hip_gpu_mod.addAnonymousImport("klm_gfx1100_hsaco", .{
            .root_source_file = b.path("kernels/klm_gfx1100.hsaco"),
        });
    }

    const triad_mod = b.addModule("triad", .{
        .root_source_file = b.path("src/triad.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "safetensors", .module = st_mod },
            .{ .name = "klm", .module = klm_mod },
            .{ .name = "hip_gpu", .module = hip_gpu_mod },
        },
    });

    const ver_mod = b.addModule("verifier", .{
        .root_source_file = b.path("src/verifier.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "safetensors", .module = st_mod },
            .{ .name = "klm", .module = klm_mod },
        },
    });

    const http_mod = b.addModule("http_client", .{
        .root_source_file = b.path("src/http_client.zig"),
        .target = target,
        .optimize = optimize,
    });

    const princ_mod = b.addModule("principal_store", .{
        .root_source_file = b.path("src/principal_store.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "vm", .module = vm_mod },
        },
    });

    const eqn_mod = b.addModule("eqn_vm", .{
        .root_source_file = b.path("src/eqn_vm.zig"),
        .target = target,
        .optimize = optimize,
    });

    const logic_mod = b.addModule("logic_vm", .{
        .root_source_file = b.path("src/logic_vm.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "vm", .module = vm_mod },
            .{ .name = "eqn_vm", .module = eqn_mod },
        },
    });

    const serve_mod = b.addModule("serve", .{
        .root_source_file = b.path("src/serve.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "vm", .module = vm_mod },
            .{ .name = "logic_vm", .module = logic_mod },
            .{ .name = "tokenizer", .module = tok_mod },
            .{ .name = "klm", .module = klm_mod },
            .{ .name = "http_client", .module = http_mod },
        },
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .pic = if (pie) true else null,
        .link_libc = !cpu_only,
        .imports = &.{
            .{ .name = "vm", .module = vm_mod },
            .{ .name = "logic_vm", .module = logic_mod },
            .{ .name = "safetensors", .module = st_mod },
            .{ .name = "tokenizer", .module = tok_mod },
            .{ .name = "klm", .module = klm_mod },
            .{ .name = "hip_gpu", .module = hip_gpu_mod },
            .{ .name = "triad", .module = triad_mod },
            .{ .name = "verifier", .module = ver_mod },
            .{ .name = "http_client", .module = http_mod },
            .{ .name = "principal_store", .module = princ_mod },
            .{ .name = "serve", .module = serve_mod },
        },
    });

    if (bionic_libc) |p| {
        exe_mod.addObjectFile(.{ .cwd_relative = p });
    }

    const exe = b.addExecutable(.{
        .name = "klm-vm",
        .root_module = exe_mod,
    });
    if (pie) exe.pie = true;
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run klm-vm");
    run_step.dependOn(&run_cmd.step);

    const test_step = b.step("test", "Run all klm-vm unit tests");
    inline for (.{ vm_mod, eqn_mod, logic_mod, tok_mod, klm_mod, hip_gpu_mod, triad_mod, ver_mod, http_mod, princ_mod, serve_mod, exe_mod }) |m| {
        const t = b.addTest(.{ .root_module = m });
        test_step.dependOn(&b.addRunArtifact(t).step);
    }
}
