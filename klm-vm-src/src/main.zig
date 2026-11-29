//! `klm-vm`: Standalone Zero-Dependency Native Zig Runtime for KLM-1.6 + TRIAD + Dual-Memory BytecodeVM + Live Escalation.
//!
//! Commands:
//!   klm-vm vm-bench
//!   klm-vm parity --model <safetensors> --tokens 1,2,3... [--adapter <st>] [--rope stock|ntk100k|yarn] [--q8] [--threads N]
//!   klm-vm triad-parity --model <st> --tokenizer <json> --triad <st> [--q8] [--threads N] --prompt "..."
//!   klm-vm run --model <st> --tokenizer <json> [--adapter <st>] [--rope stock|ntk100k|yarn]
//!              [--q8] [--threads N] [--max-tokens 64] [--max-ctx 8192] [--vm-loop] --prompt "..."
//!   klm-vm agent --model <st> --tokenizer <json> --adapter <st> --triad <st> --backend strata|opencode|stub
//!              [--q8] [--threads 8] [--rope stock|ntk100k] (--prompt "..." | --batch-file <jsonl>)

const std = @import("std");
const Io = std.Io;
const vm = @import("vm");
const logic_vm = @import("logic_vm");
const klm_mod = @import("klm");
const hip_gpu = @import("hip_gpu");
const tok_mod = @import("tokenizer");
const triad_mod = @import("triad");
const ver_mod = @import("verifier");
const http_mod = @import("http_client");
const princ_mod = @import("principal_store");
const serve_mod = @import("serve");

/// Force ELF PT_TLS p_align >= 64 bytes so Android ARM64 Bionic (`/system/bin/linker64` MAX_TLS_ALIGNMENT)
/// accepts static-PIE binaries cleanly without "TLS segment is underaligned" aborts!
export threadlocal var _bionic_tls_align_64: u8 align(64) = 0;

const DeviceKind = enum { cpu, gpu };

/// Unified CPU / RX 7900 XTX HIP GPU inference engine (zero code duplication across all subcommands!).
const RuntimeEngine = struct {
    device: DeviceKind,
    gpu_fp32: bool,
    cpu: klm_mod.KlmModel,
    cpu_cache: ?klm_mod.KlmCache = null,
    gpu: ?hip_gpu.GpuKlmModel = null,
    gpu_cache: ?hip_gpu.GpuKlmCache = null,

    fn init(
        gpa: std.mem.Allocator,
        io: Io,
        model_path: []const u8,
        adapter_path: ?[]const u8,
        rope_mode: klm_mod.RopeMode,
        device: DeviceKind,
        gpu_fp32: bool,
        use_q8: bool,
        n_threads: usize,
        max_ctx: usize,
        batch_size: usize,
    ) !RuntimeEngine {
        const cpu_q8 = if (device == .gpu) false else use_q8;
        const cpu_threads = if (device == .gpu) 1 else n_threads;
        var cpu = try klm_mod.KlmModel.load(gpa, io, model_path, adapter_path, rope_mode, cpu_q8, cpu_threads);
        errdefer cpu.deinit();

        if (device == .gpu) {
            var gpu = try hip_gpu.GpuKlmModel.initFromCpu(gpa, &cpu, gpu_fp32);
            errdefer gpu.deinit();
            const gcache = try hip_gpu.GpuKlmCache.init(&gpu, max_ctx, batch_size);
            return .{
                .device = .gpu,
                .gpu_fp32 = gpu_fp32,
                .cpu = cpu,
                .gpu = gpu,
                .gpu_cache = gcache,
            };
        } else {
            const ccache = try klm_mod.KlmCache.init(gpa, max_ctx);
            return .{
                .device = .cpu,
                .gpu_fp32 = false,
                .cpu = cpu,
                .cpu_cache = ccache,
            };
        }
    }

    fn deinit(self: *RuntimeEngine) void {
        if (self.gpu_cache) |*gc| gc.deinit(&self.gpu.?);
        if (self.gpu) |*g| g.deinit();
        if (self.cpu_cache) |*cc| cc.deinit();
        self.cpu.deinit();
    }

    fn setAdapter(self: *RuntimeEngine, on: bool) void {
        self.cpu.adapter_enabled = on;
        if (self.gpu) |*g| g.adapter_enabled = on;
    }

    fn reset(self: *RuntimeEngine) !void {
        if (self.gpu_cache) |*gc| {
            try gc.reset(&self.gpu.?);
        } else if (self.cpu_cache) |*cc| {
            cc.reset();
        }
    }

    fn step(self: *RuntimeEngine, tok_id: u32) ![]const f32 {
        if (self.gpu) |*g| {
            return try g.step(&self.gpu_cache.?, tok_id);
        }
        return try self.cpu.step(&self.cpu_cache.?, tok_id);
    }

    fn prefill(self: *RuntimeEngine, ids: []const u32) ![]const f32 {
        if (self.gpu) |*g| {
            return try g.prefill(&self.gpu_cache.?, ids);
        }
        var logits: []const f32 = &.{};
        for (ids) |tid| logits = try self.cpu.step(&self.cpu_cache.?, tid);
        return logits;
    }

    fn sense(
        self: *RuntimeEngine,
        gpa: std.mem.Allocator,
        sensor: *const triad_mod.TriadSensor,
        ids: []const u32,
    ) !triad_mod.TriadResult {
        if (self.gpu) |*g| {
            return try sensor.senseGpu(gpa, g, &self.gpu_cache.?, ids);
        }
        return try sensor.sense(gpa, &self.cpu, &self.cpu_cache.?, ids);
    }

    fn cachePos(self: *const RuntimeEngine) usize {
        if (self.gpu_cache) |*gc| return gc.pos[0];
        if (self.cpu_cache) |*cc| return cc.pos;
        return 0;
    }

    fn totalVramMib(self: *const RuntimeEngine) f64 {
        if (self.gpu) |*g| {
            const cb: usize = if (self.gpu_cache) |*gc| gc.vram_bytes else 0;
            return @as(f64, @floatFromInt(g.weight_vram_bytes + cb)) / (1024.0 * 1024.0);
        }
        return 0.0;
    }
};

/// Android/MIUI: the kernel execs `/system/bin/linker64` as the interpreter, which re-enters
/// the program with `argv = [argv0_as_invoked, /abs/path/to/exe, real args...]`.
/// Drop the injected absolute path so `args[1]` is the first real argument again.
fn normalizeAndroidArgv(arena: std.mem.Allocator, raw_args: []const [:0]const u8) ![]const [:0]const u8 {
    if (raw_args.len >= 2 and raw_args[1].len > 0 and raw_args[1][0] == '/') {
        if (std.mem.eql(u8, std.fs.path.basename(raw_args[0]), std.fs.path.basename(raw_args[1]))) {
            const fixed = try arena.alloc([:0]const u8, raw_args.len - 1);
            fixed[0] = raw_args[0];
            @memcpy(fixed[1..], raw_args[2..]);
            return fixed;
        }
    }
    return raw_args;
}

pub fn main(init: std.process.Init) !void {
    std.mem.doNotOptimizeAway(&_bionic_tls_align_64);
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const raw_args = try init.minimal.args.toSlice(arena);
    if (init.environ_map.get("KLM_ARGV_DEBUG") != null) {
        for (raw_args, 0..) |a, idx| std.debug.print("RAWARG[{d}]={s}\n", .{ idx, a });
    }
    const args = try normalizeAndroidArgv(arena, raw_args);
    const opencode_key = init.environ_map.get("OPENCODE_GO_EQUAL_API_KEY");
    const env_big_key = init.environ_map.get("KLM_BIG_API_KEY") orelse init.environ_map.get("OPENAI_API_KEY");

    var stdout_buf: [8192]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;
    defer out.flush() catch {};

    if (args.len < 2) {
        try out.print("Usage:\n  klm-vm vm-bench\n  klm-vm parity --model <st> --tokens <csv> [--device cpu|gpu] [--gpu-fp32] [--q8] [--threads N]\n  klm-vm triad-parity --model <st> --tokenizer <json> --triad <st> [--engram-nk <st>] [--device cpu|gpu] --prompt <text>\n  klm-vm principal (list | set <key> <value> [display] [aliases_csv]) [--principal-file <json>]\n  klm-vm run --model <st|klmq> --tokenizer <json> [--adapter <st>] [--device cpu|gpu] [--gpu-fp32] [--q8] [--threads N] [--vm-loop] --prompt <text>\n  klm-vm best-of-n --model <st> --tokenizer <json> --adapter <st> [--triad <st>] [--n 16] [--temp 0.7] [--top-p 0.95] [--gpu-fp32] --prompt <text>\n  klm-vm agent --model <st> --tokenizer <json> --adapter <st> --triad <st> [--engram-nk <st>] [--principal-file <json>] --backend strata|opencode|stub [--device cpu|gpu] [--gpu-fp32] [--q8] [--threads N] (--prompt <text> | --batch-file <jsonl>)\n  klm-vm chat --model <st> --tokenizer <json> --adapter <st> --triad <st> [--engram-nk <st>] [--principal-file <json>] --backend strata|opencode|stub [--device cpu|gpu] [--gpu-fp32] [--q8] [--threads N]\n  klm-vm serve --model <klmq|st> --tokenizer <json> [--adapter <st>] [--host 127.0.0.1] [--port 8089] [--threads 2] [--max-ctx 4096] [--q8] [--model-name klm-cli-v11] [--big-url <url>] [--big-api-key <key>] [--big-model <name>]\n", .{});
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "vm-bench")) {
        try runVmBench(gpa, io, out);
        return;
    }

    var model_path: []const u8 = "models/KLM-1.6/model.safetensors";
    var tok_path: []const u8 = "models/KLM-1.6/tokenizer.json";
    var adapter_path: ?[]const u8 = null;
    var triad_path: ?[]const u8 = null;
    var verifier_path: ?[]const u8 = null;
    var humility_probe_path: ?[]const u8 = null;
    var dump_ver_bin_path: ?[]const u8 = null;
    var dump_star_jsonl_path: ?[]const u8 = null;
    var engram_nk_path: ?[]const u8 = null;
    var principal_path: ?[]const u8 = null;
    var backend_kind: http_mod.BackendKind = .strata;
    var rope_mode: klm_mod.RopeMode = .stock_10k;
    var device: DeviceKind = .cpu;
    var gpu_fp32: bool = false;
    var use_q8: bool = false;
    var vm_loop: bool = false;
    var debug_mode: bool = false;
    var max_tokens: usize = 160;
    var max_ctx: usize = 8192;
    var max_ctx_set: bool = false;
    var n_threads: usize = 1;
    var bon_n: usize = 16;
    var bon_temp: f32 = 0.7;
    var bon_top_p: f32 = 0.95;
    var bon_seed: u64 = 42;
    var bon_mode: []const u8 = "consensus";
    var self_repair: u32 = 0;
    var chat_n: usize = 1;
    var humility_thr: f32 = 0.35;
    var orm_min_prob: f32 = 0.0;
    var max_big_cycles: u32 = 3;
    var tokens_csv: []const u8 = "";
    var prompt: []const u8 = "The three primary colors are";
    var raw_context: ?[]const u8 = null;
    var batch_file: ?[]const u8 = null;
    var serve_host: []const u8 = "127.0.0.1";
    var serve_port: u16 = 8089;
    var serve_model_name: []const u8 = "klm-cli-v11";
    var big_url: ?[]const u8 = null;
    var big_api_key: ?[]const u8 = env_big_key;
    var big_model: []const u8 = "default";

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, a, "--tokenizer") and i + 1 < args.len) {
            i += 1;
            tok_path = args[i];
        } else if (std.mem.eql(u8, a, "--adapter") and i + 1 < args.len) {
            i += 1;
            adapter_path = args[i];
        } else if (std.mem.eql(u8, a, "--triad") and i + 1 < args.len) {
            i += 1;
            triad_path = args[i];
        } else if (std.mem.eql(u8, a, "--verifier") and i + 1 < args.len) {
            i += 1;
            verifier_path = args[i];
        } else if (std.mem.eql(u8, a, "--humility-probe") and i + 1 < args.len) {
            i += 1;
            humility_probe_path = args[i];
        } else if (std.mem.eql(u8, a, "--humility-thr") and i + 1 < args.len) {
            i += 1;
            humility_thr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--orm-min-prob") and i + 1 < args.len) {
            i += 1;
            orm_min_prob = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--chat-n") and i + 1 < args.len) {
            i += 1;
            chat_n = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-big-cycles") and i + 1 < args.len) {
            i += 1;
            max_big_cycles = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--dump-ver-bin") and i + 1 < args.len) {
            i += 1;
            dump_ver_bin_path = args[i];
        } else if (std.mem.eql(u8, a, "--dump-star-jsonl") and i + 1 < args.len) {
            i += 1;
            dump_star_jsonl_path = args[i];
        } else if (std.mem.eql(u8, a, "--self-repair") and i + 1 < args.len) {
            i += 1;
            self_repair = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--engram-nk") and i + 1 < args.len) {
            i += 1;
            engram_nk_path = args[i];
        } else if (std.mem.eql(u8, a, "--principal-file") and i + 1 < args.len) {
            i += 1;
            principal_path = args[i];
        } else if (std.mem.eql(u8, a, "--backend") and i + 1 < args.len) {
            i += 1;
            backend_kind = http_mod.BackendKind.fromStr(args[i]);
        } else if (std.mem.eql(u8, a, "--device") and i + 1 < args.len) {
            i += 1;
            device = if (std.mem.eql(u8, args[i], "gpu")) .gpu else .cpu;
        } else if (std.mem.eql(u8, a, "--gpu-fp32")) {
            gpu_fp32 = true;
        } else if (std.mem.eql(u8, a, "--rope") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "ntk100k")) rope_mode = .ntk_100k else if (std.mem.eql(u8, args[i], "yarn")) rope_mode = .yarn_8k else rope_mode = .stock_10k;
        } else if (std.mem.eql(u8, a, "--q8")) {
            use_q8 = true;
        } else if (std.mem.eql(u8, a, "--vm-loop")) {
            vm_loop = true;
        } else if (std.mem.eql(u8, a, "--debug")) {
            debug_mode = true;
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(usize, args[i], 10);
            max_ctx_set = true;
        } else if (std.mem.eql(u8, a, "--threads") and i + 1 < args.len) {
            i += 1;
            n_threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--n") and i + 1 < args.len) {
            i += 1;
            bon_n = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--temp") and i + 1 < args.len) {
            i += 1;
            bon_temp = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--top-p") and i + 1 < args.len) {
            i += 1;
            bon_top_p = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
            i += 1;
            bon_seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--mode") and i + 1 < args.len) {
            i += 1;
            bon_mode = args[i];
        } else if (std.mem.eql(u8, a, "--tokens") and i + 1 < args.len) {
            i += 1;
            tokens_csv = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, a, "--context") and i + 1 < args.len) {
            i += 1;
            raw_context = args[i];
        } else if (std.mem.eql(u8, a, "--batch-file") and i + 1 < args.len) {
            i += 1;
            batch_file = args[i];
        } else if (std.mem.eql(u8, a, "--host") and i + 1 < args.len) {
            i += 1;
            serve_host = args[i];
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < args.len) {
            i += 1;
            serve_port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--model-name") and i + 1 < args.len) {
            i += 1;
            serve_model_name = args[i];
        } else if (std.mem.eql(u8, a, "--big-url") and i + 1 < args.len) {
            i += 1;
            big_url = args[i];
        } else if (std.mem.eql(u8, a, "--big-api-key") and i + 1 < args.len) {
            i += 1;
            big_api_key = args[i];
        } else if (std.mem.eql(u8, a, "--big-model") and i + 1 < args.len) {
            i += 1;
            big_model = args[i];
        }
    }

    if (std.mem.eql(u8, cmd, "principal")) {
        try runPrincipalCli(gpa, io, out, args[2..], principal_path orelse "data/principal_store.json");
    } else if (std.mem.eql(u8, cmd, "parity")) {
        try runParity(gpa, io, out, model_path, adapter_path, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, tokens_csv);
    } else if (std.mem.eql(u8, cmd, "triad-parity")) {
        const tp = triad_path orelse return error.MissingTriadPath;
        try runTriadParity(gpa, io, out, model_path, tok_path, tp, engram_nk_path, device, gpu_fp32, use_q8, n_threads, max_ctx, prompt);
    } else if (std.mem.eql(u8, cmd, "triad-dump-bin")) {
        const tp = triad_path orelse return error.MissingTriadPath;
        const bf = batch_file orelse return error.MissingBatchFile;
        const dp = dump_ver_bin_path orelse return error.MissingDumpVerBin;
        try runTriadDumpBin(gpa, io, out, model_path, tok_path, tp, engram_nk_path, device, gpu_fp32, use_q8, n_threads, max_ctx, bf, dp);
    } else if (std.mem.eql(u8, cmd, "run")) {
        try runGenerate(gpa, io, out, model_path, tok_path, adapter_path, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, max_tokens, vm_loop, prompt, raw_context);
    } else if (std.mem.eql(u8, cmd, "best-of-n")) {
        const ap = adapter_path orelse return error.MissingAdapterPath;
        const ctx = if (max_ctx_set) max_ctx else 512;
        try runBestOfN(gpa, io, out, model_path, tok_path, ap, triad_path, verifier_path, dump_ver_bin_path, dump_star_jsonl_path, self_repair, rope_mode, gpu_fp32, ctx, max_tokens, bon_n, bon_temp, bon_top_p, bon_seed, bon_mode, prompt, batch_file);
    } else if (std.mem.eql(u8, cmd, "agent")) {
        const ap = adapter_path orelse return error.MissingAdapterPath;
        const tp = triad_path orelse return error.MissingTriadPath;
        try runAgent(gpa, io, out, model_path, tok_path, ap, tp, engram_nk_path, principal_path, verifier_path, humility_probe_path, humility_thr, orm_min_prob, chat_n, max_big_cycles, backend_kind, opencode_key, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, max_tokens, debug_mode, prompt, batch_file);
    } else if (std.mem.eql(u8, cmd, "chat")) {
        const ap = adapter_path orelse return error.MissingAdapterPath;
        const tp = triad_path orelse return error.MissingTriadPath;
        try runChatRepl(gpa, io, out, model_path, tok_path, ap, tp, engram_nk_path, principal_path orelse "data/principal_store.json", verifier_path, humility_probe_path, humility_thr, orm_min_prob, chat_n, max_big_cycles, backend_kind, opencode_key, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, max_tokens, debug_mode);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        const ctx = if (max_ctx_set) max_ctx else 4096;
        try out.print("[klm-vm serve] Loading model={s} threads={d} max_ctx={d}...\n", .{ model_path, n_threads, ctx });
        try out.flush();
        var tokenizer = try tok_mod.Tokenizer.load(gpa, io, tok_path);
        defer tokenizer.deinit();
        var model = try klm_mod.KlmModel.load(gpa, io, model_path, adapter_path, rope_mode, use_q8, n_threads);
        defer model.deinit();
        var cache = try klm_mod.KlmCache.init(gpa, ctx);
        defer cache.deinit();
        try serve_mod.runServer(gpa, io, out, &model, &cache, &tokenizer, .{
            .host = serve_host,
            .port = serve_port,
            .model_name = serve_model_name,
            .max_tokens = max_tokens,
            .big_url = big_url,
            .big_api_key = big_api_key,
            .big_model = big_model,
            .debug = debug_mode,
        });
    } else {
        try out.print("Unknown subcommand: {s}\n", .{cmd});
    }
}

fn runPrincipalCli(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    sub_args: []const []const u8,
    store_path: []const u8,
) !void {
    var store = princ_mod.PrincipalStore.load(gpa, io, store_path) catch princ_mod.PrincipalStore.initEmpty(gpa);
    defer store.deinit();
    if (store.path == null) store.path = try gpa.dupe(u8, store_path);

    if (sub_args.len == 0 or std.mem.eql(u8, sub_args[0], "list")) {
        try store.printAll(out);
        return;
    }
    if (std.mem.eql(u8, sub_args[0], "set") and sub_args.len >= 3) {
        const k = sub_args[1];
        const v = sub_args[2];
        const d = if (sub_args.len >= 4 and !std.mem.startsWith(u8, sub_args[3], "--")) sub_args[3] else v;
        const al = if (sub_args.len >= 5 and !std.mem.startsWith(u8, sub_args[4], "--")) sub_args[4] else "";
        try store.setFact(k, v, d, al);
        try store.save(io);
        try out.print("[PrincipalStore] updated & saved '{s}' = '{s}' -> {s}\n", .{ k, v, store_path });
        return;
    }
    try out.print("Usage: klm-vm principal (list | set <key> <value> [display] [aliases_csv]) [--principal-file <json>]\n", .{});
}

fn runVmBench(gpa: std.mem.Allocator, io: Io, out: *Io.Writer) !void {
    const fib_prog_s = "<VM_BC><VM_OP_PUSH>0<VM_OP_STORE>0<VM_OP_PUSH>1<VM_OP_STORE>1<VM_OP_PUSH>0<VM_OP_CTX_INT><VM_OP_STORE>2" ++
        "<VM_OP_LOAD>0<VM_OP_LOAD>1<VM_OP_ADD><VM_OP_STORE>3<VM_OP_LOAD>1<VM_OP_STORE>0<VM_OP_LOAD>3<VM_OP_STORE>1" ++
        "<VM_OP_LOAD>2<VM_OP_PUSH>1<VM_OP_SUB><VM_OP_DUP><VM_OP_STORE>2<VM_OP_JNZ>7<VM_OP_LOAD>0<VM_OP_HALT><VM_END>";
    var prog: [64]vm.Instruction = undefined;
    const n_prog = try vm.parseProgram(fib_prog_s, &prog);
    const ctx_ints = [_]i64{30};

    var engine = try vm.DefaultVM.init(gpa);
    defer engine.deinit(gpa);
    const iters: usize = 10000;
    const t0 = Io.Timestamp.now(io, .boot);
    var last: vm.ExecResult = undefined;
    for (0..iters) |_| {
        last = try engine.run(prog[0..n_prog], &ctx_ints);
    }
    const elapsed_ns: u64 = @intCast(t0.untilNow(io, .boot).nanoseconds);
    const ns_per_run = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(iters));
    const steps_per_sec = (@as(f64, @floatFromInt(last.steps)) * @as(f64, @floatFromInt(iters))) / (@as(f64, @floatFromInt(elapsed_ns)) / 1e9);

    try out.print("[klm-vm] Dual-Memory 16-bit Zig VM Benchmark (ram[65536]=512KiB, O(1) dirty reset):\n", .{});
    try out.print("  fib(30) = {d} ({d} VM steps) | {d:.1} ns/run ({d:.2} us) | {d:.1}M VM steps/sec\n", .{
        last.value, last.steps, ns_per_run, ns_per_run / 1000.0, steps_per_sec / 1e6,
    });
}

fn runParity(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model_path: []const u8,
    adapter_path: ?[]const u8,
    rope_mode: klm_mod.RopeMode,
    device: DeviceKind,
    gpu_fp32: bool,
    use_q8: bool,
    n_threads: usize,
    max_ctx: usize,
    tokens_csv: []const u8,
) !void {
    const t_load = Io.Timestamp.now(io, .boot);
    var eng = try RuntimeEngine.init(gpa, io, model_path, adapter_path, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, 1);
    defer eng.deinit();
    const load_ms = @as(f64, @floatFromInt(t_load.untilNow(io, .boot).nanoseconds)) / 1e6;

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var it = std.mem.splitScalar(u8, tokens_csv, ',');
    while (it.next()) |tok_s| {
        const tr = std.mem.trim(u8, tok_s, " \t");
        if (tr.len == 0) continue;
        try ids.append(gpa, try std.fmt.parseInt(u32, tr, 10));
    }

    const t_run = Io.Timestamp.now(io, .boot);
    const logits = try eng.prefill(ids.items);
    const run_ms = @as(f64, @floatFromInt(t_run.untilNow(io, .boot).nanoseconds)) / 1e6;

    var top_idx: [5]usize = .{ 0, 0, 0, 0, 0 };
    var top_val: [5]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |v, idx| {
        if (!std.math.isFinite(v)) continue;
        for (0..5) |k| {
            if (v > top_val[k]) {
                var j: usize = 4;
                while (j > k) : (j -= 1) {
                    top_val[j] = top_val[j - 1];
                    top_idx[j] = top_idx[j - 1];
                }
                top_val[k] = v;
                top_idx[k] = idx;
                break;
            }
        }
    }

    try out.print("device={s} gpu_fp32={} vram_mib={d:.1} load_ms={d:.1} run_ms={d:.1} n_toks={d} tok_per_s={d:.1}\n", .{
        @tagName(device), gpu_fp32, eng.totalVramMib(), load_ms, run_ms, ids.items.len, @as(f64, @floatFromInt(ids.items.len)) / @max(run_ms / 1000.0, 1e-6),
    });
    try out.print("top5:", .{});
    for (0..5) |k| try out.print(" {d}:{d:.5}", .{ top_idx[k], top_val[k] });
    try out.print("\nfirst10:", .{});
    for (0..10) |k| try out.print(" {d:.5}", .{logits[k]});
    try out.print("\n", .{});
}

fn runTriadParity(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model_path: []const u8,
    tok_path: []const u8,
    triad_path: []const u8,
    engram_nk_path: ?[]const u8,
    device: DeviceKind,
    gpu_fp32: bool,
    use_q8: bool,
    n_threads: usize,
    max_ctx: usize,
    prompt: []const u8,
) !void {
    var tokenizer = try tok_mod.Tokenizer.load(gpa, io, tok_path);
    defer tokenizer.deinit();
    var eng = try RuntimeEngine.init(gpa, io, model_path, null, .stock_10k, device, gpu_fp32, use_q8, n_threads, max_ctx, 1);
    defer eng.deinit();
    var sensor = try triad_mod.TriadSensor.load(gpa, io, triad_path);
    defer sensor.deinit();
    if (engram_nk_path) |nkp| try sensor.loadEngramNk(gpa, io, nkp);

    const ids = try tokenizer.encode(gpa, prompt);
    defer gpa.free(ids);
    const t0 = Io.Timestamp.now(io, .boot);
    const tr = try eng.sense(gpa, &sensor, ids);
    const ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6;

    try out.print("TRIAD [{s}] prompt={s} | toks={d} | triad={d:.2} alarm={d} H={d:.2} ({s}) | pca={d:.2} nll={d:.2} rff={d:.4} nk_u={d:.4} | {d:.1}ms\n", .{
        @tagName(device), prompt, ids.len, tr.triad_score, tr.alarm, tr.entropy, tr.hBucket(), tr.pca_val, tr.nll_val, tr.rff_val, tr.nk_uncert, ms,
    });
}

/// Dump Pass-1 stock `KLM-1.6` `[b15 || b23 || triad6 || label || group_id]` taps (`1032 f32`) for Pre-Exec Humility Probe!
fn runTriadDumpBin(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model_path: []const u8,
    tok_path: []const u8,
    triad_path: []const u8,
    engram_nk_path: ?[]const u8,
    device: DeviceKind,
    gpu_fp32: bool,
    use_q8: bool,
    n_threads: usize,
    max_ctx: usize,
    batch_file: []const u8,
    out_bin_path: []const u8,
) !void {
    const t0 = Io.Timestamp.now(io, .boot);
    var tokenizer = try tok_mod.Tokenizer.load(gpa, io, tok_path);
    defer tokenizer.deinit();
    var eng = try RuntimeEngine.init(gpa, io, model_path, null, .stock_10k, device, gpu_fp32, use_q8, n_threads, max_ctx, 1);
    defer eng.deinit();
    var sensor = try triad_mod.TriadSensor.load(gpa, io, triad_path);
    defer sensor.deinit();
    if (engram_nk_path) |nkp| try sensor.loadEngramNk(gpa, io, nkp);

    const file = try Io.Dir.cwd().openFile(io, batch_file, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const fbuf = try gpa.alloc(u8, @intCast(stat.size));
    defer gpa.free(fbuf);
    _ = try file.readPositionalAll(io, fbuf, 0);

    var dump_buf: std.ArrayList(f32) = .empty;
    defer dump_buf.deinit(gpa);
    var n_rows: usize = 0;

    var lines = std.mem.splitScalar(u8, fbuf, '\n');
    while (lines.next()) |line| {
        const tr = std.mem.trim(u8, line, " \t\r");
        if (tr.len == 0) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tr, .{});
        defer parsed.deinit();
        const p = parsed.value.object.get("prompt").?.string;
        const lbl_v = parsed.value.object.get("label").?;
        const lbl_f: f32 = switch (lbl_v) {
            .float => |fv| @floatCast(fv),
            .integer => |iv| @floatFromInt(iv),
            else => 0.0,
        };
        const ids = try tokenizer.encode(gpa, p);
        defer gpa.free(ids);
        if (ids.len == 0 or ids.len >= max_ctx) continue;
        const tel = try eng.sense(gpa, &sensor, ids);
        try dump_buf.appendSlice(gpa, &tel.last_b15);
        try dump_buf.appendSlice(gpa, &tel.last_b23);
        const h6 = tel.humilityStats(ids.len);
        try dump_buf.appendSlice(gpa, &h6);
        try dump_buf.append(gpa, lbl_f);
        try dump_buf.append(gpa, @floatFromInt(n_rows));
        n_rows += 1;
    }
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_bin_path, .data = std.mem.sliceAsBytes(dump_buf.items) });
    const elapsed_s = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e9;
    try out.print("DUMPED_HUMILITY_BIN path={s} rows={d} bytes={d} elapsed_s={d:.2}\n", .{
        out_bin_path, n_rows, dump_buf.items.len * @sizeOf(f32), elapsed_s,
    });
}

fn runGenerate(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model_path: []const u8,
    tok_path: []const u8,
    adapter_path: ?[]const u8,
    rope_mode: klm_mod.RopeMode,
    device: DeviceKind,
    gpu_fp32: bool,
    use_q8: bool,
    n_threads: usize,
    max_ctx: usize,
    max_tokens: usize,
    vm_loop: bool,
    prompt: []const u8,
    raw_context: ?[]const u8,
) !void {
    const t_load = Io.Timestamp.now(io, .boot);
    var tokenizer = try tok_mod.Tokenizer.load(gpa, io, tok_path);
    defer tokenizer.deinit();
    var eng = try RuntimeEngine.init(gpa, io, model_path, adapter_path, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, 1);
    defer eng.deinit();
    const load_ms = @as(f64, @floatFromInt(t_load.untilNow(io, .boot).nanoseconds)) / 1e6;

    const prompt_ids = try tokenizer.encode(gpa, prompt);
    defer gpa.free(prompt_ids);

    const t_pre = Io.Timestamp.now(io, .boot);
    var logits = try eng.prefill(prompt_ids);
    const pre_ms = @as(f64, @floatFromInt(t_pre.untilNow(io, .boot).nanoseconds)) / 1e6;

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(gpa);

    const t_dec = Io.Timestamp.now(io, .boot);
    for (0..max_tokens) |_| {
        const nxt = klm_mod.KlmModel.argmax(logits);
        try gen_ids.append(gpa, nxt);
        logits = try eng.step(nxt);
        if (nxt == klm_mod.KlmConfig.EOS_ID) break;
        if (vm_loop and nxt == @intFromEnum(vm.VmToken.vm_end)) break;
    }
    const dec_ms = @as(f64, @floatFromInt(t_dec.untilNow(io, .boot).nanoseconds)) / 1e6;
    const dec_text = try tokenizer.decode(gpa, gen_ids.items, false);
    defer gpa.free(dec_text);

    try out.print("[klm-vm] device={s} vram={d:.1}MiB load={d:.1}ms | prefill={d} toks in {d:.1}ms ({d:.1} tok/s) | decode={d} toks in {d:.1}ms ({d:.1} tok/s) | q8={}\n", .{
        @tagName(device), eng.totalVramMib(), load_ms, prompt_ids.len, pre_ms, @as(f64, @floatFromInt(prompt_ids.len)) / @max(pre_ms / 1000.0, 1e-6),
        gen_ids.items.len, dec_ms, @as(f64, @floatFromInt(gen_ids.items.len)) / @max(dec_ms / 1000.0, 1e-6), use_q8,
    });
    try out.print("OUT: {s}\n", .{dec_text});

    if (vm_loop and gen_ids.items.len > 0) {
        if (vm.VmToken.fromId(gen_ids.items[0])) |cmd_tok| {
            switch (cmd_tok) {
                .vm_bc => {
                    const ctx_src = raw_context orelse prompt;
                    const ctx_ints_buf = try gpa.alloc(i64, 65536);
                    defer gpa.free(ctx_ints_buf);
                    const n_ctx = vm.extractContextIntegers(ctx_src, ctx_ints_buf);
                    const prog_buf = try gpa.alloc(vm.Instruction, 4096);
                    defer gpa.free(prog_buf);
                    const n_prog = try vm.parseProgram(dec_text, prog_buf);

                    const t_vm = Io.Timestamp.now(io, .boot);
                    var engine = try vm.DefaultVM.init(gpa);
                    defer engine.deinit(gpa);
                    const res = try engine.run(prog_buf[0..n_prog], ctx_ints_buf[0..n_ctx]);
                    const vm_us = @as(f64, @floatFromInt(t_vm.untilNow(io, .boot).nanoseconds)) / 1e3;

                    const out_txt = try res.formatOutput(gpa);
                    defer gpa.free(out_txt);
                    const inj_str = try std.fmt.allocPrint(gpa, "\n<VM_OUT>{s}</VM_OUT>", .{out_txt});
                    defer gpa.free(inj_str);
                    const inj_ids = try tokenizer.encode(gpa, inj_str);
                    defer gpa.free(inj_ids);
                    const t_inj = Io.Timestamp.now(io, .boot);
                    logits = try eng.prefill(inj_ids);
                    const inj_ms = @as(f64, @floatFromInt(t_inj.untilNow(io, .boot).nanoseconds)) / 1e6;

                    try out.print("VM_EXEC: op=BC steps={d} result={s} vm_time={d:.2}us | injected {d} toks into live cache (pos={d}) in {d:.1}ms\n", .{
                        res.steps, out_txt, vm_us, inj_ids.len, eng.cachePos(), inj_ms,
                    });
                },
                .vm_sat, .vm_csp, .vm_fol, .vm_eqn => {
                    const t_vm = Io.Timestamp.now(io, .boot);
                    var lres = (try logic_vm.dispatchLogic(gpa, dec_text)).?;
                    defer lres.deinit(gpa);
                    const vm_us = @as(f64, @floatFromInt(t_vm.untilNow(io, .boot).nanoseconds)) / 1e3;
                    try out.print("VM_EXEC: op={s} steps={d} result={s} vm_time={d:.2}us\n", .{
                        @tagName(cmd_tok), lres.steps, lres.output, vm_us,
                    });
                },
                .vm_princ => {
                    const ctx_src = raw_context orelse prompt;
                    const ans = vm.lookupPrincipal(ctx_src) orelse "(no match)";
                    try out.print("VM_EXEC: op=PRINCIPAL result={s}\n", .{ans});
                },
                .vm_local => {
                    const ctx_src = raw_context orelse prompt;
                    eng.setAdapter(false);
                    try eng.reset();
                    const raw_ids = try tokenizer.encode(gpa, ctx_src);
                    defer gpa.free(raw_ids);
                    logits = try eng.prefill(raw_ids);
                    var local_ids: std.ArrayList(u32) = .empty;
                    defer local_ids.deinit(gpa);
                    for (0..24) |_| {
                        const nxt = klm_mod.KlmModel.argmax(logits);
                        if (nxt == klm_mod.KlmConfig.EOS_ID) break;
                        try local_ids.append(gpa, nxt);
                        logits = try eng.step(nxt);
                    }
                    const local_txt = try tokenizer.decode(gpa, local_ids.items, true);
                    defer gpa.free(local_txt);
                    try out.print("VM_EXEC: op=LOCAL (adapter=OFF, stock KLM-1.6) result={s}\n", .{local_txt});
                },
                .vm_abst => try out.print("VM_EXEC: op=ABSTAIN result=open-ended stochastic query\n", .{}),
                .vm_big => try out.print("VM_EXEC: op=CALL_BIG (escalate)\n", .{}),
                .vm_sh => try out.print("VM_EXEC: op=SHELL cmd={s}\n", .{stripTagWrap(dec_text, "<VM_SH>")}),
                .vm_say => try out.print("VM_EXEC: op=SAY text={s}\n", .{stripTagWrap(dec_text, "<VM_SAY>")}),
                else => {},
            }
        }
    }
}

const CountdownCheck = struct {
    legal: bool,
    exact: bool,
    value: i64,
};

/// Exact zero-cheat Countdown legality verifier in native Zig:
/// - ONLY `<VM_OP_PUSH> idx <VM_OP_CTX_INT>` for `0 <= idx < nums.len` (each used at most once!)
/// - ONLY `{ADD, SUB, MUL, DIV}` (exact integer division: `b != 0 && @rem(a, b) == 0`) + terminal `HALT`
/// - Final stack depth == 1, `used_count >= 2`, and `value == target`.
fn verifyCountdownProg(prog: []const vm.Instruction, nums: []const i64, target: i64) CountdownCheck {
    if (prog.len < 5 or prog[prog.len - 1].op != .op_halt) return .{ .legal = false, .exact = false, .value = 0 };
    var used_mask: u32 = 0;
    var used_cnt: u32 = 0;
    var stack: [64]i64 = undefined;
    var sp: usize = 0;
    var i: usize = 0;
    while (i < prog.len) {
        const ins = prog[i];
        switch (ins.op) {
            .op_halt => {
                if (i != prog.len - 1) return .{ .legal = false, .exact = false, .value = 0 };
                break;
            },
            .op_push => {
                if (i + 1 >= prog.len or prog[i + 1].op != .op_ctx_int) return .{ .legal = false, .exact = false, .value = 0 };
                const idx = ins.arg;
                if (idx < 0 or idx >= @as(i64, @intCast(nums.len)) or idx >= 32) return .{ .legal = false, .exact = false, .value = 0 };
                const bit: u32 = @as(u32, 1) << @as(u5, @intCast(idx));
                if ((used_mask & bit) != 0) return .{ .legal = false, .exact = false, .value = 0 };
                used_mask |= bit;
                used_cnt += 1;
                if (sp >= stack.len) return .{ .legal = false, .exact = false, .value = 0 };
                stack[sp] = nums[@intCast(idx)];
                sp += 1;
                i += 2;
            },
            .op_add, .op_sub, .op_mul, .op_div => {
                if (sp < 2) return .{ .legal = false, .exact = false, .value = 0 };
                const b = stack[sp - 1];
                const a = stack[sp - 2];
                sp -= 2;
                const res: i64 = switch (ins.op) {
                    .op_add => a +% b,
                    .op_sub => a -% b,
                    .op_mul => a *% b,
                    .op_div => blk: {
                        if (b == 0 or @rem(a, b) != 0) return .{ .legal = false, .exact = false, .value = 0 };
                        break :blk @divTrunc(a, b);
                    },
                    else => unreachable,
                };
                stack[sp] = res;
                sp += 1;
                i += 1;
            },
            else => return .{ .legal = false, .exact = false, .value = 0 },
        }
    }
    if (sp != 1 or used_cnt < 2) return .{ .legal = false, .exact = false, .value = 0 };
    return .{ .legal = true, .exact = (stack[0] == target), .value = stack[0] };
}

const BonOutcome = struct {
    greedy_legal: bool = false,
    greedy_exact: bool = false,
    greedy_repaired: bool = false,
    any_repaired: bool = false,
    maj_exact: bool = false,
    ver_top1_exact: bool = false,
    ver_wmaj_exact: bool = false,
    pass_at_n: bool = false,
    n_legal: usize = 0,
    n_exact: usize = 0,
    steps: usize = 0,
    dec_ms: f64 = 0.0,
    vm_us: f64 = 0.0,
    ver_us: f64 = 0.0,
    greedy_ans: []u8,
    best_ans: []u8,
    best_cmd: []u8,
    best_votes: usize = 0,
    best_ver_weight: f64 = 0.0,
    best_ver_prob: f32 = 1.0,
    top1_ans: []u8,
    top1_cmd: []u8,
    top1_prob: f32 = 1.0,

    fn deinit(self: *BonOutcome, gpa: std.mem.Allocator) void {
        gpa.free(self.greedy_ans);
        gpa.free(self.best_ans);
        gpa.free(self.best_cmd);
        gpa.free(self.top1_ans);
        gpa.free(self.top1_cmd);
    }
};

fn errTagFromVm(err: anyerror) []const u8 {
    return switch (err) {
        error.Unsat => "UNSAT",
        error.Ambiguous => "AMBIGUOUS",
        error.DivisionByZero => "DIV_ZERO",
        error.Contradiction => "CONTRADICTION",
        error.Overflow, error.LimitExceeded, error.FuelExhausted => "OVERFLOW",
        else => "SYNTAX",
    };
}

fn appendJsonEscaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => if (c >= 0x20) try out.append(gpa, c) else {
                var b: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&b, "\\u{x:0>4}", .{c}) catch "\\u0020";
                try out.appendSlice(gpa, esc);
            },
        }
    }
    try out.append(gpa, '"');
}

fn tokenLogProb(logits: []const f32, target: u32) f32 {
    if (target >= logits.len) return -20.0;
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (std.math.isFinite(v) and v > max_v) max_v = v;
    }
    var sum_e: f64 = 0.0;
    for (logits) |v| {
        if (std.math.isFinite(v)) sum_e += @exp(@as(f64, v - max_v));
    }
    const log_z = @as(f64, max_v) + @log(@max(sum_e, 1e-30));
    return @floatCast(@as(f64, logits[target]) - log_z);
}

fn runOneBestOfN(
    gpa: std.mem.Allocator,
    io: Io,
    tokenizer: *const tok_mod.Tokenizer,
    gpu: *hip_gpu.GpuKlmModel,
    cache: *hip_gpu.GpuKlmCache,
    verifier: ?*const ver_mod.OrmVerifier,
    ver_scores_out: ?*std.ArrayList(ver_mod.ScoreLabel),
    dump_ver_out: ?*std.ArrayList(f32),
    dump_star_out: ?*std.ArrayList(u8),
    max_repairs: u32,
    group_id: usize,
    N: usize,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    rng: std.Random,
    is_countdown: bool,
    alarm: u8,
    h_bucket: []const u8,
    raw_prompt: []const u8,
    expected_ans: []const u8,
) !BonOutcome {
    gpu.adapter_enabled = true;
    try cache.reset(gpu);

    const wrapped = try std.fmt.allocPrint(gpa, "[TEL alarm={d} H={s}]\nQ: {s}\nA: ", .{ alarm, h_bucket, raw_prompt });
    defer gpa.free(wrapped);
    const wrapped_ids = try tokenizer.encode(gpa, wrapped);
    defer gpa.free(wrapped_ids);

    const prompt_ints_buf = try gpa.alloc(i64, 65536);
    defer gpa.free(prompt_ints_buf);
    const n_prompt_ints = vm.extractContextIntegers(raw_prompt, prompt_ints_buf);
    const prompt_ints = prompt_ints_buf[0..n_prompt_ints];
    const prog_buf = try gpa.alloc(vm.Instruction, 4096);
    defer gpa.free(prog_buf);
    var bc_engine = try vm.DefaultVM.init(gpa);
    defer bc_engine.deinit(gpa);

    const first_logits = try gpu.prefill(cache, wrapped_ids);
    try cache.cloneFromSlot0(gpu, N);

    const eos_id = klm_mod.KlmConfig.EOS_ID;
    const vm_bc_id: u32 = @intFromEnum(vm.VmToken.vm_bc);
    const vm_sat_id: u32 = @intFromEnum(vm.VmToken.vm_sat);
    const vm_csp_id: u32 = @intFromEnum(vm.VmToken.vm_csp);
    const vm_fol_id: u32 = @intFromEnum(vm.VmToken.vm_fol);
    const vm_eqn_id: u32 = @intFromEnum(vm.VmToken.vm_eqn);
    const vm_end_id: u32 = @intFromEnum(vm.VmToken.vm_end);
    const use_ver = (verifier != null);
    const capture_taps = use_ver or (dump_ver_out != null);

    var cur_turn_ids: [hip_gpu.MAX_BATCH]std.ArrayList(u32) = undefined;
    var pending_host: [hip_gpu.MAX_BATCH]std.ArrayList(u32) = undefined;
    var out_ints: [hip_gpu.MAX_BATCH]std.ArrayList(i64) = undefined;
    var last_cmd: [hip_gpu.MAX_BATCH][]u8 = undefined;
    var last_ans: [hip_gpu.MAX_BATCH][]u8 = undefined;
    for (0..N) |b| {
        cur_turn_ids[b] = .empty;
        pending_host[b] = .empty;
        out_ints[b] = .empty;
        last_cmd[b] = try gpa.dupe(u8, "");
        last_ans[b] = try gpa.dupe(u8, "");
    }
    defer for (0..N) |b| {
        cur_turn_ids[b].deinit(gpa);
        pending_host[b].deinit(gpa);
        out_ints[b].deinit(gpa);
        gpa.free(last_cmd[b]);
        gpa.free(last_ans[b]);
    };

    var pending_cur: [hip_gpu.MAX_BATCH]usize = @splat(0);
    var finished: [hip_gpu.MAX_BATCH]bool = @splat(false);
    var finishing: [hip_gpu.MAX_BATCH]bool = @splat(false);
    var slot_ok: [hip_gpu.MAX_BATCH]bool = @splat(false);
    var clean_stop: [hip_gpu.MAX_BATCH]bool = @splat(false);
    var slot_turns: [hip_gpu.MAX_BATCH]u32 = @splat(0);
    var slot_repairs: [hip_gpu.MAX_BATCH]u32 = @splat(0);
    var slot_err: [hip_gpu.MAX_BATCH][]const u8 = @splat("");
    var cur_toks: [hip_gpu.MAX_BATCH]u32 = @splat(eos_id);
    var sum_logp: [hip_gpu.MAX_BATCH]f64 = @splat(0.0);
    var min_logp: [hip_gpu.MAX_BATCH]f32 = @splat(0.0);
    var nn_tok_cnt: [hip_gpu.MAX_BATCH]usize = @splat(0);
    var total_len: [hip_gpu.MAX_BATCH]usize = @splat(wrapped_ids.len);
    var has_snap: [hip_gpu.MAX_BATCH]bool = @splat(false);

    const b15_snap = try gpa.alloc([klm_mod.KlmConfig.D]f32, N);
    defer gpa.free(b15_snap);
    const b23_snap = try gpa.alloc([klm_mod.KlmConfig.D]f32, N);
    defer gpa.free(b23_snap);
    @memset(std.mem.sliceAsBytes(b15_snap), 0);
    @memset(std.mem.sliceAsBytes(b23_snap), 0);

    const max_turns: u32 = if (is_countdown) 1 else 6;

    const t_dec = Io.Timestamp.now(io, .boot);
    // Step 0 token selection (slot 0 = greedy anchor, slots 1..N-1 = stochastic top-p!)
    for (0..N) |b| {
        const nxt = if (b == 0) klm_mod.KlmModel.argmax(first_logits) else hip_gpu.sampleTopP(first_logits, temp, top_p, rng);
        cur_toks[b] = nxt;
        if (capture_taps) {
            const lp = tokenLogProb(first_logits, nxt);
            sum_logp[b] += lp;
            min_logp[b] = lp;
            nn_tok_cnt[b] = 1;
        }
        total_len[b] += 1;
        try cur_turn_ids[b].append(gpa, nxt);
        if (nxt == eos_id or nxt == vm_end_id) {
            if (capture_taps) finishing[b] = true else finished[b] = true;
        }
    }

    var total_steps: usize = 1;
    var vm_ns: u64 = 0;

    const step_limit = @min(max_tokens, if (cache.max_ctx > wrapped_ids.len + 4) cache.max_ctx - wrapped_ids.len - 4 else 1);
    for (1..step_limit) |_| {
        var any_alive = false;
        for (0..N) |b| {
            if (!finished[b]) {
                any_alive = true;
                break;
            }
        }
        if (!any_alive) break;

        const batch_logits = try gpu.stepBatchWithTaps(cache, cur_toks[0..N], capture_taps);
        total_steps += 1;

        for (0..N) |b| {
            if (finished[b]) {
                cur_toks[b] = eos_id;
                continue;
            }
            if (capture_taps) {
                @memcpy(&b15_snap[b], gpu.b15_host[b * klm_mod.KlmConfig.D .. (b + 1) * klm_mod.KlmConfig.D]);
                @memcpy(&b23_snap[b], gpu.b23_host[b * klm_mod.KlmConfig.D .. (b + 1) * klm_mod.KlmConfig.D]);
                has_snap[b] = true;
            }
            if (finishing[b]) {
                finishing[b] = false;
                finished[b] = true;
                cur_toks[b] = eos_id;
                continue;
            }
            // If feeding host-injected `<VM_OUT>...</VM_OUT>` tokens asynchronously for slot b:
            if (pending_cur[b] < pending_host[b].items.len) {
                cur_toks[b] = pending_host[b].items[pending_cur[b]];
                pending_cur[b] += 1;
                total_len[b] += 1;
                continue;
            }

            const slot_logits = batch_logits[b * klm_mod.KlmConfig.VOCAB_ROWS .. (b + 1) * klm_mod.KlmConfig.VOCAB_ROWS];
            const nxt = if (b == 0) klm_mod.KlmModel.argmax(slot_logits) else hip_gpu.sampleTopP(slot_logits, temp, top_p, rng);
            cur_toks[b] = nxt;
            total_len[b] += 1;
            if (capture_taps) {
                const lp = tokenLogProb(slot_logits, nxt);
                sum_logp[b] += lp;
                if (nn_tok_cnt[b] == 0 or lp < min_logp[b]) min_logp[b] = lp;
                nn_tok_cnt[b] += 1;
            }

            // Start of a new turn right after `<VM_OUT>`: `<VM_END>` or `EOS` stops cleanly!
            if (cur_turn_ids[b].items.len == 0) {
                if (nxt == vm_end_id or nxt == eos_id) {
                    clean_stop[b] = true;
                    if (capture_taps) finishing[b] = true else finished[b] = true;
                    continue;
                }
                const is_exec_start = (nxt == vm_bc_id or nxt == vm_sat_id or nxt == vm_csp_id or nxt == vm_fol_id or nxt == vm_eqn_id);
                if (!is_exec_start or slot_turns[b] >= max_turns) {
                    if (capture_taps) finishing[b] = true else finished[b] = true;
                    continue;
                }
            }
            try cur_turn_ids[b].append(gpa, nxt);

            if (nxt == eos_id or nxt == vm_end_id) {
                const t_v0 = Io.Timestamp.now(io, .boot);
                const cmd_txt = try tokenizer.decode(gpa, cur_turn_ids[b].items, false);
                gpa.free(last_cmd[b]);
                last_cmd[b] = cmd_txt;
                cur_turn_ids[b].clearRetainingCapacity();

                const trimmed_cmd = std.mem.trim(u8, cmd_txt, " \t\r\n");
                if (std.mem.startsWith(u8, trimmed_cmd, "<VM_SAT>") or
                    std.mem.startsWith(u8, trimmed_cmd, "<VM_CSP>") or
                    std.mem.startsWith(u8, trimmed_cmd, "<VM_FOL>") or
                    std.mem.startsWith(u8, trimmed_cmd, "<VM_EQN>"))
                {
                    if (logic_vm.dispatchLogic(gpa, trimmed_cmd)) |maybe_lres| {
                        if (maybe_lres) |lres_val| {
                            var lres = lres_val;
                            slot_ok[b] = true;
                            slot_turns[b] += 1;
                            gpa.free(last_ans[b]);
                            last_ans[b] = lres.output; // transfer ownership!
                            lres.output = &.{};
                            if (slot_turns[b] >= max_turns) {
                                if (capture_taps) finishing[b] = true else finished[b] = true;
                            } else {
                                const inj_s = try std.fmt.allocPrint(gpa, "<VM_OUT>{s}</VM_OUT>", .{last_ans[b]});
                                defer gpa.free(inj_s);
                                const inj_ids = try tokenizer.encode(gpa, inj_s);
                                defer gpa.free(inj_ids);
                                pending_host[b].clearRetainingCapacity();
                                try pending_host[b].appendSlice(gpa, inj_ids);
                                pending_cur[b] = 0;
                            }
                        } else {
                            slot_ok[b] = false;
                            slot_err[b] = "SYNTAX";
                            if (slot_repairs[b] < max_repairs) {
                                slot_repairs[b] += 1;
                                const err_s = "<VM_ERR>SYNTAX</VM_ERR>";
                                const err_ids = try tokenizer.encode(gpa, err_s);
                                defer gpa.free(err_ids);
                                pending_host[b].clearRetainingCapacity();
                                try pending_host[b].appendSlice(gpa, err_ids);
                                pending_cur[b] = 0;
                            } else {
                                if (capture_taps) finishing[b] = true else finished[b] = true;
                            }
                        }
                    } else |lerr| {
                        const etag = errTagFromVm(lerr);
                        slot_ok[b] = false;
                        slot_err[b] = etag;
                        if (slot_repairs[b] < max_repairs) {
                            slot_repairs[b] += 1;
                            const err_s = try std.fmt.allocPrint(gpa, "<VM_ERR>{s}</VM_ERR>", .{etag});
                            defer gpa.free(err_s);
                            const err_ids = try tokenizer.encode(gpa, err_s);
                            defer gpa.free(err_ids);
                            pending_host[b].clearRetainingCapacity();
                            try pending_host[b].appendSlice(gpa, err_ids);
                            pending_cur[b] = 0;
                        } else {
                            if (capture_taps) finishing[b] = true else finished[b] = true;
                        }
                    }
                } else if (vm.parseProgram(cmd_txt, prog_buf)) |n_prog| {
                    if (is_countdown) {
                        if (n_prompt_ints >= 2) {
                            const ck = verifyCountdownProg(prog_buf[0..n_prog], prompt_ints[0 .. n_prompt_ints - 1], prompt_ints[n_prompt_ints - 1]);
                            slot_ok[b] = ck.legal;
                            if (ck.legal) {
                                gpa.free(last_ans[b]);
                                last_ans[b] = try std.fmt.allocPrint(gpa, "{d}", .{ck.value});
                            }
                        }
                        if (capture_taps) finishing[b] = true else finished[b] = true;
                    } else {
                        if (bc_engine.runWithOutputs(prog_buf[0..n_prog], prompt_ints, out_ints[b].items)) |res| {
                            slot_ok[b] = true;
                            slot_turns[b] += 1;
                            const out_s = try res.formatOutput(gpa);
                            gpa.free(last_ans[b]);
                            last_ans[b] = out_s;
                            var ext: [32]i64 = undefined;
                            const ne = vm.extractContextIntegers(out_s, &ext);
                            for (ext[0..ne]) |v| try out_ints[b].append(gpa, v);
                            if (slot_turns[b] >= max_turns) {
                                if (capture_taps) finishing[b] = true else finished[b] = true;
                            } else {
                                const inj_s = try std.fmt.allocPrint(gpa, "<VM_OUT>{s}</VM_OUT>", .{out_s});
                                defer gpa.free(inj_s);
                                const inj_ids = try tokenizer.encode(gpa, inj_s);
                                defer gpa.free(inj_ids);
                                pending_host[b].clearRetainingCapacity();
                                try pending_host[b].appendSlice(gpa, inj_ids);
                                pending_cur[b] = 0;
                            }
                        } else |_| {
                            slot_ok[b] = false;
                            if (capture_taps) finishing[b] = true else finished[b] = true;
                        }
                    }
                } else |_| {
                    slot_ok[b] = false;
                    if (capture_taps) finishing[b] = true else finished[b] = true;
                }
                vm_ns += @intCast(t_v0.untilNow(io, .boot).nanoseconds);
            }
        }
    }
    const dec_ms = @as(f64, @floatFromInt(t_dec.untilNow(io, .boot).nanoseconds)) / 1e6;

    // Optional Zero-Extra-FLOP 530K ORM Verifier scoring (< 30 us per candidate!)
    var ver_logits: [hip_gpu.MAX_BATCH]f32 = @splat(0.0);
    var ver_us: f64 = 0.0;
    if (verifier) |ver| {
        const t_vr = Io.Timestamp.now(io, .boot);
        for (0..N) |b| {
            const mean_lp: f32 = if (nn_tok_cnt[b] > 0) @floatCast(sum_logp[b] / @as(f64, @floatFromInt(nn_tok_cnt[b]))) else -10.0;
            const st = ver_mod.TraceStats{
                .turns = slot_turns[b],
                .total_len = total_len[b],
                .mean_logp = mean_lp,
                .min_logp = if (nn_tok_cnt[b] > 0) min_logp[b] else -10.0,
                .clean_stop = clean_stop[b],
                .vm_ok = slot_ok[b],
            };
            ver_logits[b] = ver.score(&b15_snap[b], &b23_snap[b], st);
            if (ver_scores_out) |vso| {
                if (slot_ok[b] and expected_ans.len > 0) {
                    const lbl: u8 = if (std.mem.eql(u8, last_ans[b], expected_ans)) 1 else 0;
                    try vso.append(gpa, .{ .score = ver_logits[b], .label = lbl });
                }
            }
        }
        ver_us = @as(f64, @floatFromInt(t_vr.untilNow(io, .boot).nanoseconds)) / 1e3;
    }

    // Tally verified votes + Verifier-Weighted Majority + Top-1!
    const Vote = struct { ans: []u8, count: usize, ver_weight: f64, first_slot: usize, cmd: []u8 };
    var votes: std.ArrayList(Vote) = .empty;
    defer {
        for (votes.items) |v| {
            gpa.free(v.ans);
            gpa.free(v.cmd);
        }
        votes.deinit(gpa);
    }

    var n_legal: usize = 0;
    var n_exact: usize = 0;
    var exact_slot: ?usize = null;
    var top1_slot: ?usize = null;
    var top1_score: f32 = -std.math.inf(f32);
    for (0..N) |b| {
        if (!slot_ok[b] or last_ans[b].len == 0) continue;
        n_legal += 1;
        const is_ex = expected_ans.len > 0 and std.mem.eql(u8, last_ans[b], expected_ans);
        if (is_ex) {
            n_exact += 1;
            if (exact_slot == null) exact_slot = b;
        }
        if (use_ver and ver_logits[b] > top1_score) {
            top1_score = ver_logits[b];
            top1_slot = b;
        }
        const vw: f64 = if (use_ver) @as(f64, ver_mod.OrmVerifier.prob(ver_logits[b])) else 1.0;
        var found = false;
        for (votes.items) |*vt| {
            if (std.mem.eql(u8, vt.ans, last_ans[b])) {
                vt.count += 1;
                vt.ver_weight += vw;
                found = true;
                break;
            }
        }
        if (!found) {
            try votes.append(gpa, .{
                .ans = try gpa.dupe(u8, last_ans[b]),
                .count = 1,
                .ver_weight = vw,
                .first_slot = b,
                .cmd = try gpa.dupe(u8, last_cmd[b]),
            });
        }
    }

    // Optional binary dump of mixed hard-contrast traces (`0 < n_exact < n_legal`) for instant 530K ORM training!
    if (dump_ver_out) |dvo| {
        if (n_exact > 0 and n_exact < n_legal and expected_ans.len > 0) {
            for (0..N) |b| {
                if (!slot_ok[b] or last_ans[b].len == 0) continue;
                try dvo.appendSlice(gpa, &b15_snap[b]);
                try dvo.appendSlice(gpa, &b23_snap[b]);
                const mean_lp: f32 = if (nn_tok_cnt[b] > 0) @floatCast(sum_logp[b] / @as(f64, @floatFromInt(nn_tok_cnt[b]))) else -10.0;
                const min_lp: f32 = if (nn_tok_cnt[b] > 0) min_logp[b] else -10.0;
                const lbl_f: f32 = if (std.mem.eql(u8, last_ans[b], expected_ans)) 1.0 else 0.0;
                const meta_vals = [_]f32{
                    @as(f32, @floatFromInt(slot_turns[b])) / 6.0,
                    @as(f32, @floatFromInt(total_len[b])) / 256.0,
                    mean_lp,
                    min_lp / 5.0,
                    if (clean_stop[b]) 1.0 else 0.0,
                    1.0, // vm_ok == true
                    lbl_f,
                    @floatFromInt(group_id),
                };
                try dvo.appendSlice(gpa, &meta_vals);
            }
        }
    }

    // Optional STaR + On-Policy `<VM_ERR>` Trap JSONL dump for Direction 2 Expert Iteration!
    if (dump_star_out) |dso| {
        const g_ex = slot_ok[0] and expected_ans.len > 0 and std.mem.eql(u8, last_ans[0], expected_ans);
        try dso.appendSlice(gpa, "{\"prompt\":");
        try appendJsonEscaped(gpa, dso, raw_prompt);
        try dso.appendSlice(gpa, ",\"gold\":");
        try appendJsonEscaped(gpa, dso, expected_ans);
        try dso.appendSlice(gpa, if (slot_ok[0]) ",\"greedy_legal\":true" else ",\"greedy_legal\":false");
        try dso.appendSlice(gpa, if (g_ex) ",\"greedy_exact\":true" else ",\"greedy_exact\":false");
        try dso.appendSlice(gpa, ",\"greedy_cmd\":");
        try appendJsonEscaped(gpa, dso, last_cmd[0]);
        try dso.appendSlice(gpa, ",\"greedy_err\":");
        try appendJsonEscaped(gpa, dso, slot_err[0]);
        // Up to 3 distinct verified-exact commands across all N slots (shortest first preferred downstream)
        try dso.appendSlice(gpa, ",\"exact_cmds\":[");
        var ex_written: usize = 0;
        var seen_ex: [3][]const u8 = undefined;
        for (0..N) |b| {
            if (ex_written >= 3) break;
            if (!slot_ok[b] or last_ans[b].len == 0 or expected_ans.len == 0) continue;
            if (!std.mem.eql(u8, last_ans[b], expected_ans)) continue;
            var dup = false;
            for (0..ex_written) |k| {
                if (std.mem.eql(u8, seen_ex[k], last_cmd[b])) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (ex_written > 0) try dso.append(gpa, ',');
            try appendJsonEscaped(gpa, dso, last_cmd[b]);
            seen_ex[ex_written] = last_cmd[b];
            ex_written += 1;
        }
        try dso.appendSlice(gpa, "],\"trapped\":[");
        // Up to 2 distinct real on-policy trapped `{cmd, err}` rollouts!
        var tr_written: usize = 0;
        var seen_tr: [2][]const u8 = undefined;
        for (0..N) |b| {
            if (tr_written >= 2) break;
            if (slot_ok[b] or slot_err[b].len == 0 or last_cmd[b].len == 0) continue;
            var dup = false;
            for (0..tr_written) |k| {
                if (std.mem.eql(u8, seen_tr[k], last_cmd[b])) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (tr_written > 0) try dso.append(gpa, ',');
            try dso.appendSlice(gpa, "{\"cmd\":");
            try appendJsonEscaped(gpa, dso, last_cmd[b]);
            try dso.appendSlice(gpa, ",\"err\":");
            try appendJsonEscaped(gpa, dso, slot_err[b]);
            try dso.append(gpa, '}');
            seen_tr[tr_written] = last_cmd[b];
            tr_written += 1;
        }
        try dso.appendSlice(gpa, "]}\n");
    }

    var any_rep = false;
    for (0..N) |b| {
        if (slot_repairs[b] > 0 and slot_ok[b]) {
            any_rep = true;
            break;
        }
    }

    var best_ans = try gpa.dupe(u8, "");
    var best_cmd = try gpa.dupe(u8, "");
    var best_votes: usize = 0;
    var best_ver_w: f64 = 0.0;
    var maj_exact = false;
    var ver_wmaj_exact = false;
    const ver_top1_exact = if (top1_slot) |ts| (expected_ans.len > 0 and std.mem.eql(u8, last_ans[ts], expected_ans)) else false;

    if (is_countdown and exact_slot != null) {
        const es = exact_slot.?;
        gpa.free(best_ans);
        gpa.free(best_cmd);
        best_ans = try gpa.dupe(u8, last_ans[es]);
        best_cmd = try gpa.dupe(u8, last_cmd[es]);
        best_votes = n_exact;
        maj_exact = true;
        ver_wmaj_exact = true;
    } else if (votes.items.len > 0) {
        var maj_idx: usize = 0;
        var wmaj_idx: usize = 0;
        for (votes.items, 0..) |vt, idx| {
            if (vt.count > votes.items[maj_idx].count or
                (vt.count == votes.items[maj_idx].count and vt.first_slot < votes.items[maj_idx].first_slot))
            {
                maj_idx = idx;
            }
            if (vt.ver_weight > votes.items[wmaj_idx].ver_weight) {
                wmaj_idx = idx;
            }
        }
        maj_exact = expected_ans.len > 0 and std.mem.eql(u8, votes.items[maj_idx].ans, expected_ans);
        ver_wmaj_exact = expected_ans.len > 0 and std.mem.eql(u8, votes.items[wmaj_idx].ans, expected_ans);
        const pick = if (use_ver) wmaj_idx else maj_idx;
        gpa.free(best_ans);
        gpa.free(best_cmd);
        best_ans = try gpa.dupe(u8, votes.items[pick].ans);
        best_cmd = try gpa.dupe(u8, votes.items[pick].cmd);
        best_votes = votes.items[pick].count;
        best_ver_w = votes.items[pick].ver_weight;
    }

    const top1_ans_s = if (top1_slot) |ts| try gpa.dupe(u8, last_ans[ts]) else try gpa.dupe(u8, best_ans);
    const top1_cmd_s = if (top1_slot) |ts| try gpa.dupe(u8, last_cmd[ts]) else try gpa.dupe(u8, best_cmd);
    const top1_p: f32 = if (use_ver and top1_slot != null) ver_mod.OrmVerifier.prob(top1_score) else 1.0;
    const mean_best_p: f32 = if (use_ver and best_votes > 0) @floatCast(best_ver_w / @as(f64, @floatFromInt(best_votes))) else 1.0;

    return .{
        .greedy_legal = slot_ok[0],
        .greedy_exact = slot_ok[0] and expected_ans.len > 0 and std.mem.eql(u8, last_ans[0], expected_ans),
        .greedy_repaired = slot_repairs[0] > 0 and slot_ok[0],
        .any_repaired = any_rep,
        .maj_exact = maj_exact,
        .ver_top1_exact = ver_top1_exact,
        .ver_wmaj_exact = ver_wmaj_exact,
        .pass_at_n = n_exact > 0,
        .n_legal = n_legal,
        .n_exact = n_exact,
        .steps = total_steps,
        .dec_ms = dec_ms,
        .vm_us = @as(f64, @floatFromInt(vm_ns)) / 1e3,
        .ver_us = ver_us,
        .greedy_ans = try gpa.dupe(u8, last_ans[0]),
        .best_ans = best_ans,
        .best_cmd = best_cmd,
        .best_votes = best_votes,
        .best_ver_weight = best_ver_w,
        .best_ver_prob = mean_best_p,
        .top1_ans = top1_ans_s,
        .top1_cmd = top1_cmd_s,
        .top1_prob = top1_p,
    };
}

/// Direction A + B Showcase: Parallel Batched GPU (`B=1..32`) + Zig `BytecodeVM` + Zero-FLOP 530K ORM Verifier!
fn runBestOfN(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model_path: []const u8,
    tok_path: []const u8,
    adapter_path: []const u8,
    triad_path: ?[]const u8,
    verifier_path: ?[]const u8,
    dump_ver_bin_path: ?[]const u8,
    dump_star_jsonl_path: ?[]const u8,
    max_repairs: u32,
    rope_mode: klm_mod.RopeMode,
    gpu_fp32: bool,
    max_ctx: usize,
    max_tokens: usize,
    n_candidates: usize,
    temp: f32,
    top_p: f32,
    seed: u64,
    mode: []const u8,
    raw_prompt: []const u8,
    batch_file: ?[]const u8,
) !void {
    const N = std.math.clamp(n_candidates, 1, hip_gpu.MAX_BATCH);
    const is_countdown = std.mem.eql(u8, mode, "countdown");
    const t_load = Io.Timestamp.now(io, .boot);
    var tokenizer = try tok_mod.Tokenizer.load(gpa, io, tok_path);
    defer tokenizer.deinit();
    var eng = try RuntimeEngine.init(gpa, io, model_path, adapter_path, rope_mode, .gpu, gpu_fp32, false, 1, max_ctx, N);
    defer eng.deinit();
    var orm_ver: ?ver_mod.OrmVerifier = null;
    if (verifier_path) |vp| {
        orm_ver = try ver_mod.OrmVerifier.load(gpa, io, vp);
    }
    defer if (orm_ver) |*v| v.deinit();
    const ver_ptr: ?*const ver_mod.OrmVerifier = if (orm_ver) |*v| v else null;
    const load_ms = @as(f64, @floatFromInt(t_load.untilNow(io, .boot).nanoseconds)) / 1e6;

    const gpu = &eng.gpu.?;
    const cache = &eng.gpu_cache.?;
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    if (batch_file == null) {
        var alarm: u8 = 0;
        var h_bucket: []const u8 = "LOW";
        if (triad_path) |tp| {
            var sensor = try triad_mod.TriadSensor.load(gpa, io, tp);
            defer sensor.deinit();
            const raw_ids = try tokenizer.encode(gpa, raw_prompt);
            defer gpa.free(raw_ids);
            const tel = try eng.sense(gpa, &sensor, raw_ids);
            alarm = tel.alarm;
            h_bucket = tel.hBucket();
        }
        var exp_s: []u8 = try gpa.dupe(u8, "");
        defer gpa.free(exp_s);
        if (is_countdown) {
            var pbuf: [64]i64 = undefined;
            const np = vm.extractContextIntegers(raw_prompt, &pbuf);
            if (np >= 2) {
                gpa.free(exp_s);
                exp_s = try std.fmt.allocPrint(gpa, "{d}", .{pbuf[np - 1]});
            }
        }
        var res = try runOneBestOfN(gpa, io, &tokenizer, gpu, cache, ver_ptr, null, null, null, max_repairs, 0, N, max_tokens, temp, top_p, rng, is_countdown, alarm, h_bucket, raw_prompt, exp_s);
        defer res.deinit(gpa);
        const batch_toks = res.steps * N;
        try out.print("[klm-vm best-of-n] mode={s} N={d} temp={d:.2} verifier={} vram={d:.1}MiB (free_after={d}MiB) load={d:.1}ms\n", .{
            mode, N, temp, ver_ptr != null, eng.totalVramMib(), gpu.free_vram_after_mib, load_ms,
        });
        try out.print("  batched_decode={d} steps x {d} slots = {d} slot-toks in {d:.2}ms ({d:.1} agg tok/s) | vm_verify={d:.1}us | orm_score={d:.1}us\n", .{
            res.steps, N, batch_toks, res.dec_ms, @as(f64, @floatFromInt(batch_toks)) / @max(res.dec_ms / 1000.0, 1e-6), res.vm_us, res.ver_us,
        });
        try out.print("  verified={d}/{d} | BEST_ANSWER={s} (votes={d}/{d}, ver_w={d:.2}) | greedy={s}\n  WINNING_BC: {s}\n", .{
            res.n_legal, N, res.best_ans, res.best_votes, N, res.best_ver_weight, res.greedy_ans, res.best_cmd,
        });
        return;
    }

    // Batch JSONL evaluation mode (Countdown, GSM8K, SVAMP, ArithMark, GSM-Symbolic!)
    const file = try Io.Dir.cwd().openFile(io, batch_file.?, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const fbuf = try gpa.alloc(u8, @intCast(stat.size));
    defer gpa.free(fbuf);
    _ = try file.readPositionalAll(io, fbuf, 0);

    var n_total: usize = 0;
    var n_greedy_legal: usize = 0;
    var n_greedy_exact: usize = 0;
    var n_greedy_repaired: usize = 0;
    var n_any_repaired: usize = 0;
    var n_maj_exact: usize = 0;
    var n_ver_top1: usize = 0;
    var n_ver_wmaj: usize = 0;
    var n_pass_at_n: usize = 0;
    var tot_slot_toks: usize = 0;
    var tot_dec_ms: f64 = 0.0;
    var tot_vm_us: f64 = 0.0;
    var tot_ver_us: f64 = 0.0;
    var ver_scores: std.ArrayList(ver_mod.ScoreLabel) = .empty;
    defer ver_scores.deinit(gpa);
    var dump_ver_buf: std.ArrayList(f32) = .empty;
    defer dump_ver_buf.deinit(gpa);
    const dump_ptr: ?*std.ArrayList(f32) = if (dump_ver_bin_path != null) &dump_ver_buf else null;
    var dump_star_buf: std.ArrayList(u8) = .empty;
    defer dump_star_buf.deinit(gpa);
    const star_ptr: ?*std.ArrayList(u8) = if (dump_star_jsonl_path != null) &dump_star_buf else null;

    var lines = std.mem.splitScalar(u8, fbuf, '\n');
    while (lines.next()) |line| {
        const tr = std.mem.trim(u8, line, " \t\r");
        if (tr.len == 0) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tr, .{});
        defer parsed.deinit();
        const p = parsed.value.object.get("prompt").?.string;
        const exp = if (parsed.value.object.get("expected_answer")) |ev| (if (ev == .string) ev.string else "") else "";

        var res = try runOneBestOfN(gpa, io, &tokenizer, gpu, cache, ver_ptr, &ver_scores, dump_ptr, star_ptr, max_repairs, n_total, N, max_tokens, temp, top_p, rng, is_countdown, 0, "LOW", p, exp);
        defer res.deinit(gpa);

        n_total += 1;
        if (res.greedy_legal) n_greedy_legal += 1;
        if (res.greedy_exact) n_greedy_exact += 1;
        if (res.greedy_repaired) n_greedy_repaired += 1;
        if (res.any_repaired) n_any_repaired += 1;
        if (res.maj_exact) n_maj_exact += 1;
        if (res.ver_top1_exact) n_ver_top1 += 1;
        if (res.ver_wmaj_exact) n_ver_wmaj += 1;
        if (res.pass_at_n) n_pass_at_n += 1;
        tot_slot_toks += res.steps * N;
        tot_dec_ms += res.dec_ms;
        tot_vm_us += res.vm_us;
        tot_ver_us += res.ver_us;
    }

    if (dump_ver_bin_path) |dp| {
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = dp, .data = std.mem.sliceAsBytes(dump_ver_buf.items) });
        try out.print("DUMPED_VER_BIN path={s} traces={d} bytes={d}\n", .{
            dp, dump_ver_buf.items.len / 1032, dump_ver_buf.items.len * @sizeOf(f32),
        });
    }
    if (dump_star_jsonl_path) |sp| {
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = sp, .data = dump_star_buf.items });
        try out.print("DUMPED_STAR_JSONL path={s} rows={d} bytes={d}\n", .{
            sp, n_total, dump_star_buf.items.len,
        });
    }

    const nf: f64 = @floatFromInt(@max(n_total, 1));
    if (ver_ptr != null) {
        const auc = try ver_mod.computeAuroc(gpa, ver_scores.items);
        try out.print(
            "BEST_OF_N_SUMMARY mode={s} N={d} temp={d:.2} repair={d} verifier=true vram={d:.1}MiB prompts={d} | greedy_legal={d}/{d} ({d:.1}%) greedy_exact={d}/{d} ({d:.1}%) repaired={d}/{d} | maj={d}/{d} ({d:.1}%) | ver_top1={d}/{d} ({d:.1}%) | ver_wmaj={d}/{d} ({d:.1}%) | pass_at_N={d}/{d} ({d:.1}%) | ver_auroc={d:.4} | agg_tok_s={d:.1} total_dec_s={d:.1} vm_ms={d:.1} orm_ms={d:.1}\n",
            .{
                mode, N, temp, max_repairs, eng.totalVramMib(), n_total,
                n_greedy_legal, n_total, 100.0 * @as(f64, @floatFromInt(n_greedy_legal)) / nf,
                n_greedy_exact, n_total, 100.0 * @as(f64, @floatFromInt(n_greedy_exact)) / nf,
                n_greedy_repaired, n_any_repaired,
                n_maj_exact, n_total, 100.0 * @as(f64, @floatFromInt(n_maj_exact)) / nf,
                n_ver_top1, n_total, 100.0 * @as(f64, @floatFromInt(n_ver_top1)) / nf,
                n_ver_wmaj, n_total, 100.0 * @as(f64, @floatFromInt(n_ver_wmaj)) / nf,
                n_pass_at_n, n_total, 100.0 * @as(f64, @floatFromInt(n_pass_at_n)) / nf,
                auc,
                @as(f64, @floatFromInt(tot_slot_toks)) / @max(tot_dec_ms / 1000.0, 1e-6),
                tot_dec_ms / 1000.0, tot_vm_us / 1000.0, tot_ver_us / 1000.0,
            },
        );
    } else {
        try out.print(
            "BEST_OF_N_SUMMARY mode={s} N={d} temp={d:.2} repair={d} vram={d:.1}MiB prompts={d} | greedy_legal={d}/{d} ({d:.1}%) greedy_exact={d}/{d} ({d:.1}%) repaired={d}/{d} | maj_or_ver_exact={d}/{d} ({d:.1}%) | pass_at_N={d}/{d} ({d:.1}%) | agg_tok_s={d:.1} total_dec_s={d:.1} total_vm_ms={d:.2}\n",
            .{
                mode, N, temp, max_repairs, eng.totalVramMib(), n_total,
                n_greedy_legal, n_total, 100.0 * @as(f64, @floatFromInt(n_greedy_legal)) / nf,
                n_greedy_exact, n_total, 100.0 * @as(f64, @floatFromInt(n_greedy_exact)) / nf,
                n_greedy_repaired, n_any_repaired,
                n_maj_exact, n_total, 100.0 * @as(f64, @floatFromInt(n_maj_exact)) / nf,
                n_pass_at_n, n_total, 100.0 * @as(f64, @floatFromInt(n_pass_at_n)) / nf,
                @as(f64, @floatFromInt(tot_slot_toks)) / @max(tot_dec_ms / 1000.0, 1e-6),
                tot_dec_ms / 1000.0, tot_vm_us / 1000.0,
            },
        );
    }
}

test "verifyCountdownProg accepts legal RPN and blocks all cheats" {
    const nums = [_]i64{ 25, 7, 3, 2 };
    var buf: [64]vm.Instruction = undefined;
    const good_n = try vm.parseProgram("<VM_BC><VM_OP_PUSH>0<VM_OP_CTX_INT><VM_OP_PUSH>1<VM_OP_CTX_INT><VM_OP_MUL><VM_OP_PUSH>2<VM_OP_CTX_INT><VM_OP_PUSH>3<VM_OP_CTX_INT><VM_OP_MUL><VM_OP_ADD><VM_OP_HALT><VM_END>", &buf);
    const ck = verifyCountdownProg(buf[0..good_n], &nums, 181);
    try std.testing.expect(ck.legal and ck.exact and ck.value == 181);
    // Block reading target ctx(4)
    const c1 = try vm.parseProgram("<VM_BC><VM_OP_PUSH>4<VM_OP_CTX_INT><VM_OP_HALT><VM_END>", &buf);
    try std.testing.expect(!verifyCountdownProg(buf[0..c1], &nums, 181).legal);
    // Block raw literal
    const c2 = try vm.parseProgram("<VM_BC><VM_OP_PUSH>181<VM_OP_HALT><VM_END>", &buf);
    try std.testing.expect(!verifyCountdownProg(buf[0..c2], &nums, 181).legal);
    // Block duplicate index
    const c3 = try vm.parseProgram("<VM_BC><VM_OP_PUSH>0<VM_OP_CTX_INT><VM_OP_PUSH>0<VM_OP_CTX_INT><VM_OP_ADD><VM_OP_HALT><VM_END>", &buf);
    try std.testing.expect(!verifyCountdownProg(buf[0..c3], &nums, 50).legal);
    // Block non-exact division (7 / 2)
    const c4 = try vm.parseProgram("<VM_BC><VM_OP_PUSH>1<VM_OP_CTX_INT><VM_OP_PUSH>3<VM_OP_CTX_INT><VM_OP_DIV><VM_OP_HALT><VM_END>", &buf);
    try std.testing.expect(!verifyCountdownProg(buf[0..c4], &nums, 3).legal);
}

const AgentOpts = struct {
    verifier: ?*const ver_mod.OrmVerifier = null,
    humility_probe: ?*const ver_mod.OrmVerifier = null,
    humility_thr: f32 = 0.35,
    orm_min_prob: f32 = 0.0,
    chat_n: usize = 1,
    max_big_cycles: u32 = 3,
    rng: std.Random,
};

const BigCycleRes = struct {
    ok: bool,
    answer: []u8,
    cycles: u32,
    exec_ms: f64,
};

fn looksLikeRefusalOrEmpty(s: []const u8) bool {
    const tr = std.mem.trim(u8, s, " \t\r\n");
    if (tr.len == 0) return true;
    var low_buf: [128]u8 = undefined;
    const n = @min(tr.len, low_buf.len);
    for (0..n) |i| low_buf[i] = std.ascii.toLower(tr[i]);
    const lo = low_buf[0..n];
    return std.mem.indexOf(u8, lo, "i don't know") != null or
        std.mem.indexOf(u8, lo, "cannot determine") != null or
        std.mem.indexOf(u8, lo, "unable to answer") != null;
}

fn containsWordNum(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        const left_ok = (idx == 0) or (!std.ascii.isDigit(haystack[idx - 1]) and haystack[idx - 1] != '.');
        const right_idx = idx + needle.len;
        const right_ok = (right_idx >= haystack.len) or (!std.ascii.isDigit(haystack[right_idx]) and haystack[right_idx] != '.');
        if (left_ok and right_ok) return true;
        pos = idx + 1;
    }
    return false;
}

/// Bounded closed-loop `<VM_BIG>` retry + asymmetric symbolic verification/critique cycle (`max_cycles <= 3`)!
fn escalateWithCycles(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    backend_kind: http_mod.BackendKind,
    opencode_key: ?[]const u8,
    raw_prompt: []const u8,
    local_candidate: ?[]const u8,
    max_cycles_in: u32,
    debug_mode: bool,
    json_out: bool,
) !BigCycleRes {
    const max_c: u32 = @max(1, @min(max_cycles_in, 3));
    var total_ms: f64 = 0.0;
    var best_ans: []u8 = try gpa.dupe(u8, "");
    var ok = false;
    var cycles: u32 = 0;

    var cur_prompt: []u8 = try gpa.dupe(u8, raw_prompt);
    defer gpa.free(cur_prompt);

    for (0..max_c) |ci| {
        cycles += 1;
        var esc = try http_mod.escalate(gpa, io, backend_kind, cur_prompt, opencode_key);
        defer esc.deinit(gpa);
        total_ms += esc.latency_ms;
        const got_ok = (esc.status_code >= 200 and esc.status_code < 300 and !looksLikeRefusalOrEmpty(esc.answer));

        if (debug_mode and !json_out) {
            try out.print("[DEBUG BIG_CYCLE {d}/{d}] status={d} ok={} ms={d:.1}\n", .{
                cycles, max_c, esc.status_code, got_ok, esc.latency_ms,
            });
        }

        if (got_ok) {
            const same_as_prev = (best_ans.len > 0 and std.mem.eql(u8, best_ans, esc.answer));
            gpa.free(best_ans);
            best_ans = try gpa.dupe(u8, esc.answer);
            ok = true;

            if (local_candidate) |lc| {
                if (lc.len > 0) {
                    if (containsWordNum(best_ans, lc)) {
                        if (debug_mode and !json_out) {
                            try out.print("[DEBUG BIG_CYCLE] VERIFIED agreement with local VM candidate '{s}'\n", .{lc});
                        }
                        break;
                    }
                    if (ci + 1 < max_c and !same_as_prev) {
                        const prev_snip = best_ans[0..@min(best_ans.len, 180)];
                        const critique = try std.fmt.allocPrint(
                            gpa,
                            "Question: {s}\nA fast symbolic check suggested '{s}', while an earlier answer was: \"{s}\". Carefully check for any wording trap or arithmetic mistake, and give the concise final verified answer.",
                            .{ raw_prompt, lc, prev_snip },
                        );
                        gpa.free(cur_prompt);
                        cur_prompt = critique;
                        continue;
                    }
                }
            }
            break;
        }

        if (ci + 1 < max_c) {
            const retry_p = try std.fmt.allocPrint(
                gpa,
                "Please answer carefully and concisely (give a direct final answer): {s}",
                .{raw_prompt},
            );
            gpa.free(cur_prompt);
            cur_prompt = retry_p;
        }
    }

    return .{ .ok = ok, .answer = best_ans, .cycles = cycles, .exec_ms = total_ms };
}

/// Complete Two-Pass 4-Quadrant Native Zig Epistemic Orchestra Conductor (Pass-1 TRIAD+Nk+Humility -> Pass-2 Adaptive B=N / ISA v4 + 3-Cycle BIG)!
fn runAgent(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model_path: []const u8,
    tok_path: []const u8,
    adapter_path: []const u8,
    triad_path: []const u8,
    engram_nk_path: ?[]const u8,
    principal_path: ?[]const u8,
    verifier_path: ?[]const u8,
    humility_probe_path: ?[]const u8,
    humility_thr: f32,
    orm_min_prob: f32,
    chat_n: usize,
    max_big_cycles: u32,
    backend_kind: http_mod.BackendKind,
    opencode_key: ?[]const u8,
    rope_mode: klm_mod.RopeMode,
    device: DeviceKind,
    gpu_fp32: bool,
    use_q8: bool,
    n_threads: usize,
    max_ctx: usize,
    max_tokens: usize,
    debug_mode: bool,
    single_prompt: []const u8,
    batch_file: ?[]const u8,
) !void {
    const t_load = Io.Timestamp.now(io, .boot);
    const eff_n: usize = if (device == .gpu) std.math.clamp(chat_n, 1, hip_gpu.MAX_BATCH) else 1;
    var tokenizer = try tok_mod.Tokenizer.load(gpa, io, tok_path);
    defer tokenizer.deinit();
    var eng = try RuntimeEngine.init(gpa, io, model_path, adapter_path, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, eff_n);
    defer eng.deinit();
    var sensor = try triad_mod.TriadSensor.load(gpa, io, triad_path);
    defer sensor.deinit();
    if (engram_nk_path) |nkp| try sensor.loadEngramNk(gpa, io, nkp);
    var pstore = if (principal_path) |pp|
        try princ_mod.PrincipalStore.load(gpa, io, pp)
    else
        princ_mod.PrincipalStore.load(gpa, io, "data/principal_store.json") catch princ_mod.PrincipalStore.initEmpty(gpa);
    defer pstore.deinit();
    var orm_ver: ?ver_mod.OrmVerifier = if (verifier_path) |vp| try ver_mod.OrmVerifier.load(gpa, io, vp) else null;
    defer if (orm_ver) |*v| v.deinit();
    var hum_probe: ?ver_mod.OrmVerifier = if (humility_probe_path) |hp| try ver_mod.OrmVerifier.load(gpa, io, hp) else null;
    defer if (hum_probe) |*h| h.deinit();
    var prng = std.Random.DefaultPrng.init(42);
    const opts = AgentOpts{
        .verifier = if (orm_ver) |*v| v else null,
        .humility_probe = if (hum_probe) |*h| h else null,
        .humility_thr = humility_thr,
        .orm_min_prob = orm_min_prob,
        .chat_n = eff_n,
        .max_big_cycles = max_big_cycles,
        .rng = prng.random(),
    };
    const load_ms = @as(f64, @floatFromInt(t_load.untilNow(io, .boot).nanoseconds)) / 1e6;

    if (batch_file == null) {
        try out.print("[klm-vm agent] loaded in {d:.1}ms (device={s}, vram={d:.1}MiB, chat_n={d}, orm={}, humility={}, big_cycles={d}, backend={s}, principal_facts={d}, debug={})\n", .{
            load_ms, @tagName(device), eng.totalVramMib(), eff_n, opts.verifier != null, opts.humility_probe != null, max_big_cycles, @tagName(backend_kind), pstore.facts.items.len, debug_mode,
        });
        try runOneAgentTurn(gpa, io, out, &tokenizer, &eng, &sensor, &pstore, opts, backend_kind, opencode_key, max_tokens, debug_mode, single_prompt, "", false);
        return;
    }

    const file = try Io.Dir.cwd().openFile(io, batch_file.?, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const fbuf = try gpa.alloc(u8, @intCast(stat.size));
    defer gpa.free(fbuf);
    _ = try file.readPositionalAll(io, fbuf, 0);

    var lines = std.mem.splitScalar(u8, fbuf, '\n');
    while (lines.next()) |line| {
        const tr = std.mem.trim(u8, line, " \t\r");
        if (tr.len == 0) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tr, .{});
        defer parsed.deinit();
        const p = parsed.value.object.get("prompt").?.string;
        const fault: []const u8 = if (parsed.value.object.get("inject_fault")) |fv| (if (fv == .string) fv.string else "") else "";
        try runOneAgentTurn(gpa, io, out, &tokenizer, &eng, &sensor, &pstore, opts, backend_kind, opencode_key, max_tokens, debug_mode, p, fault, true);
        try out.flush();
    }
}

/// Interactive Grand Conductor v2 `klm-vm chat` REPL (Adaptive GPU B=N + Humility/ORM Gates + 3-Cycle BIG + Principal + `/debug`!)
fn runChatRepl(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model_path: []const u8,
    tok_path: []const u8,
    adapter_path: []const u8,
    triad_path: []const u8,
    engram_nk_path: ?[]const u8,
    principal_path: []const u8,
    verifier_path: ?[]const u8,
    humility_probe_path: ?[]const u8,
    humility_thr: f32,
    orm_min_prob: f32,
    chat_n: usize,
    max_big_cycles: u32,
    initial_backend: http_mod.BackendKind,
    opencode_key: ?[]const u8,
    rope_mode: klm_mod.RopeMode,
    device: DeviceKind,
    gpu_fp32: bool,
    use_q8: bool,
    n_threads: usize,
    max_ctx: usize,
    max_tokens: usize,
    initial_debug: bool,
) !void {
    const t_load = Io.Timestamp.now(io, .boot);
    const eff_n: usize = if (device == .gpu) std.math.clamp(chat_n, 1, hip_gpu.MAX_BATCH) else 1;
    var tokenizer = try tok_mod.Tokenizer.load(gpa, io, tok_path);
    defer tokenizer.deinit();
    var eng = try RuntimeEngine.init(gpa, io, model_path, adapter_path, rope_mode, device, gpu_fp32, use_q8, n_threads, max_ctx, eff_n);
    defer eng.deinit();
    var sensor = try triad_mod.TriadSensor.load(gpa, io, triad_path);
    defer sensor.deinit();
    if (engram_nk_path) |nkp| try sensor.loadEngramNk(gpa, io, nkp);
    var pstore = princ_mod.PrincipalStore.load(gpa, io, principal_path) catch princ_mod.PrincipalStore.initEmpty(gpa);
    defer pstore.deinit();
    if (pstore.path == null) pstore.path = try gpa.dupe(u8, principal_path);
    var orm_ver: ?ver_mod.OrmVerifier = if (verifier_path) |vp| try ver_mod.OrmVerifier.load(gpa, io, vp) else null;
    defer if (orm_ver) |*v| v.deinit();
    var hum_probe: ?ver_mod.OrmVerifier = if (humility_probe_path) |hp| try ver_mod.OrmVerifier.load(gpa, io, hp) else null;
    defer if (hum_probe) |*h| h.deinit();
    var prng = std.Random.DefaultPrng.init(42);
    const opts = AgentOpts{
        .verifier = if (orm_ver) |*v| v else null,
        .humility_probe = if (hum_probe) |*h| h else null,
        .humility_thr = humility_thr,
        .orm_min_prob = orm_min_prob,
        .chat_n = eff_n,
        .max_big_cycles = max_big_cycles,
        .rng = prng.random(),
    };
    const load_ms = @as(f64, @floatFromInt(t_load.untilNow(io, .boot).nanoseconds)) / 1e6;

    var backend = initial_backend;
    var debug_on = initial_debug;
    var turns_done: usize = 0;
    try out.print("[klm-vm chat] ready in {d:.1}ms | device={s} vram={d:.1}MiB chat_n={d} orm={} humility={} big_cycles={d} backend={s} principal_facts={d} debug={}\n", .{
        load_ms, @tagName(device), eng.totalVramMib(), eff_n, opts.verifier != null, opts.humility_probe != null, max_big_cycles, @tagName(backend), pstore.facts.items.len, debug_on,
    });
    try out.print("Commands: /debug | /principal list | /principal set <key> <value> [aliases_csv] | /backend strata|opencode|stub | /stats | /quit\n", .{});
    try out.flush();

    var stdin_buf: [4096]u8 = undefined;
    var stdin_fr: Io.File.Reader = .init(.stdin(), io, &stdin_buf);
    const inp = &stdin_fr.interface;

    while (true) {
        try out.print("\nklm-vm> ", .{});
        try out.flush();
        const raw_line = (try inp.takeDelimiter('\n')) orelse break;
        const line = std.mem.trim(u8, raw_line, " \t\r\n");
        if (line.len == 0) continue;

        if (std.mem.eql(u8, line, "/quit") or std.mem.eql(u8, line, "/exit")) {
            try out.print("[klm-vm chat] goodbye ({d} turns served).\n", .{turns_done});
            break;
        }
        if (std.mem.eql(u8, line, "/debug")) {
            debug_on = !debug_on;
            try out.print("[klm-vm chat] debug={}\n", .{debug_on});
            continue;
        }
        if (std.mem.eql(u8, line, "/stats")) {
            try out.print("[klm-vm chat] turns={d} device={s} vram={d:.1}MiB chat_n={d} orm={} humility={} backend={s} principal_facts={d} debug={}\n", .{
                turns_done, @tagName(device), eng.totalVramMib(), eff_n, opts.verifier != null, opts.humility_probe != null, @tagName(backend), pstore.facts.items.len, debug_on,
            });
            continue;
        }
        if (std.mem.startsWith(u8, line, "/backend ")) {
            backend = http_mod.BackendKind.fromStr(std.mem.trim(u8, line[9..], " \t"));
            try out.print("[klm-vm chat] backend switched -> {s}\n", .{@tagName(backend)});
            continue;
        }
        if (std.mem.eql(u8, line, "/principal list")) {
            try pstore.printAll(out);
            continue;
        }
        if (std.mem.startsWith(u8, line, "/principal set ")) {
            var parts = std.mem.tokenizeScalar(u8, line[15..], ' ');
            const k = parts.next() orelse continue;
            const v = parts.next() orelse continue;
            const al = parts.next() orelse "";
            try pstore.setFact(k, v, v, al);
            try pstore.save(io);
            try out.print("[PrincipalStore] updated '{s}' = '{s}' (persisted to {s})\n", .{ k, v, principal_path });
            continue;
        }

        try runOneAgentTurn(gpa, io, out, &tokenizer, &eng, &sensor, &pstore, opts, backend, opencode_key, max_tokens, debug_on, line, "", false);
        turns_done += 1;
        try out.flush();
    }
}

fn stripTagWrap(raw: []const u8, open_tag: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, s, open_tag)) s = s[open_tag.len..];
    if (std.mem.indexOf(u8, s, "<VM_END>")) |pos| s = s[0..pos];
    return std.mem.trim(u8, s, " \t\r\n");
}

fn softmaxProbOf(logits: []const f32, target: u32) f32 {
    if (target >= logits.len) return 0.0;
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (v > max_v) max_v = v;
    }
    var sum_e: f64 = 0.0;
    for (logits) |v| sum_e += @exp(@as(f64, v - max_v));
    return @floatCast(@exp(@as(f64, logits[target] - max_v)) / sum_e);
}

fn printIntSlice(out: *Io.Writer, label: []const u8, vals: []const i64) !void {
    try out.print("{s}=[", .{label});
    for (vals, 0..) |v, idx| {
        if (idx > 0) try out.print(", ", .{});
        try out.print("{d}", .{v});
    }
    try out.print("]", .{});
}

fn runOneAgentTurn(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    tokenizer: *const tok_mod.Tokenizer,
    eng: *RuntimeEngine,
    sensor: *const triad_mod.TriadSensor,
    pstore: *const princ_mod.PrincipalStore,
    opts: AgentOpts,
    backend_kind: http_mod.BackendKind,
    opencode_key: ?[]const u8,
    max_tokens: usize,
    debug_mode: bool,
    raw_prompt: []const u8,
    inject_fault: []const u8,
    json_out: bool,
) !void {
    // ---- Pass 1: Live TRIAD sensing on untouched stock KLM-1.6 (adapter OFF) ----
    const raw_ids = try tokenizer.encode(gpa, raw_prompt);
    defer gpa.free(raw_ids);
    const t_p1 = Io.Timestamp.now(io, .boot);
    const tel = try eng.sense(gpa, sensor, raw_ids);
    const p1_ms = @as(f64, @floatFromInt(t_p1.untilNow(io, .boot).nanoseconds)) / 1e6;

    // Zero-extra-FLOP Pre-Execution Humility Probe (< 25 us on CPU!)
    var hum_p: f32 = 1.0;
    if (opts.humility_probe) |hp| {
        const h6 = tel.humilityStats(raw_ids.len);
        hum_p = ver_mod.OrmVerifier.prob(hp.scoreRaw(&tel.last_b15, &tel.last_b23, &h6));
    }

    if (debug_mode and !json_out) {
        try out.print(
            "[DEBUG P1] toks={d} | pca={d:.1} (z={d:.2}) | nll={d:.2} (z={d:.2}) | rff={d:.4} (z={d:.2}) | score={d:.2} vs thr={d:.2} => alarm={d} | H={d:.2} ({s}) | nk_u={d:.4} | hum_p={d:.3}\n",
            .{ raw_ids.len, tel.pca_val, tel.z_pca, tel.nll_val, tel.z_nll, tel.rff_val, tel.z_rff, tel.triad_score, tel.triad_thr, tel.alarm, tel.entropy, tel.hBucket(), tel.nk_uncert, hum_p },
        );
        if (tel.top_nll_count > 0) {
            try out.print("[DEBUG P1] top surprise tokens:", .{});
            for (0..tel.top_nll_count) |k| {
                const pos = tel.top_nll_pos[k];
                if (pos < raw_ids.len) {
                    const piece = try tokenizer.decode(gpa, raw_ids[pos .. pos + 1], false);
                    defer gpa.free(piece);
                    try out.print(" tok[{d}]='{s}'(nll={d:.2})", .{ pos, piece, tel.top_nll_val[k] });
                }
            }
            try out.print("\n", .{});
        }
    }

    // ---- Pass 2: Router decode with surgical +40 VM vocab + LoRA ON ----
    eng.setAdapter(true);
    try eng.reset();
    const wrapped = try std.fmt.allocPrint(
        gpa,
        "[TEL alarm={d} H={s}]\nQ: {s}\nA: ",
        .{ tel.alarm, tel.hBucket(), raw_prompt },
    );
    defer gpa.free(wrapped);
    const wrapped_ids = try tokenizer.encode(gpa, wrapped);
    defer gpa.free(wrapped_ids);

    const t_p2 = Io.Timestamp.now(io, .boot);
    var logits = try eng.prefill(wrapped_ids);

    if (debug_mode and !json_out and logits.len >= klm_mod.KlmConfig.ORIG_VOCAB + vm.VmToken.COUNT) {
        const p_bc = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_bc));
        const p_eqn = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_eqn));
        const p_sat = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_sat));
        const p_csp = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_csp));
        const p_fol = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_fol));
        const p_sh = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_sh));
        const p_say = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_say));
        const p_big = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_big));
        const p_princ = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_princ));
        const p_loc = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_local));
        const p_abst = softmaxProbOf(logits, @intFromEnum(vm.VmToken.vm_abst));
        try out.print(
            "[DEBUG P2] header=[TEL alarm={d} H={s}] | probs: EQN={d:.3} SAT={d:.3} CSP={d:.3} FOL={d:.3} BC={d:.3} SH={d:.3} SAY={d:.3} BIG={d:.3} PRINC={d:.3} LOCAL={d:.3} ABST={d:.3}\n",
            .{ tel.alarm, tel.hBucket(), p_eqn, p_sat, p_csp, p_fol, p_bc, p_sh, p_say, p_big, p_princ, p_loc, p_abst },
        );
    }

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(gpa);
    for (0..max_tokens) |_| {
        const nxt = klm_mod.KlmModel.argmax(logits);
        try gen_ids.append(gpa, nxt);
        logits = try eng.step(nxt);
        if (nxt == klm_mod.KlmConfig.EOS_ID or nxt == @intFromEnum(vm.VmToken.vm_end)) break;
    }
    const p2_ms = @as(f64, @floatFromInt(t_p2.untilNow(io, .boot).nanoseconds)) / 1e6;
    const raw_cmd = try tokenizer.decode(gpa, gen_ids.items, false);
    defer gpa.free(raw_cmd);

    // ---- Dispatch: Dual-Memory VM / Principal / Local (Adapter OFF) / Abstain / Live HTTP Escalation ----
    var parsed_op: []const u8 = "NONE";
    var vm_ok: bool = false;
    var vm_steps: u32 = 0;
    var vm_turns: u32 = 0;
    var exec_ms: f64 = 0.0;
    var total_p2_ms: f64 = p2_ms;
    var total_gen_toks: usize = gen_ids.items.len;
    var ans_buf: []u8 = try gpa.dupe(u8, "");
    defer gpa.free(ans_buf);
    var full_trace: std.ArrayList(u8) = .empty;
    defer full_trace.deinit(gpa);
    try full_trace.appendSlice(gpa, raw_cmd);

    if (gen_ids.items.len > 0) {
        if (vm.VmToken.fromId(gen_ids.items[0])) |first_tok| {
            switch (first_tok) {
                .vm_local => {
                    parsed_op = "LOCAL";
                    const t_loc = Io.Timestamp.now(io, .boot);
                    eng.setAdapter(false);
                    try eng.reset();
                    logits = try eng.prefill(raw_ids);
                    var loc_ids: std.ArrayList(u32) = .empty;
                    defer loc_ids.deinit(gpa);
                    for (0..18) |_| {
                        const nxt = klm_mod.KlmModel.argmax(logits);
                        if (nxt == klm_mod.KlmConfig.EOS_ID) break;
                        try loc_ids.append(gpa, nxt);
                        logits = try eng.step(nxt);
                    }
                    exec_ms = @as(f64, @floatFromInt(t_loc.untilNow(io, .boot).nanoseconds)) / 1e6;
                    vm_ok = true;
                    vm_steps = 1;
                    gpa.free(ans_buf);
                    const dec_loc = try tokenizer.decode(gpa, loc_ids.items, true);
                    defer gpa.free(dec_loc);
                    ans_buf = try gpa.dupe(u8, std.mem.trim(u8, dec_loc, " \t\r\n"));
                },
                .vm_abst => {
                    parsed_op = "ABSTAIN";
                    vm_ok = true;
                    vm_steps = 1;
                    gpa.free(ans_buf);
                    ans_buf = try gpa.dupe(u8, "open-ended stochastic query");
                },
                .vm_sh => {
                    parsed_op = "SHELL";
                    vm_ok = true;
                    vm_steps = 1;
                    vm_turns = 1;
                    gpa.free(ans_buf);
                    ans_buf = try gpa.dupe(u8, stripTagWrap(raw_cmd, "<VM_SH>"));
                },
                .vm_say => {
                    parsed_op = "SAY";
                    vm_ok = true;
                    vm_steps = 1;
                    vm_turns = 1;
                    gpa.free(ans_buf);
                    ans_buf = try gpa.dupe(u8, stripTagWrap(raw_cmd, "<VM_SAY>"));
                },
                .vm_bc, .vm_sat, .vm_csp, .vm_fol, .vm_eqn, .vm_big, .vm_princ => dispatch: {
                    // Gate 1 (Pre-Execution Humility Probe): block overconfident `<VM_EQN>`/`<VM_BC>` on lateral riddles/OOD!
                    if (opts.humility_probe != null and (first_tok == .vm_eqn or first_tok == .vm_bc) and hum_p < opts.humility_thr and backend_kind != .stub and inject_fault.len == 0) {
                        if (debug_mode and !json_out) {
                            try out.print("[DEBUG HUMILITY] p_local={d:.3} < thr={d:.2} => override {s} -> HUMILITY_OVERRIDE_BIG\n", .{
                                hum_p, opts.humility_thr, @tagName(first_tok),
                            });
                        }
                        const cyc = try escalateWithCycles(gpa, io, out, backend_kind, opencode_key, raw_prompt, null, opts.max_big_cycles, debug_mode, json_out);
                        parsed_op = "HUMILITY_BIG";
                        vm_ok = cyc.ok;
                        vm_turns = cyc.cycles;
                        vm_steps = cyc.cycles;
                        exec_ms = cyc.exec_ms;
                        gpa.free(ans_buf);
                        ans_buf = cyc.answer;
                        break :dispatch;
                    }

                    // Gate 2 (Adaptive Batched GPU Compute `--chat-n 8` + ORM + Turn-2 `<VM_ERR>` Self-Repair!):
                    if (eng.device == .gpu and opts.chat_n > 1 and (first_tok == .vm_eqn or first_tok == .vm_sat or first_tok == .vm_csp or first_tok == .vm_fol) and inject_fault.len == 0) {
                        const gpu_ptr = &eng.gpu.?;
                        const gcache_ptr = &eng.gpu_cache.?;
                        var bon = try runOneBestOfN(gpa, io, tokenizer, gpu_ptr, gcache_ptr, opts.verifier, null, null, null, 1, 0, opts.chat_n, max_tokens, 0.70, 0.95, opts.rng, false, tel.alarm, tel.hBucket(), raw_prompt, "");
                        defer bon.deinit(gpa);

                        const use_top1 = (first_tok == .vm_eqn and opts.verifier != null and bon.top1_ans.len > 0);
                        const chosen_ans = if (use_top1) bon.top1_ans else bon.best_ans;
                        const chosen_cmd = if (use_top1) bon.top1_cmd else bon.best_cmd;
                        const chosen_prob = if (use_top1) bon.top1_prob else bon.best_ver_prob;
                        const op_label = switch (first_tok) {
                            .vm_eqn => "EQN_BON",
                            .vm_sat => "SAT_BON",
                            .vm_csp => "CSP_BON",
                            .vm_fol => "FOL_BON",
                            else => "BON",
                        };
                        if (debug_mode and !json_out) {
                            try out.print("[DEBUG BON] N={d} legal={d}/{d} | best='{s}' votes={d} orm_p={d:.3} | dec={d:.1}ms vm={d:.1}us\n", .{
                                opts.chat_n, bon.n_legal, opts.chat_n, chosen_ans, bon.best_votes, chosen_prob, bon.dec_ms, bon.vm_us,
                            });
                        }
                        total_p2_ms = bon.dec_ms;
                        total_gen_toks = bon.steps;
                        exec_ms = bon.vm_us / 1000.0;
                        full_trace.clearRetainingCapacity();
                        try full_trace.appendSlice(gpa, chosen_cmd);

                        // Gate 3 (Post-Execution ORM Confidence Gate + Bounded 3-Cycle BIG Verify/Critique!):
                        const low_conf = (first_tok == .vm_eqn and opts.verifier != null and opts.orm_min_prob > 0.0 and chosen_prob < opts.orm_min_prob);
                        if (bon.n_legal > 0 and chosen_ans.len > 0 and !low_conf) {
                            parsed_op = op_label;
                            vm_ok = true;
                            vm_turns = if (bon.any_repaired) 2 else 1;
                            vm_steps = @intCast(bon.n_legal);
                            gpa.free(ans_buf);
                            ans_buf = try gpa.dupe(u8, chosen_ans);
                            break :dispatch;
                        } else if (backend_kind != .stub) {
                            if (debug_mode and !json_out) {
                                try out.print("[DEBUG ORM_GATE] low_conf={} (orm_p={d:.3} < {d:.2}) or no_legal => escalate 3-cycle BIG\n", .{
                                    low_conf, chosen_prob, opts.orm_min_prob,
                                });
                            }
                            const lc_opt: ?[]const u8 = if (chosen_ans.len > 0) chosen_ans else null;
                            const cyc = try escalateWithCycles(gpa, io, out, backend_kind, opencode_key, raw_prompt, lc_opt, opts.max_big_cycles, debug_mode, json_out);
                            parsed_op = if (low_conf) "ORM_BIG_CYCLE" else "BC_FALLBACK_BIG";
                            vm_ok = cyc.ok;
                            vm_turns = cyc.cycles;
                            vm_steps = cyc.cycles;
                            exec_ms += cyc.exec_ms;
                            gpa.free(ans_buf);
                            ans_buf = cyc.answer;
                            break :dispatch;
                        }
                    }

                    // Unified Horizon B Orchestra Conductor + ISA v3 Logic Loop (16-bit RAM + 65536 prompt_ints):
                    const prompt_ints_buf = try gpa.alloc(i64, 65536);
                    defer gpa.free(prompt_ints_buf);
                    const n_prompt_ints = vm.extractContextIntegers(raw_prompt, prompt_ints_buf);
                    const prompt_ints = prompt_ints_buf[0..n_prompt_ints];
                    const prog_buf = try gpa.alloc(vm.Instruction, 4096);
                    defer gpa.free(prog_buf);
                    var bc_engine = try vm.DefaultVM.init(gpa);
                    defer bc_engine.deinit(gpa);
                    var out_ints: std.ArrayList(i64) = .empty;
                    defer out_ints.deinit(gpa);

                    var cur_tok = first_tok;
                    var cur_cmd: []u8 = try gpa.dupe(u8, raw_cmd);
                    defer gpa.free(cur_cmd);
                    var fault_pending = inject_fault.len > 0;
                    var err_retries: u32 = 0;
                    var used_big = false;
                    var used_princ = false;
                    var used_bc = false;
                    var logic_op_tag: []const u8 = "";

                    for (0..4) |_| {
                        vm_turns += 1;
                        var turn_ok = false;
                        var turn_err: []const u8 = "VmError";
                        var turn_out: []u8 = try gpa.dupe(u8, "");
                        defer gpa.free(turn_out);
                        var display_override: ?[]u8 = null;
                        defer if (display_override) |d| gpa.free(d);

                        if (cur_tok == .vm_big) {
                            const sub_q = stripTagWrap(cur_cmd, "<VM_BIG>");
                            if (sub_q.len == 0) {
                                // Zero-arg `<VM_BIG><VM_END>`: full-prompt escalation via bounded multi-cycle loop!
                                parsed_op = "CALL_BIG";
                                if (debug_mode and !json_out) {
                                    try out.print("[DEBUG T{d}] CALL_BIG (bounded {d}-cycle escalation -> {s})\n", .{ vm_turns, opts.max_big_cycles, @tagName(backend_kind) });
                                }
                                const cyc = try escalateWithCycles(gpa, io, out, backend_kind, opencode_key, raw_prompt, null, opts.max_big_cycles, debug_mode, json_out);
                                exec_ms += cyc.exec_ms;
                                vm_ok = cyc.ok;
                                vm_steps += cyc.cycles;
                                gpa.free(ans_buf);
                                ans_buf = cyc.answer;
                                break;
                            }
                            // Parameterized `<VM_BIG>sub-question<VM_END>`: Orchestra Conductor sub-query!
                            used_big = true;
                            if (debug_mode and !json_out) {
                                try out.print("[DEBUG T{d}] BIG_SUBQ -> \"{s}\"\n", .{ vm_turns, sub_q });
                            }
                            var esc = try http_mod.escalate(gpa, io, backend_kind, sub_q, opencode_key);
                            defer esc.deinit(gpa);
                            exec_ms += esc.latency_ms;
                            if (esc.status_code >= 200 and esc.status_code < 300 and esc.answer.len > 0) {
                                turn_ok = true;
                                vm_steps += 1;
                                // Extract clean integer if big model replied with prose around a number!
                                var ext_ints: [64]i64 = undefined;
                                const n_ext = vm.extractContextIntegers(esc.answer, &ext_ints);
                                gpa.free(turn_out);
                                if (n_ext > 0) {
                                    turn_out = try std.fmt.allocPrint(gpa, "{d}", .{ext_ints[n_ext - 1]});
                                } else {
                                    turn_out = try gpa.dupe(u8, esc.answer);
                                }
                            } else {
                                turn_err = "BigBackendError";
                            }
                        } else if (cur_tok == .vm_princ) {
                            used_princ = true;
                            const t_vm = Io.Timestamp.now(io, .boot);
                            const sub_p = stripTagWrap(cur_cmd, "<VM_PRINC>");
                            const q_combined = try std.fmt.allocPrint(gpa, "{s} {s}", .{ raw_prompt, sub_p });
                            defer gpa.free(q_combined);
                            if (debug_mode and !json_out) {
                                try out.print("[DEBUG T{d}] PRINC query=\"{s}\"\n", .{ vm_turns, sub_p });
                            }
                            if (pstore.lookup(q_combined)) |hit| {
                                exec_ms += @as(f64, @floatFromInt(t_vm.untilNow(io, .boot).nanoseconds)) / 1e6;
                                turn_ok = true;
                                vm_steps += 1;
                                gpa.free(turn_out);
                                turn_out = try gpa.dupe(u8, hit.value);
                                display_override = try gpa.dupe(u8, hit.display);
                            } else {
                                turn_err = "PrincipalNotFound";
                            }
                        } else if (cur_tok == .vm_sat or cur_tok == .vm_csp or cur_tok == .vm_fol or cur_tok == .vm_eqn) {
                            used_bc = true;
                            logic_op_tag = switch (cur_tok) {
                                .vm_sat => "SAT",
                                .vm_csp => "CSP",
                                .vm_fol => "FOL",
                                .vm_eqn => "EQN",
                                else => "LOGIC",
                            };
                            if (debug_mode and !json_out) {
                                try out.print("[DEBUG T{d}] {s} cmd={s}\n", .{ vm_turns, logic_op_tag, cur_cmd });
                            }
                            const t_vm = Io.Timestamp.now(io, .boot);
                            if (logic_vm.dispatchLogic(gpa, cur_cmd)) |maybe_lres| {
                                if (maybe_lres) |lres_val| {
                                    var lres = lres_val;
                                    exec_ms += @as(f64, @floatFromInt(t_vm.untilNow(io, .boot).nanoseconds)) / 1e6;
                                    turn_ok = true;
                                    vm_steps += lres.steps;
                                    gpa.free(turn_out);
                                    turn_out = lres.output;
                                    lres.output = &.{};
                                } else {
                                    turn_err = "SYNTAX";
                                }
                            } else |err| {
                                turn_err = errTagFromVm(err);
                            }
                        } else {
                            used_bc = true;
                            if (fault_pending) {
                                fault_pending = false;
                                turn_ok = false;
                                turn_err = inject_fault;
                            } else {
                                if (vm.parseProgram(cur_cmd, prog_buf)) |n_prog| {
                                    if (debug_mode and !json_out) {
                                        const dis = try vm.formatDisasm(gpa, prog_buf[0..n_prog]);
                                        defer gpa.free(dis);
                                        try out.print("[DEBUG T{d}] BC ", .{vm_turns});
                                        try printIntSlice(out, "prompt_ints", prompt_ints);
                                        try out.print(" ", .{});
                                        try printIntSlice(out, "out_ints", out_ints.items);
                                        try out.print("\n[DEBUG T{d}] disasm ({d} insns): {s}\n", .{ vm_turns, n_prog, dis });
                                    }
                                    const t_vm = Io.Timestamp.now(io, .boot);
                                    if (bc_engine.runWithOutputs(prog_buf[0..n_prog], prompt_ints, out_ints.items)) |res| {
                                        exec_ms += @as(f64, @floatFromInt(t_vm.untilNow(io, .boot).nanoseconds)) / 1e6;
                                        turn_ok = true;
                                        vm_steps += res.steps;
                                        gpa.free(turn_out);
                                        turn_out = try res.formatOutput(gpa);
                                    } else |err| {
                                        turn_err = @errorName(err);
                                    }
                                } else |err| {
                                    turn_err = @errorName(err);
                                }
                            }
                        }

                        var host_inj: []u8 = undefined;
                        if (turn_ok) {
                            vm_ok = true;
                            gpa.free(ans_buf);
                            ans_buf = try gpa.dupe(u8, if (display_override) |d| d else turn_out);
                            host_inj = try std.fmt.allocPrint(gpa, "<VM_OUT>{s}</VM_OUT>", .{turn_out});
                            var new_outs: [256]i64 = undefined;
                            const n_new = vm.extractContextIntegers(turn_out, &new_outs);
                            for (new_outs[0..n_new]) |ov| try out_ints.append(gpa, ov);
                            if (debug_mode and !json_out) {
                                try out.print("[DEBUG T{d}] => OK {s}\n", .{ vm_turns, host_inj });
                            }
                        } else {
                            vm_ok = false;
                            err_retries += 1;
                            host_inj = try std.fmt.allocPrint(gpa, "<VM_ERR>{s}</VM_ERR>", .{turn_err});
                            if (debug_mode and !json_out) {
                                try out.print("[DEBUG T{d}] => TRAP {s} (retry #{d})\n", .{ vm_turns, host_inj, err_retries });
                            }
                        }
                        defer gpa.free(host_inj);
                        try full_trace.appendSlice(gpa, host_inj);

                        // Inject `<VM_OUT>` or `<VM_ERR>` directly into live cache (zero re-prefill!)
                        const t_cont = Io.Timestamp.now(io, .boot);
                        const inj_ids = try tokenizer.encode(gpa, host_inj);
                        defer gpa.free(inj_ids);
                        logits = try eng.prefill(inj_ids);

                        // Next NN decision token: `<VM_BC>`, `<VM_BIG>`, `<VM_PRINC>` -> continue; `<VM_END>`/EOS -> stop!
                        const next_tok_id = klm_mod.KlmModel.argmax(logits);
                        total_gen_toks += 1;
                        if (vm.VmToken.fromId(next_tok_id)) |ntok| {
                            if ((ntok == .vm_bc or ntok == .vm_sat or ntok == .vm_csp or ntok == .vm_fol or ntok == .vm_eqn or ntok == .vm_big or ntok == .vm_princ) and err_retries <= 2) {
                                var turn_ids: std.ArrayList(u32) = .empty;
                                defer turn_ids.deinit(gpa);
                                try turn_ids.append(gpa, next_tok_id);
                                logits = try eng.step(next_tok_id);
                                for (0..max_tokens) |_| {
                                    const nt = klm_mod.KlmModel.argmax(logits);
                                    try turn_ids.append(gpa, nt);
                                    total_gen_toks += 1;
                                    logits = try eng.step(nt);
                                    if (nt == klm_mod.KlmConfig.EOS_ID or nt == @intFromEnum(vm.VmToken.vm_end)) break;
                                }
                                total_p2_ms += @as(f64, @floatFromInt(t_cont.untilNow(io, .boot).nanoseconds)) / 1e6;
                                gpa.free(cur_cmd);
                                cur_cmd = try tokenizer.decode(gpa, turn_ids.items, false);
                                try full_trace.appendSlice(gpa, cur_cmd);
                                cur_tok = ntok;
                                continue;
                            }
                        }
                        total_p2_ms += @as(f64, @floatFromInt(t_cont.untilNow(io, .boot).nanoseconds)) / 1e6;
                        break;
                    }

                    if (std.mem.eql(u8, parsed_op, "NONE")) {
                        if (used_big and used_bc) {
                            parsed_op = "ORCH";
                        } else if (used_princ and used_bc) {
                            parsed_op = "ORCH_PRINC";
                        } else if (used_princ) {
                            parsed_op = "PRINCIPAL";
                        } else if (used_big) {
                            parsed_op = "CALL_BIG";
                        } else if (logic_op_tag.len > 0) {
                            parsed_op = logic_op_tag;
                        } else {
                            parsed_op = "BC";
                        }
                    }

                    // Safety net: if emitted bytecode still fails after self-debug, escalate via bounded 3-cycle loop!
                    if (!vm_ok and backend_kind != .stub) {
                        const cyc = try escalateWithCycles(gpa, io, out, backend_kind, opencode_key, raw_prompt, null, opts.max_big_cycles, debug_mode, json_out);
                        exec_ms = cyc.exec_ms;
                        vm_ok = cyc.ok;
                        parsed_op = "BC_FALLBACK_BIG";
                        gpa.free(ans_buf);
                        ans_buf = cyc.answer;
                    }
                },
                else => {},
            }
        }
    }

    if (json_out) {
        const ep = try http_mod.jsonEscape(gpa, raw_prompt);
        defer gpa.free(ep);
        const ec = try http_mod.jsonEscape(gpa, full_trace.items);
        defer gpa.free(ec);
        const ea = try http_mod.jsonEscape(gpa, ans_buf);
        defer gpa.free(ea);
        try out.print("{{\"prompt\":\"{s}\",\"triad\":{d:.2},\"alarm\":{d},\"entropy\":{d:.2},\"h_bucket\":\"{s}\",\"nk_u\":{d:.4},\"parsed_op\":\"{s}\",\"gen_tokens\":{d},\"vm_turns\":{d},\"raw_cmd\":\"{s}\",\"vm_ok\":{},\"vm_steps\":{d},\"answer\":\"{s}\",\"pass1_ms\":{d:.1},\"pass2_ms\":{d:.1},\"exec_ms\":{d:.2}}}\n", .{
            ep, tel.triad_score, tel.alarm, tel.entropy, tel.hBucket(), tel.nk_uncert, parsed_op, total_gen_toks, vm_turns, ec, vm_ok, vm_steps, ea, p1_ms, total_p2_ms, exec_ms,
        });
    } else {
        try out.print("PASS1 TRIAD: score={d:.2} alarm={d} H={d:.2} ({s}) nk_u={d:.3} [{d:.1}ms]\n", .{
            tel.triad_score, tel.alarm, tel.entropy, tel.hBucket(), tel.nk_uncert, p1_ms,
        });
        try out.print("PASS2 ROUTE: op={s} (turns={d}, {d} toks, {d:.1}ms) trace={s}\n", .{
            parsed_op, vm_turns, total_gen_toks, total_p2_ms, full_trace.items,
        });
        try out.print("RESULT (ok={}, steps={d}, exec={d:.2}ms): {s}\n", .{
            vm_ok, vm_steps, exec_ms, ans_buf,
        });
    }
}

test "normalizeAndroidArgv strips bionic injected exe path" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const bionic_args = [_][:0]const u8{
        "./klm-vm",
        "/data/data/com.termux/files/home/klm-mobile/klm-vm",
        "serve",
        "--port",
        "8089",
    };
    const fixed = try normalizeAndroidArgv(arena, &bionic_args);
    try std.testing.expectEqual(@as(usize, 4), fixed.len);
    try std.testing.expectEqualStrings("./klm-vm", fixed[0]);
    try std.testing.expectEqualStrings("serve", fixed[1]);
    try std.testing.expectEqualStrings("--port", fixed[2]);
    try std.testing.expectEqualStrings("8089", fixed[3]);

    const normal_args = [_][:0]const u8{ "./klm-vm", "serve", "--port", "8089" };
    const unchanged = try normalizeAndroidArgv(arena, &normal_args);
    try std.testing.expectEqual(@as(usize, 4), unchanged.len);
    try std.testing.expectEqualStrings("serve", unchanged[1]);

    const other_abs = [_][:0]const u8{ "./klm-vm", "/tmp/model.klmq" };
    const unchanged_abs = try normalizeAndroidArgv(arena, &other_abs);
    try std.testing.expectEqual(@as(usize, 2), unchanged_abs.len);
    try std.testing.expectEqualStrings("/tmp/model.klmq", unchanged_abs[1]);
}
