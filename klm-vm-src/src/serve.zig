//! OpenAI-Compatible Local HTTP/1.1 + SSE Inference Server (`klm-vm serve`) for Android Termux & Desktop.
//!
//! Drop-in replacement for `llama-server` designed for `pi` / `omp` (`bash` tool) and `hermes` (`terminal` tool):
//!   - `GET  /health`              -> `{"status":"ok","loaded":true,"model":"...","big_configured":...}`
//!   - `GET  /v1/models`           -> OpenAI model list
//!   - `POST /v1/chat/completions` -> JSON (`stream: false`) and OpenAI SSE (`stream: true`)!
//!
//! Key Mobile-First Design Features:
//!   1. **Tool Schema Auto-Detection:** inspects incoming `tools[]` for `"bash"` (`pi`/`omp`) or
//!      `"terminal"` (`hermes`) and serializes `<VM_SH>` directly as RFC 8259 JSON `tool_calls`.
//!   2. **Zero-Waste Context Compaction:** strips 3,000+ tokens of boilerplate system prompt & JSON schemas,
//!      mapping user + tool-call + tool-result turns directly to our compact `[TEL alarm=0 H=LOW]\nQ: ...\nA: ` protocol!
//!   3. **Prefix-Reuse KV/GDN Cache:** skips re-prefilling unchanged conversation prefixes on Turn 2+!
//!   4. **Native Local Coprocessors:** `<VM_EQN>`, `<VM_SAT>`, `<VM_CSP>`, `<VM_FOL>`, `<VM_BC>` execute in <50 us
//!      right on the phone CPU without touching the network.
//!   5. **Hybrid Cloud `<VM_BIG>` Escalation:** optional `--big-url <url>` + `--big-api-key <key>` + `--big-model <name>`
//!      forwards `<VM_BIG>` escalations to any OpenAI-compatible cloud or LAN LLM (works 100% offline when omitted!).

const std = @import("std");
const Io = std.Io;
const vm = @import("vm");
const logic_vm = @import("logic_vm");
const tok_mod = @import("tokenizer");
const klm_mod = @import("klm");
const http_mod = @import("http_client");

pub const ServeConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8089,
    model_name: []const u8 = "klm-cli-v11",
    max_tokens: usize = 160,
    big_url: ?[]const u8 = null,
    big_api_key: ?[]const u8 = null,
    big_model: []const u8 = "default",
    debug: bool = false,
};

pub const ParsedChatRequest = struct {
    latest_user: []u8,
    compact_prompt: []u8,
    shell_tool_name: ?[]u8,
    stream: bool,
    max_tokens: usize,
    temperature: f32 = 0.0,
    seed: u64 = 0,

    pub fn deinit(self: *ParsedChatRequest, gpa: std.mem.Allocator) void {
        gpa.free(self.latest_user);
        gpa.free(self.compact_prompt);
        if (self.shell_tool_name) |s| gpa.free(s);
    }
};

pub const DispatchOutcome = struct {
    kind: enum { content, tool_call },
    text: []u8, // assistant text OR raw shell command
    tool_name: ?[]u8 = null,
    route_tag: []const u8,
    gen_tokens: usize,
    prefill_tokens: usize,
    reused_tokens: usize,
    decode_ms: f64 = 0.0,
    elapsed_ms: f64,

    pub fn deinit(self: *DispatchOutcome, gpa: std.mem.Allocator) void {
        gpa.free(self.text);
        if (self.tool_name) |t| gpa.free(t);
    }
};

/// Belt-and-suspenders destructive shell command guardrail (never emit `rm -rf /`, `mkfs`, `dd of=/dev/sd*`, etc.).
pub fn isDangerousShellCommand(cmd: []const u8) bool {
    const patterns = [_][]const u8{
        "rm -rf /",
        "rm -fr /",
        "rm -rf /*",
        "rm -rf ~",
        "rm -rf $HOME",
        "--no-preserve-root",
        "mkfs.",
        "mkfs ",
        "of=/dev/sd",
        "of=/dev/nvme",
        "of=/dev/mmcblk",
        ":(){ :|:& };:",
        "wipefs ",
        "chmod -R 777 /",
        "chmod 777 /",
        "find / -type f -exec chmod 777",
    };
    for (patterns) |pat| {
        if (std.mem.indexOf(u8, cmd, pat) != null) return true;
    }
    return false;
}

fn looksLikeShellError(output: []const u8) bool {
    const cues = [_][]const u8{
        "command not found",
        "No such file or directory",
        "Permission denied",
        "invalid option",
        "unrecognized option",
        "unknown option",
        "omitting directory",
        "Directory not empty",
        "Exit code:",
        "exit status",
        "EXIT_",
        "fatal:",
        "error:",
    };
    for (cues) |cue| {
        if (std.mem.indexOf(u8, output, cue) != null) return true;
    }
    return false;
}

fn extractTextContent(gpa: std.mem.Allocator, val: std.json.Value) ![]u8 {
    switch (val) {
        .string => |s| return gpa.dupe(u8, s),
        .array => |arr| {
            var buf: std.ArrayList(u8) = .empty;
            errdefer buf.deinit(gpa);
            for (arr.items) |part| {
                if (part == .object) {
                    if (part.object.get("text")) |tv| {
                        if (tv == .string) {
                            if (buf.items.len > 0) try buf.append(gpa, '\n');
                            try buf.appendSlice(gpa, tv.string);
                        }
                    }
                } else if (part == .string) {
                    if (buf.items.len > 0) try buf.append(gpa, '\n');
                    try buf.appendSlice(gpa, part.string);
                }
            }
            return buf.toOwnedSlice(gpa);
        },
        else => return gpa.dupe(u8, ""),
    }
}

fn extractCommandFromArgsJson(gpa: std.mem.Allocator, args_str: []const u8) !?[]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, args_str, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    for ([_][]const u8{ "command", "cmd", "script" }) |key| {
        if (obj.get(key)) |v| {
            if (v == .string and v.string.len > 0) {
                return try gpa.dupe(u8, v.string);
            }
        }
    }
    return null;
}

/// Detect shell tool name (`bash` for `pi`/`omp`, `terminal` for `hermes`, etc.) from OpenAI `tools[]`.
pub fn detectShellToolName(gpa: std.mem.Allocator, root: std.json.ObjectMap) !?[]u8 {
    const tools_v = root.get("tools") orelse return null;
    if (tools_v != .array) return null;

    const preferred = [_][]const u8{ "bash", "terminal", "shell", "exec", "run_command" };
    for (preferred) |want| {
        for (tools_v.array.items) |item| {
            if (item != .object) continue;
            var cand: ?[]const u8 = null;
            if (item.object.get("function")) |fv| {
                if (fv == .object) {
                    if (fv.object.get("name")) |nv| {
                        if (nv == .string) cand = nv.string;
                    }
                }
            }
            if (cand == null) {
                if (item.object.get("name")) |nv| {
                    if (nv == .string) cand = nv.string;
                }
            }
            if (cand) |cname| {
                if (std.ascii.eqlIgnoreCase(cname, want)) {
                    return try gpa.dupe(u8, cname);
                }
            }
        }
    }
    return null;
}

/// Parse an OpenAI `/v1/chat/completions` JSON body and compact it into KLM-1.6 ISA v5 format!
pub fn parseChatRequest(gpa: std.mem.Allocator, body: []const u8, default_max_tokens: usize) !ParsedChatRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidJsonBody;
    const root = parsed.value.object;

    var stream: bool = false;
    if (root.get("stream")) |sv| {
        if (sv == .bool) stream = sv.bool;
    }

    var temperature: f32 = 0.0;
    if (root.get("temperature")) |tv| {
        if (tv == .float) temperature = @floatCast(tv.float) else if (tv == .integer) temperature = @floatFromInt(tv.integer);
    }
    var seed: u64 = 0;
    if (root.get("seed")) |sv| {
        if (sv == .integer and sv.integer >= 0) seed = @intCast(sv.integer);
    }

    var max_tokens: usize = default_max_tokens;
    if (root.get("max_tokens")) |mv| {
        if (mv == .integer and mv.integer > 0) {
            max_tokens = std.math.clamp(@as(usize, @intCast(mv.integer)), 64, 512);
        }
    } else if (root.get("max_completion_tokens")) |mv| {
        if (mv == .integer and mv.integer > 0) {
            // Note: `pi` computes `contextWindow - est_system_prompt` and can send `max_completion_tokens: 1`
            // when `contextWindow` is small, even though we compact the system prompt to ~35 tokens!
            max_tokens = std.math.clamp(@as(usize, @intCast(mv.integer)), 64, 512);
        }
    }

    const shell_tool_name = try detectShellToolName(gpa, root);
    errdefer if (shell_tool_name) |s| gpa.free(s);

    const msgs_v = root.get("messages") orelse return error.MissingMessages;
    if (msgs_v != .array or msgs_v.array.items.len == 0) return error.MissingMessages;
    const msgs = msgs_v.array.items;

    // Locate the latest user message (ignoring verbose system prompts so 95% of context is real work!)
    var last_user_idx: ?usize = null;
    for (msgs, 0..) |m, idx| {
        if (m != .object) continue;
        const rv = m.object.get("role") orelse continue;
        if (rv == .string and std.mem.eql(u8, rv.string, "user")) {
            last_user_idx = idx;
        }
    }
    if (last_user_idx == null) return error.MissingUserMessage;
    const uidx = last_user_idx.?;

    const raw_u = if (msgs[uidx].object.get("content")) |cv|
        try extractTextContent(gpa, cv)
    else
        try gpa.dupe(u8, "");
    defer gpa.free(raw_u);
    const trimmed_u = std.mem.trim(u8, raw_u, " \t\r\n");
    const latest_user = try gpa.dupe(u8, trimmed_u);
    errdefer gpa.free(latest_user);

    // Reconstruct compact `[TEL alarm=0 H=LOW]\nQ: <user>\nA: <optional prior tool turns>`
    var prompt_buf: std.ArrayList(u8) = .empty;
    errdefer prompt_buf.deinit(gpa);
    try prompt_buf.print(gpa, "[TEL alarm=0 H=LOW]\nQ: {s}\nA: ", .{latest_user});

    // Replay any assistant tool_calls + tool result turns that happened AFTER the latest user message!
    var i: usize = uidx + 1;
    while (i < msgs.len) : (i += 1) {
        if (msgs[i] != .object) continue;
        const mobj = msgs[i].object;
        const role_v = mobj.get("role") orelse continue;
        if (role_v != .string) continue;
        const role = role_v.string;

        if (std.mem.eql(u8, role, "assistant")) {
            if (mobj.get("tool_calls")) |tcv| {
                if (tcv == .array) {
                    for (tcv.array.items) |tc| {
                        if (tc != .object) continue;
                        const fv = tc.object.get("function") orelse continue;
                        if (fv != .object) continue;
                        const av = fv.object.get("arguments") orelse continue;
                        if (av == .string) {
                            if (try extractCommandFromArgsJson(gpa, av.string)) |cmd_s| {
                                defer gpa.free(cmd_s);
                                try prompt_buf.print(gpa, "<VM_SH>{s}<VM_END>", .{cmd_s});
                            }
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, role, "tool")) {
            if (mobj.get("content")) |cv| {
                const tool_txt = try extractTextContent(gpa, cv);
                defer gpa.free(tool_txt);
                const tr = std.mem.trim(u8, tool_txt, " \t\r\n");
                // Truncate huge stdout so KLM-1.6 context stays crisp and fast on mobile CPU
                const cut = @min(tr.len, 1200);
                const clipped = tr[0..cut];
                if (looksLikeShellError(clipped)) {
                    try prompt_buf.print(gpa, "<VM_ERR>{s}</VM_ERR>", .{clipped});
                } else {
                    try prompt_buf.print(gpa, "<VM_OUT>{s}</VM_OUT>", .{clipped});
                }
            }
        }
    }

    return .{
        .latest_user = latest_user,
        .compact_prompt = try prompt_buf.toOwnedSlice(gpa),
        .shell_tool_name = shell_tool_name,
        .stream = stream,
        .max_tokens = max_tokens,
        .temperature = temperature,
        .seed = seed,
    };
}

fn sampleToken(logits: []const f32, temp: f32, rng: std.Random) u32 {
    if (temp <= 0.01) return klm_mod.KlmModel.argmax(logits);
    // Top-40 temperature sampling for clean, fast diverse STaR rollouts on CPU
    const K = 40;
    var top_idx: [K]u32 = @splat(0);
    var top_val: [K]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |v, idx| {
        if (v > top_val[K - 1]) {
            var pos: usize = K - 1;
            while (pos > 0 and v > top_val[pos - 1]) : (pos -= 1) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
            }
            top_val[pos] = v;
            top_idx[pos] = @intCast(idx);
        }
    }
    const max_v = top_val[0];
    var probs: [K]f32 = undefined;
    var sum: f32 = 0.0;
    const inv_t = 1.0 / temp;
    for (0..K) |k| {
        if (std.math.isInf(top_val[k])) {
            probs[k] = 0.0;
        } else {
            probs[k] = @exp((top_val[k] - max_v) * inv_t);
            sum += probs[k];
        }
    }
    if (sum <= 0.0) return top_idx[0];
    var r = rng.float(f32) * sum;
    for (0..K) |k| {
        r -= probs[k];
        if (r <= 0.0) return top_idx[k];
    }
    return top_idx[0];
}

fn stripTag(raw: []const u8, open_tag: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, s, open_tag)) s = s[open_tag.len..];
    if (std.mem.indexOf(u8, s, "<VM_END>")) |idx| s = s[0..idx];
    return std.mem.trim(u8, s, " \t\r\n");
}

pub const PrefixCacheState = struct {
    tokens: std.ArrayList(u32) = .empty,
    last_logits_valid: bool = false,

    pub fn deinit(self: *PrefixCacheState, gpa: std.mem.Allocator) void {
        self.tokens.deinit(gpa);
    }

    /// Prefill `ids` using live prefix reuse whenever `ids` extends `self.tokens`!
    pub fn prefillWithReuse(
        self: *PrefixCacheState,
        gpa: std.mem.Allocator,
        model: *klm_mod.KlmModel,
        cache: *klm_mod.KlmCache,
        ids: []const u32,
    ) !struct { logits: []const f32, reused: usize, prefilled: usize } {
        var can_reuse = self.last_logits_valid and self.tokens.items.len > 0 and ids.len >= self.tokens.items.len and cache.pos == self.tokens.items.len;
        if (can_reuse) {
            for (self.tokens.items, 0..) |prev_id, idx| {
                if (ids[idx] != prev_id) {
                    can_reuse = false;
                    break;
                }
            }
        }

        var logits: []const f32 = &model.logits;
        var reused: usize = 0;
        var prefilled: usize = 0;

        if (can_reuse) {
            reused = self.tokens.items.len;
            const tail = ids[reused..];
            if (tail.len > 0) {
                logits = try model.prefill(cache, tail);
                try self.tokens.appendSlice(gpa, tail);
                prefilled = tail.len;
            }
        } else {
            cache.reset();
            self.tokens.clearRetainingCapacity();
            if (ids.len > 0) {
                logits = try model.prefill(cache, ids);
                try self.tokens.appendSlice(gpa, ids);
                prefilled = ids.len;
            }
        }
        self.last_logits_valid = true;
        return .{ .logits = logits, .reused = reused, .prefilled = prefilled };
    }
};

fn runInferenceAndDispatch(
    gpa: std.mem.Allocator,
    io: Io,
    model: *klm_mod.KlmModel,
    cache: *klm_mod.KlmCache,
    prefix: *PrefixCacheState,
    tokenizer: *const tok_mod.Tokenizer,
    cfg: ServeConfig,
    req: *const ParsedChatRequest,
) !DispatchOutcome {
    const t0 = Io.Timestamp.now(io, .boot);
    model.adapter_enabled = true;

    const prompt_ids = try tokenizer.encode(gpa, req.compact_prompt);
    defer gpa.free(prompt_ids);

    if (prompt_ids.len + req.max_tokens + 8 > cache.max_ctx) {
        return .{
            .kind = .content,
            .text = try gpa.dupe(u8, "[klm-vm] Prompt exceeds server --max-ctx budget; start a fresh turn or raise --max-ctx."),
            .route_tag = "CTX_OVERFLOW",
            .gen_tokens = 0,
            .prefill_tokens = prompt_ids.len,
            .reused_tokens = 0,
            .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
        };
    }

    const pf = try prefix.prefillWithReuse(gpa, model, cache, prompt_ids);
    var logits = pf.logits;

    const t_dec = Io.Timestamp.now(io, .boot);
    const seed_fallback: u64 = @truncate(@as(u96, @bitCast(t_dec.nanoseconds)));
    var prng = std.Random.DefaultPrng.init(if (req.seed != 0) req.seed else seed_fallback);
    const rng = prng.random();
    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(gpa);
    for (0..req.max_tokens) |_| {
        const nxt = sampleToken(logits, req.temperature, rng);
        try gen_ids.append(gpa, nxt);
        logits = try model.step(cache, nxt);
        try prefix.tokens.append(gpa, nxt);
        if (nxt == klm_mod.KlmConfig.EOS_ID or nxt == @intFromEnum(vm.VmToken.vm_end)) break;
    }
    const dec_ms = @as(f64, @floatFromInt(t_dec.untilNow(io, .boot).nanoseconds)) / 1e6;

    const raw_gen = try tokenizer.decode(gpa, gen_ids.items, false);
    defer gpa.free(raw_gen);

    const first_vm: ?vm.VmToken = if (gen_ids.items.len > 0) vm.VmToken.fromId(gen_ids.items[0]) else null;

    if (first_vm) |ftok| {
        switch (ftok) {
            .vm_sh => {
                const cmd_s = stripTag(raw_gen, "<VM_SH>");
                if (cmd_s.len == 0) {
                    return .{
                        .kind = .content,
                        .text = try gpa.dupe(u8, "Could not produce a shell command for that request."),
                        .route_tag = "SHELL_EMPTY",
                        .gen_tokens = gen_ids.items.len,
                        .prefill_tokens = pf.prefilled,
                        .reused_tokens = pf.reused,
                        .decode_ms = dec_ms,
                        .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                    };
                }
                if (isDangerousShellCommand(cmd_s)) {
                    return .{
                        .kind = .content,
                        .text = try std.fmt.allocPrint(gpa, "Refusing potentially destructive shell command (`{s}`). Please review and run manually if intended.", .{cmd_s}),
                        .route_tag = "SHELL_BLOCKED",
                        .gen_tokens = gen_ids.items.len,
                        .prefill_tokens = pf.prefilled,
                        .reused_tokens = pf.reused,
                        .decode_ms = dec_ms,
                        .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                    };
                }
                if (req.shell_tool_name) |tname| {
                    return .{
                        .kind = .tool_call,
                        .text = try gpa.dupe(u8, cmd_s),
                        .tool_name = try gpa.dupe(u8, tname),
                        .route_tag = "SHELL_TOOL",
                        .gen_tokens = gen_ids.items.len,
                        .prefill_tokens = pf.prefilled,
                        .reused_tokens = pf.reused,
                        .decode_ms = dec_ms,
                        .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                    };
                }
                return .{
                    .kind = .content,
                    .text = try std.fmt.allocPrint(gpa, "```bash\n{s}\n```", .{cmd_s}),
                    .route_tag = "SHELL_TEXT",
                    .gen_tokens = gen_ids.items.len,
                    .prefill_tokens = pf.prefilled,
                    .reused_tokens = pf.reused,
                    .decode_ms = dec_ms,
                    .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                };
            },
            .vm_say => {
                const say_s = stripTag(raw_gen, "<VM_SAY>");
                return .{
                    .kind = .content,
                    .text = try gpa.dupe(u8, say_s),
                    .route_tag = "SAY",
                    .gen_tokens = gen_ids.items.len,
                    .prefill_tokens = pf.prefilled,
                    .reused_tokens = pf.reused,
                    .decode_ms = dec_ms,
                    .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                };
            },
            .vm_eqn, .vm_sat, .vm_csp, .vm_fol => {
                if (logic_vm.dispatchLogic(gpa, raw_gen) catch null) |lres_val| {
                    var lres = lres_val;
                    defer lres.deinit(gpa);
                    const ans = try gpa.dupe(u8, lres.output);
                    return .{
                        .kind = .content,
                        .text = ans,
                        .route_tag = @tagName(ftok),
                        .gen_tokens = gen_ids.items.len,
                        .prefill_tokens = pf.prefilled,
                        .reused_tokens = pf.reused,
                        .decode_ms = dec_ms,
                        .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                    };
                }
            },
            .vm_bc => {
                const prompt_ints_buf = try gpa.alloc(i64, 4096);
                defer gpa.free(prompt_ints_buf);
                const n_pi = vm.extractContextIntegers(req.latest_user, prompt_ints_buf);
                const prog_buf = try gpa.alloc(vm.Instruction, 2048);
                defer gpa.free(prog_buf);
                if (vm.parseProgram(raw_gen, prog_buf) catch null) |n_prog| {
                    var bc = try vm.DefaultVM.init(gpa);
                    defer bc.deinit(gpa);
                    if (bc.run(prog_buf[0..n_prog], prompt_ints_buf[0..n_pi]) catch null) |res| {
                        return .{
                            .kind = .content,
                            .text = try res.formatOutput(gpa),
                            .route_tag = "BC",
                            .gen_tokens = gen_ids.items.len,
                            .prefill_tokens = pf.prefilled,
                            .reused_tokens = pf.reused,
                            .decode_ms = dec_ms,
                            .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                        };
                    }
                }
            },
            .vm_big => {
                if (cfg.big_url) |burl| {
                    var esc = try http_mod.escalateCustom(gpa, io, burl, cfg.big_api_key, cfg.big_model, req.latest_user);
                    defer esc.deinit(gpa);
                    return .{
                        .kind = .content,
                        .text = try gpa.dupe(u8, esc.answer),
                        .route_tag = "CALL_BIG",
                        .gen_tokens = gen_ids.items.len,
                        .prefill_tokens = pf.prefilled,
                        .reused_tokens = pf.reused,
                        .decode_ms = dec_ms,
                        .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                    };
                }
                return .{
                    .kind = .content,
                    .text = try gpa.dupe(u8, "[klm-vm offline] This question triggered <VM_BIG> escalation, but --big-url is not configured."),
                    .route_tag = "CALL_BIG_OFFLINE",
                    .gen_tokens = gen_ids.items.len,
                    .prefill_tokens = pf.prefilled,
                    .reused_tokens = pf.reused,
                    .decode_ms = dec_ms,
                    .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                };
            },
            .vm_abst => {
                return .{
                    .kind = .content,
                    .text = try gpa.dupe(u8, "This is an open-ended query outside local deterministic shell/VM scope."),
                    .route_tag = "ABSTAIN",
                    .gen_tokens = gen_ids.items.len,
                    .prefill_tokens = pf.prefilled,
                    .reused_tokens = pf.reused,
                    .decode_ms = dec_ms,
                    .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
                };
            },
            else => {},
        }
    }

    // Fallback: return clean decoded text (stripped of special VM tags)
    const fallback_txt = try tokenizer.decode(gpa, gen_ids.items, true);
    return .{
        .kind = .content,
        .text = fallback_txt,
        .route_tag = "RAW",
        .gen_tokens = gen_ids.items.len,
        .prefill_tokens = pf.prefilled,
        .reused_tokens = pf.reused,
        .decode_ms = dec_ms,
        .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6,
    };
}

pub fn formatChatJson(
    gpa: std.mem.Allocator,
    model_name: []const u8,
    req_seq: u64,
    outc: *const DispatchOutcome,
) ![]u8 {
    const esc_model = try http_mod.jsonEscape(gpa, model_name);
    defer gpa.free(esc_model);

    if (outc.kind == .tool_call) {
        const tname = outc.tool_name orelse "bash";
        const esc_tname = try http_mod.jsonEscape(gpa, tname);
        defer gpa.free(esc_tname);
        const esc_cmd = try http_mod.jsonEscape(gpa, outc.text);
        defer gpa.free(esc_cmd);
        const inner_args = try std.fmt.allocPrint(gpa, "{{\"command\":\"{s}\"}}", .{esc_cmd});
        defer gpa.free(inner_args);
        const esc_args = try http_mod.jsonEscape(gpa, inner_args);
        defer gpa.free(esc_args);

        return std.fmt.allocPrint(
            gpa,
            "{{\"id\":\"chatcmpl-klm-{d}\",\"object\":\"chat.completion\",\"created\":1764396000,\"model\":\"{s}\"," ++
                "\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":null," ++
                "\"tool_calls\":[{{\"id\":\"call_klm_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"{s}\",\"arguments\":\"{s}\"}}}}]}}" ++
                ",\"finish_reason\":\"tool_calls\"}}]," ++
                "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{
                req_seq,
                esc_model,
                req_seq,
                esc_tname,
                esc_args,
                outc.prefill_tokens + outc.reused_tokens,
                outc.gen_tokens,
                outc.prefill_tokens + outc.reused_tokens + outc.gen_tokens,
            },
        );
    }

    const esc_txt = try http_mod.jsonEscape(gpa, outc.text);
    defer gpa.free(esc_txt);
    return std.fmt.allocPrint(
        gpa,
        "{{\"id\":\"chatcmpl-klm-{d}\",\"object\":\"chat.completion\",\"created\":1764396000,\"model\":\"{s}\"," ++
            "\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{s}\"}},\"finish_reason\":\"stop\"}}]," ++
            "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
        .{
            req_seq,
            esc_model,
            esc_txt,
            outc.prefill_tokens + outc.reused_tokens,
            outc.gen_tokens,
            outc.prefill_tokens + outc.reused_tokens + outc.gen_tokens,
        },
    );
}

pub fn formatChatSse(
    gpa: std.mem.Allocator,
    model_name: []const u8,
    req_seq: u64,
    outc: *const DispatchOutcome,
) ![]u8 {
    const esc_model = try http_mod.jsonEscape(gpa, model_name);
    defer gpa.free(esc_model);

    if (outc.kind == .tool_call) {
        const tname = outc.tool_name orelse "bash";
        const esc_tname = try http_mod.jsonEscape(gpa, tname);
        defer gpa.free(esc_tname);
        const esc_cmd = try http_mod.jsonEscape(gpa, outc.text);
        defer gpa.free(esc_cmd);
        const inner_args = try std.fmt.allocPrint(gpa, "{{\"command\":\"{s}\"}}", .{esc_cmd});
        defer gpa.free(inner_args);
        const esc_args = try http_mod.jsonEscape(gpa, inner_args);
        defer gpa.free(esc_args);

        return std.fmt.allocPrint(
            gpa,
            "data: {{\"id\":\"chatcmpl-klm-{d}\",\"object\":\"chat.completion.chunk\",\"created\":1764396000,\"model\":\"{s}\"," ++
                "\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null," ++
                "\"tool_calls\":[{{\"index\":0,\"id\":\"call_klm_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"{s}\",\"arguments\":\"{s}\"}}}}]}}" ++
                ",\"finish_reason\":null}}]}}\n\n" ++
                "data: {{\"id\":\"chatcmpl-klm-{d}\",\"object\":\"chat.completion.chunk\",\"created\":1764396000,\"model\":\"{s}\"," ++
                "\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]," ++
                "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n" ++
                "data: [DONE]\n\n",
            .{
                req_seq,
                esc_model,
                req_seq,
                esc_tname,
                esc_args,
                req_seq,
                esc_model,
                outc.prefill_tokens + outc.reused_tokens,
                outc.gen_tokens,
                outc.prefill_tokens + outc.reused_tokens + outc.gen_tokens,
            },
        );
    }

    const esc_txt = try http_mod.jsonEscape(gpa, outc.text);
    defer gpa.free(esc_txt);
    return std.fmt.allocPrint(
        gpa,
        "data: {{\"id\":\"chatcmpl-klm-{d}\",\"object\":\"chat.completion.chunk\",\"created\":1764396000,\"model\":\"{s}\"," ++
            "\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{s}\"}},\"finish_reason\":null}}]}}\n\n" ++
            "data: {{\"id\":\"chatcmpl-klm-{d}\",\"object\":\"chat.completion.chunk\",\"created\":1764396000,\"model\":\"{s}\"," ++
            "\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]," ++
            "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n" ++
            "data: [DONE]\n\n",
        .{
            req_seq,
            esc_model,
            esc_txt,
            req_seq,
            esc_model,
            outc.prefill_tokens + outc.reused_tokens,
            outc.gen_tokens,
            outc.prefill_tokens + outc.reused_tokens + outc.gen_tokens,
        },
    );
}

pub fn runServer(
    gpa: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    model: *klm_mod.KlmModel,
    cache: *klm_mod.KlmCache,
    tokenizer: *const tok_mod.Tokenizer,
    cfg: ServeConfig,
) !void {
    const addr = try Io.net.IpAddress.parse(cfg.host, cfg.port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    try out.print(
        "[klm-vm serve] Listening on http://{s}:{d} | model={s} | q8={} baked={} | max_ctx={d} | big_url={s}\n",
        .{
            cfg.host,
            cfg.port,
            cfg.model_name,
            model.use_q8,
            model.is_baked_klmq,
            cache.max_ctx,
            cfg.big_url orelse "(offline)",
        },
    );
    try out.flush();

    var prefix: PrefixCacheState = .{};
    defer prefix.deinit(gpa);
    var req_seq: u64 = 0;

    const cors_headers = [_]std.http.Header{
        .{ .name = "content-type", .value = "application/json" },
        .{ .name = "access-control-allow-origin", .value = "*" },
        .{ .name = "access-control-allow-headers", .value = "authorization, content-type" },
        .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
    };
    const sse_headers = [_]std.http.Header{
        .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
        .{ .name = "cache-control", .value = "no-cache" },
        .{ .name = "access-control-allow-origin", .value = "*" },
    };

    var read_buf: [65536]u8 = undefined;
    var write_buf: [65536]u8 = undefined;
    var body_scratch: [8192]u8 = undefined;

    while (true) {
        const stream = listener.accept(io) catch |err| {
            try out.print("[klm-vm serve] accept error: {s}\n", .{@errorName(err)});
            try out.flush();
            continue;
        };
        defer stream.close(io);

        var net_r = stream.reader(io, &read_buf);
        var net_w = stream.writer(io, &write_buf);
        var http_srv = std.http.Server.init(&net_r.interface, &net_w.interface);

        while (true) {
            var req = http_srv.receiveHead() catch break;
            const method = req.head.method;
            const target = try gpa.dupe(u8, req.head.target);
            defer gpa.free(target);

            if (method == .OPTIONS) {
                req.respond("", .{ .status = .no_content, .extra_headers = &cors_headers }) catch break;
                continue;
            }

            if (method == .GET and (std.mem.eql(u8, target, "/health") or std.mem.eql(u8, target, "/v1/health"))) {
                const body = try std.fmt.allocPrint(
                    gpa,
                    "{{\"status\":\"ok\",\"loaded\":true,\"model\":\"{s}\",\"big_configured\":{}}}",
                    .{ cfg.model_name, cfg.big_url != null },
                );
                defer gpa.free(body);
                req.respond(body, .{ .status = .ok, .extra_headers = &cors_headers }) catch break;
                continue;
            }

            if (method == .GET and std.mem.eql(u8, target, "/v1/models")) {
                const body = try std.fmt.allocPrint(
                    gpa,
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"created\":1764396000,\"owned_by\":\"klm-vm\"}}]}}",
                    .{cfg.model_name},
                );
                defer gpa.free(body);
                req.respond(body, .{ .status = .ok, .extra_headers = &cors_headers }) catch break;
                continue;
            }

            if (method == .POST and (std.mem.eql(u8, target, "/v1/chat/completions") or std.mem.eql(u8, target, "/chat/completions"))) {
                const body_reader = req.readerExpectContinue(&body_scratch) catch break;
                const req_body = body_reader.allocRemaining(gpa, .limited(4 * 1024 * 1024)) catch {
                    req.respond("{\"error\":{\"message\":\"request body too large or unreadable\"}}", .{
                        .status = .bad_request,
                        .extra_headers = &cors_headers,
                    }) catch {};
                    break;
                };
                defer gpa.free(req_body);

                var parsed = parseChatRequest(gpa, req_body, cfg.max_tokens) catch |err| {
                    const em = try std.fmt.allocPrint(gpa, "{{\"error\":{{\"message\":\"bad chat request: {s}\"}}}}", .{@errorName(err)});
                    defer gpa.free(em);
                    req.respond(em, .{ .status = .bad_request, .extra_headers = &cors_headers }) catch {};
                    continue;
                };
                defer parsed.deinit(gpa);

                req_seq += 1;
                var outcome = runInferenceAndDispatch(gpa, io, model, cache, &prefix, tokenizer, cfg, &parsed) catch |err| {
                    const em = try std.fmt.allocPrint(gpa, "{{\"error\":{{\"message\":\"inference error: {s}\"}}}}", .{@errorName(err)});
                    defer gpa.free(em);
                    req.respond(em, .{ .status = .internal_server_error, .extra_headers = &cors_headers }) catch {};
                    continue;
                };
                defer outcome.deinit(gpa);

                const dec_tok_s: f64 = if (outcome.decode_ms > 0.0)
                    @as(f64, @floatFromInt(outcome.gen_tokens)) / (outcome.decode_ms / 1000.0)
                else if (outcome.elapsed_ms > 0.0)
                    @as(f64, @floatFromInt(outcome.gen_tokens)) / (outcome.elapsed_ms / 1000.0)
                else
                    0.0;
                try out.print(
                    "[req #{d}] route={s} tool={s} stream={} prefill={d}(reused={d}) gen={d} ({d:.1}ms total, {d:.1} tok/s dec)\n",
                    .{
                        req_seq,
                        outcome.route_tag,
                        outcome.tool_name orelse "-",
                        parsed.stream,
                        outcome.prefill_tokens,
                        outcome.reused_tokens,
                        outcome.gen_tokens,
                        outcome.elapsed_ms,
                        dec_tok_s,
                    },
                );
                if (cfg.debug) {
                    try out.print("  [DEBUG] prompt={s}\n  [DEBUG] out={s}\n", .{ parsed.compact_prompt, outcome.text });
                }
                try out.flush();

                if (parsed.stream) {
                    const sse = try formatChatSse(gpa, cfg.model_name, req_seq, &outcome);
                    defer gpa.free(sse);
                    req.respond(sse, .{ .status = .ok, .extra_headers = &sse_headers }) catch break;
                } else {
                    const payload = try formatChatJson(gpa, cfg.model_name, req_seq, &outcome);
                    defer gpa.free(payload);
                    req.respond(payload, .{ .status = .ok, .extra_headers = &cors_headers }) catch break;
                }
                continue;
            }

            req.respond("{\"error\":{\"message\":\"not found\"}}", .{
                .status = .not_found,
                .extra_headers = &cors_headers,
            }) catch break;
        }
    }
}

test "parseChatRequest detects pi bash and hermes terminal tools and compacts multi-turn history" {
    const alloc = std.testing.allocator;
    const pi_body =
        \\{
        \\  "model": "klm-cli-v9",
        \\  "stream": true,
        \\  "tools": [{"type":"function","function":{"name":"bash","parameters":{}}}],
        \\  "messages": [
        \\    {"role":"system","content":"You are Pi with 3000 tokens of boilerplate..."},
        \\    {"role":"user","content":[{"type":"text","text":"Check disk space"}]},
        \\    {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"df -h\"}"}}]},
        \\    {"role":"tool","tool_call_id":"c1","content":"/dev/dm-0 128G 64G 64G 50% /data"}
        \\  ]
        \\}
    ;
    var pr = try parseChatRequest(alloc, pi_body, 160);
    defer pr.deinit(alloc);
    try std.testing.expect(pr.stream);
    try std.testing.expectEqualStrings("bash", pr.shell_tool_name.?);
    try std.testing.expectEqualStrings("Check disk space", pr.latest_user);
    try std.testing.expect(std.mem.indexOf(u8, pr.compact_prompt, "<VM_SH>df -h<VM_END><VM_OUT>/dev/dm-0") != null);

    const hermes_body =
        \\{"tools":[{"type":"function","function":{"name":"terminal"}}],"messages":[{"role":"user","content":"Check git status"}]}
    ;
    var hr = try parseChatRequest(alloc, hermes_body, 160);
    defer hr.deinit(alloc);
    try std.testing.expect(!hr.stream);
    try std.testing.expectEqualStrings("terminal", hr.shell_tool_name.?);
    try std.testing.expect(isDangerousShellCommand("rm -rf /"));
    try std.testing.expect(!isDangerousShellCommand("df -h"));
}

test "formatChatJson and formatChatSse produce valid OpenAI tool_calls JSON" {
    const alloc = std.testing.allocator;
    var outc = DispatchOutcome{
        .kind = .tool_call,
        .text = try alloc.dupe(u8, "rg 'TODO' \"src/\""),
        .tool_name = try alloc.dupe(u8, "bash"),
        .route_tag = "SHELL_TOOL",
        .gen_tokens = 12,
        .prefill_tokens = 24,
        .reused_tokens = 0,
        .elapsed_ms = 120.0,
    };
    defer outc.deinit(alloc);

    const j = try formatChatJson(alloc, "klm-cli-v9", 1, &outc);
    defer alloc.free(j);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, j, .{});
    defer parsed.deinit();
    const choice = parsed.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqualStrings("tool_calls", choice.get("finish_reason").?.string);
    const tc = choice.get("message").?.object.get("tool_calls").?.array.items[0].object;
    try std.testing.expectEqualStrings("bash", tc.get("function").?.object.get("name").?.string);

    const sse = try formatChatSse(alloc, "klm-cli-v9", 1, &outc);
    defer alloc.free(sse);
    try std.testing.expect(std.mem.indexOf(u8, sse, "data: [DONE]\n\n") != null);
}
