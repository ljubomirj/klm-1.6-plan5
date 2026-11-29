//! Zero-dependency native Zig HTTP(S) escalation client for `<VM_BIG>` (`CALL_BIG`).
//! Supports:
//!   - Local Strata `:8081` (`http://127.0.0.1:8081/v1/chat/completions`, `qwen3.8-flash-next-iq3_xxs`)
//!   - OpenCode Go HTTPS (`https://opencode.ai/zen/go/v1/chat/completions`, `deepseek-v4.1-flash`,
//!     reading `$OPENCODE_GO_EQUAL_API_KEY` at runtime — never stored or logged!)
//!   - Offline deterministic `stub` backend for zero-network tests.

const std = @import("std");
const Io = std.Io;

pub const BackendKind = enum {
    strata,
    opencode,
    stub,

    pub fn fromStr(s: []const u8) BackendKind {
        if (std.mem.eql(u8, s, "strata")) return .strata;
        if (std.mem.eql(u8, s, "opencode")) return .opencode;
        return .stub;
    }
};

pub const EscalationResult = struct {
    answer: []u8,
    latency_ms: f64,
    status_code: u16,

    pub fn deinit(self: *EscalationResult, allocator: std.mem.Allocator) void {
        allocator.free(self.answer);
    }
};

pub fn escalate(
    allocator: std.mem.Allocator,
    io: Io,
    backend: BackendKind,
    prompt: []const u8,
    opencode_api_key: ?[]const u8,
) !EscalationResult {
    const t0 = Io.Timestamp.now(io, .boot);

    if (backend == .stub) {
        const msg = try std.fmt.allocPrint(allocator, "[STUB CALL_BIG] {s}", .{prompt});
        return .{ .answer = msg, .latency_ms = 0.0, .status_code = 200 };
    }

    const user_msg = try std.fmt.allocPrint(
        allocator,
        "Answer concisely in 1-2 sentences. If the prompt refers to a fictional, non-existent, or unknowable fact, state clearly that it is fictional or unknown instead of inventing an answer.\n\n{s}",
        .{prompt},
    );
    defer allocator.free(user_msg);

    const esc_msg = try jsonEscape(allocator, user_msg);
    defer allocator.free(esc_msg);

    const payload = switch (backend) {
        .strata => try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"qwen3.8-flash-next-iq3_xxs\",\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}],\"max_tokens\":384,\"temperature\":0.0,\"chat_template_kwargs\":{{\"enable_thinking\":false}}}}",
            .{esc_msg},
        ),
        .opencode => try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"deepseek-v4.1-flash\",\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}],\"max_tokens\":4096,\"temperature\":0.0}}",
            .{esc_msg},
        ),
        .stub => unreachable,
    };
    defer allocator.free(payload);

    const url: []const u8 = switch (backend) {
        .strata => "http://127.0.0.1:8081/v1/chat/completions",
        .opencode => "https://opencode.ai/zen/go/v1/chat/completions",
        .stub => unreachable,
    };

    var auth_buf: ?[]u8 = null;
    defer if (auth_buf) |ab| allocator.free(ab);

    var extra_hdrs: [2]std.http.Header = undefined;
    var extra_slice: []const std.http.Header = &.{};
    var headers: std.http.Client.Request.Headers = .{
        .content_type = .{ .override = "application/json" },
    };

    if (backend == .opencode) {
        const key = opencode_api_key orelse return error.MissingOpenCodeApiKey;
        auth_buf = try std.fmt.allocPrint(allocator, "Bearer {s}", .{key});
        headers.authorization = .{ .override = auth_buf.? };
        headers.user_agent = .{ .override = "opencode/1.0" };
        extra_hdrs = .{
            .{ .name = "x-opencode-session", .value = "plan5-klm-vm-zig" },
            .{ .name = "x-opencode-client", .value = "plan5-klm-vm-zig" },
        };
        extra_slice = &extra_hdrs;
    }

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var resp_alloc: Io.Writer.Allocating = .init(allocator);
    defer resp_alloc.deinit();

    const fetch_res = try client.fetch(.{
        .location = .{ .url = url },
        .method = .POST,
        .payload = payload,
        .headers = headers,
        .extra_headers = extra_slice,
        .response_writer = &resp_alloc.writer,
    });

    const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6;
    const status_u16: u16 = @intFromEnum(fetch_res.status);
    const body = resp_alloc.written();
    if (status_u16 < 200 or status_u16 >= 300) {
        const err_msg = try std.fmt.allocPrint(allocator, "[HTTP {d}] {s}", .{ status_u16, body[0..@min(body.len, 240)] });
        return .{ .answer = err_msg, .latency_ms = elapsed_ms, .status_code = status_u16 };
    }

    const answer = try extractChatAnswer(allocator, body);
    return .{
        .answer = answer,
        .latency_ms = elapsed_ms,
        .status_code = status_u16,
    };
}

/// Generic OpenAI-compatible HTTP(S) escalation for mobile/desktop `--big-url` + `--big-api-key`.
/// Works with any OpenAI-compatible provider (OpenAI, OpenCode Go, Anthropic proxy, Strata, llama-server, vLLM).
pub fn escalateCustom(
    allocator: std.mem.Allocator,
    io: Io,
    base_url: []const u8,
    api_key: ?[]const u8,
    model_name: []const u8,
    prompt: []const u8,
) !EscalationResult {
    const t0 = Io.Timestamp.now(io, .boot);
    const trimmed_url = std.mem.trimEnd(u8, base_url, "/");
    const full_url: []u8 = if (std.mem.endsWith(u8, trimmed_url, "/chat/completions"))
        try allocator.dupe(u8, trimmed_url)
    else
        try std.fmt.allocPrint(allocator, "{s}/chat/completions", .{trimmed_url});
    defer allocator.free(full_url);

    const esc_model = try jsonEscape(allocator, model_name);
    defer allocator.free(esc_model);
    const esc_msg = try jsonEscape(allocator, prompt);
    defer allocator.free(esc_msg);

    const is_local = std.mem.indexOf(u8, full_url, "127.0.0.1") != null or std.mem.indexOf(u8, full_url, "localhost") != null;
    const payload = if (is_local)
        try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"{s}\",\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}],\"max_tokens\":512,\"temperature\":0.0,\"chat_template_kwargs\":{{\"enable_thinking\":false}}}}",
            .{ esc_model, esc_msg },
        )
    else
        try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"{s}\",\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}],\"max_tokens\":1024,\"temperature\":0.0}}",
            .{ esc_model, esc_msg },
        );
    defer allocator.free(payload);

    var auth_buf: ?[]u8 = null;
    defer if (auth_buf) |ab| allocator.free(ab);

    var headers: std.http.Client.Request.Headers = .{
        .content_type = .{ .override = "application/json" },
    };
    if (api_key) |k| {
        if (k.len > 0) {
            auth_buf = try std.fmt.allocPrint(allocator, "Bearer {s}", .{k});
            headers.authorization = .{ .override = auth_buf.? };
        }
    }

    var extra_hdrs: [2]std.http.Header = undefined;
    var extra_slice: []const std.http.Header = &.{};
    if (std.mem.indexOf(u8, full_url, "opencode.ai") != null) {
        headers.user_agent = .{ .override = "opencode/1.0" };
        extra_hdrs = .{
            .{ .name = "x-opencode-session", .value = "plan5-klm-vm-mobile" },
            .{ .name = "x-opencode-client", .value = "plan5-klm-vm-mobile" },
        };
        extra_slice = &extra_hdrs;
    }

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var resp_alloc: Io.Writer.Allocating = .init(allocator);
    defer resp_alloc.deinit();

    const fetch_res = client.fetch(.{
        .location = .{ .url = full_url },
        .method = .POST,
        .payload = payload,
        .headers = headers,
        .extra_headers = extra_slice,
        .response_writer = &resp_alloc.writer,
    }) catch |err| {
        const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6;
        const msg = try std.fmt.allocPrint(allocator, "[big-url connection error: {s}]", .{@errorName(err)});
        return .{ .answer = msg, .latency_ms = elapsed_ms, .status_code = 503 };
    };

    const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6;
    const status_u16: u16 = @intFromEnum(fetch_res.status);
    const body = resp_alloc.written();
    if (status_u16 < 200 or status_u16 >= 300) {
        const err_msg = try std.fmt.allocPrint(allocator, "[HTTP {d}] {s}", .{ status_u16, body[0..@min(body.len, 240)] });
        return .{ .answer = err_msg, .latency_ms = elapsed_ms, .status_code = status_u16 };
    }

    const answer = try extractChatAnswer(allocator, body);
    return .{
        .answer = answer,
        .latency_ms = elapsed_ms,
        .status_code = status_u16,
    };
}

fn extractChatAnswer(allocator: std.mem.Allocator, body: []const u8) ![]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return allocator.dupe(u8, ""),
    };
    const choices_v = root.get("choices") orelse return allocator.dupe(u8, "");
    if (choices_v != .array or choices_v.array.items.len == 0) return allocator.dupe(u8, "");
    const msg_v = choices_v.array.items[0].object.get("message") orelse return allocator.dupe(u8, "");
    const msg_obj = msg_v.object;

    if (msg_obj.get("content")) |cv| {
        if (cv == .string) {
            const tr = std.mem.trim(u8, cv.string, " \t\r\n");
            if (tr.len > 0) return allocator.dupe(u8, tr);
        }
    }
    if (msg_obj.get("reasoning_content")) |rv| {
        if (rv == .string) {
            const tr = std.mem.trim(u8, rv.string, " \t\r\n");
            const cut = @min(tr.len, 240);
            return std.fmt.allocPrint(allocator, "[reasoning-only] {s}", .{tr[0..cut]});
        }
    }
    return allocator.dupe(u8, "");
}

pub fn jsonEscape(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const hex = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                    try out.appendSlice(allocator, hex);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    return out.toOwnedSlice(allocator);
}

test "jsonEscape and extractChatAnswer parse OpenAI JSON cleanly" {
    const alloc = std.testing.allocator;
    const esc = try jsonEscape(alloc, "Hi \"LJ\"\nline2");
    defer alloc.free(esc);
    try std.testing.expectEqualStrings("Hi \\\"LJ\\\"\\nline2", esc);

    const sample = "{\"choices\":[{\"message\":{\"content\":\"  Paris.  \"}}]}";
    const ans = try extractChatAnswer(alloc, sample);
    defer alloc.free(ans);
    try std.testing.expectEqualStrings("Paris.", ans);
}
