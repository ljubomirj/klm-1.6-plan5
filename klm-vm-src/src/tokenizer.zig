//! Byte-Level BPE Tokenizer for KLM-1.6 + Surgical +32 VM Vocabulary (IDs 4100..4131).
//! Loads `models/KLM-1.6/tokenizer.json` directly with zero external dependencies.

const std = @import("std");
const Io = std.Io;
const vm = @import("vm");

pub const TOTAL_VOCAB: usize = vm.VM_TOKEN_BASE + vm.VmToken.COUNT; // 4100 + 32 = 4132

/// GPT-2 ByteLevel BPE byte -> unicode codepoint table (computed at comptime!).
const BYTE_TO_CP: [256]u21 = blk: {
    var table: [256]u21 = @splat(0);
    var is_direct: [256]bool = @splat(false);
    var b: usize = 33;
    while (b <= 126) : (b += 1) is_direct[b] = true;
    b = 161;
    while (b <= 172) : (b += 1) is_direct[b] = true;
    b = 174;
    while (b <= 255) : (b += 1) is_direct[b] = true;

    var extra: u21 = 256;
    for (0..256) |i| {
        if (is_direct[i]) {
            table[i] = @intCast(i);
        } else {
            table[i] = extra;
            extra += 1;
        }
    }
    break :blk table;
};

fn cpToByte(cp: u21) ?u8 {
    inline for (0..256) |i| {
        if (BYTE_TO_CP[i] == cp) return @intCast(i);
    }
    return null;
}

pub const Tokenizer = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    id_to_raw: [TOTAL_VOCAB][]const u8,
    id_to_decoded: [TOTAL_VOCAB][]const u8,
    raw_to_id: std.StringHashMap(u32),
    merge_rank: std.StringHashMap(u32),
    special_tokens: std.ArrayList(SpecialEntry),

    const SpecialEntry = struct {
        text: []const u8,
        id: u32,
    };

    pub fn load(allocator: std.mem.Allocator, io: Io, path: []const u8) !Tokenizer {
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        const fsize: usize = @intCast(stat.size);
        const json_buf = try allocator.alloc(u8, fsize);
        defer allocator.free(json_buf);
        _ = try file.readPositionalAll(io, json_buf, 0);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_buf, .{});
        defer parsed.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var tok = Tokenizer{
            .allocator = allocator,
            .arena = arena,
            .id_to_raw = @splat(""),
            .id_to_decoded = @splat(""),
            .raw_to_id = std.StringHashMap(u32).init(allocator),
            .merge_rank = std.StringHashMap(u32).init(allocator),
            .special_tokens = .empty,
        };
        errdefer tok.deinit();

        const root = parsed.value.object;
        const model_obj = root.get("model").?.object;
        const vocab_obj = model_obj.get("vocab").?.object;

        var vit = vocab_obj.iterator();
        while (vit.next()) |e| {
            const id: u32 = @intCast(e.value_ptr.*.integer);
            if (id < TOTAL_VOCAB) {
                const raw = try aa.dupe(u8, e.key_ptr.*);
                tok.id_to_raw[id] = raw;
                tok.id_to_decoded[id] = try decodeByteLevel(aa, raw);
                try tok.raw_to_id.put(raw, id);
            }
        }

        // Load added_tokens from tokenizer.json (`0..2`, `4096..4099`)
        if (root.get("added_tokens")) |at| {
            for (at.array.items) |item| {
                const obj = item.object;
                const id: u32 = @intCast(obj.get("id").?.integer);
                const content = try aa.dupe(u8, obj.get("content").?.string);
                if (id < TOTAL_VOCAB) {
                    tok.id_to_raw[id] = content;
                    tok.id_to_decoded[id] = content;
                    try tok.raw_to_id.put(content, id);
                    try tok.special_tokens.append(allocator, .{ .text = content, .id = id });
                }
            }
        }

        // Surgically register our comptime +32 VM special tokens at exact IDs 4100..4131!
        for (vm.ALL_VM_TOKEN_STRINGS, 0..) |s, idx| {
            const id: u32 = @intCast(vm.VM_TOKEN_BASE + idx);
            tok.id_to_raw[id] = s;
            tok.id_to_decoded[id] = s;
            try tok.raw_to_id.put(s, id);
            try tok.special_tokens.append(allocator, .{ .text = s, .id = id });
        }

        // Load BPE merge ranks (supports both `"a b"` and `["a", "b"]` HF formats)
        if (model_obj.get("merges")) |mv| {
            for (mv.array.items, 0..) |m_item, rank| {
                const key = switch (m_item) {
                    .string => |s| try aa.dupe(u8, s),
                    .array => |arr| try std.fmt.allocPrint(aa, "{s} {s}", .{ arr.items[0].string, arr.items[1].string }),
                    else => continue,
                };
                try tok.merge_rank.put(key, @intCast(rank));
            }
        }

        return tok;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.raw_to_id.deinit();
        self.merge_rank.deinit();
        self.special_tokens.deinit(self.allocator);
        self.arena.deinit();
    }

    pub fn tokenText(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= TOTAL_VOCAB) return "";
        return self.id_to_decoded[id];
    }

    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (ids) |id| {
            if (skip_special and (id <= 2 or (id >= 4096 and id < 4100))) continue;
            try out.appendSlice(allocator, self.tokenText(id));
        }
        return out.toOwnedSlice(allocator);
    }

    /// Encode UTF-8 text into KLM-1.6 + VM token IDs (splitting special tokens + ByteLevel BPE).
    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);

        var pos: usize = 0;
        while (pos < text.len) {
            // Check special token match at current byte offset (longest match wins)
            var best_sp: ?SpecialEntry = null;
            for (self.special_tokens.items) |sp| {
                if (sp.text.len > 0 and pos + sp.text.len <= text.len and std.mem.eql(u8, text[pos .. pos + sp.text.len], sp.text)) {
                    if (best_sp == null or sp.text.len > best_sp.?.text.len) best_sp = sp;
                }
            }
            if (best_sp) |sp| {
                try ids.append(allocator, sp.id);
                pos += sp.text.len;
                continue;
            }

            // Find next special token boundary
            var end = pos + 1;
            outer: while (end < text.len) : (end += 1) {
                if (text[end] == '<') {
                    for (self.special_tokens.items) |sp| {
                        if (end + sp.text.len <= text.len and std.mem.eql(u8, text[end .. end + sp.text.len], sp.text)) {
                            break :outer;
                        }
                    }
                }
            }

            try self.encodePlainChunk(allocator, text[pos..end], &ids);
            pos = end;
        }

        return ids.toOwnedSlice(allocator);
    }

    /// Pre-tokenize plain text into GPT-4/KLM-style pieces (digits single, words with optional leading space, newlines) and apply BPE merges.
    fn encodePlainChunk(self: *const Tokenizer, allocator: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < chunk.len) {
            const start = i;
            const c = chunk[i];
            if (std.ascii.isDigit(c)) {
                // KLM-1.6 pretokenizer isolates every single digit (`\p{N}`)!
                i += 1;
            } else if (c == '\r' or c == '\n') {
                while (i < chunk.len and (chunk[i] == '\r' or chunk[i] == '\n')) : (i += 1) {}
            } else if (c == ' ' and i + 1 < chunk.len and std.ascii.isAlphabetic(chunk[i + 1])) {
                i += 1;
                while (i < chunk.len and std.ascii.isAlphabetic(chunk[i])) : (i += 1) {}
            } else if (std.ascii.isAlphabetic(c)) {
                while (i < chunk.len and std.ascii.isAlphabetic(chunk[i])) : (i += 1) {}
            } else if (c == ' ') {
                while (i < chunk.len and chunk[i] == ' ') : (i += 1) {}
                // If followed by a word, leave the last space attached to that word
                if (i > start + 1 and i < chunk.len and std.ascii.isAlphabetic(chunk[i])) {
                    i -= 1;
                }
            } else {
                // Punctuation or multi-byte UTF-8 sequence
                i += 1;
                while (i < chunk.len and !std.ascii.isAlphanumeric(chunk[i]) and !std.ascii.isWhitespace(chunk[i]) and chunk[i] != '\'') : (i += 1) {}
            }
            try self.bpePiece(allocator, chunk[start..i], out);
        }
    }

    fn bpePiece(self: *const Tokenizer, allocator: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        var tmp_arena = std.heap.ArenaAllocator.init(allocator);
        defer tmp_arena.deinit();
        const ta = tmp_arena.allocator();

        var syms: std.ArrayList([]const u8) = .empty;
        for (piece) |b| {
            var u8buf: [4]u8 = undefined;
            const len = std.unicode.utf8Encode(BYTE_TO_CP[b], &u8buf) catch unreachable;
            try syms.append(ta, try ta.dupe(u8, u8buf[0..len]));
        }

        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;
            for (0..syms.items.len - 1) |j| {
                const pair_key = try std.fmt.allocPrint(ta, "{s} {s}", .{ syms.items[j], syms.items[j + 1] });
                if (self.merge_rank.get(pair_key)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = j;
                    }
                }
            }
            const idx = best_idx orelse break;
            const merged = try std.mem.concat(ta, u8, &.{ syms.items[idx], syms.items[idx + 1] });
            syms.items[idx] = merged;
            _ = syms.orderedRemove(idx + 1);
        }

        for (syms.items) |sym| {
            if (self.raw_to_id.get(sym)) |id| {
                try out.append(allocator, id);
            }
        }
    }
};

fn decodeByteLevel(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var view = std.unicode.Utf8View.init(raw) catch {
        try out.appendSlice(allocator, raw);
        return out.toOwnedSlice(allocator);
    };
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (cpToByte(cp)) |b| {
            try out.append(allocator, b);
        } else {
            var buf: [4]u8 = undefined;
            const len = std.unicode.utf8Encode(cp, &buf) catch continue;
            try out.appendSlice(allocator, buf[0..len]);
        }
    }
    return out.toOwnedSlice(allocator);
}

test "GPT-2 byte-level roundtrip for ASCII space and newline" {
    const alloc = std.testing.allocator;
    // Ġ (U+0120 = 0xC4 0xA0) -> ASCII space ' '; Ċ (U+010A = 0xC4 0x8A) -> '\n'
    const dec = try decodeByteLevel(alloc, "\xc4\xa0Hello\xc4\x8a");
    defer alloc.free(dec);
    try std.testing.expectEqualStrings(" Hello\n", dec);
}
