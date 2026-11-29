//! Horizon C (Strand 1): Live File-Backed Write-Protected Principal Memory Store.
//!
//! Guarantees 0% forgetting and strict capability segmentation:
//!   - During model inference (`<VM_PRINC>`), ONLY `lookup()` is exposed (strictly read-only).
//!   - Mutations (`setFact` + `save`) are callable ONLY by explicit Principal CLI / REPL commands
//!     (`klm-vm principal set ...` or `/principal set ...` in `klm-vm chat`), never by untrusted prompts
//!     or `<VM_BC>` programs.

const std = @import("std");
const Io = std.Io;
const vm = @import("vm");

pub const PrincipalFact = struct {
    key: []u8,
    aliases: [][]u8,
    value: []u8,
    display: []u8,

    pub fn deinit(self: *PrincipalFact, alloc: std.mem.Allocator) void {
        alloc.free(self.key);
        for (self.aliases) |a| alloc.free(a);
        alloc.free(self.aliases);
        alloc.free(self.value);
        alloc.free(self.display);
    }
};

pub const LookupHit = struct {
    key: []const u8,
    value: []const u8,
    display: []const u8,
};

pub const PrincipalStore = struct {
    allocator: std.mem.Allocator,
    path: ?[]u8 = null,
    facts: std.ArrayList(PrincipalFact) = .empty,

    pub fn initEmpty(allocator: std.mem.Allocator) PrincipalStore {
        return .{ .allocator = allocator };
    }

    pub fn load(allocator: std.mem.Allocator, io: Io, path: []const u8) !PrincipalStore {
        var store = PrincipalStore{
            .allocator = allocator,
            .path = try allocator.dupe(u8, path),
        };
        errdefer store.deinit();

        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        const buf = try allocator.alloc(u8, @intCast(stat.size));
        defer allocator.free(buf);
        _ = try file.readPositionalAll(io, buf, 0);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, buf, .{});
        defer parsed.deinit();
        const facts_arr = parsed.value.object.get("facts") orelse return error.InvalidPrincipalJson;
        if (facts_arr != .array) return error.InvalidPrincipalJson;

        for (facts_arr.array.items) |item| {
            const obj = item.object;
            const k = obj.get("key").?.string;
            const v = obj.get("value").?.string;
            const d = if (obj.get("display")) |dv| dv.string else v;
            const als = obj.get("aliases").?.array.items;

            var al_list = try allocator.alloc([]u8, als.len);
            for (als, 0..) |a_val, i| {
                al_list[i] = try allocator.dupe(u8, a_val.string);
            }
            try store.facts.append(allocator, .{
                .key = try allocator.dupe(u8, k),
                .aliases = al_list,
                .value = try allocator.dupe(u8, v),
                .display = try allocator.dupe(u8, d),
            });
        }
        return store;
    }

    pub fn deinit(self: *PrincipalStore) void {
        for (self.facts.items) |*f| f.deinit(self.allocator);
        self.facts.deinit(self.allocator);
        if (self.path) |p| self.allocator.free(p);
    }

    /// Read-only Principal query lookup (safe to invoke from `<VM_PRINC>`).
    pub fn lookup(self: *const PrincipalStore, query: []const u8) ?LookupHit {
        var lower_buf: [512]u8 = undefined;
        const n = @min(query.len, lower_buf.len);
        for (0..n) |i| lower_buf[i] = std.ascii.toLower(query[i]);
        const q = lower_buf[0..n];

        var best_score: usize = 0;
        var best_idx: ?usize = null;
        for (self.facts.items, 0..) |f, idx| {
            var score: usize = 0;
            if (std.mem.indexOf(u8, q, f.key) != null) score += 3;
            for (f.aliases) |al| {
                if (al.len > 0 and std.mem.indexOf(u8, q, al) != null) {
                    score += 1;
                }
            }
            if (score > best_score) {
                best_score = score;
                best_idx = idx;
            }
        }
        if (best_idx) |i| {
            if (best_score >= 2 or (best_score == 1 and self.facts.items[i].aliases.len == 1)) {
                const f = self.facts.items[i];
                return .{ .key = f.key, .value = f.value, .display = f.display };
            }
        }
        // Fallback to built-in compiled table if no file facts loaded
        if (self.facts.items.len == 0) {
            if (vm.lookupPrincipal(query)) |fallback| {
                return .{ .key = "builtin", .value = fallback, .display = fallback };
            }
        }
        return null;
    }

    /// Explicit Principal-authenticated update (ONLY invoked by human CLI / REPL `/principal set`).
    pub fn setFact(
        self: *PrincipalStore,
        key: []const u8,
        value: []const u8,
        display: []const u8,
        extra_aliases_csv: []const u8,
    ) !void {
        // Parse aliases (key split on '_' + optional CSV aliases)
        var al_tmp: std.ArrayList([]u8) = .empty;
        errdefer {
            for (al_tmp.items) |a| self.allocator.free(a);
            al_tmp.deinit(self.allocator);
        }
        var k_it = std.mem.splitScalar(u8, key, '_');
        while (k_it.next()) |part| {
            const p = std.mem.trim(u8, part, " \t\r\n");
            if (p.len >= 2) {
                const dup = try self.allocator.alloc(u8, p.len);
                for (p, 0..) |c, i| dup[i] = std.ascii.toLower(c);
                try al_tmp.append(self.allocator, dup);
            }
        }
        if (extra_aliases_csv.len > 0) {
            var a_it = std.mem.splitScalar(u8, extra_aliases_csv, ',');
            while (a_it.next()) |part| {
                const p = std.mem.trim(u8, part, " \t\r\n");
                if (p.len > 0) {
                    const dup = try self.allocator.alloc(u8, p.len);
                    for (p, 0..) |c, i| dup[i] = std.ascii.toLower(c);
                    try al_tmp.append(self.allocator, dup);
                }
            }
        }

        // Update existing key in-place or append new fact
        for (self.facts.items) |*f| {
            if (std.mem.eql(u8, f.key, key)) {
                self.allocator.free(f.value);
                self.allocator.free(f.display);
                f.value = try self.allocator.dupe(u8, value);
                f.display = try self.allocator.dupe(u8, display);
                if (extra_aliases_csv.len > 0) {
                    for (f.aliases) |a| self.allocator.free(a);
                    self.allocator.free(f.aliases);
                    f.aliases = try al_tmp.toOwnedSlice(self.allocator);
                } else {
                    for (al_tmp.items) |a| self.allocator.free(a);
                    al_tmp.deinit(self.allocator);
                }
                return;
            }
        }

        try self.facts.append(self.allocator, .{
            .key = try self.allocator.dupe(u8, key),
            .aliases = try al_tmp.toOwnedSlice(self.allocator),
            .value = try self.allocator.dupe(u8, value),
            .display = try self.allocator.dupe(u8, display),
        });
    }

    pub fn save(self: *const PrincipalStore, io: Io) !void {
        const p = self.path orelse return error.NoPrincipalStorePath;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.allocator);
        try buf.appendSlice(self.allocator, "{\n  \"schema_version\": 1,\n  \"write_protected\": true,\n  \"facts\": [\n");
        for (self.facts.items, 0..) |f, idx| {
            try buf.appendSlice(self.allocator, "    {\"key\": \"");
            try appendEscaped(&buf, self.allocator, f.key);
            try buf.appendSlice(self.allocator, "\", \"aliases\": [");
            for (f.aliases, 0..) |al, j| {
                if (j > 0) try buf.appendSlice(self.allocator, ", ");
                try buf.append(self.allocator, '"');
                try appendEscaped(&buf, self.allocator, al);
                try buf.append(self.allocator, '"');
            }
            try buf.appendSlice(self.allocator, "], \"value\": \"");
            try appendEscaped(&buf, self.allocator, f.value);
            try buf.appendSlice(self.allocator, "\", \"display\": \"");
            try appendEscaped(&buf, self.allocator, f.display);
            try buf.appendSlice(self.allocator, "\"}");
            if (idx + 1 < self.facts.items.len) try buf.append(self.allocator, ',');
            try buf.append(self.allocator, '\n');
        }
        try buf.appendSlice(self.allocator, "  ]\n}\n");

        const file = try Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
        defer file.close(io);
        try file.writePositionalAll(io, buf.items, 0);
    }

    pub fn printAll(self: *const PrincipalStore, out: *Io.Writer) !void {
        try out.print("[PrincipalStore] {d} write-protected facts ({s}):\n", .{
            self.facts.items.len,
            self.path orelse "in-memory",
        });
        for (self.facts.items) |f| {
            try out.print("  - {s}: value={s} | display={s}\n", .{ f.key, f.value, f.display });
        }
    }
};

fn appendEscaped(dst: *std.ArrayList(u8), alloc: std.mem.Allocator, s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '"' => try dst.appendSlice(alloc, "\\\""),
            '\\' => try dst.appendSlice(alloc, "\\\\"),
            '\n' => try dst.appendSlice(alloc, "\\n"),
            else => try dst.append(alloc, c),
        }
    }
}

test "PrincipalStore lookup and explicit Principal update" {
    const alloc = std.testing.allocator;
    var store = PrincipalStore.initEmpty(alloc);
    defer store.deinit();

    try store.setFact("gigul2_strata_port", "8081", "8081 (http://127.0.0.1:8081/v1)", "gigul2,strata,port");
    try store.setFact("lab_owner_city", "London", "London, UK", "owner,city,location");

    const hit1 = store.lookup("On gigul2, what port does Strata listen on?").?;
    try std.testing.expectEqualStrings("8081", hit1.value);

    const hit2 = store.lookup("What city is the lab owner in?").?;
    try std.testing.expectEqualStrings("London", hit2.value);

    // Explicit update overwrites cleanly without losing other facts
    try store.setFact("gigul2_strata_port", "8082", "8082 (updated)", "");
    const hit3 = store.lookup("gigul2 strata port").?;
    try std.testing.expectEqualStrings("8082", hit3.value);
    try std.testing.expectEqualStrings("London", store.lookup("lab owner city").?.value);
}
