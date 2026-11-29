//! ISA v3 Declarative Formal-Logic Coprocessors (`<VM_SAT>`, `<VM_CSP>`, `<VM_FOL>`) for `klm-1.6-plan5` v4.1.
//!
//! Bit-exact Zig mirror of `scripts/logic_vm.py` supporting BOTH symbolic entity names (v4.1 default —
//! zero entity-to-integer counting for the 99M AR PDF!) AND legacy numeric variable indices:
//!   1. `<VM_SAT>`:
//!        - Symbolic: `<VM_SAT>penelope,david,zoey<VM_ASSERT>penelope david ...<VM_SOLVE><VM_END>`
//!        - Numeric:  `<VM_SAT>3<VM_ASSERT>0 1 ...<VM_SOLVE><VM_END>`
//!   2. `<VM_CSP>`:
//!        - Symbolic: `<VM_CSP>3<VM_ALLDIFF>arnold,peter,eric...<VM_ASSERT>eric arnold<VM_OP_LT>...<VM_SOLVE><VM_END>`
//!        - Numeric:  `<VM_CSP>12 3<VM_ALLDIFF>0 3...<VM_ASSERT>2 0<VM_OP_LT>...<VM_SOLVE><VM_END>`
//!   3. `<VM_FOL>`:
//!        `<VM_FOL><VM_FACT>parent(alice,bob)...<VM_RULE>anc(X,Z):-parent(X,Y),anc(Y,Z)<VM_QUERY>anc(alice,dave)<VM_END>`

const std = @import("std");
const vm = @import("vm");
const eqn_vm = @import("eqn_vm");

pub const LogicError = error{
    SyntaxError,
    OutOfRange,
    StackUnderflow,
    StackOverflow,
    Unsat,
    Ambiguous,
    Contradiction,
    LimitExceeded,
    OutOfMemory,
};

pub const LogicResult = struct {
    output: []u8,
    steps: u32,

    pub fn deinit(self: *LogicResult, gpa: std.mem.Allocator) void {
        gpa.free(self.output);
    }
};

// ---------------------------------------------------------------------------
// Shared compact token scanner for `<VM_*>` tags, integers, and symbolic identifiers
// ---------------------------------------------------------------------------

const ScanTok = union(enum) {
    tag: vm.VmToken,
    num: i64,
    ident: []const u8,
};

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentCont(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9') or c == '-' or c == '\'';
}

fn scanLogicTokens(src: []const u8, out: []ScanTok) LogicError!usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == ';' or c == ',') {
            i += 1;
            continue;
        }
        if (c == '<') {
            const close = std.mem.indexOfScalarPos(u8, src, i, '>') orelse return error.SyntaxError;
            const tok_s = src[i .. close + 1];
            const vt = vm.VmToken.fromTokenString(tok_s) orelse return error.SyntaxError;
            if (count >= out.len) return error.LimitExceeded;
            out[count] = .{ .tag = vt };
            count += 1;
            i = close + 1;
            continue;
        }
        if ((c >= '0' and c <= '9') or (c == '-' and i + 1 < src.len and src[i + 1] >= '0' and src[i + 1] <= '9')) {
            const st = i;
            i += 1;
            while (i < src.len and src[i] >= '0' and src[i] <= '9') i += 1;
            const val = std.fmt.parseInt(i64, src[st..i], 10) catch return error.SyntaxError;
            if (count >= out.len) return error.LimitExceeded;
            out[count] = .{ .num = val };
            count += 1;
            continue;
        }
        if (isIdentStart(c)) {
            const st = i;
            i += 1;
            while (i < src.len and isIdentCont(src[i])) i += 1;
            if (count >= out.len) return error.LimitExceeded;
            out[count] = .{ .ident = src[st..i] };
            count += 1;
            continue;
        }
        return error.SyntaxError;
    }
    return count;
}

/// Case-insensitive normalized symbol interner (maps `"High-School"` / `"high_school"` identically).
const SymIntern = struct {
    names: std.ArrayList([]u8) = .empty,

    fn deinit(self: *SymIntern, gpa: std.mem.Allocator) void {
        for (self.names.items) |n| gpa.free(n);
        self.names.deinit(gpa);
    }

    fn normalizeBuf(raw: []const u8, buf: []u8) LogicError![]const u8 {
        var k: usize = 0;
        var prev_us = true;
        for (raw) |ch| {
            const lc = std.ascii.toLower(ch);
            if ((lc >= 'a' and lc <= 'z') or (lc >= '0' and lc <= '9')) {
                if (k == 0 and lc >= '0' and lc <= '9') {
                    if (k + 2 >= buf.len) return error.LimitExceeded;
                    buf[k] = 'v';
                    buf[k + 1] = '_';
                    k += 2;
                }
                if (k >= buf.len) return error.LimitExceeded;
                buf[k] = lc;
                k += 1;
                prev_us = false;
            } else if (!prev_us) {
                if (k >= buf.len) return error.LimitExceeded;
                buf[k] = '_';
                k += 1;
                prev_us = true;
            }
        }
        while (k > 0 and buf[k - 1] == '_') k -= 1;
        if (k == 0) return error.SyntaxError;
        return buf[0..k];
    }

    fn lookup(self: *const SymIntern, raw: []const u8) LogicError!?usize {
        var buf: [128]u8 = undefined;
        const norm = try normalizeBuf(raw, &buf);
        for (self.names.items, 0..) |ex, idx| {
            if (std.mem.eql(u8, ex, norm)) return idx;
        }
        return null;
    }

    fn intern(self: *SymIntern, gpa: std.mem.Allocator, raw: []const u8) LogicError!usize {
        var buf: [128]u8 = undefined;
        const norm = try normalizeBuf(raw, &buf);
        for (self.names.items, 0..) |ex, idx| {
            if (std.mem.eql(u8, ex, norm)) return idx;
        }
        const cp = try gpa.dupe(u8, norm);
        try self.names.append(gpa, cp);
        return self.names.items.len - 1;
    }
};

// ---------------------------------------------------------------------------
// 1. Propositional SAT Coprocessor (`<VM_SAT>`) — Symbolic OR Numeric!
// ---------------------------------------------------------------------------

const SatOpKind = enum(u8) { var_ref, op_not, op_and, op_or, op_iff, op_imp, op_xor };
const SatOp = struct { kind: SatOpKind, var_idx: u5 = 0 };
const SatClause = struct { ops: [64]SatOp = undefined, len: usize = 0 };

fn evalSatClause(cl: *const SatClause, mask: u32) bool {
    var st: [64]bool = undefined;
    var sp: usize = 0;
    for (cl.ops[0..cl.len]) |op| {
        switch (op.kind) {
            .var_ref => {
                st[sp] = ((mask >> op.var_idx) & 1) != 0;
                sp += 1;
            },
            .op_not => st[sp - 1] = !st[sp - 1],
            .op_and => {
                sp -= 1;
                st[sp - 1] = st[sp - 1] and st[sp];
            },
            .op_or => {
                sp -= 1;
                st[sp - 1] = st[sp - 1] or st[sp];
            },
            .op_iff => {
                sp -= 1;
                st[sp - 1] = (st[sp - 1] == st[sp]);
            },
            .op_imp => {
                sp -= 1;
                st[sp - 1] = (!st[sp - 1]) or st[sp];
            },
            .op_xor => {
                sp -= 1;
                st[sp - 1] = (st[sp - 1] != st[sp]);
            },
        }
    }
    return st[0];
}

pub fn runSat(gpa: std.mem.Allocator, raw_src: []const u8) LogicError!LogicResult {
    var s = std.mem.trim(u8, raw_src, " \t\r\n");
    if (std.mem.indexOf(u8, s, "<VM_SAT>")) |p| s = s[p + "<VM_SAT>".len ..];
    if (std.mem.indexOf(u8, s, "<VM_END>")) |p| s = s[0..p];
    const solve_pos = std.mem.indexOf(u8, s, "<VM_SOLVE>") orelse return error.SyntaxError;
    const body = s[0..solve_pos];

    const first_assert = std.mem.indexOf(u8, body, "<VM_ASSERT>") orelse return error.SyntaxError;
    const header = std.mem.trim(u8, body[0..first_assert], " \t\r\n");
    const rest = body[first_assert..];

    var syms = SymIntern{};
    defer syms.deinit(gpa);
    var symbolic_mode = false;
    var n_vars_i: i64 = 0;

    if (std.fmt.parseInt(i64, header, 10)) |nv| {
        n_vars_i = nv;
    } else |_| {
        symbolic_mode = true;
        var htoks: [64]ScanTok = undefined;
        const nh = try scanLogicTokens(header, &htoks);
        if (nh == 0) return error.SyntaxError;
        for (htoks[0..nh]) |tk| {
            const nm = switch (tk) {
                .ident => |id| id,
                else => return error.SyntaxError,
            };
            if ((try syms.lookup(nm)) != null) return error.SyntaxError;
            _ = try syms.intern(gpa, nm);
        }
        n_vars_i = @intCast(syms.names.items.len);
    }
    if (n_vars_i < 1 or n_vars_i > 20) return error.OutOfRange;
    const n_vars: u5 = @intCast(n_vars_i);

    var toks_buf: [1024]ScanTok = undefined;
    const n_toks = try scanLogicTokens(rest, &toks_buf);
    if (n_toks < 2) return error.SyntaxError;

    var clauses: [64]SatClause = undefined;
    var n_clauses: usize = 0;
    var cur_idx: ?usize = null;
    var cur_depth: i32 = 0;

    for (toks_buf[0..n_toks]) |tk| {
        switch (tk) {
            .tag => |vt| {
                if (vt == .vm_assert) {
                    if (cur_idx) |ci| {
                        if (clauses[ci].len == 0 or cur_depth != 1) return error.SyntaxError;
                    }
                    if (n_clauses >= clauses.len) return error.LimitExceeded;
                    clauses[n_clauses] = .{};
                    cur_idx = n_clauses;
                    n_clauses += 1;
                    cur_depth = 0;
                } else {
                    const ci = cur_idx orelse return error.SyntaxError;
                    if (clauses[ci].len >= 64) return error.LimitExceeded;
                    const kind: SatOpKind = switch (vt) {
                        .op_not => .op_not,
                        .op_and => .op_and,
                        .op_or => .op_or,
                        .vm_iff => .op_iff,
                        .vm_imp => .op_imp,
                        .vm_xor => .op_xor,
                        else => return error.SyntaxError,
                    };
                    if (kind == .op_not) {
                        if (cur_depth < 1) return error.StackUnderflow;
                    } else {
                        if (cur_depth < 2) return error.StackUnderflow;
                        cur_depth -= 1;
                    }
                    clauses[ci].ops[clauses[ci].len] = .{ .kind = kind };
                    clauses[ci].len += 1;
                }
            },
            .num => |v| {
                const ci = cur_idx orelse return error.SyntaxError;
                if (v < 0 or v >= n_vars_i) return error.OutOfRange;
                if (clauses[ci].len >= 64) return error.LimitExceeded;
                clauses[ci].ops[clauses[ci].len] = .{ .kind = .var_ref, .var_idx = @intCast(v) };
                clauses[ci].len += 1;
                cur_depth += 1;
                if (cur_depth > 64) return error.StackOverflow;
            },
            .ident => |nm| {
                if (!symbolic_mode) return error.SyntaxError;
                const ci = cur_idx orelse return error.SyntaxError;
                const vid = (try syms.lookup(nm)) orelse return error.OutOfRange;
                if (clauses[ci].len >= 64) return error.LimitExceeded;
                clauses[ci].ops[clauses[ci].len] = .{ .kind = .var_ref, .var_idx = @intCast(vid) };
                clauses[ci].len += 1;
                cur_depth += 1;
                if (cur_depth > 64) return error.StackOverflow;
            },
        }
    }
    if (cur_idx) |ci| {
        if (clauses[ci].len == 0 or cur_depth != 1) return error.SyntaxError;
    }
    if (n_clauses == 0) return error.SyntaxError;

    const total: u32 = @as(u32, 1) << n_vars;
    var sol_count: u32 = 0;
    var found_mask: u32 = 0;
    var mask: u32 = 0;
    while (mask < total) : (mask += 1) {
        var ok = true;
        for (0..n_clauses) |ci| {
            if (!evalSatClause(&clauses[ci], mask)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            sol_count += 1;
            found_mask = mask;
            if (sol_count > 1) return error.Ambiguous;
        }
    }
    if (sol_count == 0) return error.Unsat;
    return .{
        .output = try std.fmt.allocPrint(gpa, "{d}", .{found_mask}),
        .steps = total,
    };
}

// ---------------------------------------------------------------------------
// 2. Finite-Domain CSP Coprocessor (`<VM_CSP>`) — Symbolic OR Numeric!
// ---------------------------------------------------------------------------

const MAX_CSP_VARS: usize = 36;
const MAX_CSP_CON: usize = 128;

const CspOpKind = enum(u8) {
    var_ref,
    const_val,
    op_add,
    op_sub,
    op_mul,
    op_eq,
    op_neq,
    op_lt,
    op_le,
    op_and,
    op_or,
    op_not,
    op_iff,
    op_imp,
    op_xor,
};

const CspOp = struct { kind: CspOpKind, arg: i64 = 0 };
const CspConstraint = struct { ops: [64]CspOp = undefined, len: usize = 0, var_mask: u64 = 0 };

fn evalCspConstraint(c: *const CspConstraint, vals: *const [MAX_CSP_VARS]i32) bool {
    var st: [64]i64 = undefined;
    var sp: usize = 0;
    for (c.ops[0..c.len]) |op| {
        switch (op.kind) {
            .var_ref => {
                st[sp] = vals[@intCast(op.arg)];
                sp += 1;
            },
            .const_val => {
                st[sp] = op.arg;
                sp += 1;
            },
            .op_not => st[sp - 1] = if (st[sp - 1] == 0) 1 else 0,
            .op_add => {
                sp -= 1;
                st[sp - 1] +%= st[sp];
            },
            .op_sub => {
                sp -= 1;
                st[sp - 1] -%= st[sp];
            },
            .op_mul => {
                sp -= 1;
                st[sp - 1] *%= st[sp];
            },
            .op_eq => {
                sp -= 1;
                st[sp - 1] = if (st[sp - 1] == st[sp]) 1 else 0;
            },
            .op_neq => {
                sp -= 1;
                st[sp - 1] = if (st[sp - 1] != st[sp]) 1 else 0;
            },
            .op_lt => {
                sp -= 1;
                st[sp - 1] = if (st[sp - 1] < st[sp]) 1 else 0;
            },
            .op_le => {
                sp -= 1;
                st[sp - 1] = if (st[sp - 1] <= st[sp]) 1 else 0;
            },
            .op_and => {
                sp -= 1;
                st[sp - 1] = if (st[sp - 1] != 0 and st[sp] != 0) 1 else 0;
            },
            .op_or => {
                sp -= 1;
                st[sp - 1] = if (st[sp - 1] != 0 or st[sp] != 0) 1 else 0;
            },
            .op_iff => {
                sp -= 1;
                st[sp - 1] = if ((st[sp - 1] != 0) == (st[sp] != 0)) 1 else 0;
            },
            .op_imp => {
                sp -= 1;
                st[sp - 1] = if (st[sp - 1] == 0 or st[sp] != 0) 1 else 0;
            },
            .op_xor => {
                sp -= 1;
                st[sp - 1] = if ((st[sp - 1] != 0) != (st[sp] != 0)) 1 else 0;
            },
        }
    }
    return st[0] != 0;
}

const CspSolver = struct {
    n_vars: usize,
    dom: usize,
    peers: [MAX_CSP_VARS]u64 = @splat(0),
    multi_cons: [MAX_CSP_CON]CspConstraint = undefined,
    n_multi: usize = 0,
    var_cons: [MAX_CSP_VARS][MAX_CSP_CON]u8 = undefined,
    var_cons_len: [MAX_CSP_VARS]usize = @splat(0),
    vals: [MAX_CSP_VARS]i32 = @splat(0),
    sol: [MAX_CSP_VARS]i32 = @splat(0),
    sol_count: u32 = 0,
    nodes: u32 = 0,
    max_nodes: u32 = 200_000,

    fn backtrack(self: *CspSolver, assigned_mask: u64, cur_doms: *const [MAX_CSP_VARS]u32) LogicError!void {
        if (self.sol_count > 1) return;
        self.nodes += 1;
        if (self.nodes > self.max_nodes) return error.LimitExceeded;

        var best_v: ?usize = null;
        var best_cnt: u32 = 999;
        var best_deg: usize = 0;
        for (0..self.n_vars) |v| {
            if (((assigned_mask >> @intCast(v)) & 1) != 0) continue;
            const c = @popCount(cur_doms[v]);
            if (c == 0) return;
            const deg = self.var_cons_len[v];
            if (best_v == null or c < best_cnt or (c == best_cnt and deg > best_deg)) {
                best_v = v;
                best_cnt = c;
                best_deg = deg;
            }
        }
        const bv = best_v orelse {
            self.sol_count += 1;
            if (self.sol_count == 1) self.sol = self.vals;
            return;
        };

        const new_assigned = assigned_mask | (@as(u64, 1) << @intCast(bv));
        const dmask = cur_doms[bv];
        for (1..self.dom + 1) |val| {
            const bit = @as(u32, 1) << @intCast(val);
            if ((dmask & bit) == 0) continue;
            self.vals[bv] = @intCast(val);

            var ok = true;
            for (0..self.var_cons_len[bv]) |k| {
                const ci = self.var_cons[bv][k];
                const cmask = self.multi_cons[ci].var_mask;
                if ((cmask & new_assigned) == cmask) {
                    if (!evalCspConstraint(&self.multi_cons[ci], &self.vals)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) continue;

            var next_doms = cur_doms.*;
            var pmask = self.peers[bv] & ~new_assigned;
            var wipeout = false;
            while (pmask != 0) {
                const p: usize = @intCast(@ctz(pmask));
                pmask &= pmask - 1;
                const nd = next_doms[p] & ~bit;
                if (nd == 0) {
                    wipeout = true;
                    break;
                }
                next_doms[p] = nd;
            }
            if (wipeout) continue;

            try self.backtrack(new_assigned, &next_doms);
            if (self.sol_count > 1) return;
        }
        self.vals[bv] = 0;
    }
};

pub fn runCsp(gpa: std.mem.Allocator, raw_src: []const u8) LogicError!LogicResult {
    var s = std.mem.trim(u8, raw_src, " \t\r\n");
    if (std.mem.indexOf(u8, s, "<VM_CSP>")) |p| s = s[p + "<VM_CSP>".len ..];
    if (std.mem.indexOf(u8, s, "<VM_END>")) |p| s = s[0..p];
    const solve_pos = std.mem.indexOf(u8, s, "<VM_SOLVE>") orelse return error.SyntaxError;
    const body = s[0..solve_pos];

    var toks_buf: [2048]ScanTok = undefined;
    const n_toks = try scanLogicTokens(body, &toks_buf);
    if (n_toks < 2) return error.SyntaxError;

    // Detect symbolic `<VM_CSP>D<VM_ALLDIFF>...` vs numeric `<VM_CSP>N D<VM_ALLDIFF>...`
    var symbolic_mode = false;
    var n_vars_i: i64 = 0;
    var dom_i: i64 = 0;
    var body_start: usize = 0;

    if (toks_buf[0] == .num and toks_buf[1] == .tag) {
        symbolic_mode = true;
        dom_i = toks_buf[0].num;
        body_start = 1;
    } else if (toks_buf[0] == .num and toks_buf[1] == .num) {
        n_vars_i = toks_buf[0].num;
        dom_i = toks_buf[1].num;
        body_start = 2;
    } else {
        return error.SyntaxError;
    }
    if (dom_i < 2 or dom_i > 12) return error.OutOfRange;

    const solver = try gpa.create(CspSolver);
    defer gpa.destroy(solver);
    solver.* = .{ .n_vars = 0, .dom = @intCast(dom_i) };

    var syms = SymIntern{};
    defer syms.deinit(gpa);

    // Pass 1: process ALLDIFF declarations first (interning symbolic names in declaration order!)
    var i: usize = body_start;
    while (i < n_toks) {
        const vt = switch (toks_buf[i]) {
            .tag => |t| t,
            else => return error.SyntaxError,
        };
        if (vt == .vm_alldiff) {
            var j = i + 1;
            while (j < n_toks) : (j += 1) {
                if (toks_buf[j] == .tag and (toks_buf[j].tag == .vm_alldiff or toks_buf[j].tag == .vm_assert)) break;
            }
            if (symbolic_mode) {
                var grp_ids: [MAX_CSP_VARS]usize = undefined;
                var glen: usize = 0;
                for (toks_buf[i + 1 .. j]) |tk| {
                    const nm = switch (tk) {
                        .ident => |id| id,
                        else => return error.SyntaxError,
                    };
                    const vid = try syms.intern(gpa, nm);
                    if (vid >= MAX_CSP_VARS or glen >= MAX_CSP_VARS) return error.OutOfRange;
                    grp_ids[glen] = vid;
                    glen += 1;
                }
                if (glen < 2) return error.SyntaxError;
                var grp_mask: u64 = 0;
                for (grp_ids[0..glen]) |u| grp_mask |= (@as(u64, 1) << @intCast(u));
                for (grp_ids[0..glen]) |u| solver.peers[u] |= grp_mask & ~(@as(u64, 1) << @intCast(u));
            } else {
                if (j - (i + 1) != 2 or toks_buf[i + 1] != .num or toks_buf[i + 2] != .num) return error.SyntaxError;
                const st_v = toks_buf[i + 1].num;
                const cnt = toks_buf[i + 2].num;
                if (st_v < 0 or cnt < 2 or st_v + cnt > n_vars_i or n_vars_i > MAX_CSP_VARS) return error.OutOfRange;
                const start_u: usize = @intCast(st_v);
                const cnt_u: usize = @intCast(cnt);
                var grp_mask: u64 = 0;
                for (start_u .. start_u + cnt_u) |u| grp_mask |= (@as(u64, 1) << @intCast(u));
                for (start_u .. start_u + cnt_u) |u| solver.peers[u] |= grp_mask & ~(@as(u64, 1) << @intCast(u));
            }
            i = j;
        } else if (vt == .vm_assert) {
            i += 1;
            while (i < n_toks) : (i += 1) {
                if (toks_buf[i] == .tag and (toks_buf[i].tag == .vm_alldiff or toks_buf[i].tag == .vm_assert)) break;
            }
        } else {
            return error.SyntaxError;
        }
    }

    if (symbolic_mode) n_vars_i = @intCast(syms.names.items.len);
    if (n_vars_i < 1 or n_vars_i > MAX_CSP_VARS) return error.OutOfRange;
    solver.n_vars = @intCast(n_vars_i);

    // Pass 2: parse all `<VM_ASSERT>` constraints
    var raw_cons: [MAX_CSP_CON]CspConstraint = undefined;
    var n_raw: usize = 0;
    i = body_start;
    while (i < n_toks) {
        const vt = toks_buf[i].tag;
        if (vt == .vm_alldiff) {
            i += 1;
            while (i < n_toks) : (i += 1) {
                if (toks_buf[i] == .tag and (toks_buf[i].tag == .vm_alldiff or toks_buf[i].tag == .vm_assert)) break;
            }
            continue;
        }
        if (n_raw >= MAX_CSP_CON) return error.LimitExceeded;
        var con = CspConstraint{};
        var depth: i32 = 0;
        i += 1;
        while (i < n_toks) {
            switch (toks_buf[i]) {
                .tag => |t| {
                    if (t == .vm_assert or t == .vm_alldiff) break;
                    if (t == .op_push) {
                        if (i + 1 >= n_toks or toks_buf[i + 1] != .num) return error.SyntaxError;
                        if (con.len >= 64) return error.LimitExceeded;
                        con.ops[con.len] = .{ .kind = .const_val, .arg = toks_buf[i + 1].num };
                        con.len += 1;
                        depth += 1;
                        i += 2;
                        continue;
                    }
                    const kind: CspOpKind = switch (t) {
                        .op_add => .op_add,
                        .op_sub => .op_sub,
                        .op_mul => .op_mul,
                        .op_eq => .op_eq,
                        .op_neq => .op_neq,
                        .op_lt => .op_lt,
                        .op_le => .op_le,
                        .op_and => .op_and,
                        .op_or => .op_or,
                        .op_not => .op_not,
                        .vm_iff => .op_iff,
                        .vm_imp => .op_imp,
                        .vm_xor => .op_xor,
                        else => return error.SyntaxError,
                    };
                    if (kind == .op_not) {
                        if (depth < 1) return error.StackUnderflow;
                    } else {
                        if (depth < 2) return error.StackUnderflow;
                        depth -= 1;
                    }
                    if (con.len >= 64) return error.LimitExceeded;
                    con.ops[con.len] = .{ .kind = kind };
                    con.len += 1;
                    i += 1;
                },
                .ident => |nm| {
                    if (!symbolic_mode) return error.SyntaxError;
                    const vid = (try syms.lookup(nm)) orelse return error.OutOfRange;
                    if (con.len >= 64) return error.LimitExceeded;
                    con.ops[con.len] = .{ .kind = .var_ref, .arg = @intCast(vid) };
                    con.len += 1;
                    con.var_mask |= (@as(u64, 1) << @intCast(vid));
                    depth += 1;
                    if (depth > 64) return error.StackOverflow;
                    i += 1;
                },
                .num => |v| {
                    if (con.len >= 64) return error.LimitExceeded;
                    if (symbolic_mode) {
                        con.ops[con.len] = .{ .kind = .const_val, .arg = v };
                    } else {
                        if (v < 0 or v >= n_vars_i) return error.OutOfRange;
                        con.ops[con.len] = .{ .kind = .var_ref, .arg = v };
                        con.var_mask |= (@as(u64, 1) << @intCast(v));
                    }
                    con.len += 1;
                    depth += 1;
                    if (depth > 64) return error.StackOverflow;
                    i += 1;
                },
            }
        }
        if (con.len == 0 or depth != 1) return error.SyntaxError;
        raw_cons[n_raw] = con;
        n_raw += 1;
    }

    const full_dom_mask: u32 = ((@as(u32, 1) << @intCast(dom_i)) - 1) << 1;
    var domains: [MAX_CSP_VARS]u32 = @splat(full_dom_mask);

    var tmp_vals: [MAX_CSP_VARS]i32 = @splat(0);
    for (0..n_raw) |ci| {
        const vm_mask = raw_cons[ci].var_mask;
        if (vm_mask == 0) {
            if (!evalCspConstraint(&raw_cons[ci], &tmp_vals)) return error.Unsat;
        } else if ((vm_mask & (vm_mask - 1)) == 0) {
            const v: usize = @intCast(@ctz(vm_mask));
            var new_m: u32 = 0;
            for (1..solver.dom + 1) |val| {
                const bit = @as(u32, 1) << @intCast(val);
                if ((domains[v] & bit) != 0) {
                    tmp_vals[v] = @intCast(val);
                    if (evalCspConstraint(&raw_cons[ci], &tmp_vals)) new_m |= bit;
                }
            }
            domains[v] = new_m;
            if (new_m == 0) return error.Unsat;
        } else {
            const mi = solver.n_multi;
            solver.multi_cons[mi] = raw_cons[ci];
            solver.n_multi += 1;
            for (0..solver.n_vars) |v| {
                if (((vm_mask >> @intCast(v)) & 1) != 0) {
                    solver.var_cons[v][solver.var_cons_len[v]] = @intCast(mi);
                    solver.var_cons_len[v] += 1;
                }
            }
        }
    }

    try solver.backtrack(0, &domains);
    if (solver.sol_count == 0) return error.Unsat;
    if (solver.sol_count > 1) return error.Ambiguous;

    var out_list: std.ArrayList(u8) = .empty;
    errdefer out_list.deinit(gpa);
    for (0..solver.n_vars) |v| {
        if (v > 0) try out_list.append(gpa, ',');
        var nbuf: [16]u8 = undefined;
        const ns = std.fmt.bufPrint(&nbuf, "{d}", .{solver.sol[v]}) catch unreachable;
        try out_list.appendSlice(gpa, ns);
    }
    return .{
        .output = try out_list.toOwnedSlice(gpa),
        .steps = solver.nodes,
    };
}

// ---------------------------------------------------------------------------
// 3. First-Order Horn-Clause / Datalog Engine (`<VM_FOL>`)
// ---------------------------------------------------------------------------

const FolAtom = struct {
    neg: bool = false,
    pred_id: u16 = 0,
    arity: u8 = 0,
    args: [2]i32 = .{ 0, 0 },

    fn eql(a: FolAtom, b: FolAtom) bool {
        return a.neg == b.neg and a.pred_id == b.pred_id and a.arity == b.arity and a.args[0] == b.args[0] and a.args[1] == b.args[1];
    }
};

const FolRule = struct {
    head: FolAtom,
    body: [3]FolAtom = undefined,
    body_len: usize = 0,
};

const FolIntern = struct {
    names: std.ArrayList([]u8) = .empty,

    fn deinit(self: *FolIntern, gpa: std.mem.Allocator) void {
        for (self.names.items) |n| gpa.free(n);
        self.names.deinit(gpa);
    }

    fn internLower(self: *FolIntern, gpa: std.mem.Allocator, raw: []const u8) LogicError!u16 {
        const tr = std.mem.trim(u8, raw, " \t\r\n");
        if (tr.len == 0) return error.SyntaxError;
        for (self.names.items, 0..) |ex, idx| {
            if (ex.len == tr.len and std.ascii.eqlIgnoreCase(ex, tr)) return @intCast(idx);
        }
        const cp = try gpa.alloc(u8, tr.len);
        for (tr, 0..) |ch, k| cp[k] = std.ascii.toLower(ch);
        try self.names.append(gpa, cp);
        return @intCast(self.names.items.len - 1);
    }
};

fn parseFolAtom(gpa: std.mem.Allocator, preds: *FolIntern, consts: *FolIntern, raw: []const u8, allow_vars: bool) LogicError!FolAtom {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return error.SyntaxError;
    var neg = false;
    if (s[0] == '~') {
        neg = true;
        s = std.mem.trim(u8, s[1..], " \t\r\n");
    }
    const lp = std.mem.indexOfScalar(u8, s, '(') orelse return error.SyntaxError;
    const rp = std.mem.lastIndexOfScalar(u8, s, ')') orelse return error.SyntaxError;
    if (rp <= lp) return error.SyntaxError;
    const pred_s = std.mem.trim(u8, s[0..lp], " \t\r\n");
    const arg_s = std.mem.trim(u8, s[lp + 1 .. rp], " \t\r\n");
    if (pred_s.len == 0 or arg_s.len == 0) return error.SyntaxError;

    var atom = FolAtom{
        .neg = neg,
        .pred_id = try preds.internLower(gpa, pred_s),
    };
    var it = std.mem.splitScalar(u8, arg_s, ',');
    var k: usize = 0;
    while (it.next()) |part| {
        const t = std.mem.trim(u8, part, " \t\r\n");
        if (t.len == 0) continue;
        if (k >= 2) return error.SyntaxError;
        if (t.len == 1 and t[0] >= 'A' and t[0] <= 'Z') {
            if (!allow_vars) return error.SyntaxError;
            atom.args[k] = -@as(i32, @intCast(t[0] - 'A' + 1));
        } else {
            atom.args[k] = @intCast(try consts.internLower(gpa, t));
        }
        k += 1;
    }
    if (k == 0 or k > 2) return error.SyntaxError;
    atom.arity = @intCast(k);
    return atom;
}

fn containsFact(facts: []const FolAtom, target: FolAtom) bool {
    for (facts) |f| {
        if (f.eql(target)) return true;
    }
    return false;
}

fn matchFolRule(
    gpa: std.mem.Allocator,
    rule: *const FolRule,
    bi: usize,
    env: *const [26]i32,
    facts: []const FolAtom,
    new_facts: *std.ArrayList(FolAtom),
    steps: *u32,
) LogicError!void {
    if (bi == rule.body_len) {
        var derived = rule.head;
        for (0..derived.arity) |ai| {
            if (derived.args[ai] < 0) {
                const vi: usize = @intCast(-derived.args[ai] - 1);
                if (env[vi] < 0) return;
                derived.args[ai] = env[vi];
            }
        }
        if (!containsFact(facts, derived) and !containsFact(new_facts.items, derived)) {
            try new_facts.append(gpa, derived);
        }
        return;
    }
    const b = rule.body[bi];
    for (facts) |f| {
        steps.* += 1;
        if (f.neg != b.neg or f.pred_id != b.pred_id or f.arity != b.arity) continue;
        var next_env = env.*;
        var ok = true;
        for (0..b.arity) |ai| {
            if (b.args[ai] < 0) {
                const vi: usize = @intCast(-b.args[ai] - 1);
                if (next_env[vi] >= 0) {
                    if (next_env[vi] != f.args[ai]) {
                        ok = false;
                        break;
                    }
                } else {
                    next_env[vi] = f.args[ai];
                }
            } else if (b.args[ai] != f.args[ai]) {
                ok = false;
                break;
            }
        }
        if (ok) try matchFolRule(gpa, rule, bi + 1, &next_env, facts, new_facts, steps);
    }
}

pub fn runFol(gpa: std.mem.Allocator, raw_src: []const u8) LogicError!LogicResult {
    var s = std.mem.trim(u8, raw_src, " \t\r\n");
    if (std.mem.indexOf(u8, s, "<VM_FOL>")) |p| s = s[p + "<VM_FOL>".len ..];
    if (std.mem.indexOf(u8, s, "<VM_END>")) |p| s = s[0..p];

    var preds = FolIntern{};
    defer preds.deinit(gpa);
    var consts = FolIntern{};
    defer consts.deinit(gpa);
    var facts: std.ArrayList(FolAtom) = .empty;
    defer facts.deinit(gpa);
    var rules: std.ArrayList(FolRule) = .empty;
    defer rules.deinit(gpa);
    var query: ?FolAtom = null;

    var pos: usize = 0;
    while (pos < s.len) {
        const tag_start = std.mem.indexOfScalarPos(u8, s, pos, '<') orelse break;
        const tag_end = std.mem.indexOfScalarPos(u8, s, tag_start, '>') orelse return error.SyntaxError;
        const tag_s = s[tag_start .. tag_end + 1];
        const next_tag = std.mem.indexOfScalarPos(u8, s, tag_end + 1, '<') orelse s.len;
        const payload = std.mem.trim(u8, s[tag_end + 1 .. next_tag], " \t\r\n");
        pos = next_tag;

        if (std.mem.eql(u8, tag_s, "<VM_FACT>")) {
            const a = try parseFolAtom(gpa, &preds, &consts, payload, false);
            if (!containsFact(facts.items, a)) try facts.append(gpa, a);
        } else if (std.mem.eql(u8, tag_s, "<VM_RULE>")) {
            const sep = std.mem.indexOf(u8, payload, ":-") orelse return error.SyntaxError;
            const head = try parseFolAtom(gpa, &preds, &consts, payload[0..sep], true);
            const body_s = payload[sep + 2 ..];
            var r = FolRule{ .head = head };
            var depth: i32 = 0;
            var start: usize = 0;
            for (body_s, 0..) |ch, idx| {
                if (ch == '(') depth += 1 else if (ch == ')') depth -= 1 else if (ch == ',' and depth == 0) {
                    if (r.body_len >= 3) return error.SyntaxError;
                    r.body[r.body_len] = try parseFolAtom(gpa, &preds, &consts, body_s[start..idx], true);
                    r.body_len += 1;
                    start = idx + 1;
                }
            }
            if (start < body_s.len) {
                const tail = std.mem.trim(u8, body_s[start..], " \t\r\n");
                if (tail.len > 0) {
                    if (r.body_len >= 3) return error.SyntaxError;
                    r.body[r.body_len] = try parseFolAtom(gpa, &preds, &consts, tail, true);
                    r.body_len += 1;
                }
            }
            if (r.body_len == 0) return error.SyntaxError;
            try rules.append(gpa, r);
        } else if (std.mem.eql(u8, tag_s, "<VM_QUERY>")) {
            query = try parseFolAtom(gpa, &preds, &consts, payload, false);
        } else {
            return error.SyntaxError;
        }
    }

    const q = query orelse return error.SyntaxError;
    var steps: u32 = 0;
    const empty_env: [26]i32 = @splat(-1);

    for (0..64) |_| {
        var new_facts: std.ArrayList(FolAtom) = .empty;
        defer new_facts.deinit(gpa);
        for (rules.items) |*r| {
            try matchFolRule(gpa, r, 0, &empty_env, facts.items, &new_facts, &steps);
        }
        if (new_facts.items.len == 0) break;
        for (new_facts.items) |nf| {
            if (!containsFact(facts.items, nf)) try facts.append(gpa, nf);
        }
        if (facts.items.len > 4096) return error.LimitExceeded;
    }

    var neg_q = q;
    neg_q.neg = !q.neg;
    const has_pos = containsFact(facts.items, q);
    const has_neg = containsFact(facts.items, neg_q);
    if (has_pos and has_neg) return error.Contradiction;
    const ans = if (has_pos) "TRUE" else if (has_neg) "FALSE" else "UNCERTAIN";
    return .{
        .output = try gpa.dupe(u8, ans),
        .steps = steps,
    };
}

pub fn dispatchLogic(gpa: std.mem.Allocator, cmd_txt: []const u8) LogicError!?LogicResult {
    const s = std.mem.trim(u8, cmd_txt, " \t\r\n");
    if (std.mem.startsWith(u8, s, "<VM_SAT>")) return try runSat(gpa, s);
    if (std.mem.startsWith(u8, s, "<VM_CSP>")) return try runCsp(gpa, s);
    if (std.mem.startsWith(u8, s, "<VM_FOL>")) return try runFol(gpa, s);
    if (std.mem.startsWith(u8, s, "<VM_EQN>")) {
        const er = eqn_vm.runEqn(gpa, s) catch |err| return switch (err) {
            error.Unsat => error.Unsat,
            error.Ambiguous => error.Ambiguous,
            error.LimitExceeded => error.LimitExceeded,
            error.OutOfMemory => error.OutOfMemory,
            else => error.SyntaxError,
        };
        return .{ .output = er.output, .steps = er.steps };
    }
    return null;
}

// ============================================================================
// Unit Tests (Symbolic + Numeric Parity)
// ============================================================================

test "SAT coprocessor solves symbolic AND numeric K&K and traps UNSAT/AMBIGUOUS" {
    const gpa = std.testing.allocator;
    const sym_p3 = "<VM_SAT>penelope,david,zoey" ++
        "<VM_ASSERT>penelope david david<VM_OP_NOT><VM_IFF><VM_IFF>" ++
        "<VM_ASSERT>david zoey<VM_OP_NOT>zoey<VM_IFF><VM_IFF>" ++
        "<VM_ASSERT>zoey penelope<VM_OP_NOT>david<VM_OP_NOT><VM_IMP><VM_IFF>" ++
        "<VM_SOLVE><VM_END>";
    var rs = try runSat(gpa, sym_p3);
    defer rs.deinit(gpa);
    try std.testing.expectEqualStrings("4", rs.output);

    const num_p3 = "<VM_SAT>3" ++
        "<VM_ASSERT>0 1 1<VM_OP_NOT><VM_IFF><VM_IFF>" ++
        "<VM_ASSERT>1 2<VM_OP_NOT>2<VM_IFF><VM_IFF>" ++
        "<VM_ASSERT>2 0<VM_OP_NOT>1<VM_OP_NOT><VM_IMP><VM_IFF>" ++
        "<VM_SOLVE><VM_END>";
    var rn = try runSat(gpa, num_p3);
    defer rn.deinit(gpa);
    try std.testing.expectEqualStrings("4", rn.output);

    try std.testing.expectError(error.Unsat, runSat(gpa, "<VM_SAT>alice<VM_ASSERT>alice alice<VM_OP_NOT><VM_IFF><VM_SOLVE><VM_END>"));
    try std.testing.expectError(error.Ambiguous, runSat(gpa, "<VM_SAT>alice,bob<VM_ASSERT>alice bob<VM_OP_OR><VM_SOLVE><VM_END>"));
}

test "CSP coprocessor solves symbolic AND numeric 3-house ZebraLogic" {
    const gpa = std.testing.allocator;
    const sym_z3 = "<VM_CSP>3" ++
        "<VM_ALLDIFF>arnold,peter,eric" ++
        "<VM_ALLDIFF>carnations,lilies,daffodils" ++
        "<VM_ALLDIFF>dane,swede,brit" ++
        "<VM_ALLDIFF>cherry,watermelon,desert" ++
        "<VM_ASSERT>eric arnold<VM_OP_LT>" ++
        "<VM_ASSERT>watermelon carnations<VM_OP_EQ>" ++
        "<VM_ASSERT>lilies 1<VM_OP_ADD> brit<VM_OP_EQ>" ++
        "<VM_ASSERT>arnold cherry<VM_OP_EQ>" ++
        "<VM_ASSERT>peter 1<VM_OP_ADD> cherry<VM_OP_EQ>" ++
        "<VM_ASSERT>eric swede<VM_OP_SUB> 1<VM_OP_EQ> swede eric<VM_OP_SUB> 1<VM_OP_EQ><VM_OP_OR>" ++
        "<VM_SOLVE><VM_END>";
    var rs = try runCsp(gpa, sym_z3);
    defer rs.deinit(gpa);
    try std.testing.expectEqualStrings("3,2,1,1,2,3,1,2,3,3,1,2", rs.output);

    const num_z3 = "<VM_CSP>12 3" ++
        "<VM_ALLDIFF>0 3<VM_ALLDIFF>3 3<VM_ALLDIFF>6 3<VM_ALLDIFF>9 3" ++
        "<VM_ASSERT>2 0<VM_OP_LT>" ++
        "<VM_ASSERT>10 3<VM_OP_EQ>" ++
        "<VM_ASSERT>4<VM_OP_PUSH>1<VM_OP_ADD>8<VM_OP_EQ>" ++
        "<VM_ASSERT>0 9<VM_OP_EQ>" ++
        "<VM_ASSERT>1<VM_OP_PUSH>1<VM_OP_ADD>9<VM_OP_EQ>" ++
        "<VM_ASSERT>2 7<VM_OP_SUB><VM_OP_PUSH>1<VM_OP_EQ>7 2<VM_OP_SUB><VM_OP_PUSH>1<VM_OP_EQ><VM_OP_OR>" ++
        "<VM_SOLVE><VM_END>";
    var rn = try runCsp(gpa, num_z3);
    defer rn.deinit(gpa);
    try std.testing.expectEqualStrings("3,2,1,1,2,3,1,2,3,3,1,2", rn.output);
}

test "FOL Datalog engine derives multi-hop TRUE / FALSE / UNCERTAIN" {
    const gpa = std.testing.allocator;
    const f_true = "<VM_FOL><VM_FACT>parent(alice,bob)<VM_FACT>parent(bob,carol)<VM_FACT>parent(carol,dave)" ++
        "<VM_RULE>anc(X,Y):-parent(X,Y)<VM_RULE>anc(X,Z):-parent(X,Y),anc(Y,Z)" ++
        "<VM_QUERY>anc(alice,dave)<VM_END>";
    var rt = try runFol(gpa, f_true);
    defer rt.deinit(gpa);
    try std.testing.expectEqualStrings("TRUE", rt.output);

    const f_false = "<VM_FOL><VM_FACT>penguin(opus)<VM_RULE>~fly(X):-penguin(X)<VM_QUERY>fly(opus)<VM_END>";
    var rf = try runFol(gpa, f_false);
    defer rf.deinit(gpa);
    try std.testing.expectEqualStrings("FALSE", rf.output);

    const f_unc = "<VM_FOL><VM_FACT>bird(tweety)<VM_RULE>~fly(X):-penguin(X)<VM_QUERY>fly(tweety)<VM_END>";
    var ru = try runFol(gpa, f_unc);
    defer ru.deinit(gpa);
    try std.testing.expectEqualStrings("UNCERTAIN", ru.output);
}
