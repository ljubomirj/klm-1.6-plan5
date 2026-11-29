//! ISA v4 Exact-Rational Symbolic Algebraic & Linear-System Solver (`<VM_EQN>`) for `klm-1.6-plan5` v5.
//!
//! Bit-exact Zig mirror of `scripts/eqn_vm.py` over `i128` reduced rationals `(num, den)`:
//!   - Sequential named calculations: `<VM_EQN><VM_LET>april=48<VM_LET>may=april/2<VM_LET>total=april+may<VM_QUERY>total<VM_END>`
//!   - Simultaneous linear systems:   `<VM_EQN><VM_ASSERT>bat+ball=1.10<VM_ASSERT>bat-ball=1.00<VM_QUERY>ball<VM_END>`
//!   - Mixed algebra + sequential:    `<VM_EQN><VM_ASSERT>x/10=6<VM_LET>res=x-15<VM_QUERY>res<VM_END>`
//!   - Supports integers, decimals (`1.10`), percentages (`15%`, `12.5%`), exact fractions (`3/4`),
//!     infix `+ - * / (...)`, unary `-`, iterative propagation + Gauss-Jordan RREF over Q.

const std = @import("std");

pub const EqnError = error{
    SyntaxError,
    DivisionByZero,
    IntegerOverflow,
    Unsat,
    Ambiguous,
    LimitExceeded,
    OutOfMemory,
};

pub const EqnResult = struct {
    output: []u8,
    steps: u32,

    pub fn deinit(self: *EqnResult, gpa: std.mem.Allocator) void {
        gpa.free(self.output);
    }
};

// ---------------------------------------------------------------------------
// Exact 128-bit Rational Arithmetic (`Rat`)
// ---------------------------------------------------------------------------

pub const Rat = struct {
    num: i128,
    den: i128,

    pub const ZERO = Rat{ .num = 0, .den = 1 };
    pub const ONE = Rat{ .num = 1, .den = 1 };

    fn gcd128(a_in: u128, b_in: u128) u128 {
        var a = a_in;
        var b = b_in;
        while (b != 0) {
            const t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    pub fn make(n_in: i128, d_in: i128) EqnError!Rat {
        if (d_in == 0) return error.DivisionByZero;
        if (n_in == 0) return ZERO;
        var n = n_in;
        var d = d_in;
        if (d < 0) {
            n = std.math.negate(n) catch return error.IntegerOverflow;
            d = std.math.negate(d) catch return error.IntegerOverflow;
        }
        const g = gcd128(@abs(n), @abs(d));
        return .{
            .num = @divExact(n, @as(i128, @intCast(g))),
            .den = @divExact(d, @as(i128, @intCast(g))),
        };
    }

    pub fn neg(self: Rat) EqnError!Rat {
        return .{ .num = std.math.negate(self.num) catch return error.IntegerOverflow, .den = self.den };
    }

    pub fn add(a: Rat, b: Rat) EqnError!Rat {
        if (a.num == 0) return b;
        if (b.num == 0) return a;
        const g: i128 = @intCast(gcd128(@abs(a.den), @abs(b.den)));
        const ad = @divExact(a.den, g);
        const bd = @divExact(b.den, g);
        const t1 = std.math.mul(i128, a.num, bd) catch return error.IntegerOverflow;
        const t2 = std.math.mul(i128, b.num, ad) catch return error.IntegerOverflow;
        const num = std.math.add(i128, t1, t2) catch return error.IntegerOverflow;
        const den = std.math.mul(i128, a.den, bd) catch return error.IntegerOverflow;
        return make(num, den);
    }

    pub fn sub(a: Rat, b: Rat) EqnError!Rat {
        return add(a, try b.neg());
    }

    pub fn mul(a: Rat, b: Rat) EqnError!Rat {
        if (a.num == 0 or b.num == 0) return ZERO;
        const g1: i128 = @intCast(gcd128(@abs(a.num), @abs(b.den)));
        const g2: i128 = @intCast(gcd128(@abs(b.num), @abs(a.den)));
        const num = std.math.mul(i128, @divExact(a.num, g1), @divExact(b.num, g2)) catch return error.IntegerOverflow;
        const den = std.math.mul(i128, @divExact(a.den, g2), @divExact(b.den, g1)) catch return error.IntegerOverflow;
        return make(num, den);
    }

    pub fn div(a: Rat, b: Rat) EqnError!Rat {
        if (b.num == 0) return error.DivisionByZero;
        return mul(a, .{ .num = b.den, .den = b.num });
    }

    pub fn eql(a: Rat, b: Rat) bool {
        return a.num == b.num and a.den == b.den;
    }

    pub fn formatAlloc(self: Rat, gpa: std.mem.Allocator) ![]u8 {
        if (self.den == 1) return std.fmt.allocPrint(gpa, "{d}", .{self.num});
        var d = self.den;
        var p2: u32 = 0;
        while (@rem(d, 2) == 0) : (p2 += 1) d = @divExact(d, 2);
        var p5: u32 = 0;
        while (@rem(d, 5) == 0) : (p5 += 1) d = @divExact(d, 5);
        if (d == 1) {
            const k = @max(p2, p5);
            if (k <= 18) {
                var scale: i128 = 1;
                for (0..k) |_| scale *= 10;
                const factor = @divExact(scale, self.den);
                const scaled = std.math.mul(i128, self.num, factor) catch return std.fmt.allocPrint(gpa, "{d}/{d}", .{ self.num, self.den });
                const is_neg = scaled < 0;
                const mag: u128 = @abs(scaled);
                const uscale: u128 = @intCast(scale);
                const ip = mag / uscale;
                const rem = mag % uscale;
                if (rem == 0) {
                    return if (is_neg) std.fmt.allocPrint(gpa, "-{d}", .{ip}) else std.fmt.allocPrint(gpa, "{d}", .{ip});
                }
                var fbuf: [32]u8 = undefined;
                var tmp = rem;
                var idx: usize = k;
                while (idx > 0) {
                    idx -= 1;
                    fbuf[idx] = @intCast('0' + (tmp % 10));
                    tmp /= 10;
                }
                var flen: usize = k;
                while (flen > 0 and fbuf[flen - 1] == '0') flen -= 1;
                return if (is_neg)
                    std.fmt.allocPrint(gpa, "-{d}.{s}", .{ ip, fbuf[0..flen] })
                else
                    std.fmt.allocPrint(gpa, "{d}.{s}", .{ ip, fbuf[0..flen] });
            }
        }
        return std.fmt.allocPrint(gpa, "{d}/{d}", .{ self.num, self.den });
    }
};

// ---------------------------------------------------------------------------
// Symbol Interner & Expression AST
// ---------------------------------------------------------------------------

const MAX_EQN_VARS: usize = 48;
const MAX_EQN_STMTS: usize = 64;

const VarIntern = struct {
    names: std.ArrayList([]u8) = .empty,

    fn deinit(self: *VarIntern, gpa: std.mem.Allocator) void {
        for (self.names.items) |n| gpa.free(n);
        self.names.deinit(gpa);
    }

    fn intern(self: *VarIntern, gpa: std.mem.Allocator, raw: []const u8) EqnError!u16 {
        const tr = std.mem.trim(u8, raw, " \t\r\n");
        if (tr.len == 0) return error.SyntaxError;
        for (self.names.items, 0..) |ex, idx| {
            if (ex.len == tr.len and std.ascii.eqlIgnoreCase(ex, tr)) return @intCast(idx);
        }
        if (self.names.items.len >= MAX_EQN_VARS) return error.LimitExceeded;
        const cp = try gpa.alloc(u8, tr.len);
        for (tr, 0..) |ch, k| cp[k] = std.ascii.toLower(ch);
        try self.names.append(gpa, cp);
        return @intCast(self.names.items.len - 1);
    }
};

const Tok = union(enum) {
    num: Rat,
    var_id: u16,
    plus,
    minus,
    star,
    slash,
    lparen,
    rparen,
};

fn parseNumLit(s: []const u8) EqnError!Rat {
    var raw = s;
    var is_pct = false;
    if (raw.len > 0 and raw[raw.len - 1] == '%') {
        is_pct = true;
        raw = raw[0 .. raw.len - 1];
    }
    var r: Rat = undefined;
    if (std.mem.indexOfScalar(u8, raw, '.')) |dot| {
        const ip = std.fmt.parseInt(i128, raw[0..dot], 10) catch return error.SyntaxError;
        const frac_s = raw[dot + 1 ..];
        if (frac_s.len == 0 or frac_s.len > 18) return error.SyntaxError;
        const fp = std.fmt.parseInt(i128, frac_s, 10) catch return error.SyntaxError;
        var scale: i128 = 1;
        for (0..frac_s.len) |_| scale *= 10;
        const num = std.math.add(i128, std.math.mul(i128, ip, scale) catch return error.IntegerOverflow, fp) catch return error.IntegerOverflow;
        r = try Rat.make(num, scale);
    } else {
        const iv = std.fmt.parseInt(i128, raw, 10) catch return error.SyntaxError;
        r = try Rat.make(iv, 1);
    }
    if (is_pct) r = try Rat.div(r, .{ .num = 100, .den = 1 });
    return r;
}

fn lexExpr(gpa: std.mem.Allocator, vars: *VarIntern, src: []const u8, out: *std.ArrayList(Tok)) EqnError!void {
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            i += 1;
            continue;
        }
        if (c >= '0' and c <= '9') {
            const st = i;
            while (i < src.len and src[i] >= '0' and src[i] <= '9') i += 1;
            if (i < src.len and src[i] == '.') {
                i += 1;
                while (i < src.len and src[i] >= '0' and src[i] <= '9') i += 1;
            }
            if (i < src.len and src[i] == '%') i += 1;
            try out.append(gpa, .{ .num = try parseNumLit(src[st..i]) });
            continue;
        }
        if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_') {
            const st = i;
            i += 1;
            while (i < src.len and ((src[i] >= 'a' and src[i] <= 'z') or (src[i] >= 'A' and src[i] <= 'Z') or (src[i] >= '0' and src[i] <= '9') or src[i] == '_')) i += 1;
            const vid = try vars.intern(gpa, src[st..i]);
            try out.append(gpa, .{ .var_id = vid });
            continue;
        }
        switch (c) {
            '+' => try out.append(gpa, .plus),
            '-' => try out.append(gpa, .minus),
            '*' => try out.append(gpa, .star),
            '/' => try out.append(gpa, .slash),
            '(' => try out.append(gpa, .lparen),
            ')' => try out.append(gpa, .rparen),
            else => return error.SyntaxError,
        }
        i += 1;
    }
}

const NodeKind = enum(u8) { num, var_ref, neg, add, sub, mul, div };
const AstNode = struct {
    kind: NodeKind,
    val: Rat = Rat.ZERO,
    var_id: u16 = 0,
    left: u32 = 0,
    right: u32 = 0,
};

const ExprParser = struct {
    gpa: std.mem.Allocator,
    toks: []const Tok,
    pos: usize = 0,
    nodes: *std.ArrayList(AstNode),

    fn pushNode(self: *ExprParser, nd: AstNode) EqnError!u32 {
        try self.nodes.append(self.gpa, nd);
        return @intCast(self.nodes.items.len - 1);
    }

    fn parseExpr(self: *ExprParser) EqnError!u32 {
        var node = try self.parseTerm();
        while (self.pos < self.toks.len) {
            const k: NodeKind = switch (self.toks[self.pos]) {
                .plus => .add,
                .minus => .sub,
                else => break,
            };
            self.pos += 1;
            const rhs = try self.parseTerm();
            node = try self.pushNode(.{ .kind = k, .left = node, .right = rhs });
        }
        return node;
    }

    fn parseTerm(self: *ExprParser) EqnError!u32 {
        var node = try self.parseUnary();
        while (self.pos < self.toks.len) {
            const k: NodeKind = switch (self.toks[self.pos]) {
                .star => .mul,
                .slash => .div,
                else => break,
            };
            self.pos += 1;
            const rhs = try self.parseUnary();
            node = try self.pushNode(.{ .kind = k, .left = node, .right = rhs });
        }
        return node;
    }

    fn parseUnary(self: *ExprParser) EqnError!u32 {
        if (self.pos < self.toks.len) {
            if (self.toks[self.pos] == .minus) {
                self.pos += 1;
                const sub = try self.parseUnary();
                return self.pushNode(.{ .kind = .neg, .left = sub });
            }
            if (self.toks[self.pos] == .plus) {
                self.pos += 1;
                return self.parseUnary();
            }
        }
        return self.parsePrimary();
    }

    fn parsePrimary(self: *ExprParser) EqnError!u32 {
        if (self.pos >= self.toks.len) return error.SyntaxError;
        const tk = self.toks[self.pos];
        self.pos += 1;
        switch (tk) {
            .num => |r| return self.pushNode(.{ .kind = .num, .val = r }),
            .var_id => |v| return self.pushNode(.{ .kind = .var_ref, .var_id = v }),
            .lparen => {
                const inner = try self.parseExpr();
                if (self.pos >= self.toks.len or self.toks[self.pos] != .rparen) return error.SyntaxError;
                self.pos += 1;
                return inner;
            },
            else => return error.SyntaxError,
        }
    }
};

fn evalKnown(nodes: []const AstNode, idx: u32, known_mask: u64, known_vals: *const [MAX_EQN_VARS]Rat) EqnError!?Rat {
    const nd = nodes[idx];
    return switch (nd.kind) {
        .num => nd.val,
        .var_ref => if (((known_mask >> @intCast(nd.var_id)) & 1) != 0) known_vals[nd.var_id] else null,
        .neg => if (try evalKnown(nodes, nd.left, known_mask, known_vals)) |v| try v.neg() else null,
        .add => blk: {
            const l = (try evalKnown(nodes, nd.left, known_mask, known_vals)) orelse break :blk null;
            const r = (try evalKnown(nodes, nd.right, known_mask, known_vals)) orelse break :blk null;
            break :blk try Rat.add(l, r);
        },
        .sub => blk: {
            const l = (try evalKnown(nodes, nd.left, known_mask, known_vals)) orelse break :blk null;
            const r = (try evalKnown(nodes, nd.right, known_mask, known_vals)) orelse break :blk null;
            break :blk try Rat.sub(l, r);
        },
        .mul => blk: {
            const l = (try evalKnown(nodes, nd.left, known_mask, known_vals)) orelse break :blk null;
            const r = (try evalKnown(nodes, nd.right, known_mask, known_vals)) orelse break :blk null;
            break :blk try Rat.mul(l, r);
        },
        .div => blk: {
            const l = (try evalKnown(nodes, nd.left, known_mask, known_vals)) orelse break :blk null;
            const r = (try evalKnown(nodes, nd.right, known_mask, known_vals)) orelse break :blk null;
            break :blk try Rat.div(l, r);
        },
    };
}

const LinForm = struct {
    coeffs: [MAX_EQN_VARS]Rat = @splat(Rat.ZERO),
    var_mask: u64 = 0,
    c0: Rat = Rat.ZERO,
};

fn toLinear(nodes: []const AstNode, idx: u32, n_vars: usize, known_mask: u64, known_vals: *const [MAX_EQN_VARS]Rat) EqnError!?LinForm {
    const nd = nodes[idx];
    switch (nd.kind) {
        .num => return .{ .c0 = nd.val },
        .var_ref => {
            if (((known_mask >> @intCast(nd.var_id)) & 1) != 0) {
                return .{ .c0 = known_vals[nd.var_id] };
            }
            var lf = LinForm{};
            lf.coeffs[nd.var_id] = Rat.ONE;
            lf.var_mask = (@as(u64, 1) << @intCast(nd.var_id));
            return lf;
        },
        .neg => {
            var sub = (try toLinear(nodes, nd.left, n_vars, known_mask, known_vals)) orelse return null;
            sub.c0 = try sub.c0.neg();
            for (0..n_vars) |k| {
                if (sub.coeffs[k].num != 0) sub.coeffs[k] = try sub.coeffs[k].neg();
            }
            return sub;
        },
        .add, .sub => {
            var l = (try toLinear(nodes, nd.left, n_vars, known_mask, known_vals)) orelse return null;
            const r = (try toLinear(nodes, nd.right, n_vars, known_mask, known_vals)) orelse return null;
            l.c0 = if (nd.kind == .add) try Rat.add(l.c0, r.c0) else try Rat.sub(l.c0, r.c0);
            l.var_mask = 0;
            for (0..n_vars) |k| {
                l.coeffs[k] = if (nd.kind == .add) try Rat.add(l.coeffs[k], r.coeffs[k]) else try Rat.sub(l.coeffs[k], r.coeffs[k]);
                if (l.coeffs[k].num != 0) l.var_mask |= (@as(u64, 1) << @intCast(k));
            }
            return l;
        },
        .mul => {
            const l = (try toLinear(nodes, nd.left, n_vars, known_mask, known_vals)) orelse return null;
            const r = (try toLinear(nodes, nd.right, n_vars, known_mask, known_vals)) orelse return null;
            if (l.var_mask == 0) {
                var out = LinForm{ .c0 = try Rat.mul(r.c0, l.c0) };
                for (0..n_vars) |k| {
                    out.coeffs[k] = try Rat.mul(r.coeffs[k], l.c0);
                    if (out.coeffs[k].num != 0) out.var_mask |= (@as(u64, 1) << @intCast(k));
                }
                return out;
            }
            if (r.var_mask == 0) {
                var out = LinForm{ .c0 = try Rat.mul(l.c0, r.c0) };
                for (0..n_vars) |k| {
                    out.coeffs[k] = try Rat.mul(l.coeffs[k], r.c0);
                    if (out.coeffs[k].num != 0) out.var_mask |= (@as(u64, 1) << @intCast(k));
                }
                return out;
            }
            return null;
        },
        .div => {
            const l = (try toLinear(nodes, nd.left, n_vars, known_mask, known_vals)) orelse return null;
            const r = (try toLinear(nodes, nd.right, n_vars, known_mask, known_vals)) orelse return null;
            if (r.var_mask != 0) return null;
            if (r.c0.num == 0) return error.DivisionByZero;
            var out = LinForm{ .c0 = try Rat.div(l.c0, r.c0) };
            for (0..n_vars) |k| {
                out.coeffs[k] = try Rat.div(l.coeffs[k], r.c0);
                if (out.coeffs[k].num != 0) out.var_mask |= (@as(u64, 1) << @intCast(k));
            }
            return out;
        },
    }
}

fn gaussJordanResolve(
    gpa: std.mem.Allocator,
    eqs: []const LinForm,
    n_vars: usize,
    known_mask: *u64,
    known_vals: *[MAX_EQN_VARS]Rat,
) EqnError!bool {
    if (eqs.len == 0) return false;
    var active_vars: [MAX_EQN_VARS]usize = undefined;
    var n_act: usize = 0;
    var union_mask: u64 = 0;
    for (eqs) |e| union_mask |= e.var_mask;
    if (union_mask == 0) {
        for (eqs) |e| {
            if (e.c0.num != 0) return error.Unsat;
        }
        return false;
    }
    for (0..n_vars) |v| {
        if (((union_mask >> @intCast(v)) & 1) != 0) {
            active_vars[n_act] = v;
            n_act += 1;
        }
    }

    const m = eqs.len;
    const cols = n_act + 1;
    const mat = try gpa.alloc(Rat, m * cols);
    defer gpa.free(mat);
    for (eqs, 0..) |e, r| {
        for (0..n_act) |c| mat[r * cols + c] = e.coeffs[active_vars[c]];
        mat[r * cols + n_act] = try e.c0.neg();
    }

    var piv_row: usize = 0;
    for (0..n_act) |col| {
        if (piv_row >= m) break;
        var sel: ?usize = null;
        for (piv_row..m) |r| {
            if (mat[r * cols + col].num != 0) {
                sel = r;
                break;
            }
        }
        const sr = sel orelse continue;
        if (sr != piv_row) {
            for (0..cols) |c| std.mem.swap(Rat, &mat[piv_row * cols + c], &mat[sr * cols + c]);
        }
        const pv = mat[piv_row * cols + col];
        for (0..cols) |c| mat[piv_row * cols + c] = try Rat.div(mat[piv_row * cols + c], pv);
        for (0..m) |r| {
            if (r == piv_row) continue;
            const fac = mat[r * cols + col];
            if (fac.num == 0) continue;
            for (0..cols) |c| {
                const sub_v = try Rat.mul(fac, mat[piv_row * cols + c]);
                mat[r * cols + c] = try Rat.sub(mat[r * cols + c], sub_v);
            }
        }
        piv_row += 1;
    }

    var progress = false;
    for (0..m) |r| {
        var nz_cnt: usize = 0;
        var nz_col: usize = 0;
        for (0..n_act) |c| {
            if (mat[r * cols + c].num != 0) {
                nz_cnt += 1;
                nz_col = c;
            }
        }
        if (nz_cnt == 0) {
            if (mat[r * cols + n_act].num != 0) return error.Unsat;
        } else if (nz_cnt == 1) {
            const val = try Rat.div(mat[r * cols + n_act], mat[r * cols + nz_col]);
            const v = active_vars[nz_col];
            const bit = @as(u64, 1) << @intCast(v);
            if ((known_mask.* & bit) != 0) {
                if (!known_vals[v].eql(val)) return error.Unsat;
            } else {
                known_vals[v] = val;
                known_mask.* |= bit;
                progress = true;
            }
        }
    }
    return progress;
}

const Stmt = struct {
    is_let: bool,
    let_var: u16 = 0,
    lhs: u32 = 0,
    rhs: u32 = 0,
};

fn parseExprInto(gpa: std.mem.Allocator, vars: *VarIntern, nodes: *std.ArrayList(AstNode), src: []const u8) EqnError!u32 {
    var toks: std.ArrayList(Tok) = .empty;
    defer toks.deinit(gpa);
    try lexExpr(gpa, vars, src, &toks);
    if (toks.items.len == 0) return error.SyntaxError;
    var p = ExprParser{ .gpa = gpa, .toks = toks.items, .nodes = nodes };
    const root = try p.parseExpr();
    if (p.pos != toks.items.len) return error.SyntaxError;
    return root;
}

pub fn runEqn(gpa: std.mem.Allocator, raw_src: []const u8) EqnError!EqnResult {
    var s = std.mem.trim(u8, raw_src, " \t\r\n");
    if (std.mem.indexOf(u8, s, "<VM_EQN>")) |p| s = s[p + "<VM_EQN>".len ..];
    if (std.mem.indexOf(u8, s, "<VM_END>")) |p| s = s[0..p];

    var vars = VarIntern{};
    defer vars.deinit(gpa);
    var nodes: std.ArrayList(AstNode) = .empty;
    defer nodes.deinit(gpa);
    var stmts: [MAX_EQN_STMTS]Stmt = undefined;
    var n_stmts: usize = 0;
    var query_root: ?u32 = null;

    var pos: usize = 0;
    while (pos < s.len) {
        const tag_start = std.mem.indexOfScalarPos(u8, s, pos, '<') orelse break;
        const tag_end = std.mem.indexOfScalarPos(u8, s, tag_start, '>') orelse return error.SyntaxError;
        const tag_s = s[tag_start .. tag_end + 1];
        const next_tag = std.mem.indexOfScalarPos(u8, s, tag_end + 1, '<') orelse s.len;
        const payload = std.mem.trim(u8, s[tag_end + 1 .. next_tag], " \t\r\n");
        pos = next_tag;

        if (std.mem.eql(u8, tag_s, "<VM_LET>")) {
            if (n_stmts >= MAX_EQN_STMTS) return error.LimitExceeded;
            const eq = std.mem.indexOfScalar(u8, payload, '=') orelse return error.SyntaxError;
            const vname = std.mem.trim(u8, payload[0..eq], " \t\r\n");
            const vid = try vars.intern(gpa, vname);
            const rhs = try parseExprInto(gpa, &vars, &nodes, payload[eq + 1 ..]);
            const lhs = blk: {
                try nodes.append(gpa, .{ .kind = .var_ref, .var_id = vid });
                break :blk @as(u32, @intCast(nodes.items.len - 1));
            };
            stmts[n_stmts] = .{ .is_let = true, .let_var = vid, .lhs = lhs, .rhs = rhs };
            n_stmts += 1;
        } else if (std.mem.eql(u8, tag_s, "<VM_ASSERT>")) {
            if (n_stmts >= MAX_EQN_STMTS) return error.LimitExceeded;
            const eq = std.mem.indexOfScalar(u8, payload, '=') orelse return error.SyntaxError;
            const lhs = try parseExprInto(gpa, &vars, &nodes, payload[0..eq]);
            const rhs = try parseExprInto(gpa, &vars, &nodes, payload[eq + 1 ..]);
            stmts[n_stmts] = .{ .is_let = false, .lhs = lhs, .rhs = rhs };
            n_stmts += 1;
        } else if (std.mem.eql(u8, tag_s, "<VM_QUERY>")) {
            query_root = try parseExprInto(gpa, &vars, &nodes, payload);
        } else {
            return error.SyntaxError;
        }
    }

    const q_root = query_root orelse return error.SyntaxError;
    const n_vars = vars.names.items.len;
    var known_mask: u64 = 0;
    var known_vals: [MAX_EQN_VARS]Rat = @splat(Rat.ZERO);

    var lin_buf: [MAX_EQN_STMTS]LinForm = undefined;
    var steps: u32 = 0;
    for (0..32) |_| {
        steps += 1;
        var progress = false;
        for (stmts[0..n_stmts]) |st| {
            if (st.is_let) {
                if (try evalKnown(nodes.items, st.rhs, known_mask, &known_vals)) |val| {
                    const bit = @as(u64, 1) << @intCast(st.let_var);
                    if ((known_mask & bit) != 0) {
                        if (!known_vals[st.let_var].eql(val)) return error.Unsat;
                    } else {
                        known_vals[st.let_var] = val;
                        known_mask |= bit;
                        progress = true;
                    }
                }
            } else {
                const lv = try evalKnown(nodes.items, st.lhs, known_mask, &known_vals);
                const rv = try evalKnown(nodes.items, st.rhs, known_mask, &known_vals);
                if (lv != null and rv != null and !lv.?.eql(rv.?)) return error.Unsat;
            }
        }

        var n_lin: usize = 0;
        for (stmts[0..n_stmts]) |st| {
            if (st.is_let and ((known_mask >> @intCast(st.let_var)) & 1) != 0) continue;
            const diff_idx: u32 = @intCast(nodes.items.len);
            try nodes.append(gpa, .{ .kind = .sub, .left = st.lhs, .right = st.rhs });
            if (try toLinear(nodes.items, diff_idx, n_vars, known_mask, &known_vals)) |lf| {
                lin_buf[n_lin] = lf;
                n_lin += 1;
            }
            _ = nodes.pop();
        }

        if (try gaussJordanResolve(gpa, lin_buf[0..n_lin], n_vars, &known_mask, &known_vals)) {
            progress = true;
        }
        if (!progress) break;
    }

    for (stmts[0..n_stmts]) |st| {
        if (!st.is_let) {
            const lv = try evalKnown(nodes.items, st.lhs, known_mask, &known_vals);
            const rv = try evalKnown(nodes.items, st.rhs, known_mask, &known_vals);
            if (lv != null and rv != null and !lv.?.eql(rv.?)) return error.Unsat;
        }
    }

    const ans = (try evalKnown(nodes.items, q_root, known_mask, &known_vals)) orelse return error.Ambiguous;
    return .{
        .output = try ans.formatAlloc(gpa),
        .steps = steps,
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

test "EQN solves sequential GSM8K, fractions, percentages, and linear systems exactly" {
    const gpa = std.testing.allocator;

    // 1. Sequential named GSM8K
    var r1 = try runEqn(gpa, "<VM_EQN><VM_LET>april=48<VM_LET>may=april/2<VM_LET>total=april+may<VM_QUERY>total<VM_END>");
    defer r1.deinit(gpa);
    try std.testing.expectEqualStrings("72", r1.output);

    // 2. Classic Bat & Ball linear system with decimals!
    var r2 = try runEqn(gpa, "<VM_EQN><VM_ASSERT>bat+ball=1.10<VM_ASSERT>bat-ball=1.00<VM_QUERY>ball<VM_END>");
    defer r2.deinit(gpa);
    try std.testing.expectEqualStrings("0.05", r2.output);

    // 3. Percentages & fractions with ZERO float drift (1/3 * 3 == 1, 15% of 80 == 12)
    var r3 = try runEqn(gpa, "<VM_EQN><VM_LET>disc=15%*80<VM_LET>pay=80-disc<VM_QUERY>pay<VM_END>");
    defer r3.deinit(gpa);
    try std.testing.expectEqualStrings("68", r3.output);

    // 4. Mixed algebra + sequential (Orca-Math row #1!)
    var r4 = try runEqn(gpa, "<VM_EQN><VM_ASSERT>x/10=6<VM_LET>res=x-15<VM_QUERY>res<VM_END>");
    defer r4.deinit(gpa);
    try std.testing.expectEqualStrings("45", r4.output);

    // 5. UNSAT & AMBIGUOUS traps
    try std.testing.expectError(error.Unsat, runEqn(gpa, "<VM_EQN><VM_ASSERT>x=5<VM_ASSERT>x=6<VM_QUERY>x<VM_END>"));
    try std.testing.expectError(error.Ambiguous, runEqn(gpa, "<VM_EQN><VM_ASSERT>x+y=10<VM_QUERY>x<VM_END>"));
}
