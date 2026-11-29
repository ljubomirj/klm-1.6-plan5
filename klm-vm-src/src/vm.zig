//! Zero-dependency `comptime` Dual-Memory Capability Bytecode VM (ISA v2) for `Whimsical/plan5`.
//!
//! Architecture Decision (ADR-001, Option 2 + Phase 6 ISA v2):
//!   - Unified `<VM_*>` / `<VM_OP_*>` token namespace slotted into KLM-1.6's free rows `4100..4139`
//!     (40 tokens total, leaving 20 free alignment rows `4140..4159` inside `[4160, 512]`).
//!   - Three strictly separated memory planes (zero heap allocations during VM execution!):
//!     1. Shared NN Context (`CTX_LEN`/`CTX_INT` read, `<VM_OUT>...</VM_OUT>` write).
//!     2. VM-Private Execution Memory (`stack[64]`, `regs[8]`, `ram[256]`, `emit_buf[256]`, bounded fuel).
//!     3. Immutable Principal Store (hard-gated read-only `pen11lab` facts, 0% forgetting).

const std = @import("std");

/// Exact KLM-1.6 unused alignment slot start (`len(tokenizer) == 4100`, rows `4100..4139`).
pub const VM_TOKEN_BASE: u16 = 4100;

/// Single source of truth for all 40 surgical VM / scaffold / opcode tokens (ISA v2).
/// Slots `4100..4131` preserve exact v3 IDs; `4132..4139` add ISA v2 algorithmic ops!
pub const VmToken = enum(u16) {
    // Command & scaffold delimiters (9 tokens: 4100..4108)
    vm_calc = VM_TOKEN_BASE + 0,
    vm_bc = VM_TOKEN_BASE + 1,
    vm_princ = VM_TOKEN_BASE + 2,
    vm_local = VM_TOKEN_BASE + 3,
    vm_abst = VM_TOKEN_BASE + 4,
    vm_big = VM_TOKEN_BASE + 5,
    vm_end = VM_TOKEN_BASE + 6,
    vm_out = VM_TOKEN_BASE + 7,
    vm_out_end = VM_TOKEN_BASE + 8,

    // Core 1-token BytecodeVM opcodes (23 tokens: 4109..4131)
    op_push = VM_TOKEN_BASE + 9,
    op_dup = VM_TOKEN_BASE + 10,
    op_pop = VM_TOKEN_BASE + 11,
    op_swap = VM_TOKEN_BASE + 12,
    op_load = VM_TOKEN_BASE + 13,
    op_store = VM_TOKEN_BASE + 14,
    op_mload = VM_TOKEN_BASE + 15,
    op_mstore = VM_TOKEN_BASE + 16,
    op_add = VM_TOKEN_BASE + 17,
    op_sub = VM_TOKEN_BASE + 18,
    op_mul = VM_TOKEN_BASE + 19,
    op_div = VM_TOKEN_BASE + 20,
    op_mod = VM_TOKEN_BASE + 21,
    op_pow = VM_TOKEN_BASE + 22,
    op_gcd = VM_TOKEN_BASE + 23,
    op_lt = VM_TOKEN_BASE + 24,
    op_eq = VM_TOKEN_BASE + 25,
    op_jz = VM_TOKEN_BASE + 26,
    op_jnz = VM_TOKEN_BASE + 27,
    op_jmp = VM_TOKEN_BASE + 28,
    op_ctx_int = VM_TOKEN_BASE + 29,
    op_ctx_len = VM_TOKEN_BASE + 30,
    op_halt = VM_TOKEN_BASE + 31,

    // ISA v2 algorithmic extensions (+7 opcodes + 1 error delimiter: 4132..4139)
    op_emit = VM_TOKEN_BASE + 32,
    op_over = VM_TOKEN_BASE + 33,
    op_le = VM_TOKEN_BASE + 34,
    op_neq = VM_TOKEN_BASE + 35,
    op_and = VM_TOKEN_BASE + 36,
    op_or = VM_TOKEN_BASE + 37,
    op_not = VM_TOKEN_BASE + 38,
    vm_err = VM_TOKEN_BASE + 39,

    // ISA v3 Declarative Formal-Logic Coprocessor (+12 tokens: 4140..4151)
    vm_sat = VM_TOKEN_BASE + 40,
    vm_assert = VM_TOKEN_BASE + 41,
    vm_solve = VM_TOKEN_BASE + 42,
    vm_iff = VM_TOKEN_BASE + 43,
    vm_imp = VM_TOKEN_BASE + 44,
    vm_xor = VM_TOKEN_BASE + 45,
    vm_csp = VM_TOKEN_BASE + 46,
    vm_alldiff = VM_TOKEN_BASE + 47,
    vm_fol = VM_TOKEN_BASE + 48,
    vm_fact = VM_TOKEN_BASE + 49,
    vm_rule = VM_TOKEN_BASE + 50,
    vm_query = VM_TOKEN_BASE + 51,

    // ISA v4 Exact-Rational Algebraic Solver + WASM Structured Loops (+5 tokens: 4152..4156)
    vm_eqn = VM_TOKEN_BASE + 52,
    vm_let = VM_TOKEN_BASE + 53,
    vm_loop = VM_TOKEN_BASE + 54,
    vm_br_if = VM_TOKEN_BASE + 55,
    vm_end_blk = VM_TOKEN_BASE + 56,

    // ISA v5 Shell-Tool & Concise Speech (+2 tokens: 4157..4158; 4159 still free!)
    vm_sh = VM_TOKEN_BASE + 57,
    vm_say = VM_TOKEN_BASE + 58,

    pub const COUNT: usize = 59;

    pub fn tokenString(self: VmToken) []const u8 {
        return switch (self) {
            .vm_calc => "<VM_CALC>",
            .vm_bc => "<VM_BC>",
            .vm_princ => "<VM_PRINC>",
            .vm_local => "<VM_LOCAL>",
            .vm_abst => "<VM_ABST>",
            .vm_big => "<VM_BIG>",
            .vm_end => "<VM_END>",
            .vm_out => "<VM_OUT>",
            .vm_out_end => "</VM_OUT>",
            .op_push => "<VM_OP_PUSH>",
            .op_dup => "<VM_OP_DUP>",
            .op_pop => "<VM_OP_POP>",
            .op_swap => "<VM_OP_SWAP>",
            .op_load => "<VM_OP_LOAD>",
            .op_store => "<VM_OP_STORE>",
            .op_mload => "<VM_OP_MLOAD>",
            .op_mstore => "<VM_OP_MSTORE>",
            .op_add => "<VM_OP_ADD>",
            .op_sub => "<VM_OP_SUB>",
            .op_mul => "<VM_OP_MUL>",
            .op_div => "<VM_OP_DIV>",
            .op_mod => "<VM_OP_MOD>",
            .op_pow => "<VM_OP_POW>",
            .op_gcd => "<VM_OP_GCD>",
            .op_lt => "<VM_OP_LT>",
            .op_eq => "<VM_OP_EQ>",
            .op_jz => "<VM_OP_JZ>",
            .op_jnz => "<VM_OP_JNZ>",
            .op_jmp => "<VM_OP_JMP>",
            .op_ctx_int => "<VM_OP_CTX_INT>",
            .op_ctx_len => "<VM_OP_CTX_LEN>",
            .op_halt => "<VM_OP_HALT>",
            .op_emit => "<VM_OP_EMIT>",
            .op_over => "<VM_OP_OVER>",
            .op_le => "<VM_OP_LE>",
            .op_neq => "<VM_OP_NEQ>",
            .op_and => "<VM_OP_AND>",
            .op_or => "<VM_OP_OR>",
            .op_not => "<VM_OP_NOT>",
            .vm_err => "<VM_ERR>",
            .vm_sat => "<VM_SAT>",
            .vm_assert => "<VM_ASSERT>",
            .vm_solve => "<VM_SOLVE>",
            .vm_iff => "<VM_IFF>",
            .vm_imp => "<VM_IMP>",
            .vm_xor => "<VM_XOR>",
            .vm_csp => "<VM_CSP>",
            .vm_alldiff => "<VM_ALLDIFF>",
            .vm_fol => "<VM_FOL>",
            .vm_fact => "<VM_FACT>",
            .vm_rule => "<VM_RULE>",
            .vm_query => "<VM_QUERY>",
            .vm_eqn => "<VM_EQN>",
            .vm_let => "<VM_LET>",
            .vm_loop => "<VM_LOOP>",
            .vm_br_if => "<VM_BR_IF>",
            .vm_end_blk => "<VM_END_BLK>",
            .vm_sh => "<VM_SH>",
            .vm_say => "<VM_SAY>",
        };
    }

    pub fn isBytecodeOp(self: VmToken) bool {
        const v = @intFromEnum(self);
        return (v >= @intFromEnum(VmToken.op_push) and v <= @intFromEnum(VmToken.op_not)) or
            self == .vm_loop or self == .vm_br_if or self == .vm_end_blk;
    }

    pub fn takesArg(self: VmToken) bool {
        return switch (self) {
            .op_push, .op_load, .op_store, .op_jz, .op_jnz, .op_jmp => true,
            else => false,
        };
    }

    pub fn fromId(id: u32) ?VmToken {
        if (id < VM_TOKEN_BASE or id >= VM_TOKEN_BASE + COUNT) return null;
        return @enumFromInt(@as(u16, @intCast(id)));
    }

    pub fn fromTokenString(s: []const u8) ?VmToken {
        inline for (std.enums.values(VmToken)) |tok| {
            const canon = comptime tok.tokenString();
            if (std.mem.eql(u8, s, canon)) return tok;
            // Backward-compatible legacy `<OP_*>` alias (e.g. `<OP_PUSH>` -> `.op_push`)
            if (comptime tok.isBytecodeOp()) {
                const legacy = comptime "<" ++ canon[4..];
                if (std.mem.eql(u8, s, legacy)) return tok;
            }
        }
        return null;
    }

    pub fn fromAsciiName(name: []const u8) ?VmToken {
        inline for (std.enums.values(VmToken)) |tok| {
            if (comptime tok.isBytecodeOp()) {
                // `<VM_OP_PUSH>` -> strip `<VM_OP_` (7 bytes) and `>` (1 byte)
                const full = comptime tok.tokenString();
                const short_name = comptime full[7 .. full.len - 1];
                if (std.ascii.eqlIgnoreCase(name, short_name)) return tok;
            }
        }
        return null;
    }
};

comptime {
    if (std.enums.values(VmToken).len != VmToken.COUNT) {
        @compileError("VmToken enum field count drifted from VmToken.COUNT (40)");
    }
}

/// Compile-time table of all 40 token strings in exact slot order `4100..4139`.
pub const ALL_VM_TOKEN_STRINGS: [VmToken.COUNT][]const u8 = blk: {
    var arr: [VmToken.COUNT][]const u8 = undefined;
    for (0..VmToken.COUNT) |i| {
        const tok: VmToken = @enumFromInt(VM_TOKEN_BASE + i);
        arr[i] = tok.tokenString();
    }
    break :blk arr;
};

pub const Instruction = struct {
    op: VmToken,
    arg: i64 = 0,
};

pub const VmError = error{
    EmptyProgram,
    ProgramTooLong,
    UnknownOpcode,
    MissingArgument,
    InvalidInteger,
    StackOverflow,
    StackUnderflow,
    InvalidRegister,
    RamOutOfBounds,
    EmitOverflow,
    ContextIndexOutOfBounds,
    DivisionByZero,
    IntegerOverflow,
    NegativeExponent,
    ExponentTooLarge,
    InvalidJumpTarget,
    FuelExhausted,
    EmptyResultStack,
};

pub const MAX_EMIT: usize = 4096;

pub const ExecResult = struct {
    value: i64,
    steps: u32,
    emitted_len: usize = 0,
    emitted: [MAX_EMIT]i64 = @splat(0),

    /// Format result (comma-separated stream if `<VM_OP_EMIT>` was used, else scalar `value`).
    pub fn formatOutput(self: *const ExecResult, allocator: std.mem.Allocator) ![]u8 {
        if (self.emitted_len == 0) {
            return std.fmt.allocPrint(allocator, "{d}", .{self.value});
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (self.emitted[0..self.emitted_len], 0..) |v, idx| {
            if (idx > 0) try out.appendSlice(allocator, ", ");
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
            try out.appendSlice(allocator, s);
        }
        return out.toOwnedSlice(allocator);
    }
};

/// Extract signed integer literals visible in shared NN prompt/CoT text.
/// Mirrors `inline_vm.extract_context_integers` (`(?<![A-Za-z0-9_])-?\d+`).
pub fn extractContextIntegers(text: []const u8, out: []i64) usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < text.len and count < out.len) {
        const c = text[i];
        const prev_ok = (i == 0) or !isIdentChar(text[i - 1]);
        if (prev_ok) {
            if (c == '-' and i + 1 < text.len and std.ascii.isDigit(text[i + 1])) {
                const start = i;
                i += 1;
                while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
                if (std.fmt.parseInt(i64, text[start..i], 10)) |val| {
                    out[count] = val;
                    count += 1;
                } else |_| {}
                continue;
            } else if (std.ascii.isDigit(c)) {
                const start = i;
                while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
                if (std.fmt.parseInt(i64, text[start..i], 10)) |val| {
                    out[count] = val;
                    count += 1;
                } else |_| {}
                continue;
            }
        }
        i += 1;
    }
    return count;
}

inline fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Parse canonical `<VM_OP_*>` (or legacy `<OP_*>`) compact token streams OR ASCII `PUSH 5; ADD; HALT`.
pub fn parseProgram(src: []const u8, out_prog: []Instruction) VmError!usize {
    const trimmed = std.mem.trim(u8, src, " \t\r\n");
    if (trimmed.len == 0) return error.EmptyProgram;

    if (std.mem.indexOf(u8, trimmed, "<VM_OP_") != null or std.mem.indexOf(u8, trimmed, "<OP_") != null) {
        return parseCompactProgram(trimmed, out_prog);
    }
    return parseAsciiProgram(trimmed, out_prog);
}

fn parseCompactProgram(src: []const u8, out_prog: []Instruction) VmError!usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        while (i < src.len and std.ascii.isWhitespace(src[i])) : (i += 1) {}
        if (i >= src.len) break;
        if (src[i] != '<') return error.UnknownOpcode;
        const close = std.mem.indexOfScalarPos(u8, src, i, '>') orelse return error.UnknownOpcode;
        const tok_str = src[i .. close + 1];
        i = close + 1;

        if (std.mem.eql(u8, tok_str, "<VM_BC>") or std.mem.eql(u8, tok_str, "<VM_END>")) continue;
        const tok = VmToken.fromTokenString(tok_str) orelse return error.UnknownOpcode;
        if (!tok.isBytecodeOp()) return error.UnknownOpcode;

        var arg: i64 = 0;
        if (tok.takesArg()) {
            while (i < src.len and std.ascii.isWhitespace(src[i])) : (i += 1) {}
            const num_start = i;
            if (i < src.len and src[i] == '-') i += 1;
            const dig_start = i;
            while (i < src.len and std.ascii.isDigit(src[i])) : (i += 1) {}
            if (i == dig_start) return error.MissingArgument;
            arg = std.fmt.parseInt(i64, src[num_start..i], 10) catch return error.InvalidInteger;
        }
        if (n >= out_prog.len) return error.ProgramTooLong;
        out_prog[n] = .{ .op = tok, .arg = arg };
        n += 1;
    }
    if (n == 0) return error.EmptyProgram;
    return n;
}

fn parseAsciiProgram(src: []const u8, out_prog: []Instruction) VmError!usize {
    var n: usize = 0;
    var it = std.mem.splitAny(u8, src, ";\n");
    while (it.next()) |raw_stmt| {
        const stmt = std.mem.trim(u8, raw_stmt, " \t\r");
        if (stmt.len == 0) continue;
        var parts = std.mem.tokenizeAny(u8, stmt, " \t");
        const name = parts.next() orelse continue;
        const tok = VmToken.fromAsciiName(name) orelse return error.UnknownOpcode;
        var arg: i64 = 0;
        if (tok.takesArg()) {
            const arg_s = parts.next() orelse return error.MissingArgument;
            arg = std.fmt.parseInt(i64, arg_s, 10) catch return error.InvalidInteger;
        }
        if (n >= out_prog.len) return error.ProgramTooLong;
        out_prog[n] = .{ .op = tok, .arg = arg };
        n += 1;
    }
    if (n == 0) return error.EmptyProgram;
    return n;
}

/// Comptime-parameterized Dual-Memory BytecodeVM — zero heap allocations during execution!
pub fn BytecodeVM(
    comptime max_stack: usize,
    comptime num_regs: usize,
    comptime ram_size: usize,
) type {
    return struct {
        const Self = @This();

        stack: [max_stack]i64 = @splat(0),
        sp: usize = 0,
        regs: [num_regs]i64 = @splat(0),
        ram: []i64,
        dirty: [1024]u32 = undefined,
        dirty_len: usize = 0,
        dirty_overflow: bool = false,
        max_steps: u32 = 1_000_000,

        pub fn init(gpa: std.mem.Allocator) !Self {
            const r = try gpa.alloc(i64, ram_size);
            @memset(r, 0);
            return .{ .ram = r };
        }

        pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            gpa.free(self.ram);
        }

        inline fn push(self: *Self, val: i64) VmError!void {
            if (self.sp >= max_stack) return error.StackOverflow;
            self.stack[self.sp] = val;
            self.sp += 1;
        }

        inline fn pop(self: *Self) VmError!i64 {
            if (self.sp == 0) return error.StackUnderflow;
            self.sp -= 1;
            return self.stack[self.sp];
        }

        pub fn reset(self: *Self) void {
            self.sp = 0;
            @memset(&self.regs, 0);
            if (self.dirty_overflow) {
                @memset(self.ram, 0);
            } else {
                for (self.dirty[0..self.dirty_len]) |addr| self.ram[addr] = 0;
            }
            self.dirty_len = 0;
            self.dirty_overflow = false;
        }

        pub fn run(self: *Self, prog: []const Instruction, context_ints: []const i64) VmError!ExecResult {
            return self.runWithOutputs(prog, context_ints, &.{});
        }

        /// Writing Solid Code non-aliasing contract:
        ///   - `CTX_LEN` returns `prompt_ints.len` ONLY.
        ///   - `CTX_INT(idx >= 0)` indexes `prompt_ints` ONLY (traps `ContextIndexOutOfBounds` if `idx >= prompt_ints.len`,
        ///     making silent aliasing with prior `<VM_OUT>` outputs structurally impossible!).
        ///   - `CTX_INT(idx < 0)` indexes from the end of `prompt_ints ++ out_ints` (`-1` = latest `<VM_OUT>`).
        pub fn runWithOutputs(
            self: *Self,
            prog: []const Instruction,
            prompt_ints: []const i64,
            out_ints: []const i64,
        ) VmError!ExecResult {
            self.reset();
            var pc: usize = 0;
            var steps: u32 = 0;
            var res = ExecResult{ .value = 0, .steps = 0 };
            var loop_stack: [32]usize = undefined;
            var loop_sp: usize = 0;

            while (pc < prog.len) {
                steps += 1;
                if (steps > self.max_steps) return error.FuelExhausted;
                const insn = prog[pc];
                pc += 1;

                switch (insn.op) {
                    .op_push => try self.push(insn.arg),
                    .op_dup => {
                        if (self.sp == 0) return error.StackUnderflow;
                        try self.push(self.stack[self.sp - 1]);
                    },
                    .op_pop => _ = try self.pop(),
                    .op_swap => {
                        if (self.sp < 2) return error.StackUnderflow;
                        std.mem.swap(i64, &self.stack[self.sp - 1], &self.stack[self.sp - 2]);
                    },
                    .op_over => {
                        if (self.sp < 2) return error.StackUnderflow;
                        try self.push(self.stack[self.sp - 2]);
                    },
                    .op_load => {
                        if (insn.arg < 0 or insn.arg >= num_regs) return error.InvalidRegister;
                        try self.push(self.regs[@intCast(insn.arg)]);
                    },
                    .op_store => {
                        if (insn.arg < 0 or insn.arg >= num_regs) return error.InvalidRegister;
                        self.regs[@intCast(insn.arg)] = try self.pop();
                    },
                    .op_mload => {
                        const addr = try self.pop();
                        if (addr < 0 or addr >= ram_size) return error.RamOutOfBounds;
                        try self.push(self.ram[@intCast(addr)]);
                    },
                    .op_mstore => {
                        const val = try self.pop();
                        const addr = try self.pop();
                        if (addr < 0 or addr >= ram_size) return error.RamOutOfBounds;
                        const uaddr: usize = @intCast(addr);
                        if (self.ram[uaddr] == 0 and val != 0) {
                            if (self.dirty_len < self.dirty.len) {
                                self.dirty[self.dirty_len] = @intCast(uaddr);
                                self.dirty_len += 1;
                            } else {
                                self.dirty_overflow = true;
                            }
                        }
                        self.ram[uaddr] = val;
                    },
                    .op_add => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(std.math.add(i64, a, b) catch return error.IntegerOverflow);
                    },
                    .op_sub => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(std.math.sub(i64, a, b) catch return error.IntegerOverflow);
                    },
                    .op_mul => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(std.math.mul(i64, a, b) catch return error.IntegerOverflow);
                    },
                    .op_div => {
                        const b = try self.pop();
                        const a = try self.pop();
                        if (b == 0) return error.DivisionByZero;
                        try self.push(std.math.divFloor(i64, a, b) catch return error.IntegerOverflow);
                    },
                    .op_mod => {
                        const b = try self.pop();
                        const a = try self.pop();
                        if (b == 0) return error.DivisionByZero;
                        try self.push(std.math.mod(i64, a, b) catch return error.IntegerOverflow);
                    },
                    .op_pow => {
                        const exp = try self.pop();
                        const base = try self.pop();
                        if (exp < 0) return error.NegativeExponent;
                        if (exp > 62) return error.ExponentTooLarge;
                        try self.push(std.math.powi(i64, base, exp) catch return error.IntegerOverflow);
                    },
                    .op_gcd => {
                        const b = try self.pop();
                        const a = try self.pop();
                        const ua: u64 = @abs(a);
                        const ub: u64 = @abs(b);
                        try self.push(@intCast(std.math.gcd(ua, ub)));
                    },
                    .op_lt => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(if (a < b) 1 else 0);
                    },
                    .op_le => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(if (a <= b) 1 else 0);
                    },
                    .op_eq => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(if (a == b) 1 else 0);
                    },
                    .op_neq => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(if (a != b) 1 else 0);
                    },
                    .op_and => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(if (a != 0 and b != 0) 1 else 0);
                    },
                    .op_or => {
                        const b = try self.pop();
                        const a = try self.pop();
                        try self.push(if (a != 0 or b != 0) 1 else 0);
                    },
                    .op_not => {
                        const a = try self.pop();
                        try self.push(if (a == 0) 1 else 0);
                    },
                    .op_emit => {
                        if (res.emitted_len >= MAX_EMIT) return error.EmitOverflow;
                        res.emitted[res.emitted_len] = try self.pop();
                        res.emitted_len += 1;
                    },
                    .op_jz => {
                        const cond = try self.pop();
                        if (cond == 0) {
                            if (insn.arg < 0 or insn.arg > prog.len) return error.InvalidJumpTarget;
                            pc = @intCast(insn.arg);
                        }
                    },
                    .op_jnz => {
                        const cond = try self.pop();
                        if (cond != 0) {
                            if (insn.arg < 0 or insn.arg > prog.len) return error.InvalidJumpTarget;
                            pc = @intCast(insn.arg);
                        }
                    },
                    .op_jmp => {
                        if (insn.arg < 0 or insn.arg > prog.len) return error.InvalidJumpTarget;
                        pc = @intCast(insn.arg);
                    },
                    .op_ctx_len => try self.push(@intCast(prompt_ints.len)),
                    .op_ctx_int => {
                        const idx = try self.pop();
                        if (idx >= 0) {
                            const uidx: usize = @intCast(idx);
                            if (uidx >= prompt_ints.len) return error.ContextIndexOutOfBounds;
                            try self.push(prompt_ints[uidx]);
                        } else {
                            const total: i64 = @intCast(prompt_ints.len + out_ints.len);
                            const pos_i = total + idx;
                            if (pos_i < 0 or pos_i >= total) return error.ContextIndexOutOfBounds;
                            const pos: usize = @intCast(pos_i);
                            if (pos < prompt_ints.len) {
                                try self.push(prompt_ints[pos]);
                            } else {
                                try self.push(out_ints[pos - prompt_ints.len]);
                            }
                        }
                    },
                    .vm_loop => {
                        if (loop_sp == 0 or loop_stack[loop_sp - 1] != pc) {
                            if (loop_sp >= loop_stack.len) return error.StackOverflow;
                            loop_stack[loop_sp] = pc;
                            loop_sp += 1;
                        }
                    },
                    .vm_br_if => {
                        const cond = try self.pop();
                        if (loop_sp == 0) return error.InvalidJumpTarget;
                        if (cond != 0) pc = loop_stack[loop_sp - 1];
                    },
                    .vm_end_blk => {
                        if (loop_sp == 0) return error.InvalidJumpTarget;
                        loop_sp -= 1;
                    },
                    .op_halt => break,
                    else => return error.UnknownOpcode,
                }
            }

            res.steps = steps;
            if (res.emitted_len > 0) {
                res.value = res.emitted[res.emitted_len - 1];
                return res;
            }
            if (self.sp == 0) return error.EmptyResultStack;
            res.value = self.stack[self.sp - 1];
            return res;
        }
    };
}

/// Plane 3: Immutable Strand-1 Principal Store (hard-gated, 0% forgetting, zero allocations).
pub const PrincipalEntry = struct {
    keywords: []const []const u8,
    value: []const u8,
};

pub const PEN11LAB_PRINCIPAL_STORE: []const PrincipalEntry = &.{
    .{ .keywords = &.{ "strata", "port", "8081" }, .value = "8081 (http://127.0.0.1:8081/v1)" },
    .{ .keywords = &.{ "gigul2", "lan", "ip" }, .value = "192.168.1.251" },
    .{ .keywords = &.{ "vram", "reserve" }, .value = "3072 MiB" },
    .{ .keywords = &.{ "githome", "bare", "dotfiles" }, .value = "~/.githome" },
    .{ .keywords = &.{ "nugigul", "gpu", "geforce" }, .value = "GeForce 9500 GT" },
    .{ .keywords = &.{ "thinkpad2", "hermes", "profile" }, .value = "hermep" },
};

pub fn lookupPrincipal(query: []const u8) ?[]const u8 {
    var best_score: usize = 0;
    var best_val: ?[]const u8 = null;
    for (PEN11LAB_PRINCIPAL_STORE) |entry| {
        var score: usize = 0;
        for (entry.keywords) |kw| {
            if (containsIgnoreCase(query, kw)) score += 1;
        }
        if (score > best_score) {
            best_score = score;
            best_val = entry.value;
        }
    }
    return best_val;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    for (0..haystack.len - needle.len + 1) |i| {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Default `plan5` ISA v3 Dual-Memory VM configuration (`stack[1024], regs[16], 16-bit ram[65536] = 512 KiB`).
pub const DefaultVM = BytecodeVM(1024, 16, 65536);

// ==============================================================================
// Unit Tests (run via `zig build test`)
// ==============================================================================

test "comptime VmToken ISA v4 ids match KLM-1.6 surgical slots 4100..4156" {
    try std.testing.expectEqual(@as(u16, 4100), @intFromEnum(VmToken.vm_calc));
    try std.testing.expectEqual(@as(u16, 4109), @intFromEnum(VmToken.op_push));
    try std.testing.expectEqual(@as(u16, 4131), @intFromEnum(VmToken.op_halt));
    try std.testing.expectEqual(@as(u16, 4132), @intFromEnum(VmToken.op_emit));
    try std.testing.expectEqual(@as(u16, 4139), @intFromEnum(VmToken.vm_err));
    try std.testing.expectEqual(@as(u16, 4140), @intFromEnum(VmToken.vm_sat));
    try std.testing.expectEqual(@as(u16, 4146), @intFromEnum(VmToken.vm_csp));
    try std.testing.expectEqual(@as(u16, 4148), @intFromEnum(VmToken.vm_fol));
    try std.testing.expectEqual(@as(u16, 4151), @intFromEnum(VmToken.vm_query));
    try std.testing.expectEqual(@as(u16, 4152), @intFromEnum(VmToken.vm_eqn));
    try std.testing.expectEqual(@as(u16, 4156), @intFromEnum(VmToken.vm_end_blk));
    try std.testing.expectEqual(@as(u16, 4157), @intFromEnum(VmToken.vm_sh));
    try std.testing.expectEqual(@as(u16, 4158), @intFromEnum(VmToken.vm_say));
    try std.testing.expectEqualStrings("<VM_OP_CTX_INT>", VmToken.op_ctx_int.tokenString());
    try std.testing.expectEqualStrings("<VM_EQN>", VmToken.vm_eqn.tokenString());
    try std.testing.expectEqualStrings("<VM_SH>", VmToken.vm_sh.tokenString());
    try std.testing.expectEqualStrings("<VM_SAY>", VmToken.vm_say.tokenString());
    try std.testing.expectEqual(VmToken.op_jnz, VmToken.fromId(4127).?);
    try std.testing.expectEqual(VmToken.op_mstore, VmToken.fromTokenString("<VM_OP_MSTORE>").?);
    try std.testing.expectEqual(VmToken.op_mstore, VmToken.fromTokenString("<OP_MSTORE>").?); // legacy alias
}

test "ISA v4 WASM-style structured VM_LOOP / VM_BR_IF / VM_END_BLK sums 1..100 with zero PC offsets" {
    const prog_s = "<VM_BC><VM_OP_PUSH>100<VM_OP_STORE>0<VM_OP_PUSH>0<VM_LOOP>" ++
        "<VM_OP_LOAD>0<VM_OP_ADD><VM_OP_LOAD>0<VM_OP_PUSH>1<VM_OP_SUB><VM_OP_DUP><VM_OP_STORE>0<VM_BR_IF><VM_END_BLK><VM_OP_HALT><VM_END>";
    var prog: [64]Instruction = undefined;
    const n = try parseProgram(prog_s, &prog);
    var vm = try DefaultVM.init(std.testing.allocator);
    defer vm.deinit(std.testing.allocator);
    const res = try vm.run(prog[0..n], &.{});
    try std.testing.expectEqual(@as(i64, 5050), res.value);
}

test "Dual-Memory VM solves fib(30)=832040 via canonical VM_OP compact loop" {
    const compact = "<VM_BC><VM_OP_PUSH>0<VM_OP_STORE>0<VM_OP_PUSH>1<VM_OP_STORE>1<VM_OP_PUSH>0<VM_OP_CTX_INT><VM_OP_STORE>2" ++
        "<VM_OP_LOAD>0<VM_OP_LOAD>1<VM_OP_ADD><VM_OP_STORE>3<VM_OP_LOAD>1<VM_OP_STORE>0<VM_OP_LOAD>3<VM_OP_STORE>1" ++
        "<VM_OP_LOAD>2<VM_OP_PUSH>1<VM_OP_SUB><VM_OP_DUP><VM_OP_STORE>2<VM_OP_JNZ>7<VM_OP_LOAD>0<VM_OP_HALT><VM_END>";
    var prog: [64]Instruction = undefined;
    const n = try parseProgram(compact, &prog);
    var ctx_ints: [16]i64 = undefined;
    const n_ctx = extractContextIntegers("Compute the 30-th Fibonacci number:", &ctx_ints);
    var vm = try DefaultVM.init(std.testing.allocator);
    defer vm.deinit(std.testing.allocator);
    const res = try vm.run(prog[0..n], ctx_ints[0..n_ctx]);
    try std.testing.expectEqual(@as(i64, 832040), res.value);
    try std.testing.expectEqual(@as(u32, 429), res.steps);
}

test "ISA v2 VM_OP_EMIT + R0..R15 emits multi-value output stream" {
    var prog: [32]Instruction = undefined;
    const n = try parseProgram("PUSH 2; EMIT; PUSH 3; EMIT; PUSH 5; EMIT; PUSH 7; EMIT; HALT", &prog);
    var vm = try DefaultVM.init(std.testing.allocator);
    defer vm.deinit(std.testing.allocator);
    const res = try vm.run(prog[0..n], &.{});
    try std.testing.expectEqual(@as(usize, 4), res.emitted_len);
    const formatted = try res.formatOutput(std.testing.allocator);
    defer std.testing.allocator.free(formatted);
    try std.testing.expectEqualStrings("2, 3, 5, 7", formatted);
}

test "Dual-Memory VM 16-bit private RAM[65536] MSTORE/MLOAD and fuel safety" {
    var prog: [32]Instruction = undefined;
    const n = try parseProgram("PUSH 65535; PUSH 42; MSTORE; PUSH 65535; MLOAD; PUSH 8; ADD; HALT", &prog);
    var vm = try DefaultVM.init(std.testing.allocator);
    defer vm.deinit(std.testing.allocator);
    const res = try vm.run(prog[0..n], &.{});
    try std.testing.expectEqual(@as(i64, 50), res.value);

    // Next run must see RAM cleanly zeroed by O(1) dirty-list reset!
    const n_zero = try parseProgram("PUSH 65535; MLOAD; HALT", &prog);
    try std.testing.expectEqual(@as(i64, 0), (try vm.run(prog[0..n_zero], &.{})).value);

    // Out of 16-bit bounds (65536) must trap cleanly
    const n_oob = try parseProgram("PUSH 65536; MLOAD; HALT", &prog);
    try std.testing.expectError(error.RamOutOfBounds, vm.run(prog[0..n_oob], &.{}));

    const n_inf = try parseProgram("PUSH 1; JNZ 0; HALT", &prog);
    vm.max_steps = 100;
    try std.testing.expectError(error.FuelExhausted, vm.run(prog[0..n_inf], &.{}));
}

/// Format parsed instructions as human-readable assembly for `/debug` traces (`PUSH 0; CTX_INT; MUL; HALT`).
pub fn formatDisasm(allocator: std.mem.Allocator, prog: []const Instruction) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    for (prog, 0..) |insn, idx| {
        if (idx > 0) try buf.appendSlice(allocator, "; ");
        const full = insn.op.tokenString();
        const short = if (std.mem.startsWith(u8, full, "<VM_OP_") and full.len > 8)
            full[7 .. full.len - 1]
        else
            full;
        try buf.appendSlice(allocator, short);
        if (insn.op.takesArg()) {
            var nbuf: [32]u8 = undefined;
            const ns = try std.fmt.bufPrint(&nbuf, " {d}", .{insn.arg});
            try buf.appendSlice(allocator, ns);
        }
    }
    return buf.toOwnedSlice(allocator);
}

test "Immutable Principal store returns exact pen11lab facts" {
    try std.testing.expectEqualStrings("3072 MiB", lookupPrincipal("default VRAM reserve").?);
    try std.testing.expectEqualStrings("~/.githome", lookupPrincipal("bare git dotfiles repo").?);
    try std.testing.expectEqualStrings("hermep", lookupPrincipal("thinkpad2 Hermes profile").?);
}

test "Writing Solid Code: CTX_INT positive index never aliases VM_OUT outputs" {
    const prompt_ints = [_]i64{ 43, 23 };
    const out_ints = [_]i64{989};
    var vm = try DefaultVM.init(std.testing.allocator);
    defer vm.deinit(std.testing.allocator);
    var prog: [16]Instruction = undefined;

    // CTX_LEN must return 2 (prompt count only), NOT 3
    const n_len = try parseProgram("CTX_LEN; HALT", &prog);
    try std.testing.expectEqual(@as(i64, 2), (try vm.runWithOutputs(prog[0..n_len], &prompt_ints, &out_ints)).value);

    // Negative index -1 reads out_ints[0] (989), -2 reads prompt_ints[1] (23)
    const n_neg = try parseProgram("PUSH -1; CTX_INT; PUSH -2; CTX_INT; ADD; HALT", &prog);
    try std.testing.expectEqual(@as(i64, 1012), (try vm.runWithOutputs(prog[0..n_neg], &prompt_ints, &out_ints)).value);

    // Positive index 2 MUST TRAP ContextIndexOutOfBounds instead of silently reading 989!
    const n_bad = try parseProgram("PUSH -1; CTX_INT; PUSH 2; CTX_INT; ADD; HALT", &prog);
    try std.testing.expectError(error.ContextIndexOutOfBounds, vm.runWithOutputs(prog[0..n_bad], &prompt_ints, &out_ints));
}
