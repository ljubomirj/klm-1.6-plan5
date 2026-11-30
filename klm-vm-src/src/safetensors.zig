//! Zero-dependency Safetensors loader for `klm-vm` (Zig 0.17+).
//! Reads the 8-byte header length, parses JSON tensor metadata, and returns typed slices
//! directly referencing the loaded weight buffer (zero copies per tensor!).

const std = @import("std");
const Io = std.Io;

pub const DType = enum {
    f32,
    f16,
    i8,
    u8,
    i32,
    i64,
    other,

    pub fn fromStr(s: []const u8) DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        return .other;
    }
};

pub const TensorMeta = struct {
    dtype: DType,
    data_start: usize,
    data_end: usize,
    ndim: usize,
    shape: [4]usize,
};

pub const Safetensors = struct {
    allocator: std.mem.Allocator,
    raw_buf: []align(8) u8,
    data_offset: usize,
    tensors: std.StringHashMap(TensorMeta),
    key_arena: std.heap.ArenaAllocator,

    pub fn load(allocator: std.mem.Allocator, io: Io, path: []const u8) !Safetensors {
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const stat = try file.stat(io);
        const file_size: usize = @intCast(stat.size);
        if (file_size < 16) return error.InvalidSafetensors;

        const raw_buf = try allocator.alignedAlloc(u8, .@"8", file_size);
        errdefer allocator.free(raw_buf);

        var pos: usize = 0;
        while (pos < file_size) {
            const n = try file.readPositionalAll(io, raw_buf[pos..], pos);
            if (n == 0) break;
            pos += n;
        }
        if (pos != file_size) return error.UnexpectedEof;

        const header_len: usize = @intCast(std.mem.readInt(u64, raw_buf[0..8], .little));
        if (8 + header_len > file_size) return error.InvalidSafetensorsHeader;
        const header_json = raw_buf[8 .. 8 + header_len];
        const data_offset = 8 + header_len;

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_json, .{});
        defer parsed.deinit();

        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidSafetensorsHeader,
        };

        var key_arena = std.heap.ArenaAllocator.init(allocator);
        errdefer key_arena.deinit();
        const ka = key_arena.allocator();

        var tensors = std.StringHashMap(TensorMeta).init(allocator);
        errdefer tensors.deinit();

        var it = root_obj.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const obj = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => continue,
            };

            const dtype_val = obj.get("dtype") orelse continue;
            const dtype_str = switch (dtype_val) {
                .string => |s| s,
                else => continue,
            };

            const offs_val = obj.get("data_offsets") orelse continue;
            const offs_arr = switch (offs_val) {
                .array => |a| a,
                else => continue,
            };
            if (offs_arr.items.len != 2) continue;
            const d_start: usize = @intCast(offs_arr.items[0].integer);
            const d_end: usize = @intCast(offs_arr.items[1].integer);

            var shape: [4]usize = .{ 0, 0, 0, 0 };
            var ndim: usize = 0;
            if (obj.get("shape")) |sv| {
                if (sv == .array) {
                    ndim = @min(sv.array.items.len, 4);
                    for (0..ndim) |i| {
                        shape[i] = @intCast(sv.array.items[i].integer);
                    }
                }
            }

            const owned_name = try ka.dupe(u8, name);
            try tensors.put(owned_name, .{
                .dtype = DType.fromStr(dtype_str),
                .data_start = d_start,
                .data_end = d_end,
                .ndim = ndim,
                .shape = shape,
            });
        }

        return .{
            .allocator = allocator,
            .raw_buf = raw_buf,
            .data_offset = data_offset,
            .tensors = tensors,
            .key_arena = key_arena,
        };
    }

    pub fn deinit(self: *Safetensors) void {
        self.tensors.deinit();
        self.key_arena.deinit();
        self.allocator.free(self.raw_buf);
    }

    pub fn getF32(self: *const Safetensors, name: []const u8) ![]const f32 {
        const meta = self.tensors.get(name) orelse return error.TensorNotFound;
        if (meta.dtype != .f32) return error.DTypeMismatch;
        const bytes = self.raw_buf[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
        if (bytes.len % 4 != 0) return error.InvalidTensorSize;
        const ptr: [*]const f32 = @ptrCast(@alignCast(bytes.ptr));
        return ptr[0 .. bytes.len / 4];
    }

    pub fn getF32Optional(self: *const Safetensors, name: []const u8) ?[]const f32 {
        return self.getF32(name) catch null;
    }

    pub fn getI8(self: *const Safetensors, name: []const u8) ![]const i8 {
        const meta = self.tensors.get(name) orelse return error.TensorNotFound;
        if (meta.dtype != .i8) return error.DTypeMismatch;
        const bytes = self.raw_buf[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
        const ptr: [*]const i8 = @ptrCast(bytes.ptr);
        return ptr[0..bytes.len];
    }

    pub fn getI8Optional(self: *const Safetensors, name: []const u8) ?[]const i8 {
        return self.getI8(name) catch null;
    }

    pub fn getU8(self: *const Safetensors, name: []const u8) ![]const u8 {
        const meta = self.tensors.get(name) orelse return error.TensorNotFound;
        if (meta.dtype != .u8) return error.DTypeMismatch;
        return self.raw_buf[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
    }

    pub fn getU8Optional(self: *const Safetensors, name: []const u8) ?[]const u8 {
        return self.getU8(name) catch null;
    }

    pub fn getF16(self: *const Safetensors, name: []const u8) ![]const f16 {
        const meta = self.tensors.get(name) orelse return error.TensorNotFound;
        if (meta.dtype != .f16) return error.DTypeMismatch;
        const bytes = self.raw_buf[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
        if (bytes.len % 2 != 0) return error.InvalidTensorSize;
        const ptr: [*]const f16 = @ptrCast(@alignCast(bytes.ptr));
        return ptr[0 .. bytes.len / 2];
    }

    pub fn getF16Optional(self: *const Safetensors, name: []const u8) ?[]const f16 {
        return self.getF16(name) catch null;
    }

    pub fn getI32(self: *const Safetensors, name: []const u8) ![]const i32 {
        const meta = self.tensors.get(name) orelse return error.TensorNotFound;
        if (meta.dtype != .i32) return error.DTypeMismatch;
        const bytes = self.raw_buf[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
        if (bytes.len % 4 != 0) return error.InvalidTensorSize;
        const ptr: [*]const i32 = @ptrCast(@alignCast(bytes.ptr));
        return ptr[0 .. bytes.len / 4];
    }

    pub fn getI64(self: *const Safetensors, name: []const u8) ![]const i64 {
        const meta = self.tensors.get(name) orelse return error.TensorNotFound;
        if (meta.dtype != .i64) return error.DTypeMismatch;
        const bytes = self.raw_buf[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
        if (bytes.len % 8 != 0) return error.InvalidTensorSize;
        const ptr: [*]const i64 = @ptrCast(@alignCast(bytes.ptr));
        return ptr[0 .. bytes.len / 8];
    }
};
