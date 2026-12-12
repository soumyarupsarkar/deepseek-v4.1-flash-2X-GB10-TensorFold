//! Optional runtime BF16 CAT-LoRA adapter overlay for DeepSeek-V4.1-Flash (TP2).
//!
//! Loads a single ``catpt-dsv41-lora-v1`` safetensors file (pointed to by ``TF_DS_LORA_OVERLAY``)
//! containing tail-layer attention LoRA matrices on any subset of ``{wq_a, wq_b, wkv, wo_b}`` and
//! applies the exact zero-communication TP2 decomposition on both prefill (prompt.zig) and decode
//! (round.zig) without mutating the immutable EXL3 rank cache or Keys weight overlay:
//!
//!   - ``wq_a`` (5120 -> 1280): replicated A [r, 5120], B [1280, r] -> added to ``qa`` (bf16)
//!   - ``wkv``  (5120 ->  512): replicated A [r, 5120], B [512,  r] -> added to ``y``/``ykv`` (bf16)
//!   - ``wq_b`` (1280 -> 32768): replicated A [r, 1280], row-sliced B [16384, r] per rank -> added to ``q`` (bf16) pre-RoPE
//!   - ``wo_b`` (8192 -> 5120): col-sliced A [r, 4096] per rank, replicated B [5120, r] -> added to ``pa`` (fp32)
//!
//! All additions run via cuBLAS ``cublasGemmEx`` on the engine's stream using a single preallocated
//! scratch buffer, so they remain fully compatible with CUDA graph capture in round.zig.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const cublas = @import("cublas.zig");

pub const format_tag = "catpt-dsv41-lora-v1";
/// Conservative per-rank device memory allowance for preflight admission (an 8-layer r=32 adapter is ~13 MiB/rank).
pub const extra_bytes_per_rank: u64 = 64 * 1024 * 1024;

pub const Meta = struct {
    r: usize,
    scale: f32,
};

pub const Pair = struct {
    a: u64 = 0, // bf16 [r, k]
    b: u64 = 0, // bf16 [n, r]
    k: usize = 0,
    n: usize = 0,
};

pub const LayerLora = struct {
    wq_a: ?Pair = null,
    wq_b: ?Pair = null,
    wkv: ?Pair = null,
    wo_b: ?Pair = null,
};

pub const Proj = enum { wq_a, wq_b, wkv, wo_b };

pub const ParsedName = struct {
    layer: usize,
    proj: Proj,
    is_a: bool,
};

/// Parse ``layers.<L>.attn.<proj>.lora_<A|B>``; returns null on unrecognized names.
pub fn parseTensorName(name: []const u8) ?ParsedName {
    const pfx = "layers.";
    if (!std.mem.startsWith(u8, name, pfx)) return null;
    const rest0 = name[pfx.len..];
    const dot0 = std.mem.indexOfScalar(u8, rest0, '.') orelse return null;
    const layer_str = rest0[0..dot0];
    if (layer_str.len == 0 or (layer_str.len > 1 and layer_str[0] == '0')) return null;
    const layer = std.fmt.parseInt(usize, layer_str, 10) catch return null;
    const mid = ".attn.";
    const rest1 = rest0[dot0..];
    if (!std.mem.startsWith(u8, rest1, mid)) return null;
    const rest2 = rest1[mid.len..];
    const dot1 = std.mem.indexOfScalar(u8, rest2, '.') orelse return null;
    const proj_str = rest2[0..dot1];
    const suffix = rest2[dot1 + 1 ..];
    const proj: Proj = if (std.mem.eql(u8, proj_str, "wq_a"))
        .wq_a
    else if (std.mem.eql(u8, proj_str, "wq_b"))
        .wq_b
    else if (std.mem.eql(u8, proj_str, "wkv"))
        .wkv
    else if (std.mem.eql(u8, proj_str, "wo_b"))
        .wo_b
    else
        return null;
    const is_a = if (std.mem.eql(u8, suffix, "lora_A"))
        true
    else if (std.mem.eql(u8, suffix, "lora_B"))
        false
    else
        return null;
    return .{ .layer = layer, .proj = proj, .is_a = is_a };
}

/// Extract and validate ``__metadata__`` from a safetensors JSON header.
pub fn parseMetadata(arena: std.mem.Allocator, header_json: []const u8) !Meta {
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena, header_json, .{});
    if (doc != .object) return error.BadLoraMetadata;
    const mv = doc.object.get("__metadata__") orelse return error.MissingLoraMetadata;
    if (mv != .object) return error.BadLoraMetadata;
    const m = mv.object;
    const fmt = m.get("format") orelse return error.MissingLoraMetadata;
    if (fmt != .string or !std.mem.eql(u8, fmt.string, format_tag)) return error.UnsupportedLoraFormat;
    const rv = m.get("lora_r") orelse return error.MissingLoraMetadata;
    if (rv != .string) return error.BadLoraMetadata;
    const r = std.fmt.parseInt(usize, rv.string, 10) catch return error.BadLoraMetadata;
    if (r == 0 or r > 256) return error.BadLoraRank;
    const scale: f32 = blk: {
        if (m.get("lora_scale")) |sv| {
            if (sv != .string) return error.BadLoraMetadata;
            break :blk std.fmt.parseFloat(f32, sv.string) catch return error.BadLoraMetadata;
        }
        const av = m.get("lora_alpha") orelse return error.MissingLoraMetadata;
        if (av != .string) return error.BadLoraMetadata;
        const alpha = std.fmt.parseFloat(f32, av.string) catch return error.BadLoraMetadata;
        break :blk alpha / @as(f32, @floatFromInt(r));
    };
    if (!std.math.isFinite(scale)) return error.BadLoraMetadata;
    return .{ .r = r, .scale = scale };
}

/// Slice a row-major BF16 tensor [rows, cols] along rows [row_lo, row_lo + row_count).
pub fn sliceRowsBf16(src: []const u8, cols: usize, row_lo: usize, row_count: usize) []const u8 {
    const row_bytes = cols * 2;
    return src[row_lo * row_bytes ..][0 .. row_count * row_bytes];
}

/// Slice a row-major BF16 tensor [rows, cols] along columns [col_lo, col_lo + col_count) into `dst`.
pub fn sliceColsBf16(src: []const u8, rows: usize, full_cols: usize, col_lo: usize, col_count: usize, dst: []u8) void {
    const src_stride = full_cols * 2;
    const dst_stride = col_count * 2;
    const col_off = col_lo * 2;
    for (0..rows) |row| {
        @memcpy(dst[row * dst_stride ..][0..dst_stride], src[row * src_stride + col_off ..][0..dst_stride]);
    }
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

pub const Lora = struct {
    gpa: std.mem.Allocator,
    r: usize,
    scale: f32,
    max_rows: usize,
    weights_buf: cuda.DeviceBuffer,
    scratch: cuda.DeviceBuffer,
    layers: []LayerLora,
    pair_count: u64,
    bytes: u64,

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        c: *const Config,
        rank: u32,
        world: u32,
        path: []const u8,
        max_rows: usize,
    ) !Lora {
        if (world != 2 or rank >= world) return error.UnsupportedLoraOverlaySplit;
        if (c.heads % world != 0 or c.o_groups % world != 0) return error.UnsupportedLoraOverlaySplit;

        var f = try core.safetensors.File.open(gpa, io, path);
        defer f.close(io);

        var tmp_arena = std.heap.ArenaAllocator.init(gpa);
        defer tmp_arena.deinit();
        const ta = tmp_arena.allocator();

        const header_json = f.map.memory[8..f.data];
        const meta = try parseMetadata(ta, header_json);
        const r = meta.r;

        const full_q_out = c.heads * c.head_dim;
        const local_q_out = (c.heads / world) * c.head_dim;
        const full_o_in = c.o_groups * c.o_lora;
        const local_o_in = (c.o_groups / world) * c.o_lora;

        // Pass 1: validate every tensor in the file belongs to a known pair with exact BF16 shape,
        // and compute the total packed device byte size.
        const Present = struct { a: bool = false, b: bool = false };
        const seen = try ta.alloc([4]Present, c.layers);
        @memset(seen, @splat(.{}));

        var it = f.names.iterator();
        while (it.next()) |kv| {
            const parsed = parseTensorName(kv.key_ptr.*) orelse return error.UnexpectedLoraTensor;
            if (parsed.layer >= c.layers) return error.LoraLayerOutOfRange;
            const e = kv.value_ptr.*;
            if (e.dtype != .bf16 or e.rank != 2) return error.BadLoraTensorShape;
            const want: [2]usize = switch (parsed.proj) {
                .wq_a => if (parsed.is_a) .{ r, c.hidden } else .{ c.q_lora, r },
                .wkv => if (parsed.is_a) .{ r, c.hidden } else .{ c.head_dim, r },
                .wq_b => if (parsed.is_a) .{ r, c.q_lora } else .{ full_q_out, r },
                .wo_b => if (parsed.is_a) .{ r, full_o_in } else .{ c.hidden, r },
            };
            if (e.shape[0] != want[0] or e.shape[1] != want[1]) return error.BadLoraTensorShape;
            const pi = @intFromEnum(parsed.proj);
            if (parsed.is_a) seen[parsed.layer][pi].a = true else seen[parsed.layer][pi].b = true;
        }

        var total_bytes: usize = 0;
        var pair_count: u64 = 0;
        for (seen) |row| {
            for (row, 0..) |pr, pi| {
                if (pr.a != pr.b) return error.IncompleteLoraPair;
                if (!pr.a) continue;
                pair_count += 1;
                const proj: Proj = @enumFromInt(pi);
                const dims: [2]usize = switch (proj) {
                    .wq_a => .{ c.hidden, c.q_lora },
                    .wkv => .{ c.hidden, c.head_dim },
                    .wq_b => .{ c.q_lora, local_q_out },
                    .wo_b => .{ local_o_in, c.hidden },
                };
                total_bytes += align256(r * dims[0] * 2);
                total_bytes += align256(dims[1] * r * 2);
            }
        }
        if (pair_count == 0) return error.EmptyLoraOverlay;

        // Pass 2: stage sliced BF16 weights into one contiguous host buffer (decoupled from mmap),
        // then upload in a single cuMemcpyHtoD.
        const staged = try gpa.alloc(u8, total_bytes);
        defer gpa.free(staged);
        @memset(staged, 0);

        const layers = try gpa.alloc(LayerLora, c.layers);
        errdefer gpa.free(layers);
        @memset(layers, .{});

        var weights_buf = try cuda.DeviceBuffer.alloc(d, total_bytes);
        errdefer weights_buf.free();

        var scratch = try cuda.DeviceBuffer.alloc(d, max_rows * r * 2);
        errdefer scratch.free();

        var off: usize = 0;
        var nb: [96]u8 = undefined;
        const proj_names = [_][]const u8{ "wq_a", "wq_b", "wkv", "wo_b" };
        for (0..c.layers) |li| {
            for (proj_names, 0..) |pname, pi| {
                if (!seen[li][pi].a) continue;
                const proj: Proj = @enumFromInt(pi);
                const ta_t = f.get(try std.fmt.bufPrint(&nb, "layers.{d}.attn.{s}.lora_A", .{ li, pname })).?;
                const tb_t = f.get(try std.fmt.bufPrint(&nb, "layers.{d}.attn.{s}.lora_B", .{ li, pname })).?;

                const local_k: usize = switch (proj) {
                    .wq_a, .wkv => c.hidden,
                    .wq_b => c.q_lora,
                    .wo_b => local_o_in,
                };
                const local_n: usize = switch (proj) {
                    .wq_a => c.q_lora,
                    .wkv => c.head_dim,
                    .wq_b => local_q_out,
                    .wo_b => c.hidden,
                };

                const a_off = off;
                const a_bytes = r * local_k * 2;
                if (proj == .wo_b) {
                    sliceColsBf16(ta_t.bytes, r, full_o_in, rank * local_o_in, local_o_in, staged[a_off..][0..a_bytes]);
                } else {
                    @memcpy(staged[a_off..][0..a_bytes], ta_t.bytes);
                }
                off += align256(a_bytes);

                const b_off = off;
                const b_bytes = local_n * r * 2;
                if (proj == .wq_b) {
                    const sliced = sliceRowsBf16(tb_t.bytes, r, rank * local_q_out, local_q_out);
                    @memcpy(staged[b_off..][0..b_bytes], sliced);
                } else {
                    @memcpy(staged[b_off..][0..b_bytes], tb_t.bytes);
                }
                off += align256(b_bytes);

                const pair: Pair = .{
                    .a = weights_buf.ptr + a_off,
                    .b = weights_buf.ptr + b_off,
                    .k = local_k,
                    .n = local_n,
                };
                switch (proj) {
                    .wq_a => layers[li].wq_a = pair,
                    .wq_b => layers[li].wq_b = pair,
                    .wkv => layers[li].wkv = pair,
                    .wo_b => layers[li].wo_b = pair,
                }
            }
        }
        std.debug.assert(off == total_bytes);
        try weights_buf.upload(0, staged);

        return .{
            .gpa = gpa,
            .r = r,
            .scale = meta.scale,
            .max_rows = max_rows,
            .weights_buf = weights_buf,
            .scratch = scratch,
            .layers = layers,
            .pair_count = pair_count,
            .bytes = total_bytes + scratch.len,
        };
    }

    pub fn deinit(self: *Lora) void {
        self.scratch.free();
        self.weights_buf.free();
        self.gpa.free(self.layers);
        self.* = undefined;
    }

    pub fn hasWqB(self: *const Lora, li: usize) bool {
        return li < self.layers.len and self.layers[li].wq_b != null;
    }

    pub fn addWqA(self: *const Lora, blas: *const cublas.Blas, li: usize, x: u64, qa: u64, rows: usize) !void {
        const pr = self.layers[li].wq_a orelse return;
        if (rows > self.max_rows) return error.LoraRowsOverflow;
        try blas.loraAddBf16(x, pr.a, pr.b, self.scratch.ptr, qa, rows, pr.k, self.r, pr.n, self.scale);
    }

    pub fn addWkv(self: *const Lora, blas: *const cublas.Blas, li: usize, x: u64, ykv: u64, rows: usize) !void {
        const pr = self.layers[li].wkv orelse return;
        if (rows > self.max_rows) return error.LoraRowsOverflow;
        try blas.loraAddBf16(x, pr.a, pr.b, self.scratch.ptr, ykv, rows, pr.k, self.r, pr.n, self.scale);
    }

    pub fn addWqB(self: *const Lora, blas: *const cublas.Blas, li: usize, qr: u64, q: u64, rows: usize) !void {
        const pr = self.layers[li].wq_b orelse return;
        if (rows > self.max_rows) return error.LoraRowsOverflow;
        try blas.loraAddBf16(qr, pr.a, pr.b, self.scratch.ptr, q, rows, pr.k, self.r, pr.n, self.scale);
    }

    pub fn addWoB(self: *const Lora, blas: *const cublas.Blas, li: usize, u: u64, pa: u64, rows: usize) !void {
        const pr = self.layers[li].wo_b orelse return;
        if (rows > self.max_rows) return error.LoraRowsOverflow;
        try blas.loraAddBf16ToF32(u, pr.a, pr.b, self.scratch.ptr, pa, rows, pr.k, self.r, pr.n, self.scale);
    }
};

test "parseTensorName accepts canonical CAT-LoRA names and rejects others" {
    const p0 = parseTensorName("layers.32.attn.wq_a.lora_A").?;
    try std.testing.expectEqual(@as(usize, 32), p0.layer);
    try std.testing.expectEqual(Proj.wq_a, p0.proj);
    try std.testing.expect(p0.is_a);

    const p1 = parseTensorName("layers.39.attn.wo_b.lora_B").?;
    try std.testing.expectEqual(@as(usize, 39), p1.layer);
    try std.testing.expectEqual(Proj.wo_b, p1.proj);
    try std.testing.expect(!p1.is_a);

    try std.testing.expectEqual(@as(?ParsedName, null), parseTensorName("layers.32.attn.wo_a.slice.0.lora_A"));
    try std.testing.expectEqual(@as(?ParsedName, null), parseTensorName("layers.32.ffn.gate.lora_A"));
    try std.testing.expectEqual(@as(?ParsedName, null), parseTensorName("layers.x.attn.wq_a.lora_A"));
    try std.testing.expectEqual(@as(?ParsedName, null), parseTensorName("layers.032.attn.wq_a.lora_A"));
}

test "parseMetadata validates catpt-dsv41-lora-v1 header" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ok =
        \\{"__metadata__":{"format":"catpt-dsv41-lora-v1","lora_r":"32","lora_alpha":"64.0","lora_scale":"2.0"}}
    ;
    const m = try parseMetadata(arena.allocator(), ok);
    try std.testing.expectEqual(@as(usize, 32), m.r);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), m.scale, 1e-6);

    const bad_fmt =
        \\{"__metadata__":{"format":"other","lora_r":"32","lora_scale":"2.0"}}
    ;
    try std.testing.expectError(error.UnsupportedLoraFormat, parseMetadata(arena.allocator(), bad_fmt));

    const bad_r =
        \\{"__metadata__":{"format":"catpt-dsv41-lora-v1","lora_r":"0","lora_scale":"2.0"}}
    ;
    try std.testing.expectError(error.BadLoraRank, parseMetadata(arena.allocator(), bad_r));
}

test "TP2 row and column BF16 slicing preserves exact element mapping" {
    // 2 rows x 4 cols of 16-bit values: [[10,11,12,13], [20,21,22,23]]
    const elems = [_]u16{ 10, 11, 12, 13, 20, 21, 22, 23 };
    const src = std.mem.sliceAsBytes(&elems);

    // Row slice (wq_b.lora_B): rank 0 -> row 0, rank 1 -> row 1
    const want_r0 = [_]u16{ 10, 11, 12, 13 };
    const want_r1 = [_]u16{ 20, 21, 22, 23 };
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_r0), sliceRowsBf16(src, 4, 0, 1));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_r1), sliceRowsBf16(src, 4, 1, 1));

    // Col slice (wo_b.lora_A): rank 0 -> cols 0..2, rank 1 -> cols 2..4
    var c0_u16: [4]u16 = undefined;
    var c1_u16: [4]u16 = undefined;
    sliceColsBf16(src, 2, 4, 0, 2, std.mem.sliceAsBytes(&c0_u16));
    sliceColsBf16(src, 2, 4, 2, 2, std.mem.sliceAsBytes(&c1_u16));
    try std.testing.expectEqualSlices(u16, &.{ 10, 11, 20, 21 }, &c0_u16);
    try std.testing.expectEqualSlices(u16, &.{ 12, 13, 22, 23 }, &c1_u16);
}
