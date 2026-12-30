//! A chat prompt for a GGUF engine (`Caps.owns_tokenizer`): rendered by the engine's own template where it owns one,
//! else by the host's Jinja over the GGUF's embedded template (llama.cpp), tokenized by the engine.

const std = @import("std");
const abi = @import("../../abi/engine.zig");
const log = @import("../../sdk/util/log.zig");
const Served = @import("served.zig").Served;
const types = @import("../chat/types.zig");
const render = @import("../chat/render.zig");
const serialize = @import("../chat/serialize.zig");
const Message = types.Message;
const ChatConfig = types.ChatConfig;

/// Unique sentinel injected for each image part when rendering for an engine with `Caps.images` (llama.cpp mtmd).
pub const MEDIA_MARKER = "\x1e__MLX_ENGINE_MEDIA__\x1e";

pub const EncodedWithImages = struct {
    prompt_ids: []u32,
    media: []abi.Media,
};

/// Render `messages` with `MEDIA_MARKER` in place of each image, split around the markers, tokenize each text
/// segment with `s.tokenize`, and return concatenated token ids plus `abi.Media` descriptors positioned at the
/// exact token offsets where each image is spliced.
pub fn encodeChatWithImages(
    gpa: std.mem.Allocator,
    s: *const Served,
    chat_config: *const ChatConfig,
    messages: []const Message,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    continue_final: bool,
) !EncodedWithImages {
    var images = std.ArrayList(types.ImageData).empty;
    defer images.deinit(gpa);
    for (messages) |m| {
        for (m.images orelse &.{}) |img| {
            if (!serialize.isImageItemStart(img)) continue;
            try images.append(gpa, img);
        }
    }
    var cfg = chat_config.*;
    cfg.image_placeholder = MEDIA_MARKER;
    const rendered = try render.renderChatTemplate(gpa, messages, &cfg, tools_json, tool_choice_instruction, enable_thinking, effort, continue_final);
    defer gpa.free(rendered);

    var ids = std.ArrayList(u32).empty;
    errdefer ids.deinit(gpa);
    var media = std.ArrayList(abi.Media).empty;
    errdefer media.deinit(gpa);

    var rest: []const u8 = rendered;
    var img_idx: usize = 0;
    while (std.mem.indexOf(u8, rest, MEDIA_MARKER)) |pos| {
        if (img_idx >= images.items.len) return error.MediaPlaceholderMismatch;
        const seg = rest[0..pos];
        if (seg.len > 0) {
            const seg_ids = try s.tokenize(gpa, seg, false);
            defer gpa.free(seg_ids);
            try ids.appendSlice(gpa, seg_ids);
        }
        const img = images.items[img_idx];
        const rgb_len = @as(usize, img.width) * @as(usize, img.height) * 3;
        if (rgb_len == 0 or img.pixels.len < rgb_len) return error.MediaPlaceholderMismatch;
        const rgb = img.pixels[0..rgb_len];
        var h = std.hash.Wyhash.init(0x1a0a);
        h.update(std.mem.asBytes(&[_]u32{ img.width, img.height }));
        h.update(rgb);
        try media.append(gpa, .{
            .kind = .image,
            .at = @intCast(ids.items.len),
            .width = img.width,
            .height = img.height,
            .data = abi.span(u8, rgb),
            .hash = h.final() | 1,
        });
        img_idx += 1;
        rest = rest[pos + MEDIA_MARKER.len ..];
    }
    if (img_idx != images.items.len) return error.MediaPlaceholderMismatch;
    if (rest.len > 0) {
        const tail_ids = try s.tokenize(gpa, rest, false);
        defer gpa.free(tail_ids);
        try ids.appendSlice(gpa, tail_ids);
    }
    log.info("  Multimodal ({s}): {d} image(s), {d} text tokens\n", .{ @tagName(s.kind), media.items.len, ids.items.len });
    return .{
        .prompt_ids = try ids.toOwnedSlice(gpa),
        .media = try media.toOwnedSlice(gpa),
    };
}
pub fn encodeChat(
    gpa: std.mem.Allocator,
    s: *const Served,
    chat_config: *const ChatConfig,
    messages: []const Message,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    continue_final: bool,
) ![]u32 {
    const ids = if (s.caps().owns_template) blk: {
        const chat = try templateChatJson(gpa, messages, tools_json, tool_choice_instruction, enable_thinking);
        defer gpa.free(chat);
        break :blk try s.render(gpa, chat);
    } else blk: {
        const rendered = try render.renderChatTemplate(gpa, messages, chat_config, tools_json, tool_choice_instruction, enable_thinking, effort, continue_final);
        defer gpa.free(rendered);
        // The template owns any BOS.
        break :blk try s.tokenize(gpa, rendered, false);
    };
    log.debug("  prompt ({s}): {d} messages -> {d} tokens (tools={s})\n", .{ @tagName(s.kind), messages.len, ids.len, if (tools_json != null) "yes" else "no" });
    return ids;
}

/// `{"messages":[{"role","content"}],"enable_thinking":bool}` for an engine's own template, which models neither
/// `tools` nor `role:"tool"`: the tool catalog goes into the system message, tool results become `<tool_response>`
/// user turns and assistant tool calls inline `<tool_call>` text, so agents keep their whole history.
pub fn templateChatJson(gpa: std.mem.Allocator, messages: []const Message, tools_json: ?[]const u8, tool_choice_instruction: ?[]const u8, enable_thinking: bool) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var folded: std.ArrayList(Message) = .empty;
    try folded.appendSlice(a, messages);
    _ = try types.foldSystemMessages(a, &folded, false);
    const has_tool_content = render.messagesHaveToolContent(folded.items);
    const effective = if (tools_json != null or has_tool_content)
        try render.synthesizeToolFallbackMessages(a, folded.items, tools_json, tool_choice_instruction, tools_json != null, has_tool_content, has_tool_content)
    else
        folded.items;
    const Turn = struct { role: []const u8, content: []const u8 };
    const turns = try a.alloc(Turn, effective.len);
    for (effective, turns) |m, *t| t.* = .{ .role = m.role, .content = m.content };
    return std.json.Stringify.valueAlloc(gpa, .{ .messages = turns, .enable_thinking = enable_thinking }, .{});
}

// ── tests ──

const testing = std.testing;
const ToolCall = types.ToolCall;

const Chat = struct {
    messages: []const struct { role: []const u8, content: []const u8 },
    enable_thinking: bool,
};

fn parsed(messages: []const Message, tools_json: ?[]const u8) !std.json.Parsed(Chat) {
    const json = try templateChatJson(testing.allocator, messages, tools_json, null, false);
    defer testing.allocator.free(json);
    return std.json.parseFromSlice(Chat, testing.allocator, json, .{ .allocate = .alloc_always });
}

test "templateChatJson: tools_json injects the catalog into a system message" {
    var p = try parsed(&.{.{ .role = "user", .content = "list /tmp" }}, "[{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"description\":\"Run a command\"}}]");
    defer p.deinit();
    const m = p.value.messages;
    try testing.expectEqual(@as(usize, 2), m.len);
    try testing.expectEqualStrings("system", m[0].role);
    try testing.expect(std.mem.indexOf(u8, m[0].content, "shell") != null);
    try testing.expectEqualStrings("user", m[1].role);
    try testing.expectEqualStrings("list /tmp", m[1].content);
}

test "templateChatJson: tools_json merges into an existing system message" {
    var p = try parsed(&.{ .{ .role = "system", .content = "You are helpful." }, .{ .role = "user", .content = "hi" } }, "[{\"type\":\"function\",\"function\":{\"name\":\"webSearch\"}}]");
    defer p.deinit();
    const sys = p.value.messages[0];
    try testing.expectEqualStrings("system", sys.role);
    try testing.expect(std.mem.indexOf(u8, sys.content, "You are helpful.") != null);
    try testing.expect(std.mem.indexOf(u8, sys.content, "webSearch") != null);
}

test "templateChatJson: role:tool becomes a user turn with <tool_response>" {
    var p = try parsed(&.{ .{ .role = "user", .content = "run ls" }, .{ .role = "tool", .content = "file1.txt\nfile2.txt" } }, null);
    defer p.deinit();
    const m = p.value.messages;
    try testing.expectEqual(@as(usize, 2), m.len);
    try testing.expectEqualStrings("user", m[1].role);
    try testing.expect(std.mem.indexOf(u8, m[1].content, "<tool_response>") != null);
    try testing.expect(std.mem.indexOf(u8, m[1].content, "file1.txt") != null);
}

test "templateChatJson: assistant tool_calls are inlined as <tool_call> text" {
    const calls = [_]ToolCall{.{ .id = "c1", .name = "shell", .arguments = "{\"command\":\"ls /tmp\"}" }};
    var p = try parsed(&.{
        .{ .role = "user", .content = "list tmp" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .content = "ok", .tool_call_id = "c1" },
    }, null);
    defer p.deinit();
    const m = p.value.messages;
    try testing.expectEqual(@as(usize, 3), m.len);
    try testing.expectEqualStrings("assistant", m[1].role);
    try testing.expect(std.mem.indexOf(u8, m[1].content, "<tool_call>") != null);
    try testing.expect(std.mem.indexOf(u8, m[1].content, "\"name\": \"shell\"") != null);
    try testing.expect(std.mem.indexOf(u8, m[1].content, "ls /tmp") != null);
}

test "templateChatJson: no tools and no tool content pass through; the thinking switch rides along" {
    const json = try templateChatJson(testing.allocator, &.{ .{ .role = "system", .content = "be terse" }, .{ .role = "user", .content = "hi" }, .{ .role = "assistant", .content = "hello" } }, null, null, true);
    defer testing.allocator.free(json);
    try testing.expectEqualStrings(
        \\{"messages":[{"role":"system","content":"be terse"},{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}],"enable_thinking":true}
    , json);
}
