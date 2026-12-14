const std = @import("std");
const model = @import("../model/mod.zig");
const jinja = @import("jinja.zig");

pub const Origin = jinja.Origin;
pub const PromptSpan = jinja.PromptSpan;

pub const MAX_IMAGE_DECODED_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_TEMPLATE_FILE_BYTES: usize = 2 * 1024 * 1024;

pub const TemplateError = error{
    InvalidRole,
    UnsupportedImageUri,
    InvalidBase64Image,
    ImageTooLarge,
} || std.mem.Allocator.Error;

pub const ChatTemplateError = TemplateError || jinja.Error || error{
    MissingChatTemplate,
    InvalidTemplateConfig,
    UnsafeIncludePath,
} || std.Io.Dir.ReadFileAllocError;

pub const Role = enum {
    system,
    user,
    assistant,
    tool,

    pub fn parse(text: []const u8) TemplateError!Role {
        if (std.mem.eql(u8, text, "system") or std.mem.eql(u8, text, "developer")) return .system;
        if (std.mem.eql(u8, text, "user")) return .user;
        if (std.mem.eql(u8, text, "assistant")) return .assistant;
        if (std.mem.eql(u8, text, "tool") or std.mem.eql(u8, text, "function")) return .tool;
        return error.InvalidRole;
    }

    pub fn name(self: Role) []const u8 {
        return switch (self) {
            .system => "system",
            .user => "user",
            .assistant => "assistant",
            .tool => "tool",
        };
    }
};

pub const ContentPart = union(enum) {
    text: []const u8,
    image_url: []const u8,
};

pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments: []const u8 = "{}",
};

pub const ChatMessage = struct {
    role: Role,
    content: []const u8 = "",
    reasoning_content: ?[]const u8 = null,
    parts: []const ContentPart = &.{},
    tool_calls: []const ToolCall = &.{},
    tool_call_id: ?[]const u8 = null,
    name: ?[]const u8 = null,
};

pub const ToolDefinition = struct {
    name: []const u8,
    description: []const u8 = "",
    parameters_json: []const u8 = "{}",
    raw_json: ?[]const u8 = null,
};

pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    function: []const u8,
};

pub const ResponseFormat = enum {
    text,
    json_object,
};

/// Special token IDs detected dynamically from any Refract `Tokenizer` (`BpeTokenizer`,
/// `TableTokenizer`, or `ByteTokenizer`). Tags absent as single tokens return `null`
/// and seamlessly fall back to multi-token BPE encoding/decoding.
pub const SpecialTokenIds = struct {
    im_start: ?u32 = null,
    im_end: ?u32 = null,
    endoftext: ?u32 = null,
    eot_id: ?u32 = null,
    tool_call_open: ?u32 = null,
    tool_call_close: ?u32 = null,
    eos: ?u32 = null,

    pub fn detect(tok: *const model.Tokenizer) SpecialTokenIds {
        return .{
            .im_start = tok.lookupTokenId("<|im_start|>"),
            .im_end = tok.lookupTokenId("<|im_end|>"),
            .endoftext = tok.lookupTokenId("<|endoftext|>"),
            .eot_id = tok.lookupTokenId("<|eot_id|>"),
            .tool_call_open = tok.lookupTokenId("<tool_call>"),
            .tool_call_close = tok.lookupTokenId("</tool_call>"),
            .eos = tok.eosId(),
        };
    }

    /// Preferred turn-ending stop token ID for ChatML/Instruct models.
    pub fn primaryStopTokenId(self: SpecialTokenIds) ?u32 {
        return self.im_end orelse self.eot_id orelse self.eos orelse self.endoftext;
    }

    pub fn isStopTokenId(self: SpecialTokenIds, id: u32) bool {
        if (self.im_end) |s| if (id == s) return true;
        if (self.eot_id) |s| if (id == s) return true;
        if (self.endoftext) |s| if (id == s) return true;
        if (self.eos) |s| if (id == s) return true;
        return false;
    }
};

pub const FormattedPrompt = struct {
    text: []u8,
    spans: []PromptSpan = &.{},
    prompt_opened_think: bool = false,
    image_data_uris: [][]u8,

    pub fn deinit(self: *FormattedPrompt, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        if (self.spans.len > 0) allocator.free(self.spans);
        for (self.image_data_uris) |uri| allocator.free(uri);
        allocator.free(self.image_data_uris);
        self.text = &.{};
        self.spans = &.{};
        self.prompt_opened_think = false;
        self.image_data_uris = &.{};
    }
};

/// Compiled HuggingFace Jinja2 chat template with optional tokenizer special strings.
pub const ChatTemplate = struct {
    allocator: std.mem.Allocator,
    compiled: jinja.Template,
    bos_token: ?[]u8 = null,
    eos_token: ?[]u8 = null,

    pub fn compileSource(
        allocator: std.mem.Allocator,
        source: []const u8,
        bos_token: ?[]const u8,
        eos_token: ?[]const u8,
    ) ChatTemplateError!ChatTemplate {
        var compiled = try jinja.Template.compile(allocator, source, .{});
        errdefer compiled.deinit();

        const owned_bos = if (bos_token) |b| try allocator.dupe(u8, b) else null;
        errdefer if (owned_bos) |b| allocator.free(b);

        const owned_eos = if (eos_token) |e| try allocator.dupe(u8, e) else null;
        errdefer if (owned_eos) |e| allocator.free(e);

        return .{
            .allocator = allocator,
            .compiled = compiled,
            .bos_token = owned_bos,
            .eos_token = owned_eos,
        };
    }

    pub fn deinit(self: *ChatTemplate) void {
        self.compiled.deinit();
        if (self.bos_token) |b| self.allocator.free(b);
        if (self.eos_token) |e| self.allocator.free(e);
        self.bos_token = null;
        self.eos_token = null;
    }

    pub fn facts(self: *const ChatTemplate) *const jinja.Facts {
        return &self.compiled.facts;
    }

    /// Walks the compiled Jinja AST (never raw source, so comments cannot trigger false positives)
    /// to detect XML `<function=...>` tool-call templates such as Qwen3.8-27B / Qwen3.5.
    pub fn usesXmlToolCalls(self: *const ChatTemplate) bool {
        return astStmtsContainLiteral(self.compiled.stmts, "<function=");
    }

    /// Walks the compiled Jinja AST to detect multimodal chat templates (such as Qwen3.8-27B /
    /// Qwen3.5) that accept OpenAI list-typed `message.content` parts and render `<|image_pad|>`.
    pub fn supportsMultimodalContent(self: *const ChatTemplate) bool {
        return astStmtsContainLiteral(self.compiled.stmts, "<|image_pad|>") or
            astStmtsContainLiteral(self.compiled.stmts, "image_url");
    }

    /// Normalizes OpenAI `reasoning_effort` aliases (`none`/`minimal`/`medium`/`high`/`xhigh`)
    /// to the exact enum values accepted by this template (e.g. Qwen3.8 accepts `xhigh`/`medium`/`low`
    /// while Qwen4 accepts `off`/`low`/`high`).
    pub fn normalizeReasoningEffort(self: *const ChatTemplate, raw: []const u8) []const u8 {
        if (std.ascii.eqlIgnoreCase(raw, "none")) {
            if (astStmtsContainExactStrLit(self.compiled.stmts, "off")) return "off";
            if (astStmtsContainExactStrLit(self.compiled.stmts, "none")) return "none";
            if (astStmtsContainExactStrLit(self.compiled.stmts, "low")) return "low";
            return raw;
        }
        if (std.ascii.eqlIgnoreCase(raw, "minimal")) {
            if (astStmtsContainExactStrLit(self.compiled.stmts, "minimal")) return "minimal";
            if (astStmtsContainExactStrLit(self.compiled.stmts, "low")) return "low";
            return raw;
        }
        if (std.ascii.eqlIgnoreCase(raw, "medium")) {
            if (astStmtsContainExactStrLit(self.compiled.stmts, "medium")) return "medium";
            if (astStmtsContainExactStrLit(self.compiled.stmts, "high")) return "high";
            if (astStmtsContainExactStrLit(self.compiled.stmts, "xhigh")) return "xhigh";
            return raw;
        }
        if (std.ascii.eqlIgnoreCase(raw, "high")) {
            if (astStmtsContainExactStrLit(self.compiled.stmts, "high")) return "high";
            if (astStmtsContainExactStrLit(self.compiled.stmts, "xhigh")) return "xhigh";
            return raw;
        }
        if (std.ascii.eqlIgnoreCase(raw, "xhigh")) {
            if (astStmtsContainExactStrLit(self.compiled.stmts, "xhigh")) return "xhigh";
            if (astStmtsContainExactStrLit(self.compiled.stmts, "high")) return "high";
            return raw;
        }
        return raw;
    }

    /// Loads a chat template from an explicit `.jinja` file OR a JSON metadata file
    /// (`tokenizer_config.json` or HF model API JSON). Handles `transformers >= 5`
    /// `{% include 'chat_template.jinja' %}` pointer stubs by loading the sibling `.jinja`.
    pub fn loadFromFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        path: []const u8,
    ) ChatTemplateError!ChatTemplate {
        const bytes = try dir.readFileAlloc(io, path, allocator, .limited(MAX_TEMPLATE_FILE_BYTES));
        defer allocator.free(bytes);

        const parent_dir = std.fs.path.dirname(path);

        if (std.mem.endsWith(u8, path, ".json")) {
            return loadFromConfigJsonBytes(allocator, dir, io, bytes, parent_dir);
        }

        // Raw `.jinja` file: also harvest bos_token / eos_token from sibling `tokenizer_config.json` if present.
        var bos: ?[]u8 = null;
        defer if (bos) |b| allocator.free(b);
        var eos: ?[]u8 = null;
        defer if (eos) |e| allocator.free(e);

        const cfg_path = try joinOptionalDir(allocator, parent_dir, "tokenizer_config.json");
        defer allocator.free(cfg_path);
        if (dir.readFileAlloc(io, cfg_path, allocator, .limited(MAX_TEMPLATE_FILE_BYTES))) |cfg_bytes| {
            defer allocator.free(cfg_bytes);
            extractBosEosFromJson(allocator, cfg_bytes, &bos, &eos);
        } else |_| {}

        return compileSource(allocator, bytes, bos, eos);
    }

    /// Auto-discovers a chat template next to `tokenizer_path`:
    /// 1. Sibling `tokenizer_config.json` (embedded `chat_template` string, list-of-objects
    ///    `default` entry, or `{% include 'chat_template.jinja' %}` pointer stub).
    /// 2. Sibling `chat_template.jinja` (with `bos_token`/`eos_token` harvested if available).
    /// Returns `null` cleanly when no template files exist alongside the tokenizer.
    pub fn autoDiscoverForTokenizer(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        tokenizer_path: []const u8,
    ) ChatTemplateError!?ChatTemplate {
        const parent_dir = std.fs.path.dirname(tokenizer_path);

        // 1. Check sibling `tokenizer_config.json`.
        const cfg_path = try joinOptionalDir(allocator, parent_dir, "tokenizer_config.json");
        defer allocator.free(cfg_path);
        var bos: ?[]u8 = null;
        defer if (bos) |b| allocator.free(b);
        var eos: ?[]u8 = null;
        defer if (eos) |e| allocator.free(e);

        if (dir.readFileAlloc(io, cfg_path, allocator, .limited(MAX_TEMPLATE_FILE_BYTES))) |cfg_bytes| {
            defer allocator.free(cfg_bytes);
            if (loadFromConfigJsonBytes(allocator, dir, io, cfg_bytes, parent_dir)) |tmpl| {
                return tmpl;
            } else |err| switch (err) {
                error.MissingChatTemplate => {
                    extractBosEosFromJson(allocator, cfg_bytes, &bos, &eos);
                },
                else => return err,
            }
        } else |_| {}

        // 2. Check sibling `chat_template.jinja`.
        const jinja_path = try joinOptionalDir(allocator, parent_dir, "chat_template.jinja");
        defer allocator.free(jinja_path);
        if (dir.readFileAlloc(io, jinja_path, allocator, .limited(MAX_TEMPLATE_FILE_BYTES))) |jinja_bytes| {
            defer allocator.free(jinja_bytes);
            return try compileSource(allocator, jinja_bytes, bos, eos);
        } else |_| {}

        return null;
    }
};

pub const RenderChatOptions = struct {
    chat_template: ?*const ChatTemplate = null,
    enable_thinking: ?bool = null,
    reasoning_effort: ?[]const u8 = null,
    preserve_thinking: ?bool = null,
    add_generation_prompt: bool = true,
    now_utc_seconds: ?i64 = null,
    limits: jinja.Limits = .{},
    diagnostic: ?*jinja.Diagnostic = null,
};

fn joinOptionalDir(allocator: std.mem.Allocator, parent: ?[]const u8, filename: []const u8) std.mem.Allocator.Error![]u8 {
    if (parent) |p| {
        if (p.len > 0) return std.fmt.allocPrint(allocator, "{s}/{s}", .{ p, filename });
    }
    return allocator.dupe(u8, filename);
}

fn extractTokenString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .string => |s| s,
        .object => |sub| blk: {
            if (sub.get("content")) |c| {
                if (c == .string) break :blk c.string;
            }
            break :blk null;
        },
        else => null,
    };
}

fn extractBosEosFromJson(
    allocator: std.mem.Allocator,
    json_bytes: []const u8,
    out_bos: *?[]u8,
    out_eos: *?[]u8,
) void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const root = parsed.value.object;

    if (extractTokenString(root, "bos_token")) |b| {
        out_bos.* = allocator.dupe(u8, b) catch null;
    }
    if (extractTokenString(root, "eos_token")) |e| {
        out_eos.* = allocator.dupe(u8, e) catch null;
    }
    if (root.get("config")) |cfg_v| {
        if (cfg_v == .object) {
            if (cfg_v.object.get("tokenizer_config")) |tc_v| {
                if (tc_v == .object) {
                    if (out_bos.* == null) {
                        if (extractTokenString(tc_v.object, "bos_token")) |b| {
                            out_bos.* = allocator.dupe(u8, b) catch null;
                        }
                    }
                    if (out_eos.* == null) {
                        if (extractTokenString(tc_v.object, "eos_token")) |e| {
                            out_eos.* = allocator.dupe(u8, e) catch null;
                        }
                    }
                }
            }
        }
    }
}

/// Detects a `transformers >= 5` include-only pointer stub such as
/// `{% include 'chat_template.jinja' %}` and returns the safe relative filename.
pub fn detectIncludeStubFilename(src: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, src, " \t\r\n");
    if (trimmed.len < 6) return null;
    if (!std.mem.startsWith(u8, trimmed, "{%") or !std.mem.endsWith(u8, trimmed, "%}")) return null;

    var inner = trimmed[2 .. trimmed.len - 2];
    if (inner.len > 0 and (inner[0] == '-' or inner[0] == '+')) inner = inner[1..];
    if (inner.len > 0 and (inner[inner.len - 1] == '-' or inner[inner.len - 1] == '+')) inner = inner[0 .. inner.len - 1];
    inner = std.mem.trim(u8, inner, " \t\r\n");

    // Must be a single tag (no nested/subsequent delimiters).
    if (std.mem.indexOf(u8, inner, "%}") != null or std.mem.indexOf(u8, inner, "{%") != null) return null;
    if (!std.mem.startsWith(u8, inner, "include")) return null;
    var rest = inner["include".len..];
    if (rest.len == 0 or (rest[0] != ' ' and rest[0] != '\t')) return null;
    rest = std.mem.trim(u8, rest, " \t\r\n");
    if (rest.len < 3) return null;

    const quote = rest[0];
    if ((quote != '\'' and quote != '"') or rest[rest.len - 1] != quote) return null;
    const filename = rest[1 .. rest.len - 1];
    if (filename.len == 0) return null;
    // Reject path traversal or directory separators.
    if (std.mem.indexOfScalar(u8, filename, '/') != null or
        std.mem.indexOfScalar(u8, filename, '\\') != null or
        std.mem.indexOf(u8, filename, "..") != null or
        std.mem.indexOfScalar(u8, filename, quote) != null)
    {
        return null;
    }
    return filename;
}

fn loadFromConfigJsonBytes(
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    json_bytes: []const u8,
    parent_dir: ?[]const u8,
) ChatTemplateError!ChatTemplate {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidTemplateConfig;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidTemplateConfig;
    const root = parsed.value.object;

    var bos: ?[]const u8 = extractTokenString(root, "bos_token");
    var eos: ?[]const u8 = extractTokenString(root, "eos_token");

    var tmpl_src: ?[]const u8 = null;
    if (root.get("chat_template")) |ct_val| {
        switch (ct_val) {
            .string => |s| tmpl_src = s,
            .array => |arr| {
                // HuggingFace array-of-objects format: `[{"name": "default", "template": "..."}, ...]`.
                var fallback: ?[]const u8 = null;
                for (arr.items) |entry| {
                    if (entry != .object) continue;
                    const t_val = entry.object.get("template") orelse continue;
                    if (t_val != .string) continue;
                    if (fallback == null) fallback = t_val.string;
                    if (entry.object.get("name")) |n_val| {
                        if (n_val == .string and std.mem.eql(u8, n_val.string, "default")) {
                            tmpl_src = t_val.string;
                            break;
                        }
                    }
                }
                if (tmpl_src == null) tmpl_src = fallback;
            },
            .null => {},
            else => return error.InvalidTemplateConfig,
        }
    }

    // Also support HuggingFace API JSON shape (`config.chat_template_jinja` + `config.tokenizer_config`).
    if (tmpl_src == null) {
        if (root.get("config")) |cfg_v| {
            if (cfg_v == .object) {
                if (cfg_v.object.get("chat_template_jinja")) |j_val| {
                    if (j_val == .string) tmpl_src = j_val.string;
                }
                if (cfg_v.object.get("tokenizer_config")) |tc_v| {
                    if (tc_v == .object) {
                        if (bos == null) bos = extractTokenString(tc_v.object, "bos_token");
                        if (eos == null) eos = extractTokenString(tc_v.object, "eos_token");
                    }
                }
            }
        }
    }

    const raw_src = tmpl_src orelse return error.MissingChatTemplate;

    if (detectIncludeStubFilename(raw_src)) |sidecar_name| {
        const sidecar_path = try joinOptionalDir(allocator, parent_dir, sidecar_name);
        defer allocator.free(sidecar_path);
        const sidecar_bytes = try dir.readFileAlloc(io, sidecar_path, allocator, .limited(MAX_TEMPLATE_FILE_BYTES));
        defer allocator.free(sidecar_bytes);
        return ChatTemplate.compileSource(allocator, sidecar_bytes, bos, eos);
    }

    return ChatTemplate.compileSource(allocator, raw_src, bos, eos);
}

/// Returns true iff `text` ends with an unclosed reasoning opener (`<think>`, `<think:...>`,
/// or Gemma `<|channel>thought`) followed only by optional whitespace.
/// Never triggers on openers appearing earlier inside user messages or prior assistant turns.
pub fn detectPromptOpenedThink(text: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, text, " \t\r\n");
    if (trimmed.len == 0) return false;
    if (std.mem.endsWith(u8, trimmed, "</think>") or std.mem.endsWith(u8, trimmed, "<channel|>")) {
        return false;
    }
    if (std.mem.endsWith(u8, trimmed, "<think>")) return true;
    if (std.mem.endsWith(u8, trimmed, "<|channel>thought")) return true;
    // Suffixed `<think:...>` opener at tail (reject `\n`, `\r`, `<`, `>` inside suffix).
    if (trimmed[trimmed.len - 1] == '>') {
        if (std.mem.lastIndexOf(u8, trimmed, "<think:")) |open_idx| {
            const suffix = trimmed[open_idx + "<think:".len .. trimmed.len - 1];
            if (suffix.len > 0 and std.mem.indexOfAny(u8, suffix, "\r\n<>") == null) {
                return true;
            }
        }
    }
    return false;
}

/// Span-aware variant of `detectPromptOpenedThink` that inspects ONLY the trailing
/// `.template` suffix of `text`, guaranteeing that untrusted user/tool or prior
/// assistant content ending with `<think>` can never trigger `prompt_opened_think`.
pub fn detectPromptOpenedThinkWithSpans(text: []const u8, spans: []const PromptSpan) bool {
    if (spans.len == 0) return detectPromptOpenedThink(text);
    var tail_start: usize = text.len;
    var i: usize = spans.len;
    while (i > 0) {
        i -= 1;
        const sp = spans[i];
        if (sp.len == 0) continue;
        if (sp.origin != .template) break;
        if (sp.start + sp.len != tail_start) break;
        tail_start = sp.start;
    }
    if (tail_start >= text.len) return false;
    return detectPromptOpenedThink(text[tail_start..]);
}

fn toolCallOrderKey(tool_calls: []const ToolCall, tool_call_id: ?[]const u8) usize {
    const tid = tool_call_id orelse return std.math.maxInt(usize);
    if (tid.len == 0) return std.math.maxInt(usize);
    for (tool_calls, 0..) |tc, idx| {
        if (tc.id.len > 0 and std.mem.eql(u8, tc.id, tid)) return idx;
    }
    return std.math.maxInt(usize);
}

/// Reorders consecutive runs of `>= 2` `role: "tool"` messages immediately following an
/// assistant turn with `>= 2` `tool_calls` so tool responses match the assistant's `tool_calls`
/// order by `tool_call_id` (stable sort; single-tool turns and unmatched IDs stay untouched).
pub fn normalizeToolResultOrder(
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
) std.mem.Allocator.Error![]ChatMessage {
    const ordered = try allocator.dupe(ChatMessage, messages);
    var i: usize = 0;
    while (i < ordered.len) {
        if (ordered[i].role != .tool) {
            i += 1;
            continue;
        }
        const run_start = i;
        while (i < ordered.len and ordered[i].role == .tool) : (i += 1) {}
        const run_end = i;
        if (run_end - run_start < 2 or run_start == 0) continue;

        const prev = ordered[run_start - 1];
        if (prev.role != .assistant or prev.tool_calls.len < 2) continue;

        // Stable insertion sort over the consecutive tool-result run.
        var j: usize = run_start + 1;
        while (j < run_end) : (j += 1) {
            const cur = ordered[j];
            const cur_key = toolCallOrderKey(prev.tool_calls, cur.tool_call_id);
            var k = j;
            while (k > run_start) {
                const prev_key = toolCallOrderKey(prev.tool_calls, ordered[k - 1].tool_call_id);
                if (prev_key <= cur_key) break;
                ordered[k] = ordered[k - 1];
                k -= 1;
            }
            ordered[k] = cur;
        }
    }
    return ordered;
}

/// Renders OpenAI-compatible chat messages using a compiled HuggingFace `ChatTemplate` when
/// provided (falling back cleanly to `formatChatPrompt` otherwise).
/// - Extracts multimodal base64 `image_url` data URIs from user message parts.
/// - Preserves byte-origin provenance (`PromptSpan`) so untrusted user/tool content cannot
///   activate special control tokens during tokenization.
/// - Reorders consecutive out-of-order `role: "tool"` responses to match the preceding
///   assistant `tool_calls` order by `tool_call_id`.
/// - If a template raises `TemplateRaised` on leading `system` turns (e.g., Mistral v0.3),
///   retries once folding leading system content into the first `user` turn.
pub fn renderChatPrompt(
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
    tools: []const ToolDefinition,
    tool_choice: ToolChoice,
    opts: RenderChatOptions,
) ChatTemplateError!FormattedPrompt {
    const tmpl = opts.chat_template orelse {
        return formatChatPrompt(allocator, messages, tools, tool_choice, opts.add_generation_prompt);
    };

    const ordered_messages = try normalizeToolResultOrder(allocator, messages);
    defer allocator.free(ordered_messages);

    // Extract image URIs in encounter order.
    var images: std.ArrayList([]u8) = .empty;
    errdefer {
        for (images.items) |uri| allocator.free(uri);
        images.deinit(allocator);
    }
    for (ordered_messages) |msg| {
        if (msg.role == .user) {
            for (msg.parts) |part| {
                if (part == .image_url) {
                    try images.append(allocator, try allocator.dupe(u8, part.image_url));
                }
            }
        }
    }

    var rendered = renderTemplateOnce(allocator, tmpl, ordered_messages, tools, opts) catch |err| blk: {
        if (err == error.TemplateRaised and canFoldLeadingSystem(ordered_messages)) {
            if (opts.diagnostic) |diag| diag.deinit(allocator);
            break :blk try renderWithFoldedSystem(allocator, tmpl, ordered_messages, tools, opts);
        }
        return err;
    };
    errdefer rendered.deinit(allocator);

    const opened_think = detectPromptOpenedThinkWithSpans(rendered.text, rendered.spans);
    const owned_images = try images.toOwnedSlice(allocator);

    return .{
        .text = rendered.text,
        .spans = rendered.spans,
        .prompt_opened_think = opened_think,
        .image_data_uris = owned_images,
    };
}

fn canFoldLeadingSystem(messages: []const ChatMessage) bool {
    if (messages.len < 2 or messages[0].role != .system) return false;
    var i: usize = 0;
    while (i < messages.len and messages[i].role == .system) : (i += 1) {}
    return i < messages.len and messages[i].role == .user;
}

fn renderWithFoldedSystem(
    allocator: std.mem.Allocator,
    tmpl: *const ChatTemplate,
    messages: []const ChatMessage,
    tools: []const ToolDefinition,
    opts: RenderChatOptions,
) ChatTemplateError!jinja.RenderResult {
    var sys_end: usize = 0;
    while (sys_end < messages.len and messages[sys_end].role == .system) : (sys_end += 1) {}

    var folded_text: std.ArrayList(u8) = .empty;
    defer folded_text.deinit(allocator);
    for (messages[0..sys_end], 0..) |m, idx| {
        if (idx > 0) try folded_text.append(allocator, '\n');
        try appendMessageText(allocator, &folded_text, m);
    }
    const first_user = messages[sys_end];
    const keep_mm_parts = first_user.parts.len > 0 and hasImagePart(first_user.parts) and tmpl.supportsMultimodalContent();

    var combined_parts: std.ArrayList(ContentPart) = .empty;
    defer combined_parts.deinit(allocator);

    if (keep_mm_parts) {
        if (folded_text.items.len > 0) {
            try folded_text.appendSlice(allocator, "\n\n");
            try combined_parts.append(allocator, .{ .text = folded_text.items });
        }
        if (first_user.content.len > 0) {
            try combined_parts.append(allocator, .{ .text = first_user.content });
        }
        try combined_parts.appendSlice(allocator, first_user.parts);
    } else {
        if (folded_text.items.len > 0) {
            try folded_text.appendSlice(allocator, "\n\n");
        }
        try appendMessageText(allocator, &folded_text, first_user);
    }

    const remaining = messages.len - sys_end;
    const adjusted = try allocator.alloc(ChatMessage, remaining);
    defer allocator.free(adjusted);
    adjusted[0] = .{
        .role = .user,
        .content = if (keep_mm_parts) "" else folded_text.items,
        .reasoning_content = first_user.reasoning_content,
        .parts = if (keep_mm_parts) combined_parts.items else &.{},
        .tool_calls = first_user.tool_calls,
        .tool_call_id = first_user.tool_call_id,
        .name = first_user.name,
    };
    for (messages[sys_end + 1 ..], 1..) |m, dst| {
        adjusted[dst] = m;
    }
    return renderTemplateOnce(allocator, tmpl, adjusted, tools, opts);
}

fn hasImagePart(parts: []const ContentPart) bool {
    for (parts) |part| {
        if (part == .image_url) return true;
    }
    return false;
}

fn appendMessageText(allocator: std.mem.Allocator, out: *std.ArrayList(u8), msg: ChatMessage) std.mem.Allocator.Error!void {
    if (msg.parts.len > 0) {
        var wrote = false;
        if (msg.content.len > 0) {
            try out.appendSlice(allocator, msg.content);
            wrote = true;
        }
        for (msg.parts) |part| {
            if (part == .text and part.text.len > 0) {
                if (wrote) try out.append(allocator, '\n');
                try out.appendSlice(allocator, part.text);
                wrote = true;
            }
        }
    } else {
        try out.appendSlice(allocator, msg.content);
    }
}

fn renderTemplateOnce(
    allocator: std.mem.Allocator,
    tmpl: *const ChatTemplate,
    messages: []const ChatMessage,
    tools: []const ToolDefinition,
    opts: RenderChatOptions,
) ChatTemplateError!jinja.RenderResult {
    var ctx_arena = std.heap.ArenaAllocator.init(allocator);
    defer ctx_arena.deinit();
    const ca = ctx_arena.allocator();

    var ctx = jinja.JDict{};

    // Build `messages` list with strict byte-origin provenance tags.
    const msg_list = try ca.create(jinja.JList);
    msg_list.* = .{};
    for (messages) |msg| {
        const md = try ca.create(jinja.JDict);
        md.* = .{};
        const msg_origin: Origin = if (msg.role == .assistant) .assistant else .input;

        try md.putStr(ca, "role", .{ .string = jinja.JString.fromLiteral(msg.role.name()) });

        if (msg.parts.len > 0 and hasImagePart(msg.parts) and tmpl.supportsMultimodalContent()) {
            const part_list = try ca.create(jinja.JList);
            part_list.* = .{};
            if (msg.content.len > 0) {
                const td = try ca.create(jinja.JDict);
                td.* = .{};
                try td.putStr(ca, "type", .{ .string = jinja.JString.fromLiteral("text") });
                try td.putStr(ca, "text", .{ .string = jinja.JString.fromOrigin(msg.content, msg_origin) });
                try part_list.items.append(ca, .{ .dict = td });
            }
            for (msg.parts) |part| {
                switch (part) {
                    .text => |t| {
                        const td = try ca.create(jinja.JDict);
                        td.* = .{};
                        try td.putStr(ca, "type", .{ .string = jinja.JString.fromLiteral("text") });
                        try td.putStr(ca, "text", .{ .string = jinja.JString.fromOrigin(t, msg_origin) });
                        try part_list.items.append(ca, .{ .dict = td });
                    },
                    .image_url => |uri| {
                        const id = try ca.create(jinja.JDict);
                        id.* = .{};
                        try id.putStr(ca, "type", .{ .string = jinja.JString.fromLiteral("image_url") });
                        const url_dict = try ca.create(jinja.JDict);
                        url_dict.* = .{};
                        try url_dict.putStr(ca, "url", .{ .string = jinja.JString.fromOrigin(uri, msg_origin) });
                        try id.putStr(ca, "image_url", .{ .dict = url_dict });
                        try part_list.items.append(ca, .{ .dict = id });
                    },
                }
            }
            try md.putStr(ca, "content", .{ .list = part_list });
        } else {
            var content_buf: std.ArrayList(u8) = .empty;
            try appendMessageText(ca, &content_buf, msg);
            try md.putStr(ca, "content", .{ .string = jinja.JString.fromOrigin(content_buf.items, msg_origin) });
        }

        if (msg.reasoning_content) |rc| {
            try md.putStr(ca, "reasoning_content", .{ .string = jinja.JString.fromOrigin(rc, msg_origin) });
        }
        if (msg.name) |n| {
            try md.putStr(ca, "name", .{ .string = jinja.JString.fromOrigin(n, msg_origin) });
        }
        if (msg.tool_call_id) |tid| {
            try md.putStr(ca, "tool_call_id", .{ .string = jinja.JString.fromOrigin(tid, msg_origin) });
        }
        if (msg.tool_calls.len > 0) {
            const tc_list = try ca.create(jinja.JList);
            tc_list.* = .{};
            for (msg.tool_calls) |tc| {
                const tc_dict = try ca.create(jinja.JDict);
                tc_dict.* = .{};
                try tc_dict.putStr(ca, "id", .{ .string = jinja.JString.fromOrigin(tc.id, .assistant) });
                try tc_dict.putStr(ca, "type", .{ .string = jinja.JString.fromLiteral("function") });

                const fn_dict = try ca.create(jinja.JDict);
                fn_dict.* = .{};
                try fn_dict.putStr(ca, "name", .{ .string = jinja.JString.fromOrigin(tc.name, .assistant) });

                const trimmed_args = std.mem.trim(u8, tc.arguments, " \t\r\n");
                if (trimmed_args.len > 0) {
                    // `std.json.ObjectMap` (`StringArrayHashMap`) + `jinja.JDict` preserve exact JSON key order
                    // so multi-turn tool-call prefixes remain 100% KV-cache-hot.
                    if (std.json.parseFromSlice(std.json.Value, ca, trimmed_args, .{ .duplicate_field_behavior = .use_last })) |parsed_args| {
                        const jv = try jinja.valueFromJson(ca, parsed_args.value, .assistant);
                        try fn_dict.putStr(ca, "arguments", jv);
                    } else |_| {
                        try fn_dict.putStr(ca, "arguments", .{ .string = jinja.JString.fromOrigin(tc.arguments, .assistant) });
                    }
                } else {
                    const empty_d = try ca.create(jinja.JDict);
                    empty_d.* = .{};
                    try fn_dict.putStr(ca, "arguments", .{ .dict = empty_d });
                }

                try tc_dict.putStr(ca, "function", .{ .dict = fn_dict });
                try tc_list.items.append(ca, .{ .dict = tc_dict });
            }
            try md.putStr(ca, "tool_calls", .{ .list = tc_list });
        }

        try msg_list.items.append(ca, .{ .dict = md });
    }
    try ctx.putStr(ca, "messages", .{ .list = msg_list });

    // Build `tools` list (when provided).
    if (tools.len > 0) {
        const tool_list = try ca.create(jinja.JList);
        tool_list.* = .{};
        for (tools) |tool| {
            if (tool.raw_json) |raw| {
                const trimmed_raw = std.mem.trim(u8, raw, " \t\r\n");
                if (trimmed_raw.len > 0) {
                    if (std.json.parseFromSlice(std.json.Value, ca, trimmed_raw, .{})) |parsed_raw| {
                        try tool_list.items.append(ca, try jinja.valueFromJson(ca, parsed_raw.value, .input));
                        continue;
                    } else |_| {}
                }
            }

            const td = try ca.create(jinja.JDict);
            td.* = .{};
            try td.putStr(ca, "type", .{ .string = jinja.JString.fromLiteral("function") });

            const fd = try ca.create(jinja.JDict);
            fd.* = .{};
            try fd.putStr(ca, "name", .{ .string = jinja.JString.fromOrigin(tool.name, .input) });
            try fd.putStr(ca, "description", .{ .string = jinja.JString.fromOrigin(tool.description, .input) });

            const trimmed_p = std.mem.trim(u8, tool.parameters_json, " \t\r\n");
            if (trimmed_p.len > 0) {
                if (std.json.parseFromSlice(std.json.Value, ca, trimmed_p, .{})) |parsed_p| {
                    try fd.putStr(ca, "parameters", try jinja.valueFromJson(ca, parsed_p.value, .input));
                } else |_| {
                    const empty_d = try ca.create(jinja.JDict);
                    empty_d.* = .{};
                    try fd.putStr(ca, "parameters", .{ .dict = empty_d });
                }
            } else {
                const empty_d = try ca.create(jinja.JDict);
                empty_d.* = .{};
                try fd.putStr(ca, "parameters", .{ .dict = empty_d });
            }

            try td.putStr(ca, "function", .{ .dict = fd });
            try tool_list.items.append(ca, .{ .dict = td });
        }
        try ctx.putStr(ca, "tools", .{ .list = tool_list });
    }

    try ctx.putStr(ca, "add_generation_prompt", .{ .bool_val = opts.add_generation_prompt });
    if (tmpl.bos_token) |b| try ctx.putStr(ca, "bos_token", .{ .string = jinja.JString.fromLiteral(b) });
    if (tmpl.eos_token) |e| try ctx.putStr(ca, "eos_token", .{ .string = jinja.JString.fromLiteral(e) });
    if (opts.enable_thinking) |et| try ctx.putStr(ca, "enable_thinking", .{ .bool_val = et });
    if (opts.reasoning_effort) |re| {
        const eff = tmpl.normalizeReasoningEffort(re);
        try ctx.putStr(ca, "reasoning_effort", .{ .string = jinja.JString.fromOrigin(eff, .input) });
    }
    if (opts.preserve_thinking) |pt| try ctx.putStr(ca, "preserve_thinking", .{ .bool_val = pt });

    return tmpl.compiled.render(allocator, &ctx, .{
        .limits = opts.limits,
        .now_utc_seconds = opts.now_utc_seconds,
        .diagnostic = opts.diagnostic,
    });
}

/// Appends `s` escaped as a JSON string literal (including surrounding double quotes).
/// Uses `@Vector(16, u8)` chunk scanning to bulk-copy clean ASCII/UTF-8 runs without per-byte bounds checks.
pub fn appendJsonQuotedString(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    s: []const u8,
) std.mem.Allocator.Error!void {
    try out.ensureUnusedCapacity(allocator, s.len + 2);
    out.appendAssumeCapacity('"');

    const V16 = @Vector(16, u8);
    const v_space: V16 = @splat(0x20);
    const v_quote: V16 = @splat('"');
    const v_bslash: V16 = @splat('\\');

    var i: usize = 0;
    var run_start: usize = 0;
    while (i + 16 <= s.len) {
        const chunk: V16 = s[i..][0..16].*;
        const needs_esc = (chunk < v_space) | (chunk == v_quote) | (chunk == v_bslash);
        const mask: u16 = @bitCast(needs_esc);
        if (mask == 0) {
            i += 16;
            continue;
        }
        const first: usize = @ctz(mask);
        i += first;
        if (i > run_start) {
            try out.appendSlice(allocator, s[run_start..i]);
        }
        try appendJsonEscapedByte(out, allocator, s[i]);
        i += 1;
        run_start = i;
    }
    while (i < s.len) : (i += 1) {
        const b = s[i];
        if (b < 0x20 or b == '"' or b == '\\') {
            if (i > run_start) {
                try out.appendSlice(allocator, s[run_start..i]);
            }
            try appendJsonEscapedByte(out, allocator, b);
            run_start = i + 1;
        }
    }
    if (s.len > run_start) {
        try out.appendSlice(allocator, s[run_start..s.len]);
    }
    try out.append(allocator, '"');
}

fn appendJsonEscapedByte(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    b: u8,
) std.mem.Allocator.Error!void {
    switch (b) {
        '"' => try out.appendSlice(allocator, "\\\""),
        '\\' => try out.appendSlice(allocator, "\\\\"),
        '\x08' => try out.appendSlice(allocator, "\\b"),
        '\x0c' => try out.appendSlice(allocator, "\\f"),
        '\n' => try out.appendSlice(allocator, "\\n"),
        '\r' => try out.appendSlice(allocator, "\\r"),
        '\t' => try out.appendSlice(allocator, "\\t"),
        else => {
            const hex = "0123456789abcdef";
            const esc = [6]u8{ '\\', 'u', '0', '0', hex[(b >> 4) & 0x0f], hex[b & 0x0f] };
            try out.appendSlice(allocator, &esc);
        },
    }
}

const SpanBuilder = struct {
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    spans: *std.ArrayList(PromptSpan),

    fn appendSlice(self: *SpanBuilder, s: []const u8, origin: Origin) std.mem.Allocator.Error!void {
        if (s.len == 0) return;
        const start = self.out.items.len;
        try self.out.appendSlice(self.allocator, s);
        if (self.spans.items.len > 0) {
            const last = &self.spans.items[self.spans.items.len - 1];
            if (last.origin == origin and last.start + last.len == start) {
                last.len += s.len;
                return;
            }
        }
        try self.spans.append(self.allocator, .{ .start = start, .len = s.len, .origin = origin });
    }

    fn appendByte(self: *SpanBuilder, b: u8, origin: Origin) std.mem.Allocator.Error!void {
        try self.appendSlice(&.{b}, origin);
    }

    fn appendJsonQuoted(self: *SpanBuilder, s: []const u8, origin: Origin) std.mem.Allocator.Error!void {
        const start = self.out.items.len;
        try appendJsonQuotedString(self.out, self.allocator, s);
        const added = self.out.items.len - start;
        if (added == 0) return;
        if (self.spans.items.len > 0) {
            const last = &self.spans.items[self.spans.items.len - 1];
            if (last.origin == origin and last.start + last.len == start) {
                last.len += added;
                return;
            }
        }
        try self.spans.append(self.allocator, .{ .start = start, .len = added, .origin = origin });
    }
};

fn appendToolPromptBlock(
    sb: *SpanBuilder,
    tools: []const ToolDefinition,
) std.mem.Allocator.Error!void {
    if (tools.len == 0) return;

    try sb.appendSlice("You have access to the following tools:\n", .template);
    for (tools) |tool| {
        if (tool.raw_json) |raw| {
            const trimmed_raw = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed_raw.len > 0) {
                try sb.appendSlice(trimmed_raw, .input);
                try sb.appendByte('\n', .template);
                continue;
            }
        }
        try sb.appendSlice("{\"type\":\"function\",\"function\":{\"name\":", .template);
        try sb.appendJsonQuoted(tool.name, .input);
        try sb.appendSlice(",\"description\":", .template);
        try sb.appendJsonQuoted(tool.description, .input);
        try sb.appendSlice(",\"parameters\":", .template);
        const params = std.mem.trim(u8, tool.parameters_json, " \t\r\n");
        try sb.appendSlice(if (params.len > 0) params else "{}", .input);
        try sb.appendSlice("}}\n", .template);
    }
    try sb.appendSlice(
        "To call a tool, reply with a JSON object inside XML tags:\n" ++
            "<tool_call>\n" ++
            "{\"name\": \"<function_name>\", \"arguments\": {<arguments>}}\n" ++
            "</tool_call>",
        .template,
    );
}

/// Formats OpenAI-compatible chat messages + optional tools into ChatML / SmolLM2-Instruct /
/// SmolLM3-Instruct format (`<|im_start|>role\n...<|im_end|>\n`) and extracts any base64
/// `image_url` data URIs in encounter order for multimodal vision prefill.
/// Keeps the system + tool schema prefix byte-identical across `tool_choice` transitions
/// (`required` -> `auto` / `none`) to maximize coarse prefix-cache hits in multi-turn tool loops.
pub fn formatChatPrompt(
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
    tools: []const ToolDefinition,
    tool_choice: ToolChoice,
    add_generation_prompt: bool,
) TemplateError!FormattedPrompt {
    _ = tool_choice;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var spans: std.ArrayList(PromptSpan) = .empty;
    errdefer spans.deinit(allocator);

    var sb = SpanBuilder{
        .allocator = allocator,
        .out = &out,
        .spans = &spans,
    };

    var images: std.ArrayList([]u8) = .empty;
    errdefer {
        for (images.items) |uri| allocator.free(uri);
        images.deinit(allocator);
    }

    const ordered_messages = try normalizeToolResultOrder(allocator, messages);
    defer allocator.free(ordered_messages);

    const inject_tools = tools.len > 0;
    var start_idx: usize = 0;

    // Merge leading system message(s) with injected tool definitions into a single system block.
    if (ordered_messages.len > 0 and ordered_messages[0].role == .system) {
        try sb.appendSlice("<|im_start|>system\n", .template);
        var first_sys = true;
        while (start_idx < ordered_messages.len and ordered_messages[start_idx].role == .system) : (start_idx += 1) {
            const msg = ordered_messages[start_idx];
            if (!first_sys) try sb.appendByte('\n', .template);
            first_sys = false;
            try sb.appendSlice(msg.content, .input);
            for (msg.parts) |part| {
                if (part == .text) try sb.appendSlice(part.text, .input);
            }
        }
        if (inject_tools) {
            try sb.appendSlice("\n\n", .template);
            try appendToolPromptBlock(&sb, tools);
        }
        try sb.appendSlice("<|im_end|>\n", .template);
    } else if (inject_tools) {
        try sb.appendSlice("<|im_start|>system\n", .template);
        try appendToolPromptBlock(&sb, tools);
        try sb.appendSlice("<|im_end|>\n", .template);
    }

    for (ordered_messages[start_idx..]) |msg| {
        try sb.appendSlice("<|im_start|>", .template);
        try sb.appendSlice(msg.role.name(), .template);
        try sb.appendByte('\n', .template);

        switch (msg.role) {
            .system => {
                try sb.appendSlice(msg.content, .input);
                for (msg.parts) |part| {
                    if (part == .text) try sb.appendSlice(part.text, .input);
                }
            },
            .user => {
                if (msg.parts.len > 0) {
                    var wrote_text = false;
                    for (msg.parts) |part| {
                        switch (part) {
                            .text => |t| {
                                if (wrote_text and t.len > 0) try sb.appendByte('\n', .template);
                                try sb.appendSlice(t, .input);
                                if (t.len > 0) wrote_text = true;
                            },
                            .image_url => |uri| {
                                const dup = try allocator.dupe(u8, uri);
                                errdefer allocator.free(dup);
                                try images.append(allocator, dup);
                            },
                        }
                    }
                } else {
                    try sb.appendSlice(msg.content, .input);
                }
            },
            .assistant => {
                var wrote_any = false;
                if (msg.content.len > 0) {
                    try sb.appendSlice(msg.content, .assistant);
                    wrote_any = true;
                }
                for (msg.parts) |part| {
                    if (part == .text and part.text.len > 0) {
                        if (wrote_any) try sb.appendByte('\n', .template);
                        try sb.appendSlice(part.text, .assistant);
                        wrote_any = true;
                    }
                }
                for (msg.tool_calls) |tc| {
                    if (wrote_any) try sb.appendByte('\n', .template);
                    try sb.appendSlice("<tool_call>\n{\"name\": ", .template);
                    try sb.appendJsonQuoted(tc.name, .assistant);
                    try sb.appendSlice(", \"arguments\": ", .template);
                    const args = std.mem.trim(u8, tc.arguments, " \t\r\n");
                    if (args.len > 0 and (args[0] == '{' or args[0] == '[')) {
                        try sb.appendSlice(args, .assistant);
                    } else if (args.len > 0) {
                        try sb.appendJsonQuoted(args, .assistant);
                    } else {
                        try sb.appendSlice("{}", .template);
                    }
                    try sb.appendSlice("}\n</tool_call>", .template);
                    wrote_any = true;
                }
            },
            .tool => {
                try sb.appendSlice("<tool_response>\n", .template);
                if (msg.parts.len > 0) {
                    for (msg.parts) |part| {
                        if (part == .text) try sb.appendSlice(part.text, .input);
                    }
                } else {
                    try sb.appendSlice(msg.content, .input);
                }
                try sb.appendSlice("\n</tool_response>", .template);
            },
        }

        try sb.appendSlice("<|im_end|>\n", .template);
    }

    if (add_generation_prompt) {
        try sb.appendSlice("<|im_start|>assistant\n", .template);
    }

    const opened_think = detectPromptOpenedThinkWithSpans(out.items, spans.items);
    const owned_text = try out.toOwnedSlice(allocator);
    errdefer allocator.free(owned_text);
    const owned_spans = try spans.toOwnedSlice(allocator);
    errdefer allocator.free(owned_spans);

    return .{
        .text = owned_text,
        .spans = owned_spans,
        .prompt_opened_think = opened_think,
        .image_data_uris = try images.toOwnedSlice(allocator),
    };
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Decodes an OpenAI `image_url` base64 data URI (`data:image/png;base64,...`,
/// `data:image/jpeg;base64,...`, etc.) strictly in memory. Rejects external URLs
/// (`http://`, `https://`, `file://`) to keep the local server strictly offline.
pub fn decodeBase64DataUri(allocator: std.mem.Allocator, data_uri: []const u8) TemplateError![]u8 {
    const trimmed = std.mem.trim(u8, data_uri, " \t\r\n");
    if (trimmed.len < 20) return error.UnsupportedImageUri;
    if (!std.ascii.startsWithIgnoreCase(trimmed, "data:image/")) {
        return error.UnsupportedImageUri;
    }
    const comma_idx = std.mem.indexOfScalar(u8, trimmed, ',') orelse return error.UnsupportedImageUri;
    const header = trimmed[0..comma_idx];
    if (!containsAsciiIgnoreCase(header, ";base64")) {
        return error.UnsupportedImageUri;
    }

    const raw_b64 = trimmed[comma_idx + 1 ..];
    if (raw_b64.len == 0) return error.InvalidBase64Image;

    // Strip any embedded ASCII whitespace before decoding.
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);
    try clean.ensureTotalCapacity(allocator, raw_b64.len);
    for (raw_b64) |ch| {
        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') continue;
        clean.appendAssumeCapacity(ch);
    }
    if (clean.items.len == 0) return error.InvalidBase64Image;

    const decoder = std.base64.standard.Decoder;
    const decoded_len = decoder.calcSizeForSlice(clean.items) catch return error.InvalidBase64Image;
    if (decoded_len == 0) return error.InvalidBase64Image;
    if (decoded_len > MAX_IMAGE_DECODED_BYTES) return error.ImageTooLarge;

    const decoded = try allocator.alloc(u8, decoded_len);
    errdefer allocator.free(decoded);
    decoder.decode(decoded, clean.items) catch return error.InvalidBase64Image;
    return decoded;
}

fn astStmtsContainLiteral(stmts: []const jinja.Stmt, needle: []const u8) bool {
    for (stmts) |st| {
        switch (st.node) {
            .text => |txt| {
                if (std.mem.indexOf(u8, txt, needle) != null) return true;
            },
            .output => |e| {
                if (astExprContainsLiteral(e, needle)) return true;
            },
            .if_stmt => |ifs| {
                for (ifs.branches) |br| {
                    if (astExprContainsLiteral(br.cond, needle) or astStmtsContainLiteral(br.body, needle)) return true;
                }
                if (astStmtsContainLiteral(ifs.else_body, needle)) return true;
            },
            .for_stmt => |fs| {
                if (astExprContainsLiteral(fs.iter, needle)) return true;
                if (fs.filter_cond) |fc| if (astExprContainsLiteral(fc, needle)) return true;
                if (astStmtsContainLiteral(fs.body, needle) or astStmtsContainLiteral(fs.else_body, needle)) return true;
            },
            .set_assign => |sa| {
                if (astExprContainsLiteral(sa.value, needle)) return true;
            },
            .set_block => |sb| {
                if (astStmtsContainLiteral(sb.body, needle)) return true;
            },
            .macro_stmt => |m| {
                if (astStmtsContainLiteral(m.body, needle)) return true;
            },
            .call_stmt => |c| {
                if (astExprContainsLiteral(c.callee, needle) or astStmtsContainLiteral(c.body, needle)) return true;
            },
            .filter_stmt => |f| {
                if (astStmtsContainLiteral(f.body, needle)) return true;
            },
            .generation_stmt => |body| {
                if (astStmtsContainLiteral(body, needle)) return true;
            },
            .break_stmt, .continue_stmt => {},
        }
    }
    return false;
}

fn astExprContainsLiteral(expr: *const jinja.Expr, needle: []const u8) bool {
    return switch (expr.node) {
        .str_lit => |s| std.mem.indexOf(u8, s, needle) != null,
        .list, .tuple => |items| blk: {
            for (items) |it| if (astExprContainsLiteral(it, needle)) break :blk true;
            break :blk false;
        },
        .dict => |pairs| blk: {
            for (pairs) |p| {
                if (astExprContainsLiteral(p.key, needle) or astExprContainsLiteral(p.value, needle)) break :blk true;
            }
            break :blk false;
        },
        .unary => |u| astExprContainsLiteral(u.operand, needle),
        .binary => |b| astExprContainsLiteral(b.lhs, needle) or astExprContainsLiteral(b.rhs, needle),
        .compare => |c| blk: {
            if (astExprContainsLiteral(c.first, needle)) break :blk true;
            for (c.terms) |t| if (astExprContainsLiteral(t.rhs, needle)) break :blk true;
            break :blk false;
        },
        .ternary => |t| astExprContainsLiteral(t.true_expr, needle) or
            astExprContainsLiteral(t.cond, needle) or
            (if (t.false_expr) |fe| astExprContainsLiteral(fe, needle) else false),
        .getattr => |g| astExprContainsLiteral(g.obj, needle),
        .subscript => |s| astExprContainsLiteral(s.obj, needle) or astExprContainsLiteral(s.key, needle),
        .slice => |s| astExprContainsLiteral(s.obj, needle),
        .call => |c| blk: {
            if (astExprContainsLiteral(c.callee, needle)) break :blk true;
            for (c.args) |a| {
                switch (a) {
                    .positional => |e| if (astExprContainsLiteral(e, needle)) break :blk true,
                    .star => |e| if (astExprContainsLiteral(e, needle)) break :blk true,
                    .keyword => |kw| if (astExprContainsLiteral(kw.value, needle)) break :blk true,
                    .double_star => |e| if (astExprContainsLiteral(e, needle)) break :blk true,
                }
            }
            break :blk false;
        },
        .filter => |f| astExprContainsLiteral(f.value, needle),
        .test_expr => |t| astExprContainsLiteral(t.value, needle),
        .none_lit, .bool_lit, .int_lit, .bigint_lit, .float_lit, .ident => false,
    };
}

fn astStmtsContainExactStrLit(stmts: []const jinja.Stmt, exact: []const u8) bool {
    for (stmts) |st| {
        switch (st.node) {
            .text, .break_stmt, .continue_stmt => {},
            .output => |e| if (astExprContainsExactStrLit(e, exact)) return true,
            .if_stmt => |ifs| {
                for (ifs.branches) |br| {
                    if (astExprContainsExactStrLit(br.cond, exact) or astStmtsContainExactStrLit(br.body, exact)) return true;
                }
                if (astStmtsContainExactStrLit(ifs.else_body, exact)) return true;
            },
            .for_stmt => |fs| {
                if (astExprContainsExactStrLit(fs.iter, exact)) return true;
                if (fs.filter_cond) |fc| if (astExprContainsExactStrLit(fc, exact)) return true;
                if (astStmtsContainExactStrLit(fs.body, exact) or astStmtsContainExactStrLit(fs.else_body, exact)) return true;
            },
            .set_assign => |sa| if (astExprContainsExactStrLit(sa.value, exact)) return true,
            .set_block => |sb| if (astStmtsContainExactStrLit(sb.body, exact)) return true,
            .macro_stmt => |m| if (astStmtsContainExactStrLit(m.body, exact)) return true,
            .call_stmt => |c| if (astExprContainsExactStrLit(c.callee, exact) or astStmtsContainExactStrLit(c.body, exact)) return true,
            .filter_stmt => |f| if (astStmtsContainExactStrLit(f.body, exact)) return true,
            .generation_stmt => |body| if (astStmtsContainExactStrLit(body, exact)) return true,
        }
    }
    return false;
}

fn astExprContainsExactStrLit(expr: *const jinja.Expr, exact: []const u8) bool {
    return switch (expr.node) {
        .str_lit => |s| std.mem.eql(u8, s, exact),
        .list, .tuple => |items| blk: {
            for (items) |it| if (astExprContainsExactStrLit(it, exact)) break :blk true;
            break :blk false;
        },
        .dict => |pairs| blk: {
            for (pairs) |p| {
                if (astExprContainsExactStrLit(p.key, exact) or astExprContainsExactStrLit(p.value, exact)) break :blk true;
            }
            break :blk false;
        },
        .unary => |u| astExprContainsExactStrLit(u.operand, exact),
        .binary => |b| astExprContainsExactStrLit(b.lhs, exact) or astExprContainsExactStrLit(b.rhs, exact),
        .compare => |c| blk: {
            if (astExprContainsExactStrLit(c.first, exact)) break :blk true;
            for (c.terms) |t| if (astExprContainsExactStrLit(t.rhs, exact)) break :blk true;
            break :blk false;
        },
        .ternary => |t| astExprContainsExactStrLit(t.true_expr, exact) or
            astExprContainsExactStrLit(t.cond, exact) or
            (if (t.false_expr) |fe| astExprContainsExactStrLit(fe, exact) else false),
        .getattr => |g| astExprContainsExactStrLit(g.obj, exact),
        .subscript => |s| astExprContainsExactStrLit(s.obj, exact) or astExprContainsExactStrLit(s.key, exact),
        .slice => |s| astExprContainsExactStrLit(s.obj, exact),
        .call => |c| blk: {
            if (astExprContainsExactStrLit(c.callee, exact)) break :blk true;
            for (c.args) |a| {
                switch (a) {
                    .positional => |e| if (astExprContainsExactStrLit(e, exact)) break :blk true,
                    .star => |e| if (astExprContainsExactStrLit(e, exact)) break :blk true,
                    .keyword => |kw| if (astExprContainsExactStrLit(kw.value, exact)) break :blk true,
                    .double_star => |e| if (astExprContainsExactStrLit(e, exact)) break :blk true,
                }
            }
            break :blk false;
        },
        .filter => |f| astExprContainsExactStrLit(f.value, exact),
        .test_expr => |t| astExprContainsExactStrLit(t.value, exact),
        .none_lit, .bool_lit, .int_lit, .bigint_lit, .float_lit, .ident => false,
    };
}
