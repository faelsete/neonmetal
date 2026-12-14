const std = @import("std");
const Io = std.Io;
const core = @import("core/mod.zig");
const metal = @import("metal/mod.zig");
const probe = @import("metal/probe.zig");
const model = @import("model/mod.zig");
const photon = @import("photon/mod.zig");
const generation = @import("generation/mod.zig");
const vision = @import("vision/mod.zig");
const serve = @import("serve/mod.zig");
const qwen38 = @import("qwen38/mod.zig");
const qwen4 = @import("qwen4/mod.zig");
const build_options = @import("build_options");

pub const MAX_CLI_IMAGES: usize = 16;

pub const CliError = error{
    UnknownCommand,
    MissingArgument,
    InvalidArgument,
    PromptTokenOutOfVocab,
    TokenizerRequired,
    TokenizerVocabMismatch,
    ParityFailed,
};

pub const Backend = enum {
    metal,
    cpu,

    pub fn name(self: Backend) []const u8 {
        return switch (self) {
            .metal => "metal",
            .cpu => "cpu",
        };
    }
};

pub const InspectOpts = struct {
    model_path: []const u8,
};

pub const GenerateOpts = struct {
    model_path: []const u8,
    prompt: []const u8,
    tokenizer_path: ?[]const u8 = null,
    image_paths: [MAX_CLI_IMAGES][]const u8 = @splat(&.{}),
    image_count: usize = 0,
    mode: generation.GenerationMode = .rec_gen,
    backend: Backend = .metal,
    /// `null` auto-selects `i8-nax16` on Apple M5+ (Apple10 + Metal 4), `i8` on earlier Metal GPUs, and `f32` on CPU.
    quant: ?metal.photon_weights.WeightPrecision = null,
    /// `null` auto-selects `i8` on Metal and `f32` on CPU.
    kv_quant: ?metal.KvPrecision = null,
    max_tokens: usize = 64,
    /// Defaults to `true` in `recgen` mode (use `--keep-lower-encoders` to retain them) and `false` otherwise.
    release_lower_encoders: bool = true,
    sparse_recall_k: ?u32 = null,
    seed: u64 = 0,
    temperature: f32 = 0.0,
    top_k: ?usize = null,
    top_p: ?f32 = null,
    stats: bool = false,

    pub fn images(self: *const GenerateOpts) []const []const u8 {
        return self.image_paths[0..self.image_count];
    }

    pub fn samplingConfig(self: GenerateOpts) generation.SamplerError!generation.SamplingConfig {
        const use_stochastic = self.temperature > 0.0 or self.top_k != null or self.top_p != null;
        if (!use_stochastic) {
            return .{
                .mode = .greedy,
                .seed = self.seed,
            };
        }
        const cfg = generation.SamplingConfig{
            .mode = .stochastic,
            .seed = self.seed,
            .temperature = if (self.temperature > 0.0) self.temperature else 1.0,
            .top_k = self.top_k,
            .top_p = self.top_p orelse 1.0,
        };
        try cfg.validate();
        return cfg;
    }
};

pub const ParityOpts = struct {
    model_path: []const u8,
    prompt: []const u8,
    tokenizer_path: ?[]const u8 = null,
    mode: generation.GenerationMode = .hier_gen,
    max_tokens: usize = 16,
    release_lower_encoders: bool = false,
    sparse_recall_k: ?u32 = null,
    max_abs_tolerance: f32 = 1e-4,
};

pub const ServeOpts = struct {
    model_path: []const u8,
    tokenizer_path: ?[]const u8 = null,
    chat_template_path: ?[]const u8 = null,
    host: []const u8 = serve.server.DEFAULT_HOST,
    port: u16 = serve.server.DEFAULT_PORT,
    model_id: ?[]const u8 = null,
    quant: ?metal.photon_weights.WeightPrecision = null,
    kv_quant: ?metal.KvPrecision = null,
    max_concurrency: usize = 8,
    max_context_tokens: usize = 4096,
    max_context_explicit: bool = false,
    initial_kv_cap: ?usize = null,
    kv_hot_tokens: usize = 0,
    kv_cache_dir: ?[]const u8 = null,
    kv_cache_ttl_days: u32 = serve.q4_backend.DEFAULT_KV_CACHE_TTL_DAYS,
    kv_cache_max_gib: u64 = serve.q4_backend.DEFAULT_KV_CACHE_MAX_GIB,
    kv_cache_min_tokens: usize = serve.q4_backend.DEFAULT_KV_CACHE_MIN_TOKENS,
    load_vision: bool = true,
    vision_on_demand: bool = false,
    cpu_embed: bool = false,
    expert_slots: ?usize = null,
    prefill_chunk_tokens: usize = 512,
    prefill_chunk_explicit: bool = false,
    prefix_cache_entries: usize = 16,
    /// Default ON for `serve` so continuous prefill & multi-turn tool loops work indefinitely.
    keep_lower_encoders: bool = true,
    sparse_recall_k: ?u32 = null,
    api_key: ?[]const u8 = null,
    api_key_env: ?[]const u8 = null,
    api_key_file: ?[]const u8 = null,
    api_key_strict: bool = false,
    /// Stall timeout in seconds of token silence (default: 300s).
    timeout_secs: u64 = 300,
    enable_metrics: bool = true,
    /// Qwen3.8/Qwen3.5 Hybrid PHOTON serving options (auto-detected via `RFRT v1` `arch_tag = "qwen38-hybrid-photon"`).
    qwen38_mode: Qwen38Mode = .photon,
    draft_mode: Qwen38DraftMode = .none,
    draft_mode_explicit: bool = false,
    dflash2_model_path: ?[]const u8 = null,
    draft_k: usize = 4,
    draft_k_explicit: bool = false,
    prefill_w8a8: bool = true,
    verify_checksum: bool = false,
};

pub const ChatOpts = serve.ChatOpts;

pub const Qwen38Mode = enum {
    photon,
    vanilla,

    pub fn name(self: Qwen38Mode) []const u8 {
        return switch (self) {
            .photon => "photon",
            .vanilla => "vanilla",
        };
    }
};

pub const Qwen38DraftMode = qwen38.DraftMode;

pub const DEFAULT_DFLASH2_DIR: []const u8 = "zig-out/hf-cache/Qwen3.8-27B-DFlash2";

pub const ConvertQwen38Opts = struct {
    teacher_dir: []const u8,
    out_path: []const u8,
    calib_tokens: usize = 512,
    coarse_layers: usize = 4,
    swa_window: usize = 128,
    embed_f16: bool = true,
    include_coarse_enc_layers: bool = true,
    include_vision: bool = true,
    draft_dir: ?[]const u8 = null,
    use_gptq: bool = false,
};

pub const QuantizeRfrtOpts = struct {
    in_path: []const u8,
    out_path: []const u8,
    seed: u32 = core.quant.HINT8_DEFAULT_SEED,
};

pub const QuantizeRfrtReport = struct {
    in_bytes: u64,
    out_bytes: u64,
    quantized_tensors: usize,
    copied_tensors: usize,
    sha256: [model.SHA256_SIZE]u8,
};

pub const GenerateQwen38Opts = struct {
    model_path: []const u8,
    tokenizer_path: []const u8,
    prompt: []const u8,
    prompt_file: ?[]const u8 = null,
    image_paths: [MAX_CLI_IMAGES][]const u8 = @splat(&.{}),
    image_count: usize = 0,
    mode: Qwen38Mode = .photon,
    recall: qwen38.RecallMode = .exact,
    recall_top_k: usize = qwen38.DEFAULT_RECALL_TOP_K,
    draft_mode: Qwen38DraftMode = .none,
    draft_mode_explicit: bool = false,
    draft_model_path: ?[]const u8 = null,
    dflash2_dir: ?[]const u8 = null,
    draft_k: usize = 4,
    max_tokens: usize = 64,
    max_context: usize = 4096,
    prefill_chunk: usize = qwen38.PREFILL_CHUNK_TOKENS,
    prefill_w8a8: bool = false,
    kv_quant: ?qwen38.FineKvFormat = null,
    rope_yarn_factor: f32 = 1.0,
    seed: u64 = 0,
    temperature: f32 = 0.0,
    top_k: ?usize = null,
    top_p: ?f32 = null,
    ignore_eos: bool = false,
    verify_checksum: bool = false,
    stats: bool = false,

    pub fn images(self: *const GenerateQwen38Opts) []const []const u8 {
        return self.image_paths[0..self.image_count];
    }

    pub fn samplingConfig(self: GenerateQwen38Opts) generation.SamplerError!generation.SamplingConfig {
        const use_stochastic = self.temperature > 0.0 or self.top_k != null or self.top_p != null;
        if (!use_stochastic) {
            return .{ .mode = .greedy, .seed = self.seed };
        }
        const cfg = generation.SamplingConfig{
            .mode = .stochastic,
            .seed = self.seed,
            .temperature = if (self.temperature > 0.0) self.temperature else 1.0,
            .top_k = self.top_k,
            .top_p = self.top_p orelse 1.0,
        };
        try cfg.validate();
        return cfg;
    }
};

pub const BenchQwen38Opts = struct {
    model_path: []const u8,
    tokenizer_path: []const u8,
    draft_model_path: ?[]const u8 = null,
    dflash2_dir: ?[]const u8 = null,
    prompt: []const u8 = "Explain how Gated DeltaNet and sliding-window attention work together to bound KV cache memory during long-context autoregressive decoding:",
    contexts: [8]usize = .{ 128, 8192, 32768, 0, 0, 0, 0, 0 },
    context_count: usize = 3,
    concurrency_levels: [8]usize = .{ 1, 4, 8, 16, 0, 0, 0, 0 },
    concurrency_count: usize = 4,
    conc_ctx: usize = 32768,
    max_tokens: usize = 64,
    prefill_chunk: usize = qwen38.PREFILL_CHUNK_TOKENS,
    prefill_w8a8: bool = false,
    nax_verify: bool = false,
    draft_k: usize = 4,
    mtp_k: usize = 2,
    recall: qwen38.RecallMode = .exact,
    recall_top_k: usize = qwen38.DEFAULT_RECALL_TOP_K,
    kv_quant: ?qwen38.FineKvFormat = null,
    rope_yarn_factor: f32 = 1.0,
    niah_bench: bool = false,
    verify_checksum: bool = false,
    skip_concurrency: bool = false,
    skip_vanilla: bool = false,
    skip_verify_section: bool = false,
};

pub const ConvertQwen4Opts = struct {
    source_dir: []const u8,
    out_path: []const u8,
    dflash2_dir: ?[]const u8 = null,
    include_mtp: ?bool = null,
    moe_hint4l: bool = false,
    include_vision: bool = true,
};

pub const GenerateQwen4Opts = struct {
    model_path: []const u8,
    tokenizer_path: []const u8,
    chat_template_path: ?[]const u8 = null,
    prompt: []const u8,
    prompt_file: ?[]const u8 = null,
    image_paths: [MAX_CLI_IMAGES][]const u8 = @splat(""),
    image_count: usize = 0,
    use_chat_template: bool = false,
    max_tokens: usize = 64,
    max_context: usize = 32768,
    initial_kv_cap: ?usize = null,
    kv_hot_tokens: usize = 0,
    kv_cache_dir: ?[]const u8 = null,
    kv_cache_ttl_days: u32 = serve.q4_backend.DEFAULT_KV_CACHE_TTL_DAYS,
    kv_cache_max_gib: u64 = serve.q4_backend.DEFAULT_KV_CACHE_MAX_GIB,
    kv_cache_min_tokens: usize = serve.q4_backend.DEFAULT_KV_CACHE_MIN_TOKENS,
    load_vision: bool = true,
    vision_on_demand: bool = false,
    cpu_embed: bool = false,
    expert_slots: ?usize = null,
    prefill_chunk: usize = serve.q4_backend.DEFAULT_QWEN4_PREFILL_CHUNK,
    kv_quant: metal.KvPrecision = .i8,
    draft_mode: qwen38.DraftMode = .cascade,
    draft_mode_explicit: bool = false,
    dflash2_dir: ?[]const u8 = null,
    draft_k: usize = 7,
    draft_k_explicit: bool = false,
    ignore_eos: bool = false,
    stats: bool = true,

    pub fn images(self: *const GenerateQwen4Opts) []const []const u8 {
        return self.image_paths[0..self.image_count];
    }
};

pub const Command = union(enum) {
    help,
    version,
    probe,
    inspect: InspectOpts,
    generate: GenerateOpts,
    parity: ParityOpts,
    serve: ServeOpts,
    chat: ChatOpts,
    convert_qwen38: ConvertQwen38Opts,
    quantize_rfrt: QuantizeRfrtOpts,
    generate_qwen38: GenerateQwen38Opts,
    bench_qwen38: BenchQwen38Opts,
    convert_qwen4: ConvertQwen4Opts,
    generate_qwen4: GenerateQwen4Opts,
};

pub const ParityReport = struct {
    prefill_max_abs_err: f32,
    decode_max_abs_err: f32,
    overall_max_abs_err: f32,
    tokens_generated: usize,
    tokens_match: bool,
    stop_reason_match: bool,
    counters_match: bool,
    lower_encoder_decode_dispatches: u64,
    lower_encoder_bytes_released_metal: u64,
    lower_encoder_bytes_released_cpu: u64,
    driver_allocated_before_release: u64,
    driver_allocated_after_release: u64,
    passed: bool,
};

fn parseMode(text: []const u8) CliError!generation.GenerationMode {
    if (std.mem.eql(u8, text, "hiergen")) return .hier_gen;
    if (std.mem.eql(u8, text, "hiergen-meta")) return .hier_gen_meta;
    if (std.mem.eql(u8, text, "recgen")) return .rec_gen;
    return error.InvalidArgument;
}

fn modeName(mode: generation.GenerationMode) []const u8 {
    return switch (mode) {
        .hier_gen => "hiergen",
        .hier_gen_meta => "hiergen-meta",
        .rec_gen => "recgen",
    };
}

fn parseBackend(text: []const u8) CliError!Backend {
    if (std.mem.eql(u8, text, "metal")) return .metal;
    if (std.mem.eql(u8, text, "cpu")) return .cpu;
    return error.InvalidArgument;
}

fn parseQuant(text: []const u8) CliError!metal.photon_weights.WeightPrecision {
    if (std.mem.eql(u8, text, "f32")) return .f32;
    if (std.mem.eql(u8, text, "i8")) return .i8_row;
    if (std.mem.eql(u8, text, "i8-nax16")) return .i8_row_f16;
    return error.InvalidArgument;
}

fn parseKvQuant(text: []const u8) CliError!metal.KvPrecision {
    if (std.mem.eql(u8, text, "f32")) return .f32;
    if (std.mem.eql(u8, text, "i8")) return .i8;
    return error.InvalidArgument;
}

fn parseQwen38KvQuant(text: []const u8) CliError!qwen38.FineKvFormat {
    if (std.mem.eql(u8, text, "q4")) return .q4;
    if (std.mem.eql(u8, text, "i8")) return .i8;
    if (std.mem.eql(u8, text, "f32")) return .f32;
    return error.InvalidArgument;
}

fn parseQwen38Recall(text: []const u8) CliError!qwen38.RecallMode {
    if (std.mem.eql(u8, text, "exact")) return .exact;
    if (std.mem.eql(u8, text, "coarse")) return .coarse;
    return error.InvalidArgument;
}

fn nextValue(args: []const []const u8, idx: *usize) CliError![]const u8 {
    if (idx.* + 1 >= args.len) return error.MissingArgument;
    idx.* += 1;
    return args[idx.*];
}

/// Parses CLI arguments (`argv[1..]`) into a validated `Command`.
pub fn parseArgs(args: []const []const u8) CliError!Command {
    if (args.len == 0) return .help;
    const sub = args[0];

    if (std.mem.eql(u8, sub, "--help") or std.mem.eql(u8, sub, "-h") or std.mem.eql(u8, sub, "help")) {
        return .help;
    }
    if (std.mem.eql(u8, sub, "--version") or std.mem.eql(u8, sub, "-V") or std.mem.eql(u8, sub, "version")) {
        return .version;
    }
    if (std.mem.eql(u8, sub, "probe")) {
        if (args.len > 1) return error.InvalidArgument;
        return .probe;
    }
    if (std.mem.eql(u8, sub, "inspect")) {
        var model_path: ?[]const u8 = null;
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--model")) {
                model_path = try nextValue(args, &i);
            } else {
                return error.InvalidArgument;
            }
        }
        return .{ .inspect = .{
            .model_path = model_path orelse return error.MissingArgument,
        } };
    }
    if (std.mem.eql(u8, sub, "generate")) {
        var model_path: ?[]const u8 = null;
        var prompt: ?[]const u8 = null;
        var opts = GenerateOpts{ .model_path = "", .prompt = "" };
        var release_explicit: ?bool = null;

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--model")) {
                model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--prompt")) {
                prompt = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tokenizer")) {
                const tok_path = try nextValue(args, &i);
                if (tok_path.len == 0) return error.InvalidArgument;
                opts.tokenizer_path = tok_path;
            } else if (std.mem.eql(u8, flag, "--image")) {
                const img_path = try nextValue(args, &i);
                if (img_path.len == 0 or opts.image_count >= MAX_CLI_IMAGES) return error.InvalidArgument;
                opts.image_paths[opts.image_count] = img_path;
                opts.image_count += 1;
            } else if (std.mem.eql(u8, flag, "--mode")) {
                opts.mode = try parseMode(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--backend")) {
                opts.backend = try parseBackend(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--quant") or std.mem.eql(u8, flag, "--weight-quant")) {
                opts.quant = try parseQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--kv-quant")) {
                opts.kv_quant = try parseKvQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--max-tokens")) {
                const raw = try nextValue(args, &i);
                opts.max_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--release-lower-encoders")) {
                release_explicit = true;
            } else if (std.mem.eql(u8, flag, "--keep-lower-encoders")) {
                release_explicit = false;
            } else if (std.mem.eql(u8, flag, "--sparse-recall-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidArgument;
                if (val > photon.MAX_SPARSE_RECALL_K) return error.InvalidArgument;
                opts.sparse_recall_k = val;
            } else if (std.mem.eql(u8, flag, "--seed")) {
                const raw = try nextValue(args, &i);
                opts.seed = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--temp")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val < 0.0) return error.InvalidArgument;
                opts.temperature = val;
            } else if (std.mem.eql(u8, flag, "--top-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.top_k = val;
            } else if (std.mem.eql(u8, flag, "--top-p")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val <= 0.0 or val > 1.0) return error.InvalidArgument;
                opts.top_p = val;
            } else if (std.mem.eql(u8, flag, "--stats")) {
                opts.stats = true;
            } else {
                return error.InvalidArgument;
            }
        }

        if (release_explicit == true and opts.mode != .rec_gen) {
            return error.InvalidArgument;
        }
        opts.release_lower_encoders = release_explicit orelse (opts.mode == .rec_gen);
        if (opts.quant) |q| {
            if (q.isQuantizedI8() and opts.backend != .metal) {
                return error.InvalidArgument;
            }
        }
        if (opts.kv_quant) |kvq| {
            if (kvq == .i8 and opts.backend != .metal) {
                return error.InvalidArgument;
            }
        }
        opts.model_path = model_path orelse return error.MissingArgument;
        opts.prompt = prompt orelse return error.MissingArgument;
        _ = opts.samplingConfig() catch return error.InvalidArgument;
        return .{ .generate = opts };
    }
    if (std.mem.eql(u8, sub, "parity")) {
        var model_path: ?[]const u8 = null;
        var prompt: ?[]const u8 = null;
        var opts = ParityOpts{ .model_path = "", .prompt = "" };

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--model")) {
                model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--prompt")) {
                prompt = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tokenizer")) {
                const tok_path = try nextValue(args, &i);
                if (tok_path.len == 0) return error.InvalidArgument;
                opts.tokenizer_path = tok_path;
            } else if (std.mem.eql(u8, flag, "--mode")) {
                opts.mode = try parseMode(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--max-tokens")) {
                const raw = try nextValue(args, &i);
                opts.max_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--release-lower-encoders")) {
                opts.release_lower_encoders = true;
            } else if (std.mem.eql(u8, flag, "--sparse-recall-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidArgument;
                if (val > photon.MAX_SPARSE_RECALL_K) return error.InvalidArgument;
                opts.sparse_recall_k = val;
            } else {
                return error.InvalidArgument;
            }
        }

        if (opts.release_lower_encoders and opts.mode != .rec_gen) {
            return error.InvalidArgument;
        }
        opts.model_path = model_path orelse return error.MissingArgument;
        opts.prompt = prompt orelse return error.MissingArgument;
        return .{ .parity = opts };
    }
    if (std.mem.eql(u8, sub, "serve")) {
        var model_path: ?[]const u8 = null;
        var opts = ServeOpts{ .model_path = "" };

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--model")) {
                model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tokenizer")) {
                const tok_path = try nextValue(args, &i);
                if (tok_path.len == 0) return error.InvalidArgument;
                opts.tokenizer_path = tok_path;
            } else if (std.mem.eql(u8, flag, "--chat-template")) {
                const ct_path = try nextValue(args, &i);
                if (ct_path.len == 0) return error.InvalidArgument;
                opts.chat_template_path = ct_path;
            } else if (std.mem.eql(u8, flag, "--host")) {
                const h = try nextValue(args, &i);
                if (h.len == 0) return error.InvalidArgument;
                opts.host = h;
            } else if (std.mem.eql(u8, flag, "--port")) {
                const raw = try nextValue(args, &i);
                opts.port = std.fmt.parseInt(u16, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--model-id")) {
                const mid = try nextValue(args, &i);
                if (mid.len == 0) return error.InvalidArgument;
                opts.model_id = mid;
            } else if (std.mem.eql(u8, flag, "--quant") or std.mem.eql(u8, flag, "--weight-quant")) {
                opts.quant = try parseQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--kv-quant")) {
                opts.kv_quant = try parseKvQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--max-concurrency")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.max_concurrency = val;
            } else if (std.mem.eql(u8, flag, "--max-context")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.max_context_tokens = val;
                opts.max_context_explicit = true;
            } else if (std.mem.eql(u8, flag, "--kv-cap")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.initial_kv_cap = val;
            } else if (std.mem.eql(u8, flag, "--kv-hot-tokens")) {
                const raw = try nextValue(args, &i);
                opts.kv_hot_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--kv-cache-dir")) {
                const dir_path = try nextValue(args, &i);
                if (dir_path.len == 0) return error.InvalidArgument;
                opts.kv_cache_dir = dir_path;
            } else if (std.mem.eql(u8, flag, "--kv-cache-ttl-days")) {
                const raw = try nextValue(args, &i);
                opts.kv_cache_ttl_days = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--kv-cache-max-gib")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.kv_cache_max_gib = val;
            } else if (std.mem.eql(u8, flag, "--kv-cache-min-tokens")) {
                const raw = try nextValue(args, &i);
                opts.kv_cache_min_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--no-vision")) {
                opts.load_vision = false;
            } else if (std.mem.eql(u8, flag, "--vision-on-demand")) {
                opts.vision_on_demand = true;
            } else if (std.mem.eql(u8, flag, "--cpu-embed")) {
                opts.cpu_embed = true;
            } else if (std.mem.eql(u8, flag, "--expert-slots")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.expert_slots = val;
            } else if (std.mem.eql(u8, flag, "--prefill-chunk")) {
                const raw = try nextValue(args, &i);
                opts.prefill_chunk_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                opts.prefill_chunk_explicit = true;
            } else if (std.mem.eql(u8, flag, "--prefix-cache-entries")) {
                const raw = try nextValue(args, &i);
                opts.prefix_cache_entries = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--keep-lower-encoders")) {
                opts.keep_lower_encoders = true;
            } else if (std.mem.eql(u8, flag, "--sparse-recall-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidArgument;
                if (val > photon.MAX_SPARSE_RECALL_K) return error.InvalidArgument;
                opts.sparse_recall_k = val;
            } else if (std.mem.eql(u8, flag, "--api-key")) {
                const k = try nextValue(args, &i);
                if (k.len == 0) return error.InvalidArgument;
                opts.api_key = k;
            } else if (std.mem.eql(u8, flag, "--api-key-env")) {
                const env_name = try nextValue(args, &i);
                if (env_name.len == 0) return error.InvalidArgument;
                opts.api_key_env = env_name;
            } else if (std.mem.eql(u8, flag, "--api-key-file")) {
                const fpath = try nextValue(args, &i);
                if (fpath.len == 0) return error.InvalidArgument;
                opts.api_key_file = fpath;
            } else if (std.mem.eql(u8, flag, "--api-key-strict")) {
                opts.api_key_strict = true;
            } else if (std.mem.eql(u8, flag, "--timeout")) {
                const raw = try nextValue(args, &i);
                opts.timeout_secs = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--metrics")) {
                opts.enable_metrics = true;
            } else if (std.mem.eql(u8, flag, "--no-metrics")) {
                opts.enable_metrics = false;
            } else if (std.mem.eql(u8, flag, "--qwen38-mode")) {
                const raw = try nextValue(args, &i);
                if (std.mem.eql(u8, raw, "photon")) {
                    opts.qwen38_mode = .photon;
                } else if (std.mem.eql(u8, raw, "vanilla")) {
                    opts.qwen38_mode = .vanilla;
                } else {
                    return error.InvalidArgument;
                }
            } else if (std.mem.eql(u8, flag, "--draft-mode")) {
                const raw = try nextValue(args, &i);
                if (std.mem.eql(u8, raw, "none")) {
                    opts.draft_mode = .none;
                } else if (std.mem.eql(u8, raw, "mtp")) {
                    opts.draft_mode = .mtp;
                } else if (std.mem.eql(u8, raw, "suffix")) {
                    opts.draft_mode = .suffix;
                } else if (std.mem.eql(u8, raw, "dflash2")) {
                    opts.draft_mode = .dflash2;
                } else if (std.mem.eql(u8, raw, "cascade")) {
                    opts.draft_mode = .cascade;
                } else {
                    return error.InvalidArgument;
                }
                opts.draft_mode_explicit = true;
            } else if (std.mem.eql(u8, flag, "--dflash2-model") or std.mem.eql(u8, flag, "--dflash2-dir")) {
                const path = try nextValue(args, &i);
                if (path.len == 0) return error.InvalidArgument;
                opts.dflash2_model_path = path;
            } else if (std.mem.eql(u8, flag, "--draft-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > 7) return error.InvalidArgument;
                opts.draft_k = val;
                opts.draft_k_explicit = true;
            } else if (std.mem.eql(u8, flag, "--prefill-w8a8")) {
                opts.prefill_w8a8 = true;
            } else if (std.mem.eql(u8, flag, "--no-prefill-w8a8")) {
                opts.prefill_w8a8 = false;
            } else if (std.mem.eql(u8, flag, "--verify-checksum")) {
                opts.verify_checksum = true;
            } else {
                return error.InvalidArgument;
            }
        }
        var key_sources: usize = 0;
        if (opts.api_key != null) key_sources += 1;
        if (opts.api_key_env != null) key_sources += 1;
        if (opts.api_key_file != null) key_sources += 1;
        if (key_sources > 1) return error.InvalidArgument;
        opts.model_path = model_path orelse return error.MissingArgument;
        return .{ .serve = opts };
    }
    if (std.mem.eql(u8, sub, "chat")) {
        var model_path: ?[]const u8 = null;
        var opts = ChatOpts{ .model_path = "" };

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--model")) {
                model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tokenizer")) {
                const tok_path = try nextValue(args, &i);
                if (tok_path.len == 0) return error.InvalidArgument;
                opts.tokenizer_path = tok_path;
            } else if (std.mem.eql(u8, flag, "--chat-template")) {
                const ct_path = try nextValue(args, &i);
                if (ct_path.len == 0) return error.InvalidArgument;
                opts.chat_template_path = ct_path;
            } else if (std.mem.eql(u8, flag, "--system")) {
                opts.system_prompt = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tools")) {
                opts.enable_tools = true;
            } else if (std.mem.eql(u8, flag, "--demo-tools")) {
                opts.demo_tools = true;
                opts.enable_tools = true;
            } else if (std.mem.eql(u8, flag, "--quant") or std.mem.eql(u8, flag, "--weight-quant")) {
                opts.quant = try parseQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--kv-quant")) {
                opts.kv_quant = try parseKvQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--max-tokens")) {
                const raw = try nextValue(args, &i);
                opts.max_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--max-context")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.max_context_tokens = val;
            } else if (std.mem.eql(u8, flag, "--sparse-recall-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidArgument;
                if (val > photon.MAX_SPARSE_RECALL_K) return error.InvalidArgument;
                opts.sparse_recall_k = val;
            } else if (std.mem.eql(u8, flag, "--seed")) {
                const raw = try nextValue(args, &i);
                opts.seed = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--temp")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val < 0.0) return error.InvalidArgument;
                opts.temperature = val;
            } else if (std.mem.eql(u8, flag, "--top-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.top_k = val;
            } else if (std.mem.eql(u8, flag, "--top-p")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val <= 0.0 or val > 1.0) return error.InvalidArgument;
                opts.top_p = val;
            } else {
                return error.InvalidArgument;
            }
        }
        opts.model_path = model_path orelse return error.MissingArgument;
        _ = opts.samplingConfig() catch return error.InvalidArgument;
        return .{ .chat = opts };
    }
    if (std.mem.eql(u8, sub, "convert-qwen38")) {
        var teacher_dir: ?[]const u8 = null;
        var out_path: ?[]const u8 = null;
        var opts = ConvertQwen38Opts{ .teacher_dir = "", .out_path = "" };

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--teacher-dir")) {
                teacher_dir = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--out")) {
                out_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--calib-tokens")) {
                const raw = try nextValue(args, &i);
                opts.calib_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--coarse-layers")) {
                const raw = try nextValue(args, &i);
                opts.coarse_layers = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--swa-window")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.swa_window = val;
            } else if (std.mem.eql(u8, flag, "--embed-f16")) {
                opts.embed_f16 = true;
            } else if (std.mem.eql(u8, flag, "--embed-f32")) {
                opts.embed_f16 = false;
            } else if (std.mem.eql(u8, flag, "--no-coarse-enc")) {
                opts.include_coarse_enc_layers = false;
            } else if (std.mem.eql(u8, flag, "--no-vision")) {
                opts.include_vision = false;
            } else if (std.mem.eql(u8, flag, "--draft-dir")) {
                const dir = try nextValue(args, &i);
                if (dir.len == 0) return error.InvalidArgument;
                opts.draft_dir = dir;
            } else if (std.mem.eql(u8, flag, "--gptq")) {
                opts.use_gptq = true;
            } else {
                return error.InvalidArgument;
            }
        }
        opts.teacher_dir = teacher_dir orelse return error.MissingArgument;
        opts.out_path = out_path orelse return error.MissingArgument;
        return .{ .convert_qwen38 = opts };
    }
    if (std.mem.eql(u8, sub, "quantize-rfrt")) {
        var in_path: ?[]const u8 = null;
        var out_path: ?[]const u8 = null;
        var seed: u32 = core.quant.HINT8_DEFAULT_SEED;

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--in")) {
                in_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--out")) {
                out_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--seed")) {
                const raw = try nextValue(args, &i);
                seed = std.fmt.parseInt(u32, raw, 0) catch return error.InvalidArgument;
            } else {
                return error.InvalidArgument;
            }
        }
        const resolved_in = in_path orelse return error.MissingArgument;
        const resolved_out = out_path orelse return error.MissingArgument;
        if (resolved_in.len == 0 or resolved_out.len == 0 or std.mem.eql(u8, resolved_in, resolved_out)) {
            return error.InvalidArgument;
        }
        return .{ .quantize_rfrt = .{
            .in_path = resolved_in,
            .out_path = resolved_out,
            .seed = seed,
        } };
    }
    if (std.mem.eql(u8, sub, "generate-qwen38")) {
        var model_path: ?[]const u8 = null;
        var tok_path: ?[]const u8 = null;
        var prompt: ?[]const u8 = null;
        var opts = GenerateQwen38Opts{ .model_path = "", .tokenizer_path = "", .prompt = "" };

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--model")) {
                model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tokenizer")) {
                tok_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--prompt")) {
                prompt = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--prompt-file")) {
                const pf = try nextValue(args, &i);
                if (pf.len == 0) return error.InvalidArgument;
                opts.prompt_file = pf;
            } else if (std.mem.eql(u8, flag, "--image")) {
                const img_path = try nextValue(args, &i);
                if (img_path.len == 0 or opts.image_count >= MAX_CLI_IMAGES) return error.InvalidArgument;
                opts.image_paths[opts.image_count] = img_path;
                opts.image_count += 1;
            } else if (std.mem.eql(u8, flag, "--image")) {
                const img_path = try nextValue(args, &i);
                if (img_path.len == 0 or opts.image_count >= MAX_CLI_IMAGES) return error.InvalidArgument;
                opts.image_paths[opts.image_count] = img_path;
                opts.image_count += 1;
            } else if (std.mem.eql(u8, flag, "--mode")) {
                const raw = try nextValue(args, &i);
                if (std.mem.eql(u8, raw, "photon")) {
                    opts.mode = .photon;
                } else if (std.mem.eql(u8, raw, "vanilla")) {
                    opts.mode = .vanilla;
                } else {
                    return error.InvalidArgument;
                }
            } else if (std.mem.eql(u8, flag, "--recall")) {
                opts.recall = try parseQwen38Recall(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--recall-top-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > qwen38.MAX_RECALL_TOP_K) return error.InvalidArgument;
                opts.recall_top_k = val;
            } else if (std.mem.eql(u8, flag, "--draft-mode")) {
                const raw = try nextValue(args, &i);
                if (std.mem.eql(u8, raw, "none")) {
                    opts.draft_mode = .none;
                } else if (std.mem.eql(u8, raw, "mtp")) {
                    opts.draft_mode = .mtp;
                } else if (std.mem.eql(u8, raw, "external")) {
                    opts.draft_mode = .external;
                } else if (std.mem.eql(u8, raw, "suffix")) {
                    opts.draft_mode = .suffix;
                } else if (std.mem.eql(u8, raw, "dflash2")) {
                    opts.draft_mode = .dflash2;
                } else if (std.mem.eql(u8, raw, "cascade")) {
                    opts.draft_mode = .cascade;
                } else {
                    return error.InvalidArgument;
                }
                opts.draft_mode_explicit = true;
            } else if (std.mem.eql(u8, flag, "--draft-model")) {
                opts.draft_model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--dflash2-dir")) {
                const dir = try nextValue(args, &i);
                if (dir.len == 0) return error.InvalidArgument;
                opts.dflash2_dir = dir;
            } else if (std.mem.eql(u8, flag, "--draft-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > 7) return error.InvalidArgument;
                opts.draft_k = val;
            } else if (std.mem.eql(u8, flag, "--max-tokens")) {
                const raw = try nextValue(args, &i);
                opts.max_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--max-context")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.max_context = val;
            } else if (std.mem.eql(u8, flag, "--prefill-chunk")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.prefill_chunk = val;
            } else if (std.mem.eql(u8, flag, "--prefill-w8a8")) {
                opts.prefill_w8a8 = true;
            } else if (std.mem.eql(u8, flag, "--kv-quant")) {
                opts.kv_quant = try parseQwen38KvQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--rope-yarn-factor")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val < 1.0) return error.InvalidArgument;
                opts.rope_yarn_factor = val;
            } else if (std.mem.eql(u8, flag, "--seed")) {
                const raw = try nextValue(args, &i);
                opts.seed = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--temp")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val < 0.0) return error.InvalidArgument;
                opts.temperature = val;
            } else if (std.mem.eql(u8, flag, "--top-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.top_k = val;
            } else if (std.mem.eql(u8, flag, "--top-p")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val <= 0.0 or val > 1.0) return error.InvalidArgument;
                opts.top_p = val;
            } else if (std.mem.eql(u8, flag, "--ignore-eos")) {
                opts.ignore_eos = true;
            } else if (std.mem.eql(u8, flag, "--verify-checksum")) {
                opts.verify_checksum = true;
            } else if (std.mem.eql(u8, flag, "--stats")) {
                opts.stats = true;
            } else {
                return error.InvalidArgument;
            }
        }
        opts.model_path = model_path orelse return error.MissingArgument;
        opts.tokenizer_path = tok_path orelse return error.MissingArgument;
        if (prompt == null and opts.prompt_file == null) return error.MissingArgument;
        opts.prompt = prompt orelse "";
        if (opts.mode == .vanilla and opts.kv_quant == .q4) return error.InvalidArgument;
        if (opts.draft_mode == .external and opts.draft_model_path == null) return error.MissingArgument;
        _ = opts.samplingConfig() catch return error.InvalidArgument;
        return .{ .generate_qwen38 = opts };
    }
    if (std.mem.eql(u8, sub, "bench-qwen38")) {
        var model_path: ?[]const u8 = null;
        var tok_path: ?[]const u8 = null;
        var opts = BenchQwen38Opts{ .model_path = "", .tokenizer_path = "" };

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--model")) {
                model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tokenizer")) {
                tok_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--draft-model")) {
                opts.draft_model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--dflash2-dir")) {
                const dir = try nextValue(args, &i);
                if (dir.len == 0) return error.InvalidArgument;
                opts.dflash2_dir = dir;
            } else if (std.mem.eql(u8, flag, "--prompt")) {
                opts.prompt = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--contexts")) {
                const raw = try nextValue(args, &i);
                opts.context_count = try parseCsvUsizeList(raw, &opts.contexts);
            } else if (std.mem.eql(u8, flag, "--concurrency")) {
                const raw = try nextValue(args, &i);
                opts.concurrency_count = try parseCsvUsizeList(raw, &opts.concurrency_levels);
            } else if (std.mem.eql(u8, flag, "--conc-ctx")) {
                const raw = try nextValue(args, &i);
                opts.conc_ctx = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--max-tokens")) {
                const raw = try nextValue(args, &i);
                opts.max_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--prefill-chunk")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.prefill_chunk = val;
            } else if (std.mem.eql(u8, flag, "--prefill-w8a8")) {
                opts.prefill_w8a8 = true;
            } else if (std.mem.eql(u8, flag, "--nax-verify")) {
                opts.nax_verify = true;
            } else if (std.mem.eql(u8, flag, "--draft-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > 7) return error.InvalidArgument;
                opts.draft_k = val;
            } else if (std.mem.eql(u8, flag, "--mtp-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > 7) return error.InvalidArgument;
                opts.mtp_k = val;
            } else if (std.mem.eql(u8, flag, "--kv-quant")) {
                opts.kv_quant = try parseQwen38KvQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--recall")) {
                opts.recall = try parseQwen38Recall(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--recall-top-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > qwen38.MAX_RECALL_TOP_K) return error.InvalidArgument;
                opts.recall_top_k = val;
            } else if (std.mem.eql(u8, flag, "--rope-yarn-factor")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidArgument;
                if (!std.math.isFinite(val) or val < 1.0) return error.InvalidArgument;
                opts.rope_yarn_factor = val;
            } else if (std.mem.eql(u8, flag, "--niah-bench")) {
                opts.niah_bench = true;
            } else if (std.mem.eql(u8, flag, "--verify-checksum")) {
                opts.verify_checksum = true;
            } else if (std.mem.eql(u8, flag, "--skip-concurrency")) {
                opts.skip_concurrency = true;
            } else if (std.mem.eql(u8, flag, "--skip-vanilla")) {
                opts.skip_vanilla = true;
            } else if (std.mem.eql(u8, flag, "--skip-verify-section")) {
                opts.skip_verify_section = true;
            } else {
                return error.InvalidArgument;
            }
        }
        opts.model_path = model_path orelse return error.MissingArgument;
        opts.tokenizer_path = tok_path orelse return error.MissingArgument;
        return .{ .bench_qwen38 = opts };
    }
    if (std.mem.eql(u8, sub, "convert-qwen4")) {
        var source_dir: ?[]const u8 = null;
        var out_path: ?[]const u8 = null;
        var dflash2_dir: ?[]const u8 = null;
        var include_mtp: ?bool = null;
        var moe_hint4l: bool = false;
        var include_vision: bool = true;

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--source") or std.mem.eql(u8, flag, "--source-dir")) {
                source_dir = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--out") or std.mem.eql(u8, flag, "--output")) {
                out_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--dflash2-dir") or std.mem.eql(u8, flag, "--dflash2-model")) {
                const df_path = try nextValue(args, &i);
                if (df_path.len == 0) return error.InvalidArgument;
                dflash2_dir = df_path;
            } else if (std.mem.eql(u8, flag, "--no-mtp")) {
                include_mtp = false;
            } else if (std.mem.eql(u8, flag, "--include-mtp")) {
                include_mtp = true;
            } else if (std.mem.eql(u8, flag, "--moe-hint4l")) {
                moe_hint4l = true;
            } else if (std.mem.eql(u8, flag, "--no-vision")) {
                include_vision = false;
            } else {
                return error.InvalidArgument;
            }
        }
        return .{ .convert_qwen4 = .{
            .source_dir = source_dir orelse return error.MissingArgument,
            .out_path = out_path orelse return error.MissingArgument,
            .dflash2_dir = dflash2_dir,
            .include_mtp = include_mtp,
            .moe_hint4l = moe_hint4l,
            .include_vision = include_vision,
        } };
    }
    if (std.mem.eql(u8, sub, "generate-qwen4")) {
        var model_path: ?[]const u8 = null;
        var tok_path: ?[]const u8 = null;
        var prompt: ?[]const u8 = null;
        var opts = GenerateQwen4Opts{ .model_path = "", .tokenizer_path = "", .prompt = "" };

        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (std.mem.eql(u8, flag, "--model")) {
                model_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--tokenizer")) {
                tok_path = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--chat-template")) {
                opts.chat_template_path = try nextValue(args, &i);
                opts.use_chat_template = true;
            } else if (std.mem.eql(u8, flag, "--chat")) {
                opts.use_chat_template = true;
            } else if (std.mem.eql(u8, flag, "--prompt")) {
                prompt = try nextValue(args, &i);
            } else if (std.mem.eql(u8, flag, "--prompt-file")) {
                const pf = try nextValue(args, &i);
                if (pf.len == 0) return error.InvalidArgument;
                opts.prompt_file = pf;
            } else if (std.mem.eql(u8, flag, "--image")) {
                const img_path = try nextValue(args, &i);
                if (img_path.len == 0 or opts.image_count >= MAX_CLI_IMAGES) return error.InvalidArgument;
                opts.image_paths[opts.image_count] = img_path;
                opts.image_count += 1;
            } else if (std.mem.eql(u8, flag, "--max-tokens")) {
                const raw = try nextValue(args, &i);
                opts.max_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--max-context")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > serve.q4_backend.MAX_QWEN4_CONTEXT) return error.InvalidArgument;
                opts.max_context = val;
            } else if (std.mem.eql(u8, flag, "--prefill-chunk")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.prefill_chunk = val;
            } else if (std.mem.eql(u8, flag, "--kv-quant")) {
                opts.kv_quant = try parseKvQuant(try nextValue(args, &i));
            } else if (std.mem.eql(u8, flag, "--kv-cap")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.initial_kv_cap = val;
            } else if (std.mem.eql(u8, flag, "--kv-hot-tokens")) {
                const raw = try nextValue(args, &i);
                opts.kv_hot_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--kv-cache-dir")) {
                const dir_path = try nextValue(args, &i);
                if (dir_path.len == 0) return error.InvalidArgument;
                opts.kv_cache_dir = dir_path;
            } else if (std.mem.eql(u8, flag, "--kv-cache-ttl-days")) {
                const raw = try nextValue(args, &i);
                opts.kv_cache_ttl_days = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--kv-cache-max-gib")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(u64, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.kv_cache_max_gib = val;
            } else if (std.mem.eql(u8, flag, "--kv-cache-min-tokens")) {
                const raw = try nextValue(args, &i);
                opts.kv_cache_min_tokens = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
            } else if (std.mem.eql(u8, flag, "--no-vision")) {
                opts.load_vision = false;
            } else if (std.mem.eql(u8, flag, "--vision-on-demand")) {
                opts.vision_on_demand = true;
            } else if (std.mem.eql(u8, flag, "--cpu-embed")) {
                opts.cpu_embed = true;
            } else if (std.mem.eql(u8, flag, "--expert-slots")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0) return error.InvalidArgument;
                opts.expert_slots = val;
            } else if (std.mem.eql(u8, flag, "--dflash2-dir") or std.mem.eql(u8, flag, "--dflash2-model")) {
                const df_path = try nextValue(args, &i);
                if (df_path.len == 0) return error.InvalidArgument;
                opts.dflash2_dir = df_path;
            } else if (std.mem.eql(u8, flag, "--draft-mode")) {
                const raw = try nextValue(args, &i);
                if (std.mem.eql(u8, raw, "none")) {
                    opts.draft_mode = .none;
                } else if (std.mem.eql(u8, raw, "cascade")) {
                    opts.draft_mode = .cascade;
                } else {
                    return error.InvalidArgument;
                }
                opts.draft_mode_explicit = true;
            } else if (std.mem.eql(u8, flag, "--draft-k")) {
                const raw = try nextValue(args, &i);
                const val = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidArgument;
                if (val == 0 or val > 7) return error.InvalidArgument;
                opts.draft_k = val;
                opts.draft_k_explicit = true;
            } else if (std.mem.eql(u8, flag, "--ignore-eos")) {
                opts.ignore_eos = true;
            } else if (std.mem.eql(u8, flag, "--stats")) {
                opts.stats = true;
            } else {
                return error.InvalidArgument;
            }
        }
        opts.model_path = model_path orelse return error.MissingArgument;
        opts.tokenizer_path = tok_path orelse return error.MissingArgument;
        if (prompt == null and opts.prompt_file == null) return error.MissingArgument;
        opts.prompt = prompt orelse "";
        return .{ .generate_qwen4 = opts };
    }

    return error.UnknownCommand;
}

fn parseCsvUsizeList(raw: []const u8, out: *[8]usize) CliError!usize {
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t");
        if (trimmed.len == 0) continue;
        if (count >= out.len) return error.InvalidArgument;
        const v = std.fmt.parseInt(usize, trimmed, 10) catch return error.InvalidArgument;
        if (v == 0) return error.InvalidArgument;
        out[count] = v;
        count += 1;
    }
    if (count == 0) return error.InvalidArgument;
    return count;
}

pub fn printVersion(out: *Io.Writer) !void {
    if (std.mem.eql(u8, build_options.macos_min_version, build_options.metal_min_version)) {
        try out.print(
            "refract {s} (macOS {s}+ arm64 / Apple Silicon, Zig 0.17.1, MSL {s})\n",
            .{ build_options.refract_version, build_options.macos_min_version, build_options.metal_std },
        );
    } else {
        try out.print(
            "refract {s} (macOS {s}+ arm64 / Apple Silicon, Zig 0.17.1, MSL {s} [shaders macOS {s}+])\n",
            .{
                build_options.refract_version,
                build_options.macos_min_version,
                build_options.metal_std,
                build_options.metal_min_version,
            },
        );
    }
}

pub fn printUsage(out: *Io.Writer) !void {
    try out.print(
        \\Refract ({s}) — Experimental Apple Silicon–Native PHOTON Hierarchical Inference Engine (Pre-Release)
        \\
        \\Usage:
        \\  refract --version
        \\  refract --help
        \\  refract probe
        \\  refract inspect --model <path.rfrt>
        \\  refract quantize-rfrt --in <in.rfrt> --out <out-hint8.rfrt> [--seed 0x52454652]
        \\  refract generate --model <path.rfrt> --prompt <text> [options]
        \\  refract parity --model <path.rfrt> --prompt <text> [options]
        \\  refract serve --model <path.rfrt> [options]
        \\  refract chat --model <path.rfrt> [options]
        \\  refract convert-qwen38 --teacher-dir <hf_dir> --out <path.rfrt> [--draft-dir <hf_dir>] [--no-vision] [--calib-tokens 512] [--coarse-layers 4] [--gptq]
        \\  refract generate-qwen38 --model <path.rfrt> --tokenizer <tok.json> (--prompt <text> | --prompt-file <path>) [--image <path>]... [--mode photon|vanilla] [--recall exact|coarse] [--recall-top-k 32] [--kv-quant i8|q4|f32] [--rope-yarn-factor 1.0] [--draft-mode none|mtp|external|suffix|dflash2|cascade] [--draft-model <path>] [--dflash2-dir <dir>] [--draft-k 4] [--max-tokens 64] [--stats]
        \\  refract bench-qwen38 --model <path.rfrt> --tokenizer <tok.json> [--draft-model <path.rfrt>] [--dflash2-dir <dir>] [--recall exact|coarse] [--recall-top-k 32] [--kv-quant i8|q4|f32] [--rope-yarn-factor 1.0] [--niah-bench] [--contexts 128,8192,32768] [--max-tokens 64]
        \\  refract convert-qwen4 --source <src_dir> --output <path.rfrt> [--dflash2-dir <dir>] [--no-mtp|--include-mtp] [--moe-hint4l] [--no-vision]
        \\  refract generate-qwen4 --model <path.rfrt> --tokenizer <tok.json> (--prompt <text> | --prompt-file <path>) [--image <path>]... [--chat] [--chat-template <path>] [--max-tokens 64] [--max-context 32768] [--kv-quant i8|f32] [--kv-hot-tokens <N>] [--dflash2-dir <dir>] [--draft-mode cascade|none] [--draft-k 7] [--ignore-eos]
        \\
        \\Generate options:
        \\  --tokenizer <path>                     Hugging Face BPE tokenizer (required when vocab_size != 259)
        \\  --image <path>                         Input image (repeatable; PNG/JPEG/HEIC/WebP via Apple ImageIO)
        \\  --mode <recgen|hiergen|hiergen-meta>   Decoding mode (default: recgen)
        \\  --backend <metal|cpu>                  Execution backend (default: metal)
        \\  --quant <f32|i8|i8-nax16>              Weight precision on Metal (default: i8-nax16 on M5+, else i8)
        \\  --kv-quant <f32|i8>                    Encoder KV cache precision on Metal (default: i8; f32 on CPU)
        \\  --max-tokens <N>                       Maximum generated tokens (default: 64)
        \\  --release-lower-encoders               Release lower-encoder (& vision) KV & weights (default ON in recgen)
        \\  --keep-lower-encoders                  Retain lower-encoder (& vision) weights/KV during recgen decode
        \\  --sparse-recall-k <K>                  Override Lightning-Indexer sparse recall top-K (0=off, 1..64)
        \\  --seed <S> / --temp <T> / --top-k <K> / --top-p <P> / --stats
        \\
        \\Parity options:
        \\  --tokenizer <path> --mode <hiergen|hiergen-meta|recgen> --max-tokens <N>
        \\  --release-lower-encoders --sparse-recall-k <K>
        \\
        \\Serve options (OpenAI HTTP/1.1 + SSE + Tool Calling; auto-detects RFRT v1 arch_tag):
        \\  --tokenizer <path> --chat-template <path> --host <addr> (default: 127.0.0.1) --port <N> (default: 8080)
        \\  --model-id <name> --quant <f32|i8|i8-nax16> --kv-quant <f32|i8>
        \\  --max-concurrency <N> --max-context <N> (default: 4096 dense / 32768 qwen38 & qwen4, up to 262144 qwen38 / 1048576 qwen4)
        \\  --prefill-chunk <tokens> --prefix-cache-entries <N> --keep-lower-encoders --sparse-recall-k <K>
        \\  --kv-cache-dir <path> --kv-cache-ttl-days <N> (default: 7) --kv-cache-max-gib <N> (default: 50) --kv-cache-min-tokens <N> (default: 4096) --kv-hot-tokens <N> (default: 0)
        \\  --qwen38-mode <photon|vanilla> --draft-mode <none|mtp|suffix|dflash2|cascade> --dflash2-model <dir>
        \\  --prefill-w8a8 / --no-prefill-w8a8 (default ON for qwen38-hybrid-photon) --draft-k <1..7> --verify-checksum
        \\  --api-key <key> | --api-key-env <VAR> | --api-key-file <path> [--api-key-strict]
        \\  --timeout <secs> (stall timeout, default: 300) --metrics / --no-metrics
        \\
        \\Chat options (Interactive REPL & --demo-tools):
        \\  --tokenizer <path> --chat-template <path> --system <text> --tools --demo-tools
        \\  --quant <f32|i8|i8-nax16> --kv-quant <f32|i8> --max-tokens <N> --max-context <N>
        \\  --seed <S> --temp <T> --top-k <K> --top-p <P>
        \\
    , .{build_options.refract_version});
}

fn formatGiB(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

fn formatUs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1000.0;
}

fn formatMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
}

fn formatSha256Hex(digest: [model.SHA256_SIZE]u8) [model.SHA256_SIZE * 2]u8 {
    const hex = "0123456789abcdef";
    var out: [model.SHA256_SIZE * 2]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0x0f];
    }
    return out;
}

fn tokenizerVocabCompatible(tok: *const model.Tokenizer, checkpoint_vocab_size: u32) bool {
    const tv = tok.vocabSize();
    if (tv == checkpoint_vocab_size) return true;
    // Allow standard GPU-aligned model embedding padding (e.g. Qwen2.5 151665 -> 151936, Qwen3 151669 -> 151936).
    return tok.* == .bpe and tv >= 1024 and tv < checkpoint_vocab_size and (checkpoint_vocab_size - tv) <= 1024;
}

pub fn resolveTokenizerInDir(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    tokenizer_path: ?[]const u8,
    checkpoint_vocab_size: u32,
    out: *Io.Writer,
) !model.Tokenizer {
    if (tokenizer_path) |path| {
        var tok = try model.Tokenizer.bpeFromFile(allocator, dir, io, path);
        errdefer tok.deinit();
        if (!tokenizerVocabCompatible(&tok, checkpoint_vocab_size)) {
            try out.print(
                "error: tokenizer vocab_size={d} ({s}) does not match checkpoint vocab_size={d}\n",
                .{ tok.vocabSize(), path, checkpoint_vocab_size },
            );
            return error.TokenizerVocabMismatch;
        }
        return tok;
    }
    if (checkpoint_vocab_size == model.ByteTokenizer.VOCAB_SIZE) {
        return model.Tokenizer.byteTokenizer();
    }
    try out.print(
        "error: checkpoint vocab_size={d} requires --tokenizer <path/to/tokenizer.json> (built-in ByteTokenizer only supports vocab_size={d})\n",
        .{ checkpoint_vocab_size, model.ByteTokenizer.VOCAB_SIZE },
    );
    return error.TokenizerRequired;
}

pub fn resolveTokenizerForCheckpoint(
    allocator: std.mem.Allocator,
    io: Io,
    tokenizer_path: ?[]const u8,
    checkpoint_vocab_size: u32,
    out: *Io.Writer,
) !model.Tokenizer {
    return resolveTokenizerInDir(allocator, Io.Dir.cwd(), io, tokenizer_path, checkpoint_vocab_size, out);
}

fn encodePromptWithTokenizer(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    prompt: []const u8,
    vocab_size: u32,
    out: *Io.Writer,
) ![]u32 {
    if (!tokenizerVocabCompatible(tok, vocab_size)) {
        try out.print(
            "error: tokenizer vocab_size={d} does not match checkpoint vocab_size={d}\n",
            .{ tok.vocabSize(), vocab_size },
        );
        return error.TokenizerVocabMismatch;
    }
    const ids = try tok.encode(allocator, prompt);
    errdefer allocator.free(ids);
    for (ids) |id| {
        if (id >= vocab_size) return error.PromptTokenOutOfVocab;
    }
    return ids;
}

fn decodeTokensWithTokenizer(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    ids: []const u32,
) ![]u8 {
    return tok.decodeWithOptions(allocator, ids, .{ .skip_special_tokens = true }) catch {
        return formatRawTokenIds(allocator, ids);
    };
}

fn formatRawTokenIds(allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);
    for (ids, 0..) |id, i| {
        if (i > 0) try list.append(allocator, ' ');
        var num_buf: [24]u8 = undefined;
        const text = std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch unreachable;
        try list.appendSlice(allocator, text);
    }
    return list.toOwnedSlice(allocator);
}

fn printCounters(out: *Io.Writer, counters: *const generation.GenerationCounters, num_levels: usize) !void {
    try out.print("counters.tokens                : prefilled={d} emitted={d} ingested={d} eos_hit={}\n", .{
        counters.tokens_prefilled,
        counters.tokens_emitted,
        counters.tokens_ingested,
        counters.eos_hit,
    });
    for (0..num_levels) |lvl| {
        try out.print(
            "counters.level[{d}]             : enc_prefill={d} enc_decode={d} chunker_prefill={d} chunker_decode={d} conv={d} dec_steps={d} cache_upd={d} dec_resets={d}\n",
            .{
                lvl + 1,
                counters.enc_prefill_invocations[lvl],
                counters.enc_decode_invocations[lvl],
                counters.chunker_prefill_invocations[lvl],
                counters.chunker_decode_invocations[lvl],
                counters.converter_invocations[lvl],
                counters.decoder_local_steps[lvl],
                counters.cache_updates[lvl],
                counters.dec_kv_resets[lvl],
            },
        );
    }
    try out.print("counters.recgen                : bottleneck_updates={d} fallback_reencode={d} fallback_hiergen={d}\n", .{
        counters.recgen_bottleneck_updates,
        counters.fallback_reencode_count,
        counters.fallback_to_hiergen_count,
    });
    if (counters.recall_materializations > 0) {
        try out.print("counters.sparse_recall         : recall_materializations={d}\n", .{
            counters.recall_materializations,
        });
    }
}

pub fn countersEqual(
    a: *const generation.GenerationCounters,
    b: *const generation.GenerationCounters,
    num_levels: usize,
) bool {
    if (a.tokens_ingested != b.tokens_ingested or
        a.tokens_prefilled != b.tokens_prefilled or
        a.tokens_emitted != b.tokens_emitted or
        a.eos_hit != b.eos_hit or
        a.recgen_bottleneck_updates != b.recgen_bottleneck_updates or
        a.speculative_tokens_discarded_on_eos != b.speculative_tokens_discarded_on_eos or
        a.fallback_reencode_count != b.fallback_reencode_count or
        a.fallback_to_hiergen_count != b.fallback_to_hiergen_count or
        a.fallback_reason != b.fallback_reason or
        a.recall_materializations != b.recall_materializations)
    {
        return false;
    }
    for (0..num_levels) |lvl| {
        if (a.enc_prefill_invocations[lvl] != b.enc_prefill_invocations[lvl] or
            a.enc_decode_invocations[lvl] != b.enc_decode_invocations[lvl] or
            a.chunker_prefill_invocations[lvl] != b.chunker_prefill_invocations[lvl] or
            a.chunker_decode_invocations[lvl] != b.chunker_decode_invocations[lvl] or
            a.converter_invocations[lvl] != b.converter_invocations[lvl] or
            a.decoder_local_steps[lvl] != b.decoder_local_steps[lvl] or
            a.cache_updates[lvl] != b.cache_updates[lvl] or
            a.dec_kv_resets[lvl] != b.dec_kv_resets[lvl])
        {
            return false;
        }
    }
    return true;
}

pub fn runProbe(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var device = try metal.Device.initDefault();
    defer device.deinit();

    const info = &device.info;

    try out.print("=== Refract Apple Silicon Metal Probe ===\n", .{});
    try out.print("build_version                  : {s}\n", .{build_options.refract_version});
    try out.print("macos_deployment_target        : {s}+\n", .{build_options.macos_min_version});
    try out.print("metal_shader_std               : {s} (macOS {s}+)\n", .{
        build_options.metal_std,
        build_options.metal_min_version,
    });
    try out.print("metal_device_name              : {s}\n", .{info.name()});
    try out.print("metal_device_count             : {d}\n", .{info.device_count});
    try out.print("metal_registry_id              : 0x{x}\n", .{info.registry_id});
    try out.print("has_unified_memory             : {}\n", .{info.has_unified_memory});
    try out.print("recommended_max_working_set    : {d} bytes ({d:.2} GiB)\n", .{
        info.recommended_max_working_set_size,
        formatGiB(info.recommended_max_working_set_size),
    });
    try out.print("max_buffer_length              : {d} bytes ({d:.2} GiB)\n", .{
        info.max_buffer_length,
        formatGiB(info.max_buffer_length),
    });
    try out.print("max_threadgroup_memory         : {d} bytes\n", .{info.max_threadgroup_memory_length});
    try out.print("max_threads_per_threadgroup    : ({d}, {d}, {d})\n", .{
        info.max_threads_per_threadgroup[0],
        info.max_threads_per_threadgroup[1],
        info.max_threads_per_threadgroup[2],
    });
    try out.print("highest_apple_gpu_family       : Apple{d}\n", .{info.highest_apple_family});
    try out.print("gpu_families                   : Apple7={} Apple8={} Apple9={} Apple10={} Apple11={}\n", .{
        info.supports_apple7,
        info.supports_apple8,
        info.supports_apple9,
        info.supports_apple10,
        info.supports_apple11,
    });
    try out.print("metal_api_families             : Metal3={} Metal4={}\n", .{
        info.supports_metal3,
        info.supports_metal4,
    });
    try out.print("metal4_runtime_probes          : MTL4CommandQueue={} MTL4Compiler={} MTLTensor={} MTLTensorAttachments={}\n", .{
        info.supports_mtl4_command_queue,
        info.supports_mtl4_compiler,
        info.supports_mtl4_tensor,
        info.supports_mtl4_tensor_attachments,
    });
    try out.print("gpu_timestamp_frequency_hz     : {d}\n", .{info.timestamp_frequency_hz});
    try out.print("supports_bfloat16              : {}\n", .{info.supports_bfloat16});
    try out.print("embedded_probe_metallib_bytes  : {d}\n", .{metal.probe_metallib_bytes.len});
    try out.print("embedded_photon_metallib_bytes : {d}\n", .{metal.photon_ops_metallib_bytes.len});

    var profiler = metal.Profiler.init(true);
    const res = try probe.runFullSelfTest(allocator, &device, &profiler);

    try out.print("\n=== Metal Compute & Memory Self-Test (Synthetic Fixture) ===\n", .{});
    try out.print("pipeline_limits                : max_tg={d} simd_width={d}\n", .{
        res.vec_add_pipeline_max_tg,
        res.vec_add_pipeline_simd_width,
    });
    try out.print("vec_add_f32 (N={d})         : max_abs_err={e:.3} host_submit={d:.1}us gpu={d:.1}us (valid={})\n", .{
        res.vec_add_count,
        res.vec_add_max_abs_err,
        formatUs(res.vec_add_timing.host_submit_to_complete_ns),
        formatUs(res.vec_add_timing.gpu_duration_ns),
        res.vec_add_timing.gpu_timestamps_valid,
    });
    try out.print("dot_2stage_f32 (N={d})      : cpu_f64={d:.6} gpu_f32={d:.6} abs_err={e:.3} rel_err={e:.3} dispatches={d} host_submit={d:.1}us gpu={d:.1}us (valid={})\n", .{
        res.dot_count,
        res.dot_cpu_f64,
        res.dot_gpu_f32,
        res.dot_abs_err,
        res.dot_rel_err,
        res.dot_timing.dispatch_count,
        formatUs(res.dot_timing.host_submit_to_complete_ns),
        formatUs(res.dot_timing.gpu_duration_ns),
        res.dot_timing.gpu_timestamps_valid,
    });
    try out.print("private_blit ({d} bytes)   : verified={} host_submit={d:.1}us gpu={d:.1}us (valid={})\n", .{
        res.private_blit_bytes,
        res.private_blit_verified,
        formatUs(res.private_blit_timing.host_submit_to_complete_ns),
        formatUs(res.private_blit_timing.gpu_duration_ns),
        res.private_blit_timing.gpu_timestamps_valid,
    });
    try out.print("tracked_buffer_accounting      : live_buffers={d} live_allocated={d} peak_allocated={d}\n", .{
        device.accounting.live_buffer_count,
        device.accounting.totalAllocatedBytes(),
        res.peak_allocated_bytes,
    });
    try out.print("driver_current_allocated_bytes : before={d} peak={d} after={d}\n", .{
        res.driver_allocated_before,
        res.driver_allocated_peak,
        res.driver_allocated_after,
    });

    const summary = profiler.summary();
    try out.print("profiler_summary               : samples={d} total_dispatches={d} total_host_submit={d:.1}us total_gpu={d:.1}us\n", .{
        summary.sample_count,
        summary.total_dispatches,
        formatUs(summary.total_host_submit_to_complete_ns),
        formatUs(summary.total_gpu_duration_ns),
    });

    const vec_ok = res.vec_add_max_abs_err == 0.0;
    const dot_ok = res.dot_rel_err <= 1e-5;
    const accounting_ok = device.accounting.live_buffer_count == 0 and device.accounting.totalAllocatedBytes() == 0;
    const passed = vec_ok and dot_ok and res.private_blit_verified and accounting_ok;

    try out.print("self_test_status               : {s}\n", .{if (passed) "PASS" else "FAIL"});
    if (!passed) return error.ParityFailed;
}

pub fn inspectReader(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
    source_label: []const u8,
    out: *Io.Writer,
) !void {
    const meta = reader.meta();
    const prov = reader.provenance();
    const sha_hex = formatSha256Hex(reader.sha256());

    var manifest = try model.generateExpectedManifestWithVision(allocator, meta, reader.visionHeader());
    defer manifest.deinit();

    var lower_encoder_bytes: u64 = 0;
    var core_decode_bytes: u64 = 0;
    var vision_tower_bytes: u64 = 0;
    var lower_encoder_tensors: usize = 0;
    var core_decode_tensors: usize = 0;
    var vision_tower_tensors: usize = 0;
    var hint8_tensors: usize = 0;
    for (manifest.tensors) |*exp| {
        const entry_opt = reader.findEntry(exp.name());
        const b: u64 = if (entry_opt) |e| e.byte_size else @intCast(try exp.byteSize());
        if (entry_opt) |e| {
            if (e.dtype == .hint8_b256) hint8_tensors += 1;
        }
        switch (exp.group) {
            .lower_encoder => {
                lower_encoder_bytes += b;
                lower_encoder_tensors += 1;
            },
            .top_encoder, .decoder_and_head => {
                core_decode_bytes += b;
                core_decode_tensors += 1;
            },
            .vision_tower => {
                vision_tower_bytes += b;
                vision_tower_tensors += 1;
            },
        }
    }

    try out.print("=== Refract RFRT v{d} Checkpoint Inspection ===\n", .{reader.formatVersion()});
    try out.print("source                         : {s}\n", .{source_label});
    try out.print("file_bytes                     : {d}\n", .{reader.rawBytes().len});
    try out.print("format                         : RFRT v{d} ({s})\n", .{ reader.formatVersion(), model.ARCH_TAG });
    try out.print("spec_version                   : {s}\n", .{prov.specVersion()});
    try out.print("is_synthetic_fixture           : {}\n", .{prov.is_synthetic_fixture});
    try out.print("provenance_seed                : {d}\n", .{prov.seed});
    try out.print("sha256                         : {s}\n", .{&sha_hex});
    try out.print("dtype                          : {s}\n", .{meta.dtype.name()});
    try out.print("num_levels                     : {d}\n", .{meta.num_levels});
    try out.print("vocab_size                     : {d}\n", .{meta.vocab_size});
    try out.print("enc_embed_dim                  : {d}\n", .{meta.enc_embed_dim});
    try out.print("dec_embed_dim                  : {d}\n", .{meta.dec_embed_dim});
    try out.print("max_seq_len                    : {d}\n", .{meta.max_seq_len});
    try out.print("start_latent_mode              : {s}\n", .{@tagName(meta.start_latent_mode)});
    try out.print("rope_theta                     : {d:.1}\n", .{meta.rope_theta});
    try out.print("norm_eps                       : {e:.2}\n", .{meta.norm_eps});
    try out.print("flags                          : 0x{x} (vision={} qkv_bias={} qk_norm={} nope_mask={} stride_rope={} hint8={})\n", .{
        reader.flags(),
        reader.hasVision(),
        meta.has_qkv_bias,
        meta.has_qk_norm,
        meta.hasAnyNopeMask(),
        meta.use_stride_rope,
        reader.hasHint8Weights(),
    });
    try out.print("has_hint8_weights              : {} ({d} hint8_b256 tensors)\n", .{
        reader.hasHint8Weights(),
        hint8_tensors,
    });
    try out.print("local_swa_window               : {d} (dec[1] split-region SWA, ring_slots={d})\n", .{
        meta.local_swa_window,
        @as(u64, meta.local_swa_window) + 1,
    });
    {
        var meta_stride: u64 = 1;
        for (0..meta.num_levels) |lvl| meta_stride *= meta.levels[lvl].chunk_size;
        try out.print("sparse_recall_top_k            : {d} (lightning-indexer 3-branch recall, <= {d} raw tokens)\n", .{
            meta.sparse_recall_top_k,
            @as(u64, meta.sparse_recall_top_k) * meta_stride,
        });
    }
    {
        const d_top: u64 = meta.levels[meta.num_levels - 1].hidden_dim;
        const idx_params: u64 = 2 * @as(u64, meta.lightning_indexer_dim) * d_top + @as(u64, meta.lightning_indexer_heads);
        try out.print("lightning_indexer              : dim={d} heads={d} head_dim={d} (+{d} params, FP32 in core_decode_group)\n", .{
            meta.lightning_indexer_dim,
            meta.lightning_indexer_heads,
            meta.lightning_indexer_dim / meta.lightning_indexer_heads,
            idx_params,
        });
    }

    for (0..meta.num_levels) |lvl| {
        const lm = meta.levels[lvl];
        if (lm.enc_nope_mask != 0 or lm.dec_nope_mask != 0) {
            try out.print(
                "level[{d}]                       : C={d} R={d} D={d} d_ff={d} heads={d}/{d} head_dim={d} enc_layers={d} dec_layers={d} chunker={s} enc_nope=0x{x} dec_nope=0x{x}\n",
                .{
                    lvl + 1,
                    lm.chunk_size,
                    lm.prefix_len,
                    lm.hidden_dim,
                    lm.d_ff,
                    lm.n_heads,
                    lm.n_kv_heads,
                    lm.head_dim,
                    lm.enc_layers,
                    lm.dec_layers,
                    @tagName(lm.chunker_type),
                    lm.enc_nope_mask,
                    lm.dec_nope_mask,
                },
            );
        } else {
            try out.print(
                "level[{d}]                       : C={d} R={d} D={d} d_ff={d} heads={d}/{d} head_dim={d} enc_layers={d} dec_layers={d} chunker={s}\n",
                .{
                    lvl + 1,
                    lm.chunk_size,
                    lm.prefix_len,
                    lm.hidden_dim,
                    lm.d_ff,
                    lm.n_heads,
                    lm.n_kv_heads,
                    lm.head_dim,
                    lm.enc_layers,
                    lm.dec_layers,
                    @tagName(lm.chunker_type),
                },
            );
        }
    }

    if (reader.visionHeader()) |vh| {
        try out.print(
            "vision_tower                   : arch={s} img={d} patch={d} merge={d}x{d} layers={d} dim={d} heads={d} mlp={d} proj={s} inj_level={d} img_tok={d}\n",
            .{
                @tagName(vh.vision_arch),
                vh.image_size,
                vh.patch_size,
                vh.spatial_merge_size,
                vh.spatial_merge_size,
                vh.vision_layers,
                vh.vision_hidden_dim,
                vh.vision_heads,
                vh.vision_mlp_dim,
                @tagName(vh.projector_type),
                vh.injection_level,
                vh.image_token_id,
            },
        );
    }

    try out.print("tensor_count                   : {d}\n", .{reader.tensorCount()});
    try out.print("total_parameters               : {d}\n", .{reader.totalParameters()});
    if (vision_tower_tensors > 0) {
        try out.print("vision_tower_group_bytes       : {d} ({d} tensors)\n", .{ vision_tower_bytes, vision_tower_tensors });
    }
    try out.print("lower_encoder_group_bytes      : {d} ({d} tensors)\n", .{ lower_encoder_bytes, lower_encoder_tensors });
    try out.print("core_decode_group_bytes        : {d} ({d} tensors)\n", .{ core_decode_bytes, core_decode_tensors });
    try out.print("total_tensor_bytes             : {d}\n", .{vision_tower_bytes + lower_encoder_bytes + core_decode_bytes});
    try out.print("validation_status              : VALID\n", .{});
}

pub fn inspectQwen38Reader(
    reader: *const qwen38.Q38pReader,
    source_label: []const u8,
    out: *Io.Writer,
) !void {
    const hdr = reader.header;
    const sha_hex = formatSha256Hex(reader.sha256);
    const hint8_count = reader.countHint8Tensors();

    var num_gdn: usize = 0;
    var num_full: usize = 0;
    for (reader.layer_types) |lt| {
        switch (lt) {
            .linear_attention => num_gdn += 1,
            .full_attention => num_full += 1,
        }
    }

    try out.print("=== Refract RFRT v{d} Checkpoint Inspection ===\n", .{hdr.format_version});
    try out.print("source                         : {s}\n", .{source_label});
    try out.print("file_bytes                     : {d}\n", .{reader.file_len});
    try out.print("format                         : RFRT v1 (qwen38-hybrid-photon)\n", .{});
    try out.print("arch_tag                       : {s}\n", .{model.ARCH_TAG_QWEN38_HYBRID});
    try out.print("is_synthetic_fixture           : {}\n", .{hdr.isSynthetic()});
    try out.print("sha256                         : {s}\n", .{&sha_hex});
    try out.print("flags                          : 0x{x} (hint8={} embed_f16={} coarse={} mtp={} tied={} vision={} drafter={})\n", .{
        hdr.flags,
        hdr.hasHint8Weights(),
        hdr.embedIsF16(),
        hdr.hasHybridCoarse(),
        hdr.hasMtp(),
        hdr.tiedEmbeddings(),
        hdr.hasVision(),
        hdr.hasDrafter(),
    });
    try out.print("has_hint8_weights              : {} ({d} hint8_pc tensors)\n", .{
        hdr.hasHint8Weights(),
        hint8_count,
    });
    try out.print("layers                         : {d}L = {d} GDN + {d} full\n", .{
        hdr.num_hidden_layers,
        num_gdn,
        num_full,
    });
    try out.print("hidden_size                    : {d}\n", .{hdr.hidden_size});
    try out.print("intermediate_size              : {d}\n", .{hdr.intermediate_size});
    try out.print("vocab_size                     : {d}\n", .{hdr.vocab_size});
    try out.print("max_position_embeddings        : {d}\n", .{hdr.max_position_embeddings});
    try out.print("rope_theta                     : {d:.1} (yarn_factor={d:.2})\n", .{ hdr.rope_theta, hdr.rope_yarn_factor });
    try out.print("has_mtp                        : {}\n", .{hdr.hasMtp()});
    if (hdr.hasVision()) {
        const vm = hdr.toVisionMetadata();
        try out.print(
            "has_vision                     : true (depth={d} D={d} H={d} hd={d} ff={d} out={d} mrope_section=[{d},{d},{d}])\n",
            .{
                vm.depth,
                vm.hidden_size,
                vm.num_heads,
                vm.headDim(),
                vm.intermediate_size,
                vm.out_hidden_size,
                hdr.mrope_section[0],
                hdr.mrope_section[1],
                hdr.mrope_section[2],
            },
        );
    } else {
        try out.print("has_vision                     : false\n", .{});
    }
    if (hdr.hasDrafter()) {
        try out.print("has_drafter                    : true (layers={d} block_size={d} taps=[", .{
            hdr.dflash2_num_hidden_layers,
            hdr.dflash2_block_size,
        });
        const tap_n: usize = @min(@as(usize, hdr.dflash2_num_target_taps), hdr.dflash2_target_layer_ids.len);
        for (0..tap_n) |ti| {
            if (ti > 0) try out.print(",", .{});
            try out.print("{d}", .{hdr.dflash2_target_layer_ids[ti]});
        }
        try out.print("] selector_top_k={d})\n", .{hdr.dflash2_selector_top_k});
    } else {
        try out.print("has_drafter                    : false\n", .{});
    }
    try out.print("coarse_layers                  : [", .{});
    for (0..hdr.selected_coarse_count) |i| {
        if (i > 0) try out.print(",", .{});
        try out.print("{d}", .{hdr.selected_coarse_layers[i]});
    }
    try out.print("] (swa_window={d} chunk={d} prefix={d})\n", .{
        hdr.swa_window,
        hdr.coarse_chunk_size,
        hdr.prefix_len,
    });
    try out.print("tensor_count                   : {d}\n", .{hdr.num_tensors});
    try out.print("total_tensor_bytes             : {d}\n", .{hdr.total_data_bytes});
    try out.print("validation_status              : VALID\n", .{});
}

pub fn inspectQwen4File(
    rf: *const qwen4.Q4RfrtFile,
    source_label: []const u8,
    out: *Io.Writer,
) !void {
    const hdr = &rf.header;
    const cfg = &hdr.config;
    var num_gdn: usize = 0;
    var num_full: usize = 0;
    for (cfg.layer_types) |lt| {
        switch (lt) {
            .linear_attention => num_gdn += 1,
            .full_attention => num_full += 1,
        }
    }
    var gpu_bytes: u64 = 0;
    var mmap_bytes: u64 = 0;
    for (rf.entries) |e| {
        switch (e.residency) {
            .gpu => gpu_bytes += e.byte_len,
            .host_mmap => mmap_bytes += e.byte_len,
        }
    }

    try out.print("=== Refract RFRT v{d} Checkpoint Inspection ===\n", .{qwen4.rfrt_io.Q4_FORMAT_VERSION});
    try out.print("source                         : {s}\n", .{source_label});
    try out.print("file_bytes                     : {d}\n", .{hdr.file_size});
    try out.print("format                         : RFRT v1 ({s})\n", .{model.ARCH_TAG_QWEN4_MOE});
    try out.print("arch_tag                       : {s}\n", .{model.ARCH_TAG_QWEN4_MOE});
    try out.print("flags                          : 0x{x} (hint8_pc={} ple={} vision={} dflash2={} tied={})\n", .{
        hdr.flags,
        (hdr.flags & qwen4.rfrt_io.FLAG_Q4_HINT8_PC) != 0,
        (hdr.flags & qwen4.rfrt_io.FLAG_Q4_HAS_PLE) != 0,
        (hdr.flags & qwen4.rfrt_io.FLAG_Q4_HAS_VISION) != 0,
        hdr.hasDFlash2(),
        (hdr.flags & qwen4.rfrt_io.FLAG_Q4_TIED_EMBEDDINGS) != 0,
    });
    try out.print("layers                         : {d}L = {d} GDN + {d} QSA full\n", .{
        cfg.num_hidden_layers,
        num_gdn,
        num_full,
    });
    try out.print("hidden_size                    : {d}\n", .{cfg.hidden_size});
    try out.print("vocab_size                     : {d}\n", .{cfg.vocab_size});
    try out.print("max_position_embeddings        : {d}\n", .{cfg.max_position_embeddings});
    try out.print("moe                            : {d} experts, top-{d} (ff={d}, shared={d})\n", .{
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size,
    });
    try out.print("tensor_count                   : {d} (gpu_bytes={d}, host_mmap_bytes={d})\n", .{
        hdr.tensor_count,
        gpu_bytes,
        mmap_bytes,
    });
    try out.print("validation_status              : VALID\n", .{});
}

pub fn runInspect(allocator: std.mem.Allocator, io: Io, opts: InspectOpts, out: *Io.Writer) !void {
    if (isQwen4Checkpoint(io, opts.model_path)) {
        var rf = try qwen4.Q4RfrtFile.open(allocator, Io.Dir.cwd(), io, opts.model_path);
        defer rf.deinit();
        try inspectQwen4File(&rf, opts.model_path, out);
        return;
    }
    if (isQ38pCheckpoint(io, opts.model_path)) {
        var reader = try qwen38.Q38pReader.open(allocator, io, opts.model_path, true);
        defer reader.deinit();
        try inspectQwen38Reader(&reader, opts.model_path, out);
        return;
    }
    var reader = try model.CheckpointReader.openFile(allocator, Io.Dir.cwd(), io, opts.model_path);
    defer reader.deinit();
    try inspectReader(allocator, &reader, opts.model_path, out);
}

fn convertDenseTensorToF32(
    allocator: std.mem.Allocator,
    dtype: core.DType,
    raw_bytes: []const u8,
    numel: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, numel);
    errdefer allocator.free(out);
    switch (dtype) {
        .f32 => {
            for (0..numel) |i| {
                const bits = std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
        .f16 => {
            for (0..numel) |i| {
                const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                out[i] = @floatCast(h);
            }
        },
        .bf16 => {
            for (0..numel) |i| {
                const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                out[i] = (core.Bf16{ .bits = bits }).toF32();
            }
        },
        else => return error.InvalidArgument,
    }
    return out;
}

/// Converts any dense `"photon-hierarchical"` `.rfrt` checkpoint into a canonical `RFRT v1`
/// checkpoint with on-disk `hint8_b256` (`I8-H256-B256F`) linear projection weights and fresh SHA-256.
pub fn runQuantizeRfrt(
    allocator: std.mem.Allocator,
    io: Io,
    opts: QuantizeRfrtOpts,
    out: *Io.Writer,
) !QuantizeRfrtReport {
    if (opts.in_path.len == 0 or opts.out_path.len == 0 or std.mem.eql(u8, opts.in_path, opts.out_path)) {
        return error.InvalidArgument;
    }
    var reader = try model.CheckpointReader.openFile(allocator, Io.Dir.cwd(), io, opts.in_path);
    defer reader.deinit();

    const vision_opt: ?model.VisionHeader = if (reader.visionHeader()) |vh| vh.* else null;
    var writer = try model.CheckpointWriter.initWithVision(
        allocator,
        reader.meta().*,
        vision_opt,
        reader.provenance(),
    );
    defer writer.deinit();

    var owned_hint8: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_hint8.items) |buf| allocator.free(buf);
        owned_hint8.deinit(allocator);
    }

    var quantized_tensors: usize = 0;
    var copied_tensors: usize = 0;

    for (reader.entries()) |entry| {
        if (entry.dtype != .hint8_b256 and model.isHint8EligibleTensor(entry.name, entry.shape)) {
            const rows = entry.shape.dims[0];
            const cols = entry.shape.dims[1];
            const raw = try reader.tensorBytes(entry.name);
            const f32_buf = try convertDenseTensorToF32(allocator, entry.dtype, raw, rows * cols);
            defer allocator.free(f32_buf);

            const packed_h8 = try core.quant.packHint8B256Cpu(allocator, f32_buf, rows, cols, opts.seed);
            owned_hint8.append(allocator, packed_h8) catch |err| {
                allocator.free(packed_h8);
                return err;
            };
            const td = try model.TensorData.fromHint8Bytes(entry.name, rows, cols, packed_h8);
            try writer.addTensor(td);
            quantized_tensors += 1;
        } else {
            const raw = try reader.tensorBytes(entry.name);
            try writer.addTensor(.{
                .name = entry.name,
                .dtype = entry.dtype,
                .shape = entry.shape,
                .bytes = raw,
            });
            copied_tensors += 1;
        }
    }

    const out_bytes = try writer.writeToOwnedBytes(allocator);
    defer allocator.free(out_bytes);
    try model.writeFileChunked(Io.Dir.cwd(), io, opts.out_path, out_bytes);

    var sha256: [model.SHA256_SIZE]u8 = undefined;
    @memcpy(&sha256, out_bytes[out_bytes.len - model.SHA256_SIZE ..]);
    const sha_hex = formatSha256Hex(sha256);

    const in_bytes: u64 = @intCast(reader.rawBytes().len);
    const out_len: u64 = @intCast(out_bytes.len);
    const ratio: f64 = if (out_len > 0)
        @as(f64, @floatFromInt(in_bytes)) / @as(f64, @floatFromInt(out_len))
    else
        1.0;

    try out.print(
        "RFRT v1 hint8_b256 quantization complete:\n  in={s} ({d} bytes)\n  out={s} ({d} bytes, {d:.2}x compression)\n  quantized_tensors={d} copied_tensors={d} seed=0x{x}\n  sha256={s}\n",
        .{
            opts.in_path,
            in_bytes,
            opts.out_path,
            out_len,
            ratio,
            quantized_tensors,
            copied_tensors,
            opts.seed,
            &sha_hex,
        },
    );
    try out.flush();

    return .{
        .in_bytes = in_bytes,
        .out_bytes = out_len,
        .quantized_tensors = quantized_tensors,
        .copied_tensors = copied_tensors,
        .sha256 = sha256,
    };
}

pub fn generateFromReaderWithTokenizer(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
    tok: *const model.Tokenizer,
    opts: GenerateOpts,
    out: *Io.Writer,
) !void {
    const meta = reader.meta();
    const prov = reader.provenance();
    const prompt_ids = try encodePromptWithTokenizer(allocator, tok, opts.prompt, meta.vocab_size, out);
    defer allocator.free(prompt_ids);

    const sampling = try opts.samplingConfig();
    const eos_id: ?u32 = tok.eosId();

    const cli_images = opts.images();
    var decoded_tensors: std.ArrayList(core.HostTensor) = .empty;
    defer {
        for (decoded_tensors.items) |*t| t.deinit();
        decoded_tensors.deinit(allocator);
    }
    var segments: std.ArrayList(vision.PromptSegment) = .empty;
    defer segments.deinit(allocator);

    var extra_visual_ctx: usize = 0;
    if (cli_images.len > 0) {
        const vh = try reader.requireVision();
        var inj_stride: usize = 1;
        for (0..vh.injection_level) |lvl| {
            inj_stride *= meta.levels[lvl].chunk_size;
        }
        const vtok_per_img: usize = @intCast(try vh.numVisualTokens());
        for (cli_images) |img_path| {
            var rgba = try vision.decodeFile(img_path, vision.image_io.DEFAULT_MAX_DIM);
            defer rgba.deinit();
            var resized = try vision.resizeRgba8Bilinear(allocator, rgba.view(), vh.image_size, vh.image_size);
            defer resized.deinit();
            var norm = try vision.normalizeToPlanarChw(allocator, resized.view(), vh.image_mean, vh.image_std);
            errdefer norm.deinit();
            try decoded_tensors.append(allocator, norm);
        }
        for (decoded_tensors.items) |*t| {
            try segments.append(allocator, .{ .image = .{ .tiles_nchw = t } });
        }
        if (prompt_ids.len > 0) {
            try segments.append(allocator, .{ .text = prompt_ids });
        }
        extra_visual_ctx = cli_images.len * vtok_per_img * inj_stride;
    }

    const min_ctx = extra_visual_ctx + prompt_ids.len + opts.max_tokens + 16;
    const max_ctx = @max(min_ctx, @as(usize, meta.max_seq_len));

    const do_release_lower = opts.release_lower_encoders and opts.mode == .rec_gen;

    const sess_cfg = generation.SessionConfig{
        .mode = opts.mode,
        .max_context_tokens = max_ctx,
        .eos_token_id = eos_id,
        .ignore_eos = false,
        // Retain during prefill when lower-encoder release is enabled so we can measure
        // the exact combined session+weights release transition right after prefill.
        .retain_encoder_for_multiturn = do_release_lower,
        .sparse_recall_top_k_override = opts.sparse_recall_k,
        .sampling = sampling,
    };

    switch (opts.backend) {
        .metal => {
            var device = try metal.Device.initDefault();
            defer device.deinit();
            var kernels = try metal.PhotonKernelLib.init(&device);
            defer kernels.deinit();

            const effective_quant: metal.photon_weights.WeightPrecision = opts.quant orelse
                if (device.info.supports_apple10 and device.info.supports_metal4) .i8_row_f16 else .i8_row;
            const effective_kv_quant: metal.KvPrecision = opts.kv_quant orelse .i8;

            var weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, reader, .{
                .precision = effective_quant,
            });
            defer weights.deinit();
            const load_comp = weights.compressionStats();

            var session = try metal.MetalSession.initWithKvPrecision(
                allocator,
                &device,
                &kernels,
                null,
                &weights,
                sess_cfg,
                effective_kv_quant,
            );
            defer session.deinit();

            const t0 = metal.profiler.hostTimeNs();
            if (cli_images.len > 0) {
                _ = try session.prefillMultimodal(segments.items, .{});
            } else {
                try session.prefill(prompt_ids);
            }
            const t_prefill = metal.profiler.hostTimeNs();

            var release_report: ?metal.MetalFullReleaseReport = null;
            var dual_release_report: ?metal.MetalDualReleaseReport = null;
            var vision_release_bytes: u64 = 0;
            if (do_release_lower) {
                if (weights.hasVision()) {
                    const dual = session.releaseVisionAndLowerEncoders(&weights);
                    dual_release_report = dual;
                    vision_release_bytes = dual.vision.allocated_bytes_released;
                    release_report = .{ .session = dual.session, .weights = dual.weights };
                } else {
                    release_report = session.releaseLowerEncodersAndWeights(&weights);
                }
            }

            var gen_res = try session.generate(allocator, .{
                .max_new_tokens = opts.max_tokens,
                .capture_pre_sample_logits = false,
            });
            defer gen_res.deinit();
            const t_done = metal.profiler.hostTimeNs();

            const decoded = try decodeTokensWithTokenizer(allocator, tok, gen_res.tokens);
            defer allocator.free(decoded);
            try out.print("{s}\n", .{decoded});

            if (opts.stats) {
                const prefill_ns = t_prefill -| t0;
                const decode_ns = t_done -| t_prefill;
                const total_ns = t_done -| t0;
                const prefill_tok_s: f64 = if (prefill_ns > 0)
                    @as(f64, @floatFromInt(prompt_ids.len)) * 1e9 / @as(f64, @floatFromInt(prefill_ns))
                else
                    0.0;
                const decode_tok_s: f64 = if (decode_ns > 0)
                    @as(f64, @floatFromInt(gen_res.tokens.len)) * 1e9 / @as(f64, @floatFromInt(decode_ns))
                else
                    0.0;
                const mem = session.memoryReport();

                try out.print("\n=== Refract Generation Stats ===\n", .{});
                try out.print("backend                        : metal ({s})\n", .{device.info.name()});
                try out.print("mode                           : {s}\n", .{modeName(opts.mode)});
                try out.print("quant                          : {s} (compression={d:.2}x overall, {d:.2}x linear, fp32_ref={d}B -> resident={d}B, quantized_mats={d})\n", .{
                    effective_quant.name(),
                    load_comp.overall_compression_ratio,
                    load_comp.linear_compression_ratio,
                    load_comp.fp32_reference_bytes,
                    load_comp.resident_tensor_bytes,
                    load_comp.quantized_matrix_count,
                });
                {
                    var fp32_enc_kv_ref: u64 = 0;
                    for (session.enc_kv) |*c| {
                        if (c.isAllocated()) {
                            fp32_enc_kv_ref += 2 * @as(u64, @intCast(c.n_layers)) * @as(u64, @intCast(c.capacity)) * @as(u64, @intCast(c.n_kv_heads)) * @as(u64, @intCast(c.head_dim)) * @sizeOf(f32);
                        }
                    }
                    const kv_ratio: f64 = if (mem.enc_kv_allocated_bytes > 0)
                        @as(f64, @floatFromInt(fp32_enc_kv_ref)) / @as(f64, @floatFromInt(mem.enc_kv_allocated_bytes))
                    else
                        1.0;
                    try out.print("kv_quant                       : {s} (enc_kv_alloc={d}B vs fp32_ref={d}B, ratio={d:.2}x)\n", .{
                        effective_kv_quant.name(),
                        mem.enc_kv_allocated_bytes,
                        fp32_enc_kv_ref,
                        kv_ratio,
                    });
                }
                if (effective_quant.isQuantizedI8()) {
                    try out.print("int8_dispatches                : matvec={d} matmul={d} nax_w8a32={d} nax_w8a16={d}\n", .{
                        session.gpu_stats.int8_matvec_dispatches,
                        session.gpu_stats.int8_matmul_dispatches,
                        session.gpu_stats.int8_nax_f32_dispatches,
                        session.gpu_stats.int8_nax_f16_dispatches,
                    });
                }
                try out.print("is_synthetic_fixture           : {}\n", .{prov.is_synthetic_fixture});
                try out.print("prompt_tokens                  : {d}\n", .{prompt_ids.len});
                try out.print("generated_tokens               : {d} (stop={s})\n", .{ gen_res.tokens.len, @tagName(gen_res.stop_reason) });
                try out.print("ttft_ms                        : {d:.3}\n", .{formatMs(prefill_ns)});
                try out.print("prefill_tok_per_s              : {d:.1}\n", .{prefill_tok_s});
                try out.print("decode_tok_per_s               : {d:.1}\n", .{decode_tok_s});
                try out.print("total_ms                       : {d:.3}\n", .{formatMs(total_ns)});
                try out.print("metal_gpu_ms                   : {d:.3} (host_submit={d:.3}ms, prefill_cbs={d}, decode_cbs={d}, dispatches={d})\n", .{
                    formatMs(session.gpu_stats.total_gpu_ns),
                    formatMs(session.gpu_stats.total_host_submit_to_complete_ns),
                    session.gpu_stats.prefill_command_buffers,
                    session.gpu_stats.decode_command_buffers,
                    session.gpu_stats.total_dispatches,
                });
                try out.print("lower_encoder_decode_dispatches: {d}\n", .{session.gpu_stats.lower_encoder_decode_dispatches});
                if (cli_images.len > 0 or weights.hasVision()) {
                    try out.print("vision_dispatches              : prefill={d} decode={d}\n", .{
                        session.gpu_stats.vision_prefill_dispatches,
                        session.gpu_stats.vision_decode_dispatches,
                    });
                    if (session.gpu_stats.vision_encode_gpu_ns > 0) {
                        try out.print("vision_encode_gpu_ms           : {d:.3}\n", .{formatMs(session.gpu_stats.vision_encode_gpu_ns)});
                    }
                }
                if (do_release_lower and (cli_images.len > 0 or weights.hasVision())) {
                    try out.print("vision_release_bytes           : {d}\n", .{vision_release_bytes});
                }
                try printCounters(out, &session.counters, weights.config.num_levels);
                try out.print("memory.kv_bytes                : enc_logical={d} enc_alloc={d} (lower={d} top={d}) dec_logical={d} dec_alloc={d}\n", .{
                    mem.enc_kv_logical_bytes,
                    mem.enc_kv_allocated_bytes,
                    mem.lower_enc_kv_allocated_bytes,
                    mem.top_enc_kv_allocated_bytes,
                    mem.dec_kv_logical_bytes,
                    mem.dec_kv_allocated_bytes,
                });
                try out.print("memory.swa_ring_bytes          : window={d} ring_slots={d} logical={d} alloc={d}\n", .{
                    weights.config.local_swa_window,
                    @as(u64, weights.config.local_swa_window) + 1,
                    session.swaKvLogicalBytes(),
                    session.swaKvAllocatedBytes(),
                });
                if (session.effectiveSparseRecallK() > 0) {
                    try out.print("sparse_recall                  : sparse_recall_k={d} indexer_routing_mode={s} recall_materializations={d} recall_kv_alloc={d} recall_kv_logical={d} indexer_kv_alloc={d} history_tokens_bytes={d}\n", .{
                        session.effectiveSparseRecallK(),
                        session.indexerRoutingMode(),
                        session.counters.recall_materializations,
                        session.recallKvAllocatedBytes(),
                        session.recallKvLogicalBytes(),
                        session.indexerKvAllocatedBytes(),
                        session.historyTokensBytes(),
                    });
                }
                try out.print("memory.weights_bytes           : logical={d} allocated={d} (lower_released={})\n", .{
                    mem.weights_logical_bytes,
                    mem.weights_allocated_bytes,
                    weights.lowerEncodersReleased(),
                });
                try out.print("memory.device_bytes            : tracked_logical={d} tracked_alloc={d} live_buffers={d} driver_current={d}\n", .{
                    mem.device_tracked_logical_bytes,
                    mem.device_tracked_allocated_bytes,
                    mem.device_live_buffers,
                    mem.driver_current_allocated_bytes,
                });
                if (dual_release_report) |dual| {
                    try out.print("dual_release                   : vision_alloc_freed={d} lower_session_freed={d} lower_weights_freed={d} total_alloc_freed={d} tracked={d}->{d} driver={d}->{d}\n", .{
                        dual.vision.allocated_bytes_released,
                        dual.session.totalAllocatedBytesReleased(),
                        dual.weights.allocated_bytes_released,
                        dual.totalAllocatedBytesReleased(),
                        dual.vision.tracked_allocated_before,
                        dual.weights.tracked_allocated_after,
                        dual.vision.driver_allocated_before,
                        dual.weights.driver_allocated_after,
                    });
                }
                if (release_report) |rep| {
                    try out.print("lower_encoder_release          : session_alloc_freed={d} weights_alloc_freed={d} total_alloc_freed={d} tracked={d}->{d} driver={d}->{d}\n", .{
                        rep.session.totalAllocatedBytesReleased(),
                        rep.weights.allocated_bytes_released,
                        rep.totalAllocatedBytesReleased(),
                        rep.session.tracked_allocated_before,
                        rep.weights.tracked_allocated_after,
                        rep.session.driver_allocated_before,
                        rep.weights.driver_allocated_after,
                    });
                }
            }
        },
        .cpu => {
            if (opts.quant) |q| {
                if (q.isQuantizedI8()) {
                    try out.print(
                        "error: --quant {s} is only supported with --backend metal (CPU reference backend supports --quant f32 only)\n",
                        .{q.name()},
                    );
                    return error.InvalidArgument;
                }
            }
            if (opts.kv_quant) |kvq| {
                if (kvq == .i8) {
                    try out.print(
                        "error: --kv-quant {s} is only supported with --backend metal (CPU reference backend supports --kv-quant f32 only)\n",
                        .{kvq.name()},
                    );
                    return error.InvalidArgument;
                }
            }
            var loaded = try generation.loadWeightsFromReader(allocator, reader);
            defer loaded.deinit();

            var rec_weights_opt: ?generation.RecGenWeights = if (do_release_lower)
                try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &loaded.weights)
            else
                null;
            defer if (rec_weights_opt) |*rw| rw.deinit();

            var session = if (rec_weights_opt) |*rw|
                try generation.GenerationSession.initWithRecGenWeights(allocator, rw, sess_cfg)
            else
                try generation.GenerationSession.init(allocator, &loaded.weights, sess_cfg);
            defer session.deinit();

            const t0 = metal.profiler.hostTimeNs();
            if (cli_images.len > 0) {
                var vis_w = try vision.VisionWeights.loadFromCheckpointReader(allocator, reader);
                defer vis_w.deinit();
                _ = try vision.prefillMultimodalCpu(&session, &vis_w, segments.items, .{});
            } else {
                try generation.runPrefill(&session, prompt_ids);
            }
            const t_prefill = metal.profiler.hostTimeNs();

            var cpu_release: ?generation.ReleaseReport = null;
            if (do_release_lower) {
                cpu_release = session.releaseLowerEncodersAndWeights();
            }

            var gen_res = try generation.generate(allocator, &session, .{
                .max_new_tokens = opts.max_tokens,
                .capture_pre_sample_logits = false,
            });
            defer gen_res.deinit();
            const t_done = metal.profiler.hostTimeNs();

            const decoded = try decodeTokensWithTokenizer(allocator, tok, gen_res.tokens);
            defer allocator.free(decoded);
            try out.print("{s}\n", .{decoded});

            if (opts.stats) {
                const prefill_ns = t_prefill -| t0;
                const decode_ns = t_done -| t_prefill;
                const total_ns = t_done -| t0;
                const prefill_tok_s: f64 = if (prefill_ns > 0)
                    @as(f64, @floatFromInt(prompt_ids.len)) * 1e9 / @as(f64, @floatFromInt(prefill_ns))
                else
                    0.0;
                const decode_tok_s: f64 = if (decode_ns > 0)
                    @as(f64, @floatFromInt(gen_res.tokens.len)) * 1e9 / @as(f64, @floatFromInt(decode_ns))
                else
                    0.0;

                try out.print("\n=== Refract Generation Stats ===\n", .{});
                try out.print("backend                        : cpu (FP32 reference)\n", .{});
                try out.print("mode                           : {s}\n", .{modeName(opts.mode)});
                try out.print("is_synthetic_fixture           : {}\n", .{prov.is_synthetic_fixture});
                try out.print("prompt_tokens                  : {d}\n", .{prompt_ids.len});
                try out.print("generated_tokens               : {d} (stop={s})\n", .{ gen_res.tokens.len, @tagName(gen_res.stop_reason) });
                try out.print("ttft_ms                        : {d:.3}\n", .{formatMs(prefill_ns)});
                try out.print("prefill_tok_per_s              : {d:.1}\n", .{prefill_tok_s});
                try out.print("decode_tok_per_s               : {d:.1}\n", .{decode_tok_s});
                try out.print("total_ms                       : {d:.3}\n", .{formatMs(total_ns)});
                try printCounters(out, &session.counters, loaded.weights.config.num_levels);
                try out.print("memory.kv_bytes                : enc_logical={d} dec_logical={d} total_alloc={d} lower_enc_alloc={d}\n", .{
                    session.totalEncoderKvLogicalBytes(),
                    session.totalDecoderKvLogicalBytes(),
                    session.totalAllocatedKvBytes(),
                    session.lowerEncoderAllocatedKvBytes(),
                });
                if (session.effectiveSparseRecallK() > 0) {
                    try out.print("sparse_recall                  : sparse_recall_k={d} indexer_routing_mode={s} recall_materializations={d} recall_kv_alloc={d} recall_kv_logical={d} indexer_kv_alloc={d} history_tokens_bytes={d}\n", .{
                        session.effectiveSparseRecallK(),
                        session.indexerRoutingMode(),
                        session.counters.recall_materializations,
                        session.recallKvAllocatedBytes(),
                        session.recallKvLogicalBytes(),
                        session.indexerKvAllocatedBytes(),
                        session.historyTokensBytes(),
                    });
                }
                if (cpu_release) |rep| {
                    try out.print("lower_encoder_release          : kv_freed={d} open_state_freed={d} weights_freed={d} total_freed={d}\n", .{
                        rep.kv_bytes_released,
                        rep.open_state_bytes_released,
                        rep.weight_bytes_released,
                        rep.totalBytesReleased(),
                    });
                }
            }
        },
    }
}

pub fn generateFromReader(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
    opts: GenerateOpts,
    out: *Io.Writer,
) !void {
    if (opts.tokenizer_path != null) return error.InvalidArgument;
    const vocab_size = reader.meta().vocab_size;
    if (vocab_size != model.ByteTokenizer.VOCAB_SIZE) {
        try out.print(
            "error: checkpoint vocab_size={d} requires --tokenizer <path/to/tokenizer.json> (built-in ByteTokenizer only supports vocab_size={d})\n",
            .{ vocab_size, model.ByteTokenizer.VOCAB_SIZE },
        );
        return error.TokenizerRequired;
    }
    const tok = model.Tokenizer.byteTokenizer();
    try generateFromReaderWithTokenizer(allocator, reader, &tok, opts, out);
}

pub fn runGenerate(allocator: std.mem.Allocator, io: Io, opts: GenerateOpts, out: *Io.Writer) !void {
    var reader = try model.CheckpointReader.openFile(allocator, Io.Dir.cwd(), io, opts.model_path);
    defer reader.deinit();
    var tok = try resolveTokenizerForCheckpoint(allocator, io, opts.tokenizer_path, reader.meta().vocab_size, out);
    defer tok.deinit();
    try generateFromReaderWithTokenizer(allocator, &reader, &tok, opts, out);
}

pub fn parityFromReaderWithTokenizer(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
    tok: *const model.Tokenizer,
    opts: ParityOpts,
    out: *Io.Writer,
) !ParityReport {
    const meta = reader.meta();
    const prov = reader.provenance();
    const prompt_ids = try encodePromptWithTokenizer(allocator, tok, opts.prompt, meta.vocab_size, out);
    defer allocator.free(prompt_ids);

    const eos_id: ?u32 = tok.eosId();
    const min_ctx = prompt_ids.len + opts.max_tokens + 16;
    const max_ctx = @max(min_ctx, @as(usize, meta.max_seq_len));

    const sess_cfg = generation.SessionConfig{
        .mode = opts.mode,
        .max_context_tokens = max_ctx,
        .eos_token_id = eos_id,
        .ignore_eos = false,
        .retain_encoder_for_multiturn = opts.release_lower_encoders,
        .sparse_recall_top_k_override = opts.sparse_recall_k,
        .sampling = .{ .mode = .greedy, .seed = 0 },
    };

    // CPU reference side
    var loaded = try generation.loadWeightsFromReader(allocator, reader);
    defer loaded.deinit();
    var cpu_rec_opt: ?generation.RecGenWeights = if (opts.release_lower_encoders)
        try generation.RecGenWeights.fromPhotonWeightsClone(allocator, &loaded.weights)
    else
        null;
    defer if (cpu_rec_opt) |*rw| rw.deinit();

    var cpu_sess = if (cpu_rec_opt) |*rw|
        try generation.GenerationSession.initWithRecGenWeights(allocator, rw, sess_cfg)
    else
        try generation.GenerationSession.init(allocator, &loaded.weights, sess_cfg);
    defer cpu_sess.deinit();

    try generation.runPrefill(&cpu_sess, prompt_ids);
    const cpu_prefill_logits = try allocator.dupe(f32, try cpu_sess.nextLogits());
    defer allocator.free(cpu_prefill_logits);

    var cpu_released_bytes: u64 = 0;
    if (opts.release_lower_encoders) {
        const rep = cpu_sess.releaseLowerEncodersAndWeights();
        cpu_released_bytes = rep.totalBytesReleased();
    }

    var cpu_res = try generation.generate(allocator, &cpu_sess, .{
        .max_new_tokens = opts.max_tokens,
        .capture_pre_sample_logits = true,
    });
    defer cpu_res.deinit();

    // Apple Silicon Metal side
    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var metal_weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, reader, .{});
    defer metal_weights.deinit();

    var metal_sess = try metal.MetalSession.init(allocator, &device, &kernels, &metal_weights, sess_cfg);
    defer metal_sess.deinit();

    try metal_sess.prefill(prompt_ids);
    const metal_prefill_logits = try metal_sess.nextLogits();

    var prefill_max_err: f32 = 0.0;
    for (cpu_prefill_logits, metal_prefill_logits) |cv, mv| {
        const diff = @abs(cv - mv);
        if (diff > prefill_max_err) prefill_max_err = diff;
    }

    var metal_released_bytes: u64 = 0;
    var driver_before: u64 = device.driverCurrentAllocatedBytes();
    var driver_after: u64 = driver_before;
    if (opts.release_lower_encoders) {
        const rep = metal_sess.releaseLowerEncodersAndWeights(&metal_weights);
        metal_released_bytes = rep.totalAllocatedBytesReleased();
        driver_before = rep.session.driver_allocated_before;
        driver_after = rep.weights.driver_allocated_after;
    }

    var metal_res = try metal_sess.generate(allocator, .{
        .max_new_tokens = opts.max_tokens,
        .capture_pre_sample_logits = true,
    });
    defer metal_res.deinit();

    const tokens_match = std.mem.eql(u32, cpu_res.tokens, metal_res.tokens);
    const stop_match = cpu_res.stop_reason == metal_res.stop_reason;
    const counters_match = countersEqual(&cpu_sess.counters, &metal_sess.counters, loaded.weights.config.num_levels);

    var decode_max_err: f32 = 0.0;
    if (cpu_res.pre_sample_logits) |cl| {
        if (metal_res.pre_sample_logits) |ml| {
            const cmp_len = @min(cl.len, ml.len);
            for (cl[0..cmp_len], ml[0..cmp_len]) |cv, mv| {
                const diff = @abs(cv - mv);
                if (diff > decode_max_err) decode_max_err = diff;
            }
        }
    }

    const overall_max_err = @max(prefill_max_err, decode_max_err);
    const lower_dispatches = metal_sess.gpu_stats.lower_encoder_decode_dispatches;
    const recgen_lower_ok = if (opts.mode == .rec_gen) lower_dispatches == 0 else true;
    const release_ok = if (opts.release_lower_encoders and loaded.weights.config.num_levels >= 2)
        metal_released_bytes > 0 and cpu_released_bytes > 0 and metal_weights.lowerEncodersReleased()
    else
        true;

    const passed = overall_max_err <= opts.max_abs_tolerance and
        tokens_match and
        stop_match and
        counters_match and
        recgen_lower_ok and
        release_ok;

    try out.print("=== Refract CPU vs Apple Silicon Metal Parity ===\n", .{});
    try out.print("metal_device                   : {s}\n", .{device.info.name()});
    try out.print("mode                           : {s}\n", .{modeName(opts.mode)});
    try out.print("is_synthetic_fixture           : {}\n", .{prov.is_synthetic_fixture});
    try out.print("prompt_tokens                  : {d}\n", .{prompt_ids.len});
    try out.print("generated_tokens               : cpu={d} metal={d} (match={}, stop_match={})\n", .{
        cpu_res.tokens.len,
        metal_res.tokens.len,
        tokens_match,
        stop_match,
    });
    try out.print("max_abs_logit_err              : overall={e:.3} (prefill={e:.3} decode={e:.3}, tol={e:.1})\n", .{
        overall_max_err,
        prefill_max_err,
        decode_max_err,
        opts.max_abs_tolerance,
    });
    try out.print("counters_match                 : {}\n", .{counters_match});
    try out.print("lower_encoder_decode_dispatches: {d}\n", .{lower_dispatches});
    if (opts.release_lower_encoders) {
        try out.print("lower_encoder_release          : cpu_freed={d} metal_alloc_freed={d} driver={d}->{d}\n", .{
            cpu_released_bytes,
            metal_released_bytes,
            driver_before,
            driver_after,
        });
    }
    try out.print("metal_gpu_ms                   : {d:.3} (host_submit={d:.3}ms, dispatches={d})\n", .{
        formatMs(metal_sess.gpu_stats.total_gpu_ns),
        formatMs(metal_sess.gpu_stats.total_host_submit_to_complete_ns),
        metal_sess.gpu_stats.total_dispatches,
    });
    try out.print("parity_status                  : {s}\n", .{if (passed) "PASS" else "FAIL"});

    const report = ParityReport{
        .prefill_max_abs_err = prefill_max_err,
        .decode_max_abs_err = decode_max_err,
        .overall_max_abs_err = overall_max_err,
        .tokens_generated = metal_res.tokens.len,
        .tokens_match = tokens_match,
        .stop_reason_match = stop_match,
        .counters_match = counters_match,
        .lower_encoder_decode_dispatches = lower_dispatches,
        .lower_encoder_bytes_released_metal = metal_released_bytes,
        .lower_encoder_bytes_released_cpu = cpu_released_bytes,
        .driver_allocated_before_release = driver_before,
        .driver_allocated_after_release = driver_after,
        .passed = passed,
    };
    if (!passed) return error.ParityFailed;
    return report;
}

pub fn parityFromReader(
    allocator: std.mem.Allocator,
    reader: *const model.CheckpointReader,
    opts: ParityOpts,
    out: *Io.Writer,
) !ParityReport {
    if (opts.tokenizer_path != null) return error.InvalidArgument;
    const vocab_size = reader.meta().vocab_size;
    if (vocab_size != model.ByteTokenizer.VOCAB_SIZE) {
        try out.print(
            "error: checkpoint vocab_size={d} requires --tokenizer <path/to/tokenizer.json> (built-in ByteTokenizer only supports vocab_size={d})\n",
            .{ vocab_size, model.ByteTokenizer.VOCAB_SIZE },
        );
        return error.TokenizerRequired;
    }
    const tok = model.Tokenizer.byteTokenizer();
    return parityFromReaderWithTokenizer(allocator, reader, &tok, opts, out);
}

pub fn runParity(allocator: std.mem.Allocator, io: Io, opts: ParityOpts, out: *Io.Writer) !ParityReport {
    var reader = try model.CheckpointReader.openFile(allocator, Io.Dir.cwd(), io, opts.model_path);
    defer reader.deinit();
    var tok = try resolveTokenizerForCheckpoint(allocator, io, opts.tokenizer_path, reader.meta().vocab_size, out);
    defer tok.deinit();
    return parityFromReaderWithTokenizer(allocator, &reader, &tok, opts, out);
}

fn defaultModelIdFromPath(path: []const u8) []const u8 {
    const base = std.fs.path.basename(path);
    if (std.mem.endsWith(u8, base, ".rfrt") and base.len > 5) {
        return base[0 .. base.len - 5];
    }
    return if (base.len > 0) base else "refract-local";
}

/// Peeks the canonical unified `RFRT v1` header via `model.peekRfrtArchKind`
/// to detect `qwen38-hybrid-photon` checkpoints strictly by header metadata.
pub fn isQ38pCheckpoint(io: Io, model_path: []const u8) bool {
    const file = Io.Dir.cwd().openFile(io, model_path, .{}) catch return false;
    defer file.close(io);
    var hdr: [model.FIXED_HEADER_SIZE]u8 = undefined;
    const n = file.readPositionalAll(io, &hdr, 0) catch return false;
    if (n < 48) return false;
    const kind = model.peekRfrtArchKind(hdr[0..n]) catch return false;
    return kind == .qwen38_hybrid_photon;
}

pub fn isQwen4Checkpoint(io: Io, model_path: []const u8) bool {
    const file = Io.Dir.cwd().openFile(io, model_path, .{}) catch return false;
    defer file.close(io);
    var hdr: [model.FIXED_HEADER_SIZE]u8 = undefined;
    const n = file.readPositionalAll(io, &hdr, 0) catch return false;
    if (n < 48) return false;
    const kind = model.peekRfrtArchKind(hdr[0..n]) catch return false;
    return kind == .qwen4_moe;
}

fn peekQ38pHeader(io: Io, model_path: []const u8) !qwen38.Q38pHeader {
    const file = try Io.Dir.cwd().openFile(io, model_path, .{});
    defer file.close(io);
    var hdr_buf: [qwen38.q38p_io.Q38P_HEADER_BYTES]u8 = undefined;
    const n = try file.readPositionalAll(io, &hdr_buf, 0);
    return qwen38.Q38pHeader.decodeSlice(hdr_buf[0..n]);
}

pub fn resolveChatTemplate(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    explicit_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
) !?serve.ChatTemplate {
    if (explicit_path) |path| {
        return try serve.ChatTemplate.loadFromFile(allocator, dir, io, path);
    }
    if (tokenizer_path) |tok_path| {
        if (try serve.ChatTemplate.autoDiscoverForTokenizer(allocator, dir, io, tok_path)) |tmpl| {
            return tmpl;
        }
        // Fallback: check sibling `hf_model_api.json` (used by local HF cache snapshots).
        const parent = std.fs.path.dirname(tok_path);
        const api_path = if (parent) |p|
            if (p.len > 0) try std.fmt.allocPrint(allocator, "{s}/hf_model_api.json", .{p}) else try allocator.dupe(u8, "hf_model_api.json")
        else
            try allocator.dupe(u8, "hf_model_api.json");
        defer allocator.free(api_path);
        if (serve.ChatTemplate.loadFromFile(allocator, dir, io, api_path)) |tmpl| {
            return tmpl;
        } else |_| {}
    }
    return null;
}

pub fn runServe(io: Io, opts: ServeOpts, out: *Io.Writer) !void {
    if (isQ38pCheckpoint(io, opts.model_path)) {
        return runServeQ38p(io, opts, out);
    }
    if (isQwen4Checkpoint(io, opts.model_path)) {
        return runServeQwen4(io, opts, out);
    }

    // Use thread-safe malloc-backed allocator so per-request memory is reclaimed immediately.
    const alloc = std.heap.c_allocator;

    var reader = try model.CheckpointReader.openFile(alloc, Io.Dir.cwd(), io, opts.model_path);
    defer reader.deinit();

    var tok = try resolveTokenizerForCheckpoint(alloc, io, opts.tokenizer_path, reader.meta().vocab_size, out);
    defer tok.deinit();

    var chat_tmpl = try resolveChatTemplate(alloc, Io.Dir.cwd(), io, opts.chat_template_path, opts.tokenizer_path);
    defer if (chat_tmpl) |*ct| ct.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();

    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const effective_quant: metal.photon_weights.WeightPrecision = opts.quant orelse
        if (device.info.supports_apple10 and device.info.supports_metal4) .i8_row_f16 else .i8_row;
    const effective_kv_quant: metal.KvPrecision = opts.kv_quant orelse .i8;

    var weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(alloc, &device, &reader, .{
        .precision = effective_quant,
    });
    defer weights.deinit();

    var int8_lib: ?metal.int8_kernels.Int8KernelLib = if (weights.precision.isQuantizedI8())
        try metal.int8_kernels.Int8KernelLib.init(&device)
    else
        null;
    defer if (int8_lib) |*ik| ik.deinit();

    const model_id = opts.model_id orelse defaultModelIdFromPath(opts.model_path);
    const max_ctx = @max(opts.max_context_tokens, @as(usize, reader.meta().max_seq_len));

    var srv = try serve.RefractServer.init(alloc, io, &device, &kernels, &weights, &tok, .{
        .host = opts.host,
        .port = opts.port,
        .model_id = model_id,
        .max_concurrency = opts.max_concurrency,
        .max_context_tokens = max_ctx,
        .prefill_chunk_tokens = opts.prefill_chunk_tokens,
        .stall_timeout_ms = opts.timeout_secs *| 1_000,
        .kv_precision = effective_kv_quant,
        .sparse_recall_top_k_override = opts.sparse_recall_k,
        .retain_encoder_for_multiturn = opts.keep_lower_encoders,
        .prefix_cache = .{ .max_entries = opts.prefix_cache_entries },
        .chat_template = if (chat_tmpl) |*ct| ct else null,
        .auth = .{
            .api_key = opts.api_key,
            .api_key_env = opts.api_key_env,
            .api_key_file = opts.api_key_file,
            .strict = opts.api_key_strict,
        },
        .enable_metrics = opts.enable_metrics,
        .borrowed_int8_kernels = if (int8_lib) |*ik| ik else null,
    });
    defer srv.deinit();

    serve.server.installSignalHandlers();
    try srv.startBackground();

    try out.print(
        "Refract Server listening on http://{s}:{d} (model={s}, quant={s}, kv_quant={s}, max_concurrency={d}, prefill_chunk={d}, prefix_cache={d}, jinja_template={}, auth={}, metrics={}, timeout={d}s, device={s})\n",
        .{
            opts.host,
            srv.boundPort(),
            model_id,
            effective_quant.name(),
            effective_kv_quant.name(),
            opts.max_concurrency,
            opts.prefill_chunk_tokens,
            opts.prefix_cache_entries,
            chat_tmpl != null,
            srv.auth.isEnabled(),
            opts.enable_metrics,
            opts.timeout_secs,
            device.info.name(),
        },
    );
    try out.flush();

    while (!serve.server.signalStopRequested() and !srv.stopping.load(.acquire)) {
        io.sleep(.fromMilliseconds(50), .awake) catch break;
    }

    try out.print("Refract Server shutting down...\n", .{});
    try out.flush();
    srv.stop();
}

fn runServeQ38p(io: Io, opts: ServeOpts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;

    const hdr = try peekQ38pHeader(io, opts.model_path);

    const effective_max_ctx: usize = if (opts.max_context_explicit)
        opts.max_context_tokens
    else
        serve.q38p_backend.DEFAULT_Q38P_MAX_CONTEXT;
    if (effective_max_ctx == 0 or effective_max_ctx > serve.q38p_backend.MAX_Q38P_CONTEXT) {
        return error.InvalidArgument;
    }

    const effective_prefill_chunk: usize = if (opts.prefill_chunk_explicit and opts.prefill_chunk_tokens > 0)
        opts.prefill_chunk_tokens
    else
        qwen38.PREFILL_CHUNK_TOKENS;
    const effective_kv_quant: metal.KvPrecision = opts.kv_quant orelse .i8;

    var tok = try resolveTokenizerForCheckpoint(alloc, io, opts.tokenizer_path, hdr.vocab_size, out);
    defer tok.deinit();

    var chat_tmpl = try resolveChatTemplate(alloc, Io.Dir.cwd(), io, opts.chat_template_path, opts.tokenizer_path);
    defer if (chat_tmpl) |*ct| ct.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();

    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const q38p_mode: serve.Q38pMode = switch (opts.qwen38_mode) {
        .photon => .photon,
        .vanilla => .vanilla,
    };
    const dflash2_dir: ?[]const u8 = if (opts.dflash2_model_path != null)
        opts.dflash2_model_path
    else if (hdr.hasDrafter())
        null
    else if (opts.draft_mode == .dflash2 or opts.draft_mode == .cascade)
        DEFAULT_DFLASH2_DIR
    else
        null;

    var engine = try serve.Q38pServeEngine.initFromPath(alloc, io, &device, &photon_kernels, opts.model_path, .{
        .mode = q38p_mode,
        .draft_mode = opts.draft_mode,
        .draft_mode_explicit = opts.draft_mode_explicit,
        .dflash2_dir = dflash2_dir,
        .draft_k = opts.draft_k,
        .max_context_tokens = effective_max_ctx,
        .prefill_chunk_tokens = effective_prefill_chunk,
        .prefill_w8a8 = opts.prefill_w8a8,
        .kv_precision = effective_kv_quant,
        .verify_checksum = opts.verify_checksum,
        .load_vision = true,
    });
    defer engine.deinit();

    const model_id = opts.model_id orelse defaultModelIdFromPath(opts.model_path);

    var srv = try serve.RefractServer.initQ38p(alloc, io, &device, engine, &tok, .{
        .host = opts.host,
        .port = opts.port,
        .model_id = model_id,
        .max_concurrency = opts.max_concurrency,
        .max_context_tokens = effective_max_ctx,
        .prefill_chunk_tokens = effective_prefill_chunk,
        .stall_timeout_ms = opts.timeout_secs *| 1_000,
        .kv_precision = effective_kv_quant,
        .chat_template = if (chat_tmpl) |*ct| ct else null,
        .auth = .{
            .api_key = opts.api_key,
            .api_key_env = opts.api_key_env,
            .api_key_file = opts.api_key_file,
            .strict = opts.api_key_strict,
        },
        .enable_metrics = opts.enable_metrics,
    });
    defer srv.deinit();

    serve.server.installSignalHandlers();
    try srv.startBackground();

    const driver_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
    const weights_mib = @as(f64, @floatFromInt(engine.totalGpuWeightBytes())) / (1024.0 * 1024.0);
    const template_name: []const u8 = if (chat_tmpl != null) "jinja2" else "chatml-fallback";

    try out.print(
        "Refract Server listening on http://{s}:{d} (arch=qwen38-hybrid-photon, model={s}, qwen38_mode={s}, quant={s}, max_context={d}, prefill_chunk={d}, prefill_w8a8={}, draft_mode={s}, vision={}, embedded_drafter={}, kv_quant={s}, gpu_mib={d:.1}, weights_mib={d:.1}, chat_template={s}, auth={}, metrics={}, timeout={d}s, device={s})\n",
        .{
            opts.host,
            srv.boundPort(),
            model_id,
            q38p_mode.name(),
            engine.quantName(),
            effective_max_ctx,
            effective_prefill_chunk,
            engine.w8a8Active(),
            engine.draftMode().name(),
            engine.hasVision(),
            engine.hasEmbeddedDrafter(),
            engine.kvQuantName(),
            driver_mib,
            weights_mib,
            template_name,
            srv.auth.isEnabled(),
            opts.enable_metrics,
            opts.timeout_secs,
            device.info.name(),
        },
    );
    try out.flush();

    while (!serve.server.signalStopRequested() and !srv.stopping.load(.acquire)) {
        io.sleep(.fromMilliseconds(50), .awake) catch break;
    }

    try out.print("Refract Server shutting down...\n", .{});
    try out.flush();
    srv.stop();
}

fn runServeQwen4(io: Io, opts: ServeOpts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;

    var reader = try qwen4.Q4RfrtFile.open(alloc, Io.Dir.cwd(), io, opts.model_path);
    const vocab_size: u32 = @intCast(reader.header.config.vocab_size);
    const has_dflash2_in_file = reader.header.hasDFlash2();
    reader.deinit();

    const effective_max_ctx: usize = if (opts.max_context_explicit)
        opts.max_context_tokens
    else
        serve.q4_backend.DEFAULT_QWEN4_MAX_CONTEXT;
    if (effective_max_ctx == 0 or effective_max_ctx > serve.q4_backend.MAX_QWEN4_CONTEXT) {
        return error.InvalidArgument;
    }

    const effective_prefill_chunk: usize = if (opts.prefill_chunk_explicit and opts.prefill_chunk_tokens > 0)
        opts.prefill_chunk_tokens
    else
        serve.q4_backend.DEFAULT_QWEN4_PREFILL_CHUNK;
    const effective_kv_quant: metal.KvPrecision = opts.kv_quant orelse .i8;
    const has_dflash2_dir = opts.dflash2_model_path != null;
    if (opts.draft_mode_explicit and opts.draft_mode != .cascade and opts.draft_mode != .none) {
        try out.print(
            "Error: Qwen4 only supports --draft-mode cascade (SAM + DFlash-2-Agent) or none; '{s}' is not supported.\n",
            .{opts.draft_mode.name()},
        );
        try out.flush();
        return error.InvalidArgument;
    }
    const effective_draft_mode: qwen38.DraftMode = if (opts.draft_mode_explicit)
        opts.draft_mode
    else if (has_dflash2_dir or has_dflash2_in_file)
        .cascade
    else
        .none;
    if (effective_draft_mode == .cascade and !has_dflash2_dir and !has_dflash2_in_file) {
        try out.print(
            "Error: Qwen4 --draft-mode cascade requires embedded DFlash-2 in '{s}' or --dflash2-dir <path>.\n",
            .{opts.model_path},
        );
        try out.flush();
        return error.InvalidArgument;
    }

    var tok = try resolveTokenizerForCheckpoint(alloc, io, opts.tokenizer_path, vocab_size, out);
    defer tok.deinit();

    var chat_tmpl = try resolveChatTemplate(alloc, Io.Dir.cwd(), io, opts.chat_template_path, opts.tokenizer_path);
    defer if (chat_tmpl) |*ct| ct.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();

    const default_q4_k: usize = 7;
    const t_load0 = metal.profiler.hostTimeNs();
    var engine = serve.Qwen4ServeEngine.create(alloc, &device, Io.Dir.cwd(), io, opts.model_path, .{
        .max_context_tokens = effective_max_ctx,
        .initial_kv_cap = opts.initial_kv_cap,
        .kv_hot_tokens = opts.kv_hot_tokens,
        .kv_cache_dir = opts.kv_cache_dir,
        .kv_cache_ttl_days = opts.kv_cache_ttl_days,
        .kv_cache_max_gib = opts.kv_cache_max_gib,
        .kv_cache_min_tokens = opts.kv_cache_min_tokens,
        .load_vision = opts.load_vision,
        .vision_on_demand = opts.vision_on_demand,
        .cpu_embed = opts.cpu_embed,
        .expert_slots = opts.expert_slots,
        .prefill_chunk = effective_prefill_chunk,
        .kv_precision = effective_kv_quant,
        .draft_mode = effective_draft_mode,
        .draft_k = if (opts.draft_k_explicit) @min(opts.draft_k, default_q4_k) else default_q4_k,
        .dflash2_dir = opts.dflash2_model_path,
    }) catch |err| {
        if (err == error.ObsoleteCheckpointRequiresReconvert) {
            try out.print(
                "Error: '{s}' is an obsolete Qwen4 checkpoint (missing canonical HINT8-PC or legacy format). Re-run `refract convert-qwen4` to build a canonical pure 8-bit HINT8-PC checkpoint.\n",
                .{opts.model_path},
            );
            try out.flush();
        }
        return err;
    };
    defer engine.destroy();
    const load_ms = formatMs(metal.profiler.hostTimeNs() -| t_load0);

    const model_id = opts.model_id orelse defaultModelIdFromPath(opts.model_path);

    var srv = try serve.RefractServer.initQwen4(alloc, io, &device, engine, &tok, .{
        .host = opts.host,
        .port = opts.port,
        .model_id = model_id,
        .max_concurrency = opts.max_concurrency,
        .max_context_tokens = effective_max_ctx,
        .prefill_chunk_tokens = effective_prefill_chunk,
        .stall_timeout_ms = opts.timeout_secs *| 1_000,
        .kv_precision = effective_kv_quant,
        .chat_template = if (chat_tmpl) |*ct| ct else null,
        .auth = .{
            .api_key = opts.api_key,
            .api_key_env = opts.api_key_env,
            .api_key_file = opts.api_key_file,
            .strict = opts.api_key_strict,
        },
        .enable_metrics = opts.enable_metrics,
    });
    defer srv.deinit();

    serve.server.installSignalHandlers();
    try srv.startBackground();

    const driver_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
    const weights_mib = @as(f64, @floatFromInt(engine.weightsGpuBytes())) / (1024.0 * 1024.0);
    const template_name: []const u8 = if (chat_tmpl != null) "jinja2" else "chatml-fallback";

    try out.print(
        "Refract Server listening on http://{s}:{d} (arch=qwen4-moe, model={s}, quant={s}, max_context={d}, prefill_chunk={d}, draft_mode={s}, dflash2={}, vision={}, ple_mmap={}, kv_quant={s}, kv_hot_tokens={d}, kv_cache_dir={s}, load_ms={d:.1}, gpu_mib={d:.1}, weights_mib={d:.1}, chat_template={s}, auth={}, metrics={}, timeout={d}s, device={s})\n",
        .{
            opts.host,
            srv.boundPort(),
            model_id,
            engine.quantName(),
            effective_max_ctx,
            effective_prefill_chunk,
            effective_draft_mode.name(),
            engine.hasDFlash2(),
            engine.hasVision(),
            engine.hasPle(),
            engine.kvQuantName(),
            opts.kv_hot_tokens,
            opts.kv_cache_dir orelse "off",
            load_ms,
            driver_mib,
            weights_mib,
            template_name,
            srv.auth.isEnabled(),
            opts.enable_metrics,
            opts.timeout_secs,
            device.info.name(),
        },
    );
    try out.flush();

    while (!serve.server.signalStopRequested() and !srv.stopping.load(.acquire)) {
        io.sleep(.fromMilliseconds(50), .awake) catch break;
    }

    try out.print("Refract Server shutting down...\n", .{});
    try out.flush();
    srv.stop();
}

pub fn runConvertQwen4(io: Io, opts: ConvertQwen4Opts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;
    const quant_label: []const u8 = if (opts.moe_hint4l) "hint8_pc+moe_hint4l" else "hint8_pc";
    try out.print(
        "Converting Qwen4-MoE directory {s} -> {s} (quant={s}, vision={}, dflash2={s}) ...\n",
        .{ opts.source_dir, opts.out_path, quant_label, opts.include_vision, opts.dflash2_dir orelse "none" },
    );
    try out.flush();

    var device = try metal.Device.initDefault();
    defer device.deinit();

    const report = try qwen4.convert.convertMlxDirToRfrtWithOptions(
        alloc,
        &device,
        Io.Dir.cwd(),
        io,
        opts.source_dir,
        opts.out_path,
        opts.dflash2_dir,
        .{ .moe_hint4l = opts.moe_hint4l, .include_vision = opts.include_vision, .include_mtp = opts.include_mtp },
    );
    try out.print(
        "Done in {d:.2} s: quant={s}, tensors={d} (gpu={d}, host_mmap={d}), gpu={d:.2} GiB, host_mmap={d:.2} GiB, file={d:.2} GiB, ple={}, vision={}, dflash2={} (tensors={d}, {d:.2} MiB)\n",
        .{
            report.elapsed_ms / 1000.0,
            quant_label,
            report.total_tensors,
            report.gpu_tensors,
            report.host_mmap_tensors,
            formatGiB(report.gpu_bytes),
            formatGiB(report.host_mmap_bytes),
            formatGiB(report.file_size),
            report.has_ple,
            report.has_vision,
            report.has_dflash2,
            report.dflash2_tensors,
            @as(f64, @floatFromInt(report.dflash2_bytes)) / (1024.0 * 1024.0),
        },
    );
    try out.flush();
}

pub fn runGenerateQwen4(io: Io, opts: GenerateQwen4Opts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();

    const t_load0 = metal.profiler.hostTimeNs();
    var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
    defer q4_kernels.deinit();
    var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer q38_kernels.deinit();

    var weights = qwen4.Qwen4MetalWeights.loadFromRfrtWithOptions(
        alloc,
        &device,
        Io.Dir.cwd(),
        io,
        opts.model_path,
        .{ .load_vision = opts.load_vision, .cpu_embed = opts.cpu_embed, .expert_slots = opts.expert_slots },
    ) catch |err| {
        if (err == error.ObsoleteCheckpointRequiresReconvert) {
            try out.print(
                "Error: '{s}' is an obsolete Qwen4 checkpoint (missing canonical HINT8-PC or legacy format). Re-run `refract convert-qwen4` to build a canonical pure 8-bit HINT8-PC checkpoint.\n",
                .{opts.model_path},
            );
            try out.flush();
        }
        return err;
    };
    defer weights.deinit();
    const load_ms = formatMs(metal.profiler.hostTimeNs() -| t_load0);

    var tok = try resolveTokenizerForCheckpoint(alloc, io, opts.tokenizer_path, @intCast(weights.config.vocab_size), out);
    defer tok.deinit();

    var prompt_owned: ?[]u8 = null;
    defer if (prompt_owned) |p| alloc.free(p);
    const raw_prompt: []const u8 = if (opts.prompt_file) |pf| blk: {
        const f = try Io.Dir.cwd().openFile(io, pf, .{});
        defer f.close(io);
        const st = try f.stat(io);
        const buf = try alloc.alloc(u8, @intCast(st.size));
        _ = try f.readPositionalAll(io, buf, 0);
        prompt_owned = buf;
        break :blk buf;
    } else opts.prompt;

    const cli_images = opts.images();
    var chat_prompt_owned: ?[]u8 = null;
    defer if (chat_prompt_owned) |cp| alloc.free(cp);
    var prompt_ids: []u32 = undefined;
    if (opts.use_chat_template) {
        var chat_tmpl = try resolveChatTemplate(alloc, Io.Dir.cwd(), io, opts.chat_template_path, opts.tokenizer_path);
        defer if (chat_tmpl) |*ct| ct.deinit();
        var user_content: []const u8 = raw_prompt;
        if (cli_images.len > 0 and std.mem.indexOf(u8, raw_prompt, "<|image_pad|>") == null) {
            var buf: std.ArrayList(u8) = .empty;
            errdefer buf.deinit(alloc);
            for (0..cli_images.len) |_| {
                try buf.appendSlice(alloc, "<|vision_start|><|image_pad|><|vision_end|>");
            }
            try buf.appendSlice(alloc, raw_prompt);
            chat_prompt_owned = try buf.toOwnedSlice(alloc);
            user_content = chat_prompt_owned.?;
        }
        const msgs = [_]serve.ChatMessage{.{ .role = .user, .content = user_content }};
        var formatted = try serve.renderChatPrompt(alloc, &msgs, &.{}, .auto, .{
            .chat_template = if (chat_tmpl) |*ct| ct else null,
        });
        defer formatted.deinit(alloc);
        prompt_ids = try encodePromptWithTokenizer(alloc, &tok, formatted.text, @intCast(weights.config.vocab_size), out);
    } else {
        prompt_ids = try encodePromptWithTokenizer(alloc, &tok, raw_prompt, @intCast(weights.config.vocab_size), out);
    }
    defer alloc.free(prompt_ids);
    if (prompt_ids.len == 0) return error.InvalidArgument;

    // Optional multimodal image preprocessing & Metal GPU ViT encoding for `--image`
    var encoded_imgs: std.ArrayList(qwen38.EncodedImageResult) = .empty;
    defer {
        for (encoded_imgs.items) |*ei| ei.deinit();
        encoded_imgs.deinit(alloc);
    }
    var img_spans: std.ArrayList(qwen38.gdn_cpu.MultimodalImageSpan) = .empty;
    defer img_spans.deinit(alloc);
    var prepended_prompt: ?[]u32 = null;
    defer if (prepended_prompt) |pp| alloc.free(pp);

    var effective_prompt: []const u32 = prompt_ids;
    var effective_prompt_len: usize = prompt_ids.len;

    if (cli_images.len > 0) {
        if (weights.vision == null) {
            try out.print("Error: checkpoint '{s}' does not contain an embedded vision tower (required for --image)\n", .{opts.model_path});
            try out.flush();
            return error.InvalidArgument;
        }
        const cfg = &weights.config;
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();
        var vis_kernels = try qwen38.Qwen38VisionKernelLib.init(&device);
        defer vis_kernels.deinit();

        const vm = weights.vision.?.config;
        const resize_opts: qwen38.SmartResizeOptions = if (vm.num_position_embeddings > 0 and vm.num_position_embeddings < 256) blk: {
            const factor = vm.spatialFactor();
            const grid_side = std.math.sqrt(vm.num_position_embeddings);
            const max_side = @max(factor, grid_side * vm.patch_size);
            break :blk .{
                .min_pixels = factor * factor,
                .max_pixels = @min(qwen38.vision.DEFAULT_MAX_PIXELS, max_side * max_side),
            };
        } else .{};

        try encoded_imgs.ensureTotalCapacity(alloc, cli_images.len);
        try img_spans.ensureTotalCapacity(alloc, cli_images.len);

        const vis_t0 = metal.profiler.hostTimeNs();
        var total_merged_tokens: usize = 0;
        for (cli_images) |img_path| {
            var pre = try qwen38.vision.preprocessImageFileForQwen38(alloc, img_path, vm, resize_opts);
            defer pre.deinit();
            var enc = try qwen38.vision.encodePatchesMetal(
                alloc,
                &device,
                &photon_kernels,
                &vis_kernels,
                &weights.vision.?,
                &pre,
            );
            errdefer enc.deinit();
            total_merged_tokens += enc.num_tokens;
            encoded_imgs.appendAssumeCapacity(enc);
            const stored = &encoded_imgs.items[encoded_imgs.items.len - 1];
            img_spans.appendAssumeCapacity(.{
                .embeddings = stored.embeddings,
                .grid_t = stored.grid_t,
                .grid_h_merged = stored.grid_h_merged,
                .grid_w_merged = stored.grid_w_merged,
            });
        }
        const vis_ms = formatMs(metal.profiler.hostTimeNs() -| vis_t0);
        try out.print("[qwen4 vision] images={d} merged_tokens={d} encode_ms={d:.1}\n", .{
            cli_images.len,
            total_merged_tokens,
            vis_ms,
        });
        try out.flush();

        var placeholder_count: usize = 0;
        for (prompt_ids) |tid| {
            if (tid == cfg.image_token_id) placeholder_count += 1;
        }
        if (placeholder_count == 0) {
            const use_delims = cfg.vision_start_token_id < cfg.vocab_size and
                cfg.vision_end_token_id < cfg.vocab_size and
                (cfg.vision_start_token_id != 0 or cfg.vision_end_token_id != 0);
            const per_img: usize = if (use_delims) 3 else 1;
            const buf = try alloc.alloc(u32, cli_images.len * per_img + prompt_ids.len);
            prepended_prompt = buf;
            var pos: usize = 0;
            for (0..cli_images.len) |_| {
                if (use_delims) {
                    buf[pos] = cfg.vision_start_token_id;
                    buf[pos + 1] = cfg.image_token_id;
                    buf[pos + 2] = cfg.vision_end_token_id;
                    pos += 3;
                } else {
                    buf[pos] = cfg.image_token_id;
                    pos += 1;
                }
            }
            @memcpy(buf[pos..], prompt_ids);
            effective_prompt = buf;
        } else if (placeholder_count != cli_images.len) {
            try out.print("Error: prompt contains {d} <|image_pad|> tokens but {d} --image arguments were provided\n", .{
                placeholder_count,
                cli_images.len,
            });
            try out.flush();
            return error.InvalidArgument;
        }
        effective_prompt_len = effective_prompt.len + (total_merged_tokens -| cli_images.len);
    }

    if (opts.draft_mode_explicit and opts.draft_mode != .cascade and opts.draft_mode != .none) {
        try out.print(
            "Error: Qwen4 only supports --draft-mode cascade (SAM + DFlash-2-Agent) or none; '{s}' is not supported.\n",
            .{opts.draft_mode.name()},
        );
        try out.flush();
        return error.InvalidArgument;
    }

    const eff_draft_mode: qwen38.DraftMode = if (opts.draft_mode_explicit)
        opts.draft_mode
    else if (opts.dflash2_dir != null or weights.config.has_dflash2)
        .cascade
    else
        .none;

    if (eff_draft_mode == .cascade and opts.dflash2_dir == null and !weights.config.has_dflash2) {
        try out.print(
            "Error: Qwen4 --draft-mode cascade requires embedded DFlash-2 in '{s}' or --dflash2-dir <path>.\n",
            .{opts.model_path},
        );
        try out.flush();
        return error.InvalidArgument;
    }

    const cascade_active = (eff_draft_mode == .cascade);

    var df_photon_kernels: ?metal.PhotonKernelLib = null;
    defer if (df_photon_kernels) |*pk| pk.deinit();
    var df_int8_kernels: ?metal.int8_kernels.Int8KernelLib = null;
    defer if (df_int8_kernels) |*ik| ik.deinit();
    var df_kernels: ?qwen38.dflash2.DFlash2KernelLib = null;
    defer if (df_kernels) |*dk| dk.deinit();
    var df_weights: ?qwen38.dflash2.DFlash2MetalWeights = null;
    defer if (df_weights) |*dw| dw.deinit();
    var df_sess: ?qwen38.dflash2.DFlash2MetalSession = null;
    defer if (df_sess) |*ds| ds.deinit();

    if (cascade_active) {
        df_photon_kernels = try metal.PhotonKernelLib.init(&device);
        df_int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
        df_kernels = try qwen38.dflash2.DFlash2KernelLib.init(&device);
        var dw = if (opts.dflash2_dir) |df_dir|
            try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
                alloc,
                io,
                &device,
                df_dir,
                .i8,
                .private,
            )
        else if (weights.engram_rfrt) |*rf|
            try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(alloc, &device, rf, .private)
        else blk: {
            var rf = try qwen4.Q4RfrtFile.open(alloc, Io.Dir.cwd(), io, opts.model_path);
            defer rf.deinit();
            break :blk try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(alloc, &device, &rf, .private);
        };
        errdefer dw.deinit();
        if (dw.config.hidden_size != weights.config.hidden_size or
            dw.config.vocab_size != weights.config.vocab_size)
        {
            return error.InvalidArgument;
        }
        for (dw.config.targetLayers()) |tid| {
            if (tid >= weights.config.num_hidden_layers) return error.InvalidArgument;
        }
        df_weights = dw;
        df_sess = try qwen38.dflash2.DFlash2MetalSession.init(
            alloc,
            &device,
            &df_photon_kernels.?,
            &q38_kernels,
            &df_int8_kernels.?,
            &df_kernels.?,
            &df_weights.?,
            .{
                .max_ctx_chunk = 256,
                .allocate_logits_buffer = true,
            },
        );
    }

    var suffix_drafter: ?generation.AdaptiveSuffixDrafter = if (cascade_active)
        try generation.AdaptiveSuffixDrafter.init(alloc, .{ .max_draft = 7 })
    else
        null;
    defer if (suffix_drafter) |*sd| sd.deinit();

    const max_verify: usize = if (cascade_active) 8 else 1;
    const req_max_seq = @max(opts.max_context, effective_prompt_len + opts.max_tokens + 16);
    var sess = try qwen4.Qwen4MetalSession.init(alloc, &device, &q4_kernels, &q38_kernels, &weights, .{
        .max_seq = req_max_seq,
        .initial_kv_cap = opts.initial_kv_cap,
        .kv_hot_tokens = opts.kv_hot_tokens,
        .max_prefill_chunk = opts.prefill_chunk,
        .max_verify_tokens = max_verify,
        .kv_precision = opts.kv_quant,
        .use_wy64_prefill = true,
    });
    defer sess.deinit();

    const isStop = struct {
        fn check(cfg: *const qwen4.Qwen4Config, t: u32, ignore_eos: bool) bool {
            if (ignore_eos) return false;
            for (cfg.stop_token_ids[0..cfg.stop_token_count]) |st| {
                if (t == st) return true;
            }
            return false;
        }
    }.check;
    const argmaxF32 = struct {
        fn call(xs: []const f32) u32 {
            var bi: usize = 0;
            var bv: f32 = xs[0];
            for (xs[1..], 1..) |v, i| {
                if (v > bv) {
                    bv = v;
                    bi = i;
                }
            }
            return @intCast(bi);
        }
    }.call;

    var tap_u16: [qwen4.session.MAX_TAP_LAYERS]u16 = undefined;
    var tap_count: usize = 0;
    var taps_enabled = false;
    if (cascade_active) {
        const tids = df_weights.?.config.targetLayers();
        tap_count = tids.len;
        for (tids, 0..) |tid, ti| tap_u16[ti] = @intCast(tid);
    }
    if (suffix_drafter) |*sd| {
        try sd.appendTokens(effective_prompt);
    }

    const t_pref0 = metal.profiler.hostTimeNs();
    var pre_lg: []const f32 = undefined;
    if (img_spans.items.len > 0) {
        if (cascade_active) {
            try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
            taps_enabled = true;
        }
        pre_lg = try sess.prefillMultimodalWithDFlash2(
            effective_prompt,
            img_spans.items,
            if (cascade_active) &df_sess.? else null,
        );
    } else if (cascade_active) {
        const df = &df_sess.?;
        try sess.ensureQsaCapacity(sess.pos + effective_prompt.len);
        errdefer sess.waitInFlightPrefill() catch {};
        const df_win_start: usize = if (effective_prompt.len > df.ring_cap) effective_prompt.len - df.ring_cap else 0;
        const split_at_df_win = serve.q4_backend.shouldSplitAtDfWindow(
            effective_prompt.len,
            df_win_start,
            sess.scfg.max_prefill_chunk,
        );
        var off: usize = 0;
        var ple_preloaded = false;
        while (off < effective_prompt.len) {
            const seg_limit = if (split_at_df_win and off < df_win_start) df_win_start else effective_prompt.len;
            const take = serve.q4_backend.nextBalancedChunkLen(seg_limit - off, sess.scfg.max_prefill_chunk);
            const next_off = off + take;
            const is_last = (next_off == effective_prompt.len);
            const overlaps_window = (next_off > df_win_start);
            if (!overlaps_window and taps_enabled) {
                try sess.setHiddenTapLayers(&.{});
                taps_enabled = false;
            } else if (overlaps_window and !taps_enabled) {
                try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
            const next_tokens: ?[]const u32 = if (!is_last) blk: {
                const next_lim = if (split_at_df_win and next_off < df_win_start) df_win_start else effective_prompt.len;
                const next_take = serve.q4_backend.nextBalancedChunkLen(next_lim - next_off, sess.scfg.max_prefill_chunk);
                break :blk effective_prompt[next_off .. next_off + next_take];
            } else null;
            if (!overlaps_window and !is_last) {
                try sess.prefillChunkAsync(
                    effective_prompt[off..next_off],
                    ple_preloaded,
                    next_tokens,
                );
                ple_preloaded = (next_tokens != null);
                df.advanceContextLen(take);
            } else {
                const lg_opt = try sess.prefillChunkOverlapped(
                    effective_prompt[off..next_off],
                    is_last,
                    ple_preloaded,
                    next_tokens,
                );
                ple_preloaded = (next_tokens != null);
                if (overlaps_window) {
                    if (off < df_win_start) {
                        const skip_n = df_win_start - off;
                        const ingest_n = next_off - df_win_start;
                        df.advanceContextLen(skip_n);
                        const tap_range = sess.tappedHiddenTailRange(ingest_n) orelse return error.InvalidConfig;
                        try df.ingestTargetContextGpu(tap_range, ingest_n, false);
                    } else {
                        const tap_range = sess.tappedHiddenRange(take) orelse return error.InvalidConfig;
                        try df.ingestTargetContextGpu(tap_range, take, false);
                    }
                } else {
                    df.advanceContextLen(take);
                }
                if (is_last) pre_lg = lg_opt.?;
            }
            off = next_off;
        }
    } else {
        try sess.ensureQsaCapacity(sess.pos + effective_prompt.len);
        errdefer sess.waitInFlightPrefill() catch {};
        var off: usize = 0;
        var ple_preloaded = false;
        while (off < effective_prompt.len) {
            const take = serve.q4_backend.nextBalancedChunkLen(effective_prompt.len - off, sess.scfg.max_prefill_chunk);
            const next_off = off + take;
            const is_last = (next_off == effective_prompt.len);
            const next_tokens: ?[]const u32 = if (!is_last) blk: {
                const next_take = serve.q4_backend.nextBalancedChunkLen(effective_prompt.len - next_off, sess.scfg.max_prefill_chunk);
                break :blk effective_prompt[next_off .. next_off + next_take];
            } else null;
            if (!is_last) {
                try sess.prefillChunkAsync(
                    effective_prompt[off..next_off],
                    ple_preloaded,
                    next_tokens,
                );
                ple_preloaded = (next_tokens != null);
            } else {
                const lg_opt = try sess.prefillChunkOverlapped(
                    effective_prompt[off..next_off],
                    true,
                    ple_preloaded,
                    null,
                );
                pre_lg = lg_opt.?;
            }
            off = next_off;
        }
    }
    const prefill_ns = metal.profiler.hostTimeNs() -| t_pref0;

    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(alloc);

    const first_tok = argmaxF32(pre_lg);
    var spec_proposed: u64 = 0;
    var spec_accepted: u64 = 0;
    var spec_steps: u64 = 0;
    var spec_draft_ns: u64 = 0;
    var spec_verify_ns: u64 = 0;

    const t_dec0 = metal.profiler.hostTimeNs();
    if (opts.max_tokens > 0 and !isStop(&weights.config, first_tok, opts.ignore_eos)) {
        try generated.append(alloc, first_tok);
        if (suffix_drafter) |*sd| try sd.appendToken(first_tok);

        var cur_tok = first_tok;
        if (cascade_active) {
            const df = &df_sess.?;
            var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
            const target_shared = try sess.sharedDFlash2Ref(&lm_head_view);
            var pending_df_ingest_n: usize = 0;
            var df_k_ctrl = serve.q4_backend.DFlash2VerifyKController{};

            while (generated.items.len < opts.max_tokens) {
                const remain = opts.max_tokens - generated.items.len;
                const avail_ctx = sess.scfg.max_seq - sess.pos - 1;
                const max_k = @min(@min(remain, avail_ctx), sess.scfg.max_verify_tokens - 1);
                if (max_k == 0) {
                    if (df.stashed_tap_count > 0) try df.flushStashedTargetContextGpu();
                    if (pending_df_ingest_n > 0) {
                        const tr = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                        try df.ingestTargetContextGpu(tr, pending_df_ingest_n, false);
                        pending_df_ingest_n = 0;
                    }
                    const nt = try sess.decodeStepGreedy(cur_tok);
                    if (isStop(&weights.config, nt, opts.ignore_eos)) break;
                    try generated.append(alloc, nt);
                    if (suffix_drafter) |*sd| try sd.appendToken(nt);
                    cur_tok = nt;
                    break;
                }

                var draft_buf: [8]u32 = undefined;
                var draft_len: usize = 0;
                var df_eff_dl: usize = 0;
                var used_suffix = false;

                const t_d0 = metal.profiler.hostTimeNs();
                if (suffix_drafter) |*sd| {
                    const prop = sd.propose(@min(max_k, 7));
                    if (prop.shouldUse() and prop.len >= 3) {
                        @memcpy(draft_buf[0..prop.len], prop.slice());
                        draft_len = prop.len;
                        used_suffix = true;
                        if (df.stashed_tap_count > 0) try df.flushStashedTargetContextGpu();
                        if (pending_df_ingest_n > 0) {
                            const tr = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df.ingestTargetContextGpu(tr, pending_df_ingest_n, false);
                            pending_df_ingest_n = 0;
                        }
                    }
                }
                if (draft_len == 0) {
                    if (!opts.draft_k_explicit and df_k_ctrl.shouldSkipDraft()) {
                        if (pending_df_ingest_n > 0) {
                            const tr = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df.stashTargetContextGpu(tr, pending_df_ingest_n);
                            pending_df_ingest_n = 0;
                        }
                    } else {
                        const k_cap = if (opts.draft_k_explicit) @min(max_k, opts.draft_k) else max_k;
                        const eff_dl = if (opts.draft_k_explicit) k_cap else df_k_ctrl.draftLimit(k_cap);
                        df_eff_dl = eff_dl;
                        const df_res = if (pending_df_ingest_n > 0 or df.stashed_tap_count > 0) blk: {
                            const tr = if (pending_df_ingest_n > 0)
                                (sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig)
                            else
                                metal.BufferSlice.whole(&df.ctx_taps_buf);
                            const r = try df.ingestAndDraftStepWithLimit(tr, pending_df_ingest_n, cur_tok, target_shared, null, null, eff_dl);
                            pending_df_ingest_n = 0;
                            break :blk r;
                        } else try df.draftStepWithLimit(cur_tok, target_shared, null, null, eff_dl);

                        const avail_df = @min(df_res.len, eff_dl);
                        const k_eff = if (opts.draft_k_explicit)
                            avail_df
                        else
                            df_k_ctrl.resolveVerifyKForContext(df_res.slot_probs[0..avail_df], avail_df, sess.pos);
                        draft_len = k_eff;
                        if (draft_len > 0) {
                            @memcpy(draft_buf[0..draft_len], df_res.slice()[0..draft_len]);
                        } else {
                            df_k_ctrl.recordEarlyExit(k_cap);
                        }
                    }
                }
                spec_draft_ns += metal.profiler.hostTimeNs() -| t_d0;

                if (draft_len == 0) {
                    const t_v0 = metal.profiler.hostTimeNs();
                    const nt = try sess.decodeStepGreedy(cur_tok);
                    spec_verify_ns += metal.profiler.hostTimeNs() -| t_v0;
                    spec_steps += 1;
                    pending_df_ingest_n = 1;
                    if (isStop(&weights.config, nt, opts.ignore_eos)) break;
                    try generated.append(alloc, nt);
                    if (suffix_drafter) |*sd| try sd.appendToken(nt);
                    cur_tok = nt;
                    continue;
                }

                var verify_in: [9]u32 = undefined;
                verify_in[0] = cur_tok;
                @memcpy(verify_in[1 .. 1 + draft_len], draft_buf[0..draft_len]);

                const t_v0 = metal.profiler.hostTimeNs();
                try sess.snapshotState();
                const argmax_toks = try sess.verifyDraftTokensGreedy(verify_in[0 .. 1 + draft_len]);
                var ver = generation.speculative.VerifyOutcome{
                    .accepted_count = draft_len,
                    .next_token = argmax_toks[draft_len],
                    .all_accepted = true,
                };
                for (0..draft_len) |di| {
                    if (draft_buf[di] != argmax_toks[di]) {
                        ver = .{
                            .accepted_count = di,
                            .next_token = argmax_toks[di],
                            .all_accepted = false,
                        };
                        break;
                    }
                }
                const consumed = 1 + ver.accepted_count;
                try sess.restoreStateTo(consumed);
                spec_verify_ns += metal.profiler.hostTimeNs() -| t_v0;

                spec_proposed += draft_len;
                spec_accepted += ver.accepted_count;
                spec_steps += 1;
                if (used_suffix) {
                    if (suffix_drafter) |*sd| sd.recordOutcome(draft_len, ver.accepted_count);
                } else {
                    const k_cap = if (opts.draft_k_explicit) @min(max_k, opts.draft_k) else max_k;
                    df_k_ctrl.recordVerifiedStep(df_eff_dl, draft_len, ver.accepted_count, k_cap);
                }
                pending_df_ingest_n = consumed;

                var hit_stop = false;
                for (0..ver.accepted_count) |ai| {
                    if (isStop(&weights.config, draft_buf[ai], opts.ignore_eos)) {
                        hit_stop = true;
                        break;
                    }
                    try generated.append(alloc, draft_buf[ai]);
                    if (suffix_drafter) |*sd| try sd.appendToken(draft_buf[ai]);
                    if (generated.items.len >= opts.max_tokens) break;
                }
                if (hit_stop or generated.items.len >= opts.max_tokens) break;
                if (isStop(&weights.config, ver.next_token, opts.ignore_eos)) break;
                try generated.append(alloc, ver.next_token);
                if (suffix_drafter) |*sd| try sd.appendToken(ver.next_token);
                cur_tok = ver.next_token;
            }
        } else {
            while (generated.items.len < opts.max_tokens and sess.pos < sess.scfg.max_seq) {
                const nt = try sess.decodeStepGreedy(cur_tok);
                if (isStop(&weights.config, nt, opts.ignore_eos)) break;
                try generated.append(alloc, nt);
                cur_tok = nt;
            }
        }
    }
    const decode_ns = metal.profiler.hostTimeNs() -| t_dec0;

    const decoded_text = try tok.decode(alloc, generated.items);
    defer alloc.free(decoded_text);
    try out.print("{s}\n", .{decoded_text});

    if (opts.stats) {
        const prefill_tps = (@as(f64, @floatFromInt(effective_prompt_len)) * 1e9) / @as(f64, @floatFromInt(@max(prefill_ns, 1)));
        const dec_toks: usize = if (generated.items.len > 1) generated.items.len - 1 else 0;
        const decode_tps = if (dec_toks > 0)
            (@as(f64, @floatFromInt(dec_toks)) * 1e9) / @as(f64, @floatFromInt(@max(decode_ns, 1)))
        else
            0.0;
        const acc_pct: f64 = if (spec_proposed > 0)
            (100.0 * @as(f64, @floatFromInt(spec_accepted))) / @as(f64, @floatFromInt(spec_proposed))
        else
            0.0;
        const tok_per_step: f64 = if (spec_steps > 0)
            @as(f64, @floatFromInt(spec_accepted + spec_steps)) / @as(f64, @floatFromInt(spec_steps))
        else
            1.0;
        const driver_gib = formatGiB(device.driverCurrentAllocatedBytes());
        const draft_label: []const u8 = if (cascade_active) "cascade" else "none";
        try out.print(
            "\n[qwen4 stats] load={d:.1} ms | prompt={d} tok ({d:.1} tok/s, {d:.1} ms) | decode={d} tok ({d:.1} tok/s, {d:.1} ms) | draft={s} (accepted={d}/{d}, {d:.1}%, tok/step={d:.2}, steps={d}, draft={d:.1}ms, verify={d:.1}ms) | gpu_vram={d:.2} GiB | kv={s}\n",
            .{
                load_ms,
                effective_prompt_len,
                prefill_tps,
                formatMs(prefill_ns),
                generated.items.len,
                decode_tps,
                formatMs(decode_ns),
                draft_label,
                spec_accepted,
                spec_proposed,
                acc_pct,
                tok_per_step,
                spec_steps,
                formatMs(spec_draft_ns),
                formatMs(spec_verify_ns),
                driver_gib,
                opts.kv_quant.name(),
            },
        );
        if (weights.expert_cache) |ec| {
            try out.print(
                "[expert cache] slots={d}/{d} | hits={d} misses={d} | hit_rate={d:.2}%\n",
                .{ ec.num_slots, ec.num_experts, ec.hits, ec.misses, ec.hitRate() * 100.0 },
            );
        }
    }
    try out.flush();
}

pub fn runChat(io: Io, opts: ChatOpts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;

    var reader = try model.CheckpointReader.openFile(alloc, Io.Dir.cwd(), io, opts.model_path);
    defer reader.deinit();

    var tok = try resolveTokenizerForCheckpoint(alloc, io, opts.tokenizer_path, reader.meta().vocab_size, out);
    defer tok.deinit();

    var chat_tmpl = try resolveChatTemplate(alloc, Io.Dir.cwd(), io, opts.chat_template_path, opts.tokenizer_path);
    defer if (chat_tmpl) |*ct| ct.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();

    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    const effective_quant: metal.photon_weights.WeightPrecision = opts.quant orelse
        if (device.info.supports_apple10 and device.info.supports_metal4) .i8_row_f16 else .i8_row;
    const effective_kv_quant: metal.KvPrecision = opts.kv_quant orelse .i8;

    var weights = try metal.MetalPhotonWeights.uploadFromCheckpointReader(alloc, &device, &reader, .{
        .precision = effective_quant,
    });
    defer weights.deinit();

    var int8_lib: ?metal.int8_kernels.Int8KernelLib = if (weights.precision.isQuantizedI8())
        try metal.int8_kernels.Int8KernelLib.init(&device)
    else
        null;
    defer if (int8_lib) |*ik| ik.deinit();

    var vocab_table = try serve.VocabByteTable.init(alloc, &tok);
    defer vocab_table.deinit();

    var prefix_cache = serve.CoarsePrefixCache.init(alloc, .{});
    defer prefix_cache.deinit();

    const sampling = try opts.samplingConfig();
    const max_ctx = @max(opts.max_context_tokens, @as(usize, reader.meta().max_seq_len));
    const mode: generation.GenerationMode = if (weights.config.num_levels == 1 and weights.config.d_0_enc != weights.config.d0Dec())
        .hier_gen
    else
        .rec_gen;

    var session = try metal.MetalSession.initWithKvPrecision(
        alloc,
        &device,
        &kernels,
        if (int8_lib) |*ik| ik else null,
        &weights,
        .{
            .mode = mode,
            .max_context_tokens = max_ctx,
            .eos_token_id = vocab_table.specials.primaryStopTokenId(),
            .ignore_eos = false,
            .retain_encoder_for_multiturn = true,
            .sparse_recall_top_k_override = opts.sparse_recall_k,
            .sampling = sampling,
        },
        effective_kv_quant,
    );
    defer session.deinit();

    if (opts.demo_tools) {
        _ = try serve.runDemoToolsWorkflowWithTemplate(
            alloc,
            io,
            &session,
            &tok,
            &vocab_table,
            &prefix_cache,
            if (chat_tmpl) |*ct| ct else null,
            opts.system_prompt,
            opts.max_tokens,
            out,
        );
    } else {
        try serve.runInteractiveReplWithTemplate(
            alloc,
            io,
            &session,
            &tok,
            &vocab_table,
            &prefix_cache,
            if (chat_tmpl) |*ct| ct else null,
            opts,
            out,
        );
    }
}

pub fn runConvertQwen38(io: Io, opts: ConvertQwen38Opts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    try out.print(
        "Converting Qwen3.8/Qwen3.5 checkpoint -> canonical RFRT v1 (qwen38-hybrid-photon, hint8_pc):\n  teacher_dir={s}\n  out={s}\n  calib_tokens={d} coarse_layers={d} swa_window={d} embed_f16={} include_vision={} draft_dir={s} gptq={}\n",
        .{
            opts.teacher_dir,
            opts.out_path,
            opts.calib_tokens,
            opts.coarse_layers,
            opts.swa_window,
            opts.embed_f16,
            opts.include_vision,
            opts.draft_dir orelse "<none>",
            opts.use_gptq,
        },
    );
    try out.flush();

    const rep = try qwen38.convertQwen38Streaming(
        alloc,
        io,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        opts.teacher_dir,
        opts.out_path,
        .{
            .calib_tokens = opts.calib_tokens,
            .coarse_layers = opts.coarse_layers,
            .swa_window = opts.swa_window,
            .embed_f16 = opts.embed_f16,
            .include_coarse_enc_layers = opts.include_coarse_enc_layers,
            .include_vision = opts.include_vision,
            .draft_dir = opts.draft_dir,
            .use_gptq = opts.use_gptq,
        },
    );

    const hex = std.fmt.bytesToHex(rep.sha256, .lower);
    try out.print(
        "RFRT v1 (qwen38-hybrid-photon) conversion complete:\n  file_bytes={d} ({d:.2} GiB) tensors={d} hint8={} gptq={} has_mtp={} embed_f16={}\n  embedded_vision={} vision_tensors={d} vision_bytes={d}\n  embedded_drafter={} drafter_tensors={d} drafter_bytes={d}\n  calib_ms={d:.1} quant_write_ms={d:.1} total_ms={d:.1} peak_gpu_mib={d:.1}\n  selected_coarse_layers=[",
        .{
            rep.file_bytes,
            @as(f64, @floatFromInt(rep.file_bytes)) / (1024.0 * 1024.0 * 1024.0),
            rep.num_tensors,
            rep.use_hint8,
            rep.use_gptq,
            rep.has_mtp,
            rep.embed_f16,
            rep.embedded_vision,
            rep.vision_tensors,
            rep.vision_bytes,
            rep.embedded_drafter,
            rep.drafter_tensors,
            rep.drafter_bytes,
            rep.calib_ms,
            rep.quant_write_ms,
            rep.total_ms,
            @as(f64, @floatFromInt(rep.peak_gpu_bytes)) / (1024.0 * 1024.0),
        },
    );
    for (0..rep.selected_coarse_count) |i| {
        if (i > 0) try out.print(",", .{});
        try out.print("{d}", .{rep.selected_coarse_layers[i]});
    }
    try out.print("]\n  sha256={s}\n", .{hex});
    try out.flush();
}

pub fn runGenerateQwen38(io: Io, opts: GenerateQwen38Opts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;

    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, opts.tokenizer_path, alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(tok_bytes);
    var tok = try model.BpeTokenizer.initFromJsonBytes(alloc, tok_bytes);
    defer tok.deinit();

    var prompt_owned: ?[]u8 = null;
    defer if (prompt_owned) |p| alloc.free(p);
    const prompt_text: []const u8 = if (opts.prompt_file) |pf| blk: {
        const bytes = try Io.Dir.cwd().readFileAlloc(io, pf, alloc, .limited(32 * 1024 * 1024));
        prompt_owned = bytes;
        break :blk bytes;
    } else opts.prompt;

    const prompt_ids = try tok.encode(alloc, prompt_text);
    defer alloc.free(prompt_ids);
    if (prompt_ids.len == 0) return error.InvalidArgument;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const cli_images = opts.images();
    const external_df_dir: ?[]const u8 = opts.dflash2_dir orelse
        (if (opts.draft_mode != .external) opts.draft_model_path else null);
    const want_embedded_drafter = (external_df_dir == null) and
        (if (opts.draft_mode_explicit)
            (opts.draft_mode == .dflash2 or opts.draft_mode == .cascade)
        else
            (opts.draft_mode == .none or opts.draft_mode == .dflash2 or opts.draft_mode == .cascade));

    const load_t0 = metal.profiler.hostTimeNs();
    var loaded = try qwen38.loadQ38pToMetal(alloc, io, &device, opts.model_path, .{
        .verify_checksum = opts.verify_checksum,
        .load_hybrid_coarse = (opts.mode == .photon),
        .load_mtp = (opts.draft_mode == .mtp),
        .load_vision = (cli_images.len > 0),
        .load_drafter = want_embedded_drafter,
    });
    defer loaded.deinit();
    if (opts.rope_yarn_factor > 1.0) {
        loaded.weights.config.rope_yarn_factor = opts.rope_yarn_factor;
    }
    if (opts.prefill_w8a8) {
        try loaded.weights.prepareW8A8PrefillWeights(&device, &qwen38_kernels);
    }
    const load_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| load_t0)) / 1_000_000.0;

    const effective_draft_mode: Qwen38DraftMode = if (!opts.draft_mode_explicit and opts.draft_mode == .none and
        (loaded.dflash2_weights != null or external_df_dir != null))
        .cascade
    else
        opts.draft_mode;

    // Optional multimodal image preprocessing & Metal GPU encoding for `--image`.
    var encoded_imgs: std.ArrayList(qwen38.EncodedImageResult) = .empty;
    defer {
        for (encoded_imgs.items) |*ei| ei.deinit();
        encoded_imgs.deinit(alloc);
    }
    var img_spans: std.ArrayList(qwen38.gdn_cpu.MultimodalImageSpan) = .empty;
    defer img_spans.deinit(alloc);
    var mm_expanded: ?qwen38.gdn_cpu.ExpandedMultimodalPrompt = null;
    defer if (mm_expanded) |*mm| mm.deinit();
    var prepended_prompt: ?[]u32 = null;
    defer if (prepended_prompt) |pp| alloc.free(pp);

    if (cli_images.len > 0) {
        if (!loaded.header.hasVision() or loaded.vision_weights == null) {
            try out.print("Error: checkpoint '{s}' does not contain an embedded vision tower (required for --image)\n", .{opts.model_path});
            try out.flush();
            return error.InvalidArgument;
        }
        const cfg = &loaded.weights.config;
        var vis_kernels = try qwen38.Qwen38VisionKernelLib.init(&device);
        defer vis_kernels.deinit();

        const resize_opts: qwen38.SmartResizeOptions = if (cfg.vision.num_position_embeddings > 0 and cfg.vision.num_position_embeddings < 256) blk: {
            const factor = cfg.vision.spatialFactor();
            const grid_side = std.math.sqrt(cfg.vision.num_position_embeddings);
            const max_side = @max(factor, grid_side * cfg.vision.patch_size);
            break :blk .{
                .min_pixels = factor * factor,
                .max_pixels = @min(qwen38.vision.DEFAULT_MAX_PIXELS, max_side * max_side),
            };
        } else .{};

        try encoded_imgs.ensureTotalCapacity(alloc, cli_images.len);
        try img_spans.ensureTotalCapacity(alloc, cli_images.len);

        const vis_t0 = metal.profiler.hostTimeNs();
        var total_merged_tokens: usize = 0;
        for (cli_images) |img_path| {
            var pre = try qwen38.vision.preprocessImageFileForQwen38(alloc, img_path, cfg.vision, resize_opts);
            defer pre.deinit();
            var enc = try qwen38.vision.encodePatchesMetal(
                alloc,
                &device,
                &photon_kernels,
                &vis_kernels,
                &loaded.vision_weights.?,
                &pre,
            );
            errdefer enc.deinit();
            total_merged_tokens += enc.num_tokens;
            encoded_imgs.appendAssumeCapacity(enc);
            const stored = &encoded_imgs.items[encoded_imgs.items.len - 1];
            img_spans.appendAssumeCapacity(.{
                .embeddings = stored.embeddings,
                .grid_t = stored.grid_t,
                .grid_h_merged = stored.grid_h_merged,
                .grid_w_merged = stored.grid_w_merged,
            });
        }
        const vis_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| vis_t0)) / 1_000_000.0;
        try out.print("[vision] images={d} merged_tokens={d} encode_ms={d:.1}\n", .{
            cli_images.len,
            total_merged_tokens,
            vis_ms,
        });
        try out.flush();

        var placeholder_count: usize = 0;
        for (prompt_ids) |tid| {
            if (tid == cfg.image_token_id) placeholder_count += 1;
        }
        const raw_mm_prompt: []const u32 = if (placeholder_count == 0) blk: {
            const use_delims = cfg.vision_start_token_id < cfg.vocab_size and
                cfg.vision_end_token_id < cfg.vocab_size and
                (cfg.vision_start_token_id != 0 or cfg.vision_end_token_id != 0);
            const per_img: usize = if (use_delims) 3 else 1;
            const buf = try alloc.alloc(u32, cli_images.len * per_img + prompt_ids.len);
            prepended_prompt = buf;
            var pos: usize = 0;
            for (0..cli_images.len) |_| {
                if (use_delims) {
                    buf[pos] = cfg.vision_start_token_id;
                    buf[pos + 1] = cfg.image_token_id;
                    buf[pos + 2] = cfg.vision_end_token_id;
                    pos += 3;
                } else {
                    buf[pos] = cfg.image_token_id;
                    pos += 1;
                }
            }
            @memcpy(buf[pos..], prompt_ids);
            break :blk buf;
        } else if (placeholder_count == cli_images.len)
            prompt_ids
        else {
            try out.print("Error: prompt contains {d} <|image_pad|> tokens but {d} --image arguments were provided\n", .{
                placeholder_count,
                cli_images.len,
            });
            try out.flush();
            return error.InvalidArgument;
        };

        mm_expanded = try qwen38.gdn_cpu.expandMultimodalTokens(
            alloc,
            raw_mm_prompt,
            cfg.image_token_id,
            img_spans.items,
        );
    }

    const effective_prompt_len: usize = if (mm_expanded) |*mm| mm.tokens.len else prompt_ids.len;
    const max_verify: usize = if (effective_draft_mode == .suffix or effective_draft_mode == .cascade) 16 else 8;
    const max_seq = @max(opts.max_context, effective_prompt_len + opts.max_tokens + 16);
    const sampling = try opts.samplingConfig();

    const vanilla_kv_prec: metal.KvPrecision = if (opts.kv_quant == .f32) .f32 else .i8;
    const eff_photon_kv: qwen38.FineKvFormat = opts.kv_quant orelse .i8;

    var vanilla_sess: ?qwen38.Qwen38MetalSession = null;
    defer if (vanilla_sess) |*s| s.deinit();
    var hybrid_sess: ?qwen38.Qwen38HybridPhotonSession = null;
    defer if (hybrid_sess) |*s| s.deinit();

    const target: qwen38.Qwen38TargetSession = switch (opts.mode) {
        .vanilla => blk: {
            vanilla_sess = try qwen38.Qwen38MetalSession.init(
                alloc,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &loaded.weights,
                .{
                    .max_seq = max_seq,
                    .max_prefill_chunk = opts.prefill_chunk,
                    .kv_precision = vanilla_kv_prec,
                    .use_wy_prefill = true,
                    .max_verify_tokens = max_verify,
                },
            );
            break :blk .{ .vanilla = &vanilla_sess.? };
        },
        .photon => blk: {
            const cw = &(loaded.coarse_weights orelse return error.InvalidArgument);
            var hcfg = loaded.hcfg;
            hcfg.recall_mode = opts.recall;
            hcfg.recall_top_k = opts.recall_top_k;
            hcfg.fine_kv_format = eff_photon_kv;
            hybrid_sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                alloc,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &loaded.weights,
                cw,
                hcfg,
                max_seq,
                max_verify,
                opts.prefill_chunk,
            );
            break :blk .{ .hybrid = &hybrid_sess.? };
        },
    };

    var mtp_sess: ?qwen38.MtpMetalSession = null;
    defer if (mtp_sess) |*m| m.deinit();
    var draft_loaded: ?qwen38.LoadedQ38pMetal = null;
    defer if (draft_loaded) |*dl| dl.deinit();
    var draft_metal_sess: ?qwen38.Qwen38MetalSession = null;
    defer if (draft_metal_sess) |*ds| ds.deinit();
    var ext_drafter: ?qwen38.ExternalQwen38Drafter = null;
    var suffix_drafter: ?generation.AdaptiveSuffixDrafter = null;
    defer if (suffix_drafter) |*s| s.deinit();
    var dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null;
    defer if (dflash2_kernels) |*dk| dk.deinit();
    var dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null;
    defer if (dflash2_weights) |*dw| dw.deinit();
    var dflash2_sess: ?qwen38.dflash2.DFlash2MetalSession = null;
    defer if (dflash2_sess) |*ds| ds.deinit();

    const drafter: qwen38.Qwen38Drafter = switch (effective_draft_mode) {
        .none => .none,
        .mtp => blk: {
            const mw = &(loaded.mtp_weights orelse return error.InvalidArgument);
            mtp_sess = try qwen38.MtpMetalSession.init(
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &loaded.weights,
                mw,
                max_seq,
                vanilla_kv_prec,
            );
            break :blk .{ .mtp = &mtp_sess.? };
        },
        .external => blk: {
            draft_loaded = try qwen38.loadQ38pToMetal(alloc, io, &device, opts.draft_model_path.?, .{
                .verify_checksum = opts.verify_checksum,
                .load_hybrid_coarse = false,
                .load_mtp = false,
                .load_vision = false,
                .load_drafter = false,
            });
            draft_metal_sess = try qwen38.Qwen38MetalSession.init(
                alloc,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &draft_loaded.?.weights,
                .{
                    .max_seq = max_seq,
                    .max_prefill_chunk = 256,
                    .kv_precision = vanilla_kv_prec,
                    .use_wy_prefill = true,
                    .max_verify_tokens = 8,
                },
            );
            ext_drafter = qwen38.ExternalQwen38Drafter.init(&draft_metal_sess.?);
            break :blk .{ .external = &ext_drafter.? };
        },
        .suffix => blk: {
            suffix_drafter = try generation.AdaptiveSuffixDrafter.init(alloc, .{});
            break :blk .{ .suffix = &suffix_drafter.? };
        },
        .dflash2 => blk: {
            dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(&device);
            const df_w_ptr: *const qwen38.dflash2.DFlash2MetalWeights = if (external_df_dir) |df_dir| wblk: {
                dflash2_weights = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(alloc, io, &device, df_dir, .i8, .private);
                break :wblk &dflash2_weights.?;
            } else if (loaded.dflash2_weights) |*emb|
                emb
            else wblk: {
                dflash2_weights = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(alloc, io, &device, DEFAULT_DFLASH2_DIR, .i8, .private);
                break :wblk &dflash2_weights.?;
            };
            dflash2_sess = try qwen38.dflash2.DFlash2MetalSession.init(
                alloc,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &dflash2_kernels.?,
                df_w_ptr,
                .{ .max_ctx_chunk = 64 },
            );
            break :blk .{ .dflash2 = &dflash2_sess.? };
        },
        .cascade => blk: {
            suffix_drafter = try generation.AdaptiveSuffixDrafter.init(alloc, .{});
            dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(&device);
            const df_w_ptr: *const qwen38.dflash2.DFlash2MetalWeights = if (external_df_dir) |df_dir| wblk: {
                dflash2_weights = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(alloc, io, &device, df_dir, .i8, .private);
                break :wblk &dflash2_weights.?;
            } else if (loaded.dflash2_weights) |*emb|
                emb
            else wblk: {
                dflash2_weights = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(alloc, io, &device, DEFAULT_DFLASH2_DIR, .i8, .private);
                break :wblk &dflash2_weights.?;
            };
            dflash2_sess = try qwen38.dflash2.DFlash2MetalSession.init(
                alloc,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &dflash2_kernels.?,
                df_w_ptr,
                .{ .max_ctx_chunk = 64 },
            );
            break :blk .{ .cascade = .{
                .suffix = &suffix_drafter.?,
                .dflash2 = &dflash2_sess.?,
            } };
        },
    };

    const eos_id = tok.eosId();

    var res = try qwen38.generateQwen38(alloc, target, drafter, prompt_ids, .{
        .max_new_tokens = opts.max_tokens,
        .draft_k = opts.draft_k,
        .eos_token_id = eos_id,
        .ignore_eos = opts.ignore_eos,
        .sampling = sampling,
        .multimodal_prompt = if (mm_expanded) |*mm| mm else null,
        .multimodal_images = img_spans.items,
    });
    defer res.deinit();

    const text = try tok.decode(alloc, res.tokens);
    defer alloc.free(text);
    try out.print("{s}\n", .{text});

    if (opts.stats) {
        const ttft_ms = @as(f64, @floatFromInt(res.ttft_ns)) / 1_000_000.0;
        const prefill_tok_s = if (res.prefill_ns > 0)
            (@as(f64, @floatFromInt(effective_prompt_len)) * 1_000_000_000.0) / @as(f64, @floatFromInt(res.prefill_ns))
        else
            0.0;
        const driver_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
        const draft_ms = @as(f64, @floatFromInt(res.stats.draft_ns)) / 1_000_000.0;
        const verify_ms = @as(f64, @floatFromInt(res.stats.verify_ns)) / 1_000_000.0;
        const rollback_ms = @as(f64, @floatFromInt(res.stats.rollback_ns)) / 1_000_000.0;
        const kv_name: []const u8 = if (opts.mode == .photon) eff_photon_kv.name() else vanilla_kv_prec.name();
        try out.print(
            "[stats] mode={s} recall={s} top_k={d} kv={s} yarn={d:.2} draft={s} k={d} load_ms={d:.1} prompt_toks={d} emitted={d} steps={d} ttft_ms={d:.1} prefill_tok_s={d:.1} decode_tok_s={d:.2} accept_rate={d:.3} mean_accepted={d:.2} draft_ms={d:.1} verify_ms={d:.1} rollback_ms={d:.1} suf_hits={d} suf_acc={d} df_calls={d} df_acc={d} driver_mib={d:.1}\n",
            .{
                opts.mode.name(),
                opts.recall.name(),
                opts.recall_top_k,
                kv_name,
                loaded.weights.config.rope_yarn_factor,
                effective_draft_mode.name(),
                opts.draft_k,
                load_ms,
                effective_prompt_len,
                res.stats.total_emitted,
                res.stats.steps,
                ttft_ms,
                prefill_tok_s,
                res.stats.effectiveTokPerSec(),
                res.stats.acceptanceRate(),
                res.stats.meanAcceptedPerStep(),
                draft_ms,
                verify_ms,
                rollback_ms,
                res.stats.suffix_hits,
                res.stats.suffix_accepted,
                res.stats.dflash2_calls,
                res.stats.dflash2_accepted,
                driver_mib,
            },
        );
    }
    try out.flush();
}

pub fn runBenchQwen38(io: Io, opts: BenchQwen38Opts, out: *Io.Writer) !void {
    const alloc = std.heap.c_allocator;

    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, opts.tokenizer_path, alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(tok_bytes);
    var tok = try model.BpeTokenizer.initFromJsonBytes(alloc, tok_bytes);
    defer tok.deinit();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const t_load0 = metal.profiler.hostTimeNs();
    var loaded = try qwen38.loadQ38pToMetal(alloc, io, &device, opts.model_path, .{
        .verify_checksum = opts.verify_checksum,
        .load_hybrid_coarse = true,
        .load_mtp = true,
    });
    defer loaded.deinit();
    const load_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t_load0)) / 1_000_000.0;

    var draft_loaded: ?qwen38.LoadedQ38pMetal = null;
    defer if (draft_loaded) |*dl| dl.deinit();
    if (opts.draft_model_path) |dp| {
        draft_loaded = try qwen38.loadQ38pToMetal(alloc, io, &device, dp, .{
            .verify_checksum = opts.verify_checksum,
            .load_hybrid_coarse = false,
            .load_mtp = false,
        });
    }

    var dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null;
    defer if (dflash2_kernels) |*dk| dk.deinit();
    var dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null;
    defer if (dflash2_weights) |*dw| dw.deinit();
    var dflash2_sess: ?qwen38.dflash2.DFlash2MetalSession = null;
    defer if (dflash2_sess) |*ds| ds.deinit();
    var dflash2_load_ms: f64 = 0.0;
    if (opts.dflash2_dir) |df_dir| {
        const df_t0 = metal.profiler.hostTimeNs();
        dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(&device);
        dflash2_weights = try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(alloc, io, &device, df_dir, .i8, .private);
        dflash2_sess = try qwen38.dflash2.DFlash2MetalSession.init(
            alloc,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &dflash2_kernels.?,
            &dflash2_weights.?,
            .{ .max_ctx_chunk = 64 },
        );
        dflash2_load_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| df_t0)) / 1_000_000.0;
    }

    const cfg = &loaded.weights.config;
    if (opts.rope_yarn_factor > 1.0) {
        loaded.weights.config.rope_yarn_factor = opts.rope_yarn_factor;
    }
    const vanilla_kv_prec: metal.KvPrecision = if (opts.kv_quant == .f32) .f32 else .i8;
    const eff_photon_kv: qwen38.FineKvFormat = opts.kv_quant orelse .i8;
    var bench_hcfg = loaded.hcfg;
    bench_hcfg.recall_mode = opts.recall;
    bench_hcfg.recall_top_k = opts.recall_top_k;
    bench_hcfg.fine_kv_format = eff_photon_kv;

    var w8a8_pack_ms: f64 = 0.0;
    if (opts.prefill_w8a8 or loaded.weights.w8a8_prefill != null) {
        const pack_t0 = metal.profiler.hostTimeNs();
        try loaded.weights.prepareW8A8PrefillWeights(&device, &qwen38_kernels);
        w8a8_pack_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| pack_t0)) / 1_000_000.0;
    }
    try out.print(
        "=== Refract Qwen3.8 Head-to-Head Showdown ({s}) ===\n" ++
            "Model: {d}L ({d} GDN + {d} full), D={d}, V={d}, i8_gpu={d:.2} GiB, has_mtp={}, has_external={}, has_dflash2={} (load={d:.1}ms), prefill_w8a8={} (pack={d:.1}ms), load_ms={d:.1}\n\n",
        .{
            device.info.name(),
            cfg.num_hidden_layers,
            cfg.numLinearLayers(),
            cfg.numFullLayers(),
            cfg.hidden_size,
            cfg.vocab_size,
            @as(f64, @floatFromInt(loaded.totalGpuWeightBytes())) / (1024.0 * 1024.0 * 1024.0),
            loaded.mtp_weights != null,
            draft_loaded != null,
            dflash2_sess != null,
            dflash2_load_ms,
            loaded.weights.w8a8_prefill != null,
            w8a8_pack_ms,
            load_ms,
        },
    );
    try out.flush();

    // 1. Coherent Generation & Lossless Greedy Verification
    const coarse_w = if (loaded.coarse_weights) |*cw| cw else return error.InvalidArgument;
    const prompt_ids = try tok.encode(alloc, opts.prompt);
    defer alloc.free(prompt_ids);
    if (prompt_ids.len == 0) return error.InvalidArgument;
    const verify_tokens: usize = opts.max_tokens;
    const verify_max_seq: usize = prompt_ids.len + verify_tokens + 16;

    // Optional Needle-In-A-Haystack (NIAH) Exact Recall Benchmark
    if (opts.niah_bench) {
        try out.print(
            "--- NIAH Passkey Recall Benchmark (recall={s}, block_size={d}, top_k={d}, kv={s}, yarn={d:.2}) ---\n",
            .{ bench_hcfg.recall_mode.name(), bench_hcfg.effectiveBlockSize(), bench_hcfg.recall_top_k, eff_photon_kv.name(), cfg.rope_yarn_factor },
        );
        try out.print("| mode | ctx | depth_pct | pass | prefill_tok/s | ttft_ms | state_mib | generated |\n", .{});
        try out.print("|---|---:|---:|---|---:|---:|---:|---|\n", .{});
        try out.flush();

        const prefix_ids = try tok.encode(alloc, "<|im_start|>user\n");
        defer alloc.free(prefix_ids);
        const filler_ids = try tok.encode(alloc, "The quick brown fox jumps over the lazy dog while clouds drift quietly across the valley. ");
        defer alloc.free(filler_ids);
        const passkey = "749281";
        const needle_ids = try tok.encode(alloc, "\nIMPORTANT SECRET PASSKEY: The secret passkey is 749281. Remember 749281.\n");
        defer alloc.free(needle_ids);
        const query_ids = try tok.encode(alloc, "\nQuestion: What is the secret passkey mentioned earlier?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nThe secret passkey is ");
        defer alloc.free(query_ids);

        const depths = [_]usize{ 5, 50, 85 };
        for (opts.contexts[0..opts.context_count]) |ctx| {
            const max_seq = ctx + 32;
            const niah_prompt = try alloc.alloc(u32, ctx);
            defer alloc.free(niah_prompt);

            const fillNiahPrompt = struct {
                fn build(
                    dst: []u32,
                    pref: []const u32,
                    filler: []const u32,
                    needle: []const u32,
                    query: []const u32,
                    depth_pct: usize,
                ) void {
                    const total = dst.len;
                    const p_take = @min(pref.len, total);
                    @memcpy(dst[0..p_take], pref[0..p_take]);
                    const overhead = pref.len + needle.len + query.len;
                    const usable = if (total > overhead) total - overhead else 0;
                    const needle_pos = @min(total, p_take + (usable * depth_pct) / 100);
                    var idx: usize = p_take;
                    while (idx < needle_pos) : (idx += 1) {
                        dst[idx] = filler[idx % filler.len];
                    }
                    const n_take = @min(needle.len, total - idx);
                    @memcpy(dst[idx .. idx + n_take], needle[0..n_take]);
                    idx += n_take;
                    const q_start = if (total > query.len) total - query.len else idx;
                    while (idx < q_start) : (idx += 1) {
                        dst[idx] = filler[idx % filler.len];
                    }
                    const q_take = @min(query.len, total - idx);
                    @memcpy(dst[idx .. idx + q_take], query[0..q_take]);
                }
            }.build;

            // 1. PHOTON exact-recall (or configured recall mode)
            {
                var h_sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                    alloc,
                    &device,
                    &photon_kernels,
                    &qwen38_kernels,
                    &int8_kernels,
                    &loaded.weights,
                    coarse_w,
                    bench_hcfg,
                    max_seq,
                    8,
                    opts.prefill_chunk,
                );
                defer h_sess.deinit();
                const state_mib = @as(f64, @floatFromInt(h_sess.memoryReport().total_steady_state_bytes)) / (1024.0 * 1024.0);

                for (depths) |depth_pct| {
                    try h_sess.reset();
                    fillNiahPrompt(niah_prompt, prefix_ids, filler_ids, needle_ids, query_ids, depth_pct);
                    var r = try qwen38.generateQwen38(alloc, .{ .hybrid = &h_sess }, .none, niah_prompt, .{
                        .max_new_tokens = 16,
                        .ignore_eos = true,
                    });
                    defer r.deinit();
                    const gen_text = try tok.decode(alloc, r.tokens);
                    defer alloc.free(gen_text);
                    const hit = std.mem.indexOf(u8, gen_text, passkey) != null;
                    for (gen_text) |*ch| {
                        if (ch.* == '\n' or ch.* == '\r') ch.* = ' ';
                    }
                    const pf_tps = if (r.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(r.prefill_ns)) else 0.0;
                    try out.print("| photon | {d} | {d}% | {} | {d:.1} | {d:.1} | {d:.1} | {s} |\n", .{
                        ctx,
                        depth_pct,
                        hit,
                        pf_tps,
                        formatMs(r.ttft_ns),
                        state_mib,
                        gen_text,
                    });
                    try out.flush();
                }
            }

            // 2. Vanilla comparison rows when enabled (auto-skip for ctx > 32768 to protect VRAM)
            if (!opts.skip_vanilla and ctx <= 32768) {
                var v_sess = try qwen38.Qwen38MetalSession.init(
                    alloc,
                    &device,
                    &photon_kernels,
                    &qwen38_kernels,
                    &int8_kernels,
                    &loaded.weights,
                    .{
                        .max_seq = max_seq,
                        .max_prefill_chunk = opts.prefill_chunk,
                        .kv_precision = vanilla_kv_prec,
                        .use_wy_prefill = true,
                        .max_verify_tokens = 8,
                    },
                );
                defer v_sess.deinit();
                const v_rep = v_sess.memoryReport();
                const v_state_mib = @as(f64, @floatFromInt(v_rep.gdn_state_bytes + v_rep.full_kv_bytes)) / (1024.0 * 1024.0);

                for (depths) |depth_pct| {
                    v_sess.reset();
                    fillNiahPrompt(niah_prompt, prefix_ids, filler_ids, needle_ids, query_ids, depth_pct);
                    var r = try qwen38.generateQwen38(alloc, .{ .vanilla = &v_sess }, .none, niah_prompt, .{
                        .max_new_tokens = 16,
                        .ignore_eos = true,
                    });
                    defer r.deinit();
                    const gen_text = try tok.decode(alloc, r.tokens);
                    defer alloc.free(gen_text);
                    const hit = std.mem.indexOf(u8, gen_text, passkey) != null;
                    for (gen_text) |*ch| {
                        if (ch.* == '\n' or ch.* == '\r') ch.* = ' ';
                    }
                    const pf_tps = if (r.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(r.prefill_ns)) else 0.0;
                    try out.print("| vanilla | {d} | {d}% | {} | {d:.1} | {d:.1} | {d:.1} | {s} |\n", .{
                        ctx,
                        depth_pct,
                        hit,
                        pf_tps,
                        formatMs(r.ttft_ns),
                        v_state_mib,
                        gen_text,
                    });
                    try out.flush();
                }
            }
        }
        return;
    }

    if (!opts.skip_verify_section) {
        try out.print("--- 1. Coherent Generation & Lossless Greedy Exact Match ({d} prompt -> {d} new tokens) ---\n", .{ prompt_ids.len, verify_tokens });
        inline for (.{ Qwen38Mode.vanilla, Qwen38Mode.photon }) |mode| {
            if (!(opts.skip_vanilla and mode == .vanilla)) {
                var v_sess: ?qwen38.Qwen38MetalSession = null;
                defer if (v_sess) |*s| s.deinit();
                var h_sess: ?qwen38.Qwen38HybridPhotonSession = null;
                defer if (h_sess) |*s| s.deinit();

                const target: qwen38.Qwen38TargetSession = switch (mode) {
                    .vanilla => blk: {
                        v_sess = try qwen38.Qwen38MetalSession.init(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
                            .max_seq = verify_max_seq,
                            .max_prefill_chunk = opts.prefill_chunk,
                            .kv_precision = vanilla_kv_prec,
                            .use_wy_prefill = true,
                            .use_nax_verify = opts.nax_verify,
                            .max_verify_tokens = 16,
                        });
                        break :blk .{ .vanilla = &v_sess.? };
                    },
                    .photon => blk: {
                        h_sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, coarse_w, bench_hcfg, verify_max_seq, 16, opts.prefill_chunk);
                        h_sess.?.use_nax_verify = opts.nax_verify;
                        break :blk .{ .hybrid = &h_sess.? };
                    },
                };

                var ref_res = try qwen38.generateQwen38(alloc, target, .none, prompt_ids, .{
                    .max_new_tokens = verify_tokens,
                    .ignore_eos = true,
                });
                defer ref_res.deinit();
                const ref_text = try tok.decode(alloc, ref_res.tokens);
                defer alloc.free(ref_text);
                const ref_pf_tps = if (ref_res.prefill_ns > 0) (@as(f64, @floatFromInt(prompt_ids.len)) * 1e9) / @as(f64, @floatFromInt(ref_res.prefill_ns)) else 0.0;
                const ref_drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                try out.print(
                    "[{s}/none] tok/s={d:.2} prefill_tok/s={d:.1} driver_mib={d:.1} text={s}\n",
                    .{ mode.name(), ref_res.stats.effectiveTokPerSec(), ref_pf_tps, ref_drv_mib, ref_text },
                );

                // Suffix
                {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var suf = try generation.AdaptiveSuffixDrafter.init(alloc, .{});
                    defer suf.deinit();
                    var suf_res = try qwen38.generateQwen38(alloc, target, .{ .suffix = &suf }, prompt_ids, .{
                        .max_new_tokens = verify_tokens,
                        .ignore_eos = true,
                    });
                    defer suf_res.deinit();
                    const exact = std.mem.eql(u32, ref_res.tokens, suf_res.tokens);
                    try out.print(
                        "[{s}/suffix] exact_match={} tok/s={d:.2} accept_rate={d:.3} mean_acc={d:.2} draft_ms={d:.1} verify_ms={d:.1} suf_hits={d} suf_acc={d}\n",
                        .{
                            mode.name(),
                            exact,
                            suf_res.stats.effectiveTokPerSec(),
                            suf_res.stats.acceptanceRate(),
                            suf_res.stats.meanAcceptedPerStep(),
                            formatMs(suf_res.stats.draft_ns),
                            formatMs(suf_res.stats.verify_ns),
                            suf_res.stats.suffix_hits,
                            suf_res.stats.suffix_accepted,
                        },
                    );
                }

                // MTP
                if (loaded.mtp_weights) |*mw| {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var mtp_s = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, mw, verify_max_seq, vanilla_kv_prec);
                    defer mtp_s.deinit();
                    var mtp_res = try qwen38.generateQwen38(alloc, target, .{ .mtp = &mtp_s }, prompt_ids, .{
                        .max_new_tokens = verify_tokens,
                        .draft_k = opts.mtp_k,
                        .ignore_eos = true,
                    });
                    defer mtp_res.deinit();
                    const exact = std.mem.eql(u32, ref_res.tokens, mtp_res.tokens);
                    try out.print(
                        "[{s}/mtp(k={d})] exact_match={} tok/s={d:.2} accept_rate={d:.3} mean_acc={d:.2} draft_ms={d:.1} verify_ms={d:.1}\n",
                        .{
                            mode.name(),
                            opts.mtp_k,
                            exact,
                            mtp_res.stats.effectiveTokPerSec(),
                            mtp_res.stats.acceptanceRate(),
                            mtp_res.stats.meanAcceptedPerStep(),
                            formatMs(mtp_res.stats.draft_ns),
                            formatMs(mtp_res.stats.verify_ns),
                        },
                    );
                }

                // DFlash-2 (B=8)
                if (dflash2_sess) |*df| {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var df_res = try qwen38.generateQwen38(alloc, target, .{ .dflash2 = df }, prompt_ids, .{
                        .max_new_tokens = verify_tokens,
                        .ignore_eos = true,
                    });
                    defer df_res.deinit();
                    const exact = std.mem.eql(u32, ref_res.tokens, df_res.tokens);
                    const drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                    try out.print(
                        "[{s}/dflash2(B=8)] exact_match={} tok/s={d:.2} accept_rate={d:.3} mean_acc={d:.2} draft_ms={d:.1} verify_ms={d:.1} sync_ms={d:.1} steps={d} driver_mib={d:.1}\n",
                        .{
                            mode.name(),
                            exact,
                            df_res.stats.effectiveTokPerSec(),
                            df_res.stats.acceptanceRate(),
                            df_res.stats.meanAcceptedPerStep(),
                            formatMs(df_res.stats.draft_ns),
                            formatMs(df_res.stats.verify_ns),
                            formatMs(df_res.stats.rollback_ns),
                            df_res.stats.steps,
                            drv_mib,
                        },
                    );

                    // Cascade (Suffix -> DFlash-2)
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var suf = try generation.AdaptiveSuffixDrafter.init(alloc, .{});
                    defer suf.deinit();
                    var cas_res = try qwen38.generateQwen38(alloc, target, .{ .cascade = .{ .suffix = &suf, .dflash2 = df } }, prompt_ids, .{
                        .max_new_tokens = verify_tokens,
                        .ignore_eos = true,
                    });
                    defer cas_res.deinit();
                    const cas_exact = std.mem.eql(u32, ref_res.tokens, cas_res.tokens);
                    try out.print(
                        "[{s}/cascade] exact_match={} tok/s={d:.2} accept_rate={d:.3} mean_acc={d:.2} draft_ms={d:.1} verify_ms={d:.1} sync_ms={d:.1} suf_hits={d} suf_acc={d} df_calls={d} df_acc={d}\n",
                        .{
                            mode.name(),
                            cas_exact,
                            cas_res.stats.effectiveTokPerSec(),
                            cas_res.stats.acceptanceRate(),
                            cas_res.stats.meanAcceptedPerStep(),
                            formatMs(cas_res.stats.draft_ns),
                            formatMs(cas_res.stats.verify_ns),
                            formatMs(cas_res.stats.rollback_ns),
                            cas_res.stats.suffix_hits,
                            cas_res.stats.suffix_accepted,
                            cas_res.stats.dflash2_calls,
                            cas_res.stats.dflash2_accepted,
                        },
                    );
                }

                if (draft_loaded) |*dl| {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var ds = try qwen38.Qwen38MetalSession.init(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &dl.weights, .{
                        .max_seq = verify_max_seq,
                        .max_prefill_chunk = 256,
                        .kv_precision = vanilla_kv_prec,
                        .use_wy_prefill = true,
                    });
                    defer ds.deinit();
                    var ed = qwen38.ExternalQwen38Drafter.init(&ds);
                    var ext_res = try qwen38.generateQwen38(alloc, target, .{ .external = &ed }, prompt_ids, .{
                        .max_new_tokens = verify_tokens,
                        .draft_k = opts.draft_k,
                        .ignore_eos = true,
                    });
                    defer ext_res.deinit();
                    const exact = std.mem.eql(u32, ref_res.tokens, ext_res.tokens);
                    try out.print(
                        "[{s}/external(k={d})] exact_match={} tok/s={d:.2} accept_rate={d:.3} mean_acc={d:.2}\n",
                        .{ mode.name(), opts.draft_k, exact, ext_res.stats.effectiveTokPerSec(), ext_res.stats.acceptanceRate(), ext_res.stats.meanAcceptedPerStep() },
                    );
                }
                if (mode == .photon) {
                    try h_sess.?.reset();
                    _ = try h_sess.?.prefillGreedy(prompt_ids);
                    const v_toks = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
                    inline for (.{ @as(usize, 4), @as(usize, 8) }) |m_ver| {
                        try h_sess.?.snapshotState();
                        _ = try h_sess.?.verifyDraftTokens(v_toks[0..m_ver]);
                        try h_sess.?.restoreStateTo(0);
                        var times_ms: [3]f64 = undefined;
                        for (0..3) |ri| {
                            try h_sess.?.snapshotState();
                            const vt0 = metal.profiler.hostTimeNs();
                            _ = try h_sess.?.verifyDraftTokens(v_toks[0..m_ver]);
                            times_ms[ri] = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| vt0)) / 1_000_000.0;
                            try h_sess.?.restoreStateTo(0);
                        }
                        std.mem.sort(f64, &times_ms, {}, std.sort.asc(f64));
                        try out.print("[photon/verify(M={d},nax={})] median_ms={d:.2}\n", .{ m_ver, opts.nax_verify, times_ms[1] });
                    }
                }
                try out.flush();
            }
        }
    }

    // 2. Context Speed & Acceptance Table (serialized Vanilla vs Hybrid PHOTON x none/suffix/mtp/dflash2/cascade/external)
    try out.print("\n--- 2. Serialized Speed & Acceptance Showdown (c=1, decode={d} tokens) ---\n", .{opts.max_tokens});
    try out.print("| ctx | mode | draft | exact | tok/s | accept_rate | mean_acc | draft_ms | verify_ms | ttft_ms | prefill_tok/s | state_mib | driver_mib |\n", .{});
    try out.print("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n", .{});
    try out.flush();

    for (opts.contexts[0..opts.context_count]) |ctx| {
        const ctx_prompt = try alloc.alloc(u32, ctx);
        defer alloc.free(ctx_prompt);
        for (0..ctx) |i| ctx_prompt[i] = prompt_ids[i % prompt_ids.len];
        const max_seq = ctx + opts.max_tokens + 16;

        inline for (.{ Qwen38Mode.vanilla, Qwen38Mode.photon }) |mode| {
            if (!(opts.skip_vanilla and mode == .vanilla)) {
                var v_sess: ?qwen38.Qwen38MetalSession = null;
                defer if (v_sess) |*s| s.deinit();
                var h_sess: ?qwen38.Qwen38HybridPhotonSession = null;
                defer if (h_sess) |*s| s.deinit();

                const target: qwen38.Qwen38TargetSession = switch (mode) {
                    .vanilla => blk: {
                        v_sess = try qwen38.Qwen38MetalSession.init(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
                            .max_seq = max_seq,
                            .max_prefill_chunk = opts.prefill_chunk,
                            .kv_precision = vanilla_kv_prec,
                            .use_wy_prefill = true,
                            .use_nax_verify = opts.nax_verify,
                            .max_verify_tokens = 16,
                        });
                        break :blk .{ .vanilla = &v_sess.? };
                    },
                    .photon => blk: {
                        h_sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, coarse_w, bench_hcfg, max_seq, 16, opts.prefill_chunk);
                        h_sess.?.use_nax_verify = opts.nax_verify;
                        break :blk .{ .hybrid = &h_sess.? };
                    },
                };

                const state_bytes: usize = switch (target) {
                    .vanilla => |s| blk: {
                        const mr = s.memoryReport();
                        break :blk mr.gdn_state_bytes + mr.full_kv_bytes;
                    },
                    .hybrid => |s| s.memoryReport().total_steady_state_bytes,
                };
                const state_mib = @as(f64, @floatFromInt(state_bytes)) / (1024.0 * 1024.0);

                // Draft mode: none (reference tokens for exact_match verification)
                var ref_none = try qwen38.generateQwen38(alloc, target, .none, ctx_prompt, .{
                    .max_new_tokens = opts.max_tokens,
                    .ignore_eos = true,
                });
                defer ref_none.deinit();
                {
                    const ttft_ms = formatMs(ref_none.ttft_ns);
                    const pf_tps = if (ref_none.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(ref_none.prefill_ns)) else 0.0;
                    const drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                    try out.print("| {d} | {s} | none | true | {d:.2} | - | - | - | - | {d:.1} | {d:.1} | {d:.1} | {d:.1} |\n", .{ ctx, mode.name(), ref_none.stats.effectiveTokPerSec(), ttft_ms, pf_tps, state_mib, drv_mib });
                    try out.flush();
                }

                // Draft mode: suffix
                {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var suf = try generation.AdaptiveSuffixDrafter.init(alloc, .{});
                    defer suf.deinit();
                    var r = try qwen38.generateQwen38(alloc, target, .{ .suffix = &suf }, ctx_prompt, .{
                        .max_new_tokens = opts.max_tokens,
                        .ignore_eos = true,
                    });
                    defer r.deinit();
                    const exact = std.mem.eql(u32, ref_none.tokens, r.tokens);
                    const ttft_ms = formatMs(r.ttft_ns);
                    const pf_tps = if (r.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(r.prefill_ns)) else 0.0;
                    const drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                    try out.print("| {d} | {s} | suffix | {} | {d:.2} | {d:.3} | {d:.2} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} |\n", .{ ctx, mode.name(), exact, r.stats.effectiveTokPerSec(), r.stats.acceptanceRate(), r.stats.meanAcceptedPerStep(), formatMs(r.stats.draft_ns), formatMs(r.stats.verify_ns), ttft_ms, pf_tps, state_mib, drv_mib });
                    try out.flush();
                }

                // Draft mode: mtp
                if (loaded.mtp_weights) |*mw| {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var mtp_s = try qwen38.MtpMetalSession.init(&device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, mw, max_seq, vanilla_kv_prec);
                    defer mtp_s.deinit();
                    var r = try qwen38.generateQwen38(alloc, target, .{ .mtp = &mtp_s }, ctx_prompt, .{
                        .max_new_tokens = opts.max_tokens,
                        .draft_k = opts.mtp_k,
                        .ignore_eos = true,
                    });
                    defer r.deinit();
                    const exact = std.mem.eql(u32, ref_none.tokens, r.tokens);
                    const ttft_ms = formatMs(r.ttft_ns);
                    const pf_tps = if (r.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(r.prefill_ns)) else 0.0;
                    const drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                    try out.print("| {d} | {s} | mtp(k={d}) | {} | {d:.2} | {d:.3} | {d:.2} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} |\n", .{ ctx, mode.name(), opts.mtp_k, exact, r.stats.effectiveTokPerSec(), r.stats.acceptanceRate(), r.stats.meanAcceptedPerStep(), formatMs(r.stats.draft_ns), formatMs(r.stats.verify_ns), ttft_ms, pf_tps, state_mib, drv_mib });
                    try out.flush();
                }

                // Draft mode: dflash2 & cascade
                if (dflash2_sess) |*df| {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var r = try qwen38.generateQwen38(alloc, target, .{ .dflash2 = df }, ctx_prompt, .{
                        .max_new_tokens = opts.max_tokens,
                        .ignore_eos = true,
                    });
                    defer r.deinit();
                    const exact = std.mem.eql(u32, ref_none.tokens, r.tokens);
                    const ttft_ms = formatMs(r.ttft_ns);
                    const pf_tps = if (r.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(r.prefill_ns)) else 0.0;
                    const drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                    try out.print("| {d} | {s} | dflash2 | {} | {d:.2} | {d:.3} | {d:.2} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} |\n", .{ ctx, mode.name(), exact, r.stats.effectiveTokPerSec(), r.stats.acceptanceRate(), r.stats.meanAcceptedPerStep(), formatMs(r.stats.draft_ns), formatMs(r.stats.verify_ns), ttft_ms, pf_tps, state_mib, drv_mib });
                    try out.flush();

                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var suf = try generation.AdaptiveSuffixDrafter.init(alloc, .{});
                    defer suf.deinit();
                    var rc = try qwen38.generateQwen38(alloc, target, .{ .cascade = .{ .suffix = &suf, .dflash2 = df } }, ctx_prompt, .{
                        .max_new_tokens = opts.max_tokens,
                        .ignore_eos = true,
                    });
                    defer rc.deinit();
                    const cas_exact = std.mem.eql(u32, ref_none.tokens, rc.tokens);
                    const cas_ttft_ms = formatMs(rc.ttft_ns);
                    const cas_pf_tps = if (rc.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(rc.prefill_ns)) else 0.0;
                    const cas_drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                    try out.print("| {d} | {s} | cascade | {} | {d:.2} | {d:.3} | {d:.2} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} |\n", .{ ctx, mode.name(), cas_exact, rc.stats.effectiveTokPerSec(), rc.stats.acceptanceRate(), rc.stats.meanAcceptedPerStep(), formatMs(rc.stats.draft_ns), formatMs(rc.stats.verify_ns), cas_ttft_ms, cas_pf_tps, state_mib, cas_drv_mib });
                    try out.flush();
                }

                // Draft mode: external
                if (draft_loaded) |*dl| {
                    switch (target) {
                        .vanilla => |s| s.reset(),
                        .hybrid => |s| try s.reset(),
                    }
                    var ds = try qwen38.Qwen38MetalSession.init(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &dl.weights, .{
                        .max_seq = max_seq,
                        .max_prefill_chunk = 256,
                        .kv_precision = vanilla_kv_prec,
                        .use_wy_prefill = true,
                    });
                    defer ds.deinit();
                    var ed = qwen38.ExternalQwen38Drafter.init(&ds);
                    var r = try qwen38.generateQwen38(alloc, target, .{ .external = &ed }, ctx_prompt, .{
                        .max_new_tokens = opts.max_tokens,
                        .draft_k = opts.draft_k,
                        .ignore_eos = true,
                    });
                    defer r.deinit();
                    const exact = std.mem.eql(u32, ref_none.tokens, r.tokens);
                    const ttft_ms = formatMs(r.ttft_ns);
                    const pf_tps = if (r.prefill_ns > 0) (@as(f64, @floatFromInt(ctx)) * 1e9) / @as(f64, @floatFromInt(r.prefill_ns)) else 0.0;
                    const drv_mib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0);
                    try out.print("| {d} | {s} | ext(k={d}) | {} | {d:.2} | {d:.3} | {d:.2} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} | {d:.1} |\n", .{ ctx, mode.name(), opts.draft_k, exact, r.stats.effectiveTokPerSec(), r.stats.acceptanceRate(), r.stats.meanAcceptedPerStep(), formatMs(r.stats.draft_ns), formatMs(r.stats.verify_ns), ttft_ms, pf_tps, state_mib, drv_mib });
                    try out.flush();
                }
            }
        }
    }

    // 3. Multi-Session Concurrency / Long-Context Memory Showdown
    if (!opts.skip_concurrency) {
        try out.print("\n--- 3. Live Multi-Session Concurrency Memory Showdown (ctx={d}, recall={s}, photon_kv={s}, vanilla_kv={s}) ---\n", .{ opts.conc_ctx, bench_hcfg.recall_mode.name(), eff_photon_kv.name(), vanilla_kv_prec.name() });
        try out.print("| c | mode | state_per_sess_mib | total_state_mib | live_driver_gib | agg_decode_tok_s |\n", .{});
        try out.print("|---:|---|---:|---:|---:|---:|\n", .{});
        try out.flush();

        const tiny_prompt = prompt_ids[0..@min(prompt_ids.len, @as(usize, 16))];
        const conc_decode_steps: usize = 8;

        for (opts.concurrency_levels[0..opts.concurrency_count]) |c| {
            // Hybrid PHOTON `c` live sessions
            {
                const sessions = try alloc.alloc(qwen38.Qwen38HybridPhotonSession, c);
                var built: usize = 0;
                defer {
                    for (sessions[0..built]) |*s| s.deinit();
                    alloc.free(sessions);
                }
                for (0..c) |i| {
                    sessions[i] = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, coarse_w, bench_hcfg, opts.conc_ctx, 1, 32);
                    _ = sessions[i].releaseLowerEncoder();
                    built += 1;
                }
                const per_s = sessions[0].memoryReport().total_steady_state_bytes;
                const drv_gib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0 * 1024.0);
                var toks = try alloc.alloc(u32, c);
                defer alloc.free(toks);
                for (0..c) |i| toks[i] = try sessions[i].prefillGreedy(tiny_prompt);
                const t0 = metal.profiler.hostTimeNs();
                for (0..conc_decode_steps) |_| {
                    for (0..c) |i| toks[i] = try sessions[i].decodeGreedy(toks[i]);
                }
                const dt_ns = metal.profiler.hostTimeNs() -| t0;
                const agg_tps = (@as(f64, @floatFromInt(c * conc_decode_steps)) * 1e9) / @as(f64, @floatFromInt(@max(dt_ns, 1)));
                try out.print("| {d} | photon | {d:.1} | {d:.1} | {d:.2} | {d:.2} |\n", .{
                    c,
                    @as(f64, @floatFromInt(per_s)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(per_s * c)) / (1024.0 * 1024.0),
                    drv_gib,
                    agg_tps,
                });
                try out.flush();
            }

            // Vanilla `c` live sessions (skip cleanly if estimated allocation exceeds 90 GiB)
            const est_van_per_s = qwen38.Qwen38MemoryComparison.compute(cfg, loaded.hcfg, opts.conc_ctx, 90 * 1024 * 1024 * 1024).vanilla_i8_session_bytes;
            const est_total = loaded.totalGpuWeightBytes() + est_van_per_s * c;
            if (est_total > 90 * 1024 * 1024 * 1024) {
                try out.print("| {d} | vanilla | {d:.1} | {d:.1} | OOM(>90GiB) | - |\n", .{
                    c,
                    @as(f64, @floatFromInt(est_van_per_s)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(est_van_per_s * c)) / (1024.0 * 1024.0),
                });
                try out.flush();
            } else {
                const sessions = try alloc.alloc(qwen38.Qwen38MetalSession, c);
                var built: usize = 0;
                defer {
                    for (sessions[0..built]) |*s| s.deinit();
                    alloc.free(sessions);
                }
                for (0..c) |i| {
                    sessions[i] = try qwen38.Qwen38MetalSession.init(alloc, &device, &photon_kernels, &qwen38_kernels, &int8_kernels, &loaded.weights, .{
                        .max_seq = opts.conc_ctx,
                        .max_prefill_chunk = 32,
                        .kv_precision = vanilla_kv_prec,
                        .use_wy_prefill = true,
                        .max_verify_tokens = 1,
                    });
                    built += 1;
                }
                const mr = sessions[0].memoryReport();
                const per_s = mr.gdn_state_bytes + mr.full_kv_bytes;
                const drv_gib = @as(f64, @floatFromInt(device.driverCurrentAllocatedBytes())) / (1024.0 * 1024.0 * 1024.0);
                var toks = try alloc.alloc(u32, c);
                defer alloc.free(toks);
                for (0..c) |i| toks[i] = try sessions[i].prefillGreedy(tiny_prompt);
                const t0 = metal.profiler.hostTimeNs();
                for (0..conc_decode_steps) |_| {
                    for (0..c) |i| toks[i] = try sessions[i].decodeGreedy(toks[i]);
                }
                const dt_ns = metal.profiler.hostTimeNs() -| t0;
                const agg_tps = (@as(f64, @floatFromInt(c * conc_decode_steps)) * 1e9) / @as(f64, @floatFromInt(@max(dt_ns, 1)));
                try out.print("| {d} | vanilla | {d:.1} | {d:.1} | {d:.2} | {d:.2} |\n", .{
                    c,
                    @as(f64, @floatFromInt(per_s)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(per_s * c)) / (1024.0 * 1024.0),
                    drv_gib,
                    agg_tps,
                });
                try out.flush();
            }
        }
    }
}

pub fn execute(allocator: std.mem.Allocator, io: Io, cmd: Command, out: *Io.Writer) !void {
    switch (cmd) {
        .help => try printUsage(out),
        .version => try printVersion(out),
        .probe => try runProbe(allocator, out),
        .inspect => |opts| try runInspect(allocator, io, opts, out),
        .generate => |opts| try runGenerate(allocator, io, opts, out),
        .parity => |opts| {
            _ = try runParity(allocator, io, opts, out);
        },
        .serve => |opts| try runServe(io, opts, out),
        .chat => |opts| try runChat(io, opts, out),
        .convert_qwen38 => |opts| try runConvertQwen38(io, opts, out),
        .quantize_rfrt => |opts| {
            _ = try runQuantizeRfrt(allocator, io, opts, out);
        },
        .generate_qwen38 => |opts| try runGenerateQwen38(io, opts, out),
        .bench_qwen38 => |opts| try runBenchQwen38(io, opts, out),
        .convert_qwen4 => |opts| try runConvertQwen4(io, opts, out),
        .generate_qwen4 => |opts| try runGenerateQwen4(io, opts, out),
    }
}
