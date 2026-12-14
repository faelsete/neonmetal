pub const DeviceHandle = ?*anyopaque;
pub const QueueHandle = ?*anyopaque;
pub const BufferHandle = ?*anyopaque;
pub const LibraryHandle = ?*anyopaque;
pub const PipelineHandle = ?*anyopaque;
pub const CommandBufferHandle = ?*anyopaque;
pub const ComputeEncoderHandle = ?*anyopaque;
pub const BlitEncoderHandle = ?*anyopaque;

pub const StorageMode = enum(c_int) {
    shared = 0,
    private = 1,
};

pub const DeviceInfo = extern struct {
    name: [256]u8,
    registry_id: u64,
    recommended_max_working_set_size: u64,
    max_buffer_length: u64,
    max_threadgroup_memory_length: u64,
    current_allocated_size: u64,
    max_threads_per_threadgroup_x: u64,
    max_threads_per_threadgroup_y: u64,
    max_threads_per_threadgroup_z: u64,
    timestamp_frequency_hz: u64,
    device_count: u32,
    highest_apple_family: u32,
    has_unified_memory: bool,
    supports_apple7: bool,
    supports_apple8: bool,
    supports_apple9: bool,
    supports_apple10: bool,
    supports_apple11: bool,
    supports_metal3: bool,
    supports_metal4: bool,
    supports_mtl4_command_queue: bool,
    supports_mtl4_compiler: bool,
    supports_mtl4_tensor: bool,
    supports_mtl4_tensor_attachments: bool,
    supports_bfloat16: bool,
};

pub const PipelineInfo = extern struct {
    max_total_threads_per_threadgroup: u64,
    thread_execution_width: u64,
    static_threadgroup_memory_length: u64,
};

pub const BufferBinding = extern struct {
    buffer: BufferHandle,
    gpu_address: u64,
    offset: u64,
    index: u32,
    _pad: u32 = 0,
};

pub const AddressBinding = extern struct {
    gpu_address: u64,
    index: u32,
    _pad: u32 = 0,
};

pub const BytesBinding = extern struct {
    data: ?*const anyopaque,
    length: u64,
    index: u32,
    _pad: u32 = 0,
};

pub const CommandTiming = extern struct {
    kernel_start_s: f64,
    kernel_end_s: f64,
    gpu_start_s: f64,
    gpu_end_s: f64,
    status: i32,
    _pad: u32 = 0,
};

pub extern "c" fn refract_metal_host_time_ns() u64;

pub extern "c" fn refract_metal_device_create_default() DeviceHandle;
pub extern "c" fn refract_metal_device_release(device: DeviceHandle) void;
pub extern "c" fn refract_metal_device_query_info(device: DeviceHandle, out_info: *DeviceInfo) bool;
pub extern "c" fn refract_metal_device_current_allocated_size(device: DeviceHandle) u64;

pub extern "c" fn refract_metal_queue_create(device: DeviceHandle) QueueHandle;
pub extern "c" fn refract_metal_queue_release(queue: QueueHandle) void;

pub extern "c" fn refract_metal_buffer_create(
    device: DeviceHandle,
    length: u64,
    storage_mode: StorageMode,
) BufferHandle;
pub extern "c" fn refract_metal_buffer_release(buffer: BufferHandle) void;
pub extern "c" fn refract_metal_buffer_release_on_device(device: DeviceHandle, buffer: BufferHandle) void;
pub extern "c" fn refract_metal_buffer_contents(buffer: BufferHandle) ?*anyopaque;
pub extern "c" fn refract_metal_buffer_length(buffer: BufferHandle) u64;
pub extern "c" fn refract_metal_buffer_allocated_size(buffer: BufferHandle) u64;
pub extern "c" fn refract_metal_buffer_gpu_address(buffer: BufferHandle) u64;

pub extern "c" fn refract_metal_library_create_from_data(
    device: DeviceHandle,
    bytes: [*]const u8,
    length: usize,
    err_buf: ?[*]u8,
    err_buf_len: usize,
) LibraryHandle;
pub extern "c" fn refract_metal_library_create_from_file(
    device: DeviceHandle,
    path: [*:0]const u8,
    err_buf: ?[*]u8,
    err_buf_len: usize,
) LibraryHandle;
pub extern "c" fn refract_metal_library_release(library: LibraryHandle) void;

pub extern "c" fn refract_metal_pipeline_create(
    device: DeviceHandle,
    library: LibraryHandle,
    function_name: [*:0]const u8,
    err_buf: ?[*]u8,
    err_buf_len: usize,
) PipelineHandle;
pub extern "c" fn refract_metal_pipeline_release(pipeline: PipelineHandle) void;
pub extern "c" fn refract_metal_pipeline_query_info(
    pipeline: PipelineHandle,
    out_info: *PipelineInfo,
) bool;

pub extern "c" fn refract_metal_cmd_create(queue: QueueHandle) CommandBufferHandle;
pub extern "c" fn refract_metal_cmd_release(cmd: CommandBufferHandle) void;

pub extern "c" fn refract_metal_cmd_begin_compute(cmd: CommandBufferHandle) ComputeEncoderHandle;
pub extern "c" fn refract_metal_cmd_begin_compute_concurrent(cmd: CommandBufferHandle) ComputeEncoderHandle;
pub extern "c" fn refract_metal_compute_memory_barrier(encoder: ComputeEncoderHandle) void;
pub extern "c" fn refract_metal_compute_dispatch_threads(
    encoder: ComputeEncoderHandle,
    pipeline: PipelineHandle,
    grid_x: u64,
    grid_y: u64,
    grid_z: u64,
    tg_x: u64,
    tg_y: u64,
    tg_z: u64,
    buffers: ?[*]const BufferBinding,
    buffer_count: usize,
    bytes_bindings: ?[*]const BytesBinding,
    bytes_count: usize,
) void;
pub extern "c" fn refract_metal_compute_dispatch_threadgroups(
    encoder: ComputeEncoderHandle,
    pipeline: PipelineHandle,
    tg_grid_x: u64,
    tg_grid_y: u64,
    tg_grid_z: u64,
    tg_x: u64,
    tg_y: u64,
    tg_z: u64,
    buffers: ?[*]const BufferBinding,
    buffer_count: usize,
    bytes_bindings: ?[*]const BytesBinding,
    bytes_count: usize,
) void;
pub extern "c" fn refract_metal_compute_dispatch_threadgroups_indirect(
    encoder: ComputeEncoderHandle,
    pipeline: PipelineHandle,
    indirect_buffer: BufferHandle,
    indirect_gpu_address: u64,
    indirect_offset: u64,
    tg_x: u64,
    tg_y: u64,
    tg_z: u64,
    buffers: ?[*]const BufferBinding,
    buffer_count: usize,
    bytes_bindings: ?[*]const BytesBinding,
    bytes_count: usize,
) void;
pub extern "c" fn refract_metal_compute_dispatch_threads_addr(
    encoder: ComputeEncoderHandle,
    pipeline: PipelineHandle,
    grid_x: u64,
    grid_y: u64,
    grid_z: u64,
    tg_x: u64,
    tg_y: u64,
    tg_z: u64,
    buffers: ?[*]const AddressBinding,
    buffer_count: usize,
    bytes_bindings: ?[*]const BytesBinding,
    bytes_count: usize,
) void;
pub extern "c" fn refract_metal_compute_dispatch_threadgroups_addr(
    encoder: ComputeEncoderHandle,
    pipeline: PipelineHandle,
    tg_grid_x: u64,
    tg_grid_y: u64,
    tg_grid_z: u64,
    tg_x: u64,
    tg_y: u64,
    tg_z: u64,
    buffers: ?[*]const AddressBinding,
    buffer_count: usize,
    bytes_bindings: ?[*]const BytesBinding,
    bytes_count: usize,
) void;
pub extern "c" fn refract_metal_compute_dispatch_threadgroups_indirect_addr(
    encoder: ComputeEncoderHandle,
    pipeline: PipelineHandle,
    indirect_gpu_address: u64,
    tg_x: u64,
    tg_y: u64,
    tg_z: u64,
    buffers: ?[*]const AddressBinding,
    buffer_count: usize,
    bytes_bindings: ?[*]const BytesBinding,
    bytes_count: usize,
) void;
pub extern "c" fn refract_metal_compute_end(encoder: ComputeEncoderHandle) void;

pub extern "c" fn refract_metal_cmd_begin_blit(cmd: CommandBufferHandle) BlitEncoderHandle;
pub extern "c" fn refract_metal_blit_copy(
    encoder: BlitEncoderHandle,
    src: BufferHandle,
    src_offset: u64,
    dst: BufferHandle,
    dst_offset: u64,
    size: u64,
) bool;
pub extern "c" fn refract_metal_blit_end(encoder: BlitEncoderHandle) void;

pub extern "c" fn refract_metal_cmd_encode_blit_copy(
    cmd: CommandBufferHandle,
    src: BufferHandle,
    src_offset: u64,
    dst: BufferHandle,
    dst_offset: u64,
    size: u64,
) bool;

pub extern "c" fn refract_metal_cmd_commit(cmd: CommandBufferHandle) bool;
pub extern "c" fn refract_metal_cmd_commit_with_timing(cmd: CommandBufferHandle) bool;
pub extern "c" fn refract_metal_cmd_wait(
    cmd: CommandBufferHandle,
    out_timing: ?*CommandTiming,
    err_buf: ?[*]u8,
    err_buf_len: usize,
) bool;
pub extern "c" fn refract_metal_cmd_commit_and_wait(
    cmd: CommandBufferHandle,
    out_timing: ?*CommandTiming,
    err_buf: ?[*]u8,
    err_buf_len: usize,
) bool;

pub extern "c" fn refract_metal_autorelease_pool_push() ?*anyopaque;
pub extern "c" fn refract_metal_autorelease_pool_pop(pool: ?*anyopaque) void;
