//! Zero-link-time dynamic Vulkan 1.0+ loader (`dlopen("libvulkan.so.1")` /
//! `LoadLibraryA("vulkan-1.dll")`), strict hardware-GPU-only physical device
//! selection, and headless `VkDevice` context (no WSI / swapchain).

#![allow(
    dead_code,
    non_camel_case_types,
    non_snake_case,
    clippy::too_many_arguments,
    clippy::missing_transmute_annotations
)]

use super::vulkan_table::{Commands, Level};
use crate::api::{is_software_renderer, ApiAvailability, ApiInfo, GraphicsApi};
use std::ffi::{c_char, c_void, CStr};

// ---- Handle & basic types (64-bit native targets) ----
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandBuffer = *mut c_void;

pub type VkDeviceMemory = u64;
pub type VkBuffer = u64;
pub type VkImage = u64;
pub type VkImageView = u64;
pub type VkSampler = u64;
pub type VkShaderModule = u64;
pub type VkRenderPass = u64;
pub type VkFramebuffer = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;
pub type VkPipelineLayout = u64;
pub type VkPipeline = u64;
pub type VkPipelineCache = u64;
pub type VkCommandPool = u64;
pub type VkFence = u64;
pub type VkSemaphore = u64;
pub type VkEvent = u64;
pub type VkQueryPool = u64;
pub type VkBufferView = u64;

pub type VkFlags = u32;
pub type VkBool32 = u32;
pub type VkDeviceSize = u64;
pub type VkResult = i32;

pub const VK_NULL_HANDLE: u64 = 0;
pub const VK_FALSE: VkBool32 = 0;
pub const VK_TRUE: VkBool32 = 1;
pub const VK_SUCCESS: VkResult = 0;
/// Target application API version for `GraphicsApi::Vulkan` (Vulkan 1.0 core).
/// A future Vulkan 1.3-only suite should request `(1 << 22) | (3 << 12)` and
/// enforce a 1.3.0 physical-device probe gate rather than overloading 1.0.
pub const VK_API_VERSION_1_0: u32 = 1 << 22;
pub const VK_SUBPASS_EXTERNAL: u32 = !0u32;
pub const VK_QUEUE_FAMILY_IGNORED: u32 = !0u32;
pub const VK_WHOLE_SIZE: u64 = !0u64;

// Structure types
pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
pub const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: u32 = 19;
pub const VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: u32 = 20;
pub const VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: u32 = 22;
pub const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: u32 = 23;
pub const VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: u32 = 24;
pub const VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO: u32 = 25;
pub const VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: u32 = 26;
pub const VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO: u32 = 27;
pub const VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO: u32 = 28;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO: u32 = 37;
pub const VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO: u32 = 38;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO: u32 = 43;
pub const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;
pub const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT: u32 = 1_000_190_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT: u32 = 1_000_190_002;

// Physical device types
pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

// Formats
pub const VK_FORMAT_R4G4B4A4_UNORM_PACK16: u32 = 2;
pub const VK_FORMAT_R5G6B5_UNORM_PACK16: u32 = 4;
pub const VK_FORMAT_R5G5B5A1_UNORM_PACK16: u32 = 6;
pub const VK_FORMAT_R8_UNORM: u32 = 9;
pub const VK_FORMAT_R8G8_UNORM: u32 = 16;
pub const VK_FORMAT_R8G8_UINT: u32 = 20;
pub const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub const VK_FORMAT_R8G8B8A8_SNORM: u32 = 38;
pub const VK_FORMAT_R8G8B8A8_UINT: u32 = 41;
pub const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
pub const VK_FORMAT_A8B8G8R8_UNORM_PACK32: u32 = 51;
pub const VK_FORMAT_R16G16_UNORM: u32 = 77;
pub const VK_FORMAT_R16G16_SINT: u32 = 82;
pub const VK_FORMAT_R16G16_SFLOAT: u32 = 83;
pub const VK_FORMAT_R16G16B16A16_SNORM: u32 = 92;
pub const VK_FORMAT_R16G16B16A16_UINT: u32 = 95;
pub const VK_FORMAT_R16G16B16A16_SINT: u32 = 96;
pub const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
pub const VK_FORMAT_R32_UINT: u32 = 98;
pub const VK_FORMAT_R32G32_SFLOAT: u32 = 103;
pub const VK_FORMAT_R32G32B32_SFLOAT: u32 = 106;
pub const VK_FORMAT_R32G32B32A32_SINT: u32 = 108;
pub const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
pub const VK_FORMAT_D24_UNORM_S8_UINT: u32 = 129;
pub const VK_FORMAT_D32_SFLOAT_S8_UINT: u32 = 130;

// Flags & enums
pub const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: VkFlags = 0x0000_0001;
pub const VK_QUEUE_GRAPHICS_BIT: VkFlags = 0x0000_0001;
pub const VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT: VkFlags = 0x0000_0040;
pub const VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT: VkFlags = 0x0000_0080;
pub const VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT: VkFlags = 0x0000_0200;
pub const VK_FORMAT_FEATURE_BLIT_SRC_BIT: VkFlags = 0x0000_0400;
pub const VK_FORMAT_FEATURE_BLIT_DST_BIT: VkFlags = 0x0000_0800;

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x01;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x02;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x04;

pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x01;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x02;
pub const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: VkFlags = 0x10;
pub const VK_BUFFER_USAGE_INDEX_BUFFER_BIT: VkFlags = 0x40;
pub const VK_BUFFER_USAGE_VERTEX_BUFFER_BIT: VkFlags = 0x80;

pub const VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT: VkFlags = 0x10;
pub const VK_IMAGE_TYPE_2D: u32 = 1;
pub const VK_IMAGE_TILING_OPTIMAL: u32 = 0;
pub const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x01;
pub const VK_IMAGE_USAGE_TRANSFER_DST_BIT: VkFlags = 0x02;
pub const VK_IMAGE_USAGE_SAMPLED_BIT: VkFlags = 0x04;
pub const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: VkFlags = 0x10;
pub const VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT: VkFlags = 0x20;
pub const VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT: VkFlags = 0x40;
pub const VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT: VkFlags = 0x80;
const _: () = assert!(VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT == 0);
pub const VK_SAMPLE_COUNT_1_BIT: VkFlags = 0x01;
pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

pub const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: u32 = 2;
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: u32 = 3;
pub const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;

pub const VK_IMAGE_VIEW_TYPE_2D: u32 = 1;
pub const VK_IMAGE_VIEW_TYPE_CUBE: u32 = 3;
pub const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;

pub const VK_COMPONENT_SWIZZLE_IDENTITY: u32 = 0;
pub const VK_COMPONENT_SWIZZLE_ZERO: u32 = 1;
pub const VK_COMPONENT_SWIZZLE_ONE: u32 = 2;
pub const VK_COMPONENT_SWIZZLE_R: u32 = 3;
pub const VK_COMPONENT_SWIZZLE_G: u32 = 4;
pub const VK_COMPONENT_SWIZZLE_B: u32 = 5;
pub const VK_COMPONENT_SWIZZLE_A: u32 = 6;

pub const VK_IMAGE_ASPECT_COLOR_BIT: VkFlags = 0x01;
pub const VK_IMAGE_ASPECT_DEPTH_BIT: VkFlags = 0x02;
pub const VK_IMAGE_ASPECT_STENCIL_BIT: VkFlags = 0x04;

pub const VK_FILTER_NEAREST: u32 = 0;
pub const VK_FILTER_LINEAR: u32 = 1;
pub const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
pub const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;
pub const VK_SAMPLER_ADDRESS_MODE_REPEAT: u32 = 0;
pub const VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: u32 = 1;
pub const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;

pub const VK_SHADER_STAGE_VERTEX_BIT: VkFlags = 0x01;
pub const VK_SHADER_STAGE_FRAGMENT_BIT: VkFlags = 0x10;
pub const VK_SHADER_STAGE_ALL_GRAPHICS: VkFlags = 0x1F;

pub const VK_VERTEX_INPUT_RATE_VERTEX: u32 = 0;
pub const VK_VERTEX_INPUT_RATE_INSTANCE: u32 = 1;

pub const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: u32 = 3;
pub const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: u32 = 4;
pub const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: u32 = 5;
pub const VK_POLYGON_MODE_FILL: u32 = 0;
pub const VK_CULL_MODE_NONE: VkFlags = 0;
pub const VK_CULL_MODE_BACK_BIT: VkFlags = 2;
pub const VK_FRONT_FACE_COUNTER_CLOCKWISE: u32 = 0;
pub const VK_FRONT_FACE_CLOCKWISE: u32 = 1;

pub const VK_COMPARE_OP_NEVER: u32 = 0;
pub const VK_COMPARE_OP_LESS: u32 = 1;
pub const VK_COMPARE_OP_EQUAL: u32 = 2;
pub const VK_COMPARE_OP_LESS_OR_EQUAL: u32 = 3;
pub const VK_COMPARE_OP_GREATER: u32 = 4;
pub const VK_COMPARE_OP_ALWAYS: u32 = 7;

pub const VK_STENCIL_OP_KEEP: u32 = 0;
pub const VK_STENCIL_OP_REPLACE: u32 = 2;
pub const VK_STENCIL_OP_INCREMENT_AND_CLAMP: u32 = 3;
pub const VK_STENCIL_OP_INVERT: u32 = 5;
pub const VK_STENCIL_FACE_FRONT_AND_BACK: VkFlags = 0x0000_0003;

pub const VK_BLEND_FACTOR_ZERO: u32 = 0;
pub const VK_BLEND_FACTOR_ONE: u32 = 1;
pub const VK_BLEND_FACTOR_SRC_COLOR: u32 = 2;
pub const VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: u32 = 3;
pub const VK_BLEND_FACTOR_DST_COLOR: u32 = 4;
pub const VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: u32 = 5;
pub const VK_BLEND_FACTOR_SRC_ALPHA: u32 = 6;
pub const VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: u32 = 7;
pub const VK_BLEND_FACTOR_DST_ALPHA: u32 = 8;
pub const VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: u32 = 9;
pub const VK_BLEND_FACTOR_CONSTANT_COLOR: u32 = 10;
pub const VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: u32 = 11;
pub const VK_BLEND_FACTOR_CONSTANT_ALPHA: u32 = 12;
pub const VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA: u32 = 13;
pub const VK_BLEND_FACTOR_SRC1_COLOR: u32 = 15;
pub const VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: u32 = 16;
pub const VK_BLEND_FACTOR_SRC1_ALPHA: u32 = 17;
pub const VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: u32 = 18;

pub const VK_BLEND_OP_ADD: u32 = 0;
pub const VK_BLEND_OP_SUBTRACT: u32 = 1;
pub const VK_BLEND_OP_REVERSE_SUBTRACT: u32 = 2;
pub const VK_BLEND_OP_MIN: u32 = 3;
pub const VK_BLEND_OP_MAX: u32 = 4;

pub const VK_COLOR_COMPONENT_R_BIT: VkFlags = 0x1;
pub const VK_COLOR_COMPONENT_G_BIT: VkFlags = 0x2;
pub const VK_COLOR_COMPONENT_B_BIT: VkFlags = 0x4;
pub const VK_COLOR_COMPONENT_A_BIT: VkFlags = 0x8;
pub const VK_COLOR_COMPONENT_ALL: VkFlags = 0xF;

pub const VK_DYNAMIC_STATE_VIEWPORT: u32 = 0;
pub const VK_DYNAMIC_STATE_SCISSOR: u32 = 1;
pub const VK_DYNAMIC_STATE_BLEND_CONSTANTS: u32 = 4;
pub const VK_DYNAMIC_STATE_STENCIL_REFERENCE: u32 = 8;

pub const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
pub const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;
pub const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
pub const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
pub const VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: u32 = 10;
pub const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: VkFlags = 0x01;

pub const VK_ATTACHMENT_LOAD_OP_LOAD: u32 = 0;
pub const VK_ATTACHMENT_LOAD_OP_CLEAR: u32 = 1;
pub const VK_ATTACHMENT_LOAD_OP_DONT_CARE: u32 = 2;
pub const VK_ATTACHMENT_STORE_OP_STORE: u32 = 0;
pub const VK_ATTACHMENT_STORE_OP_DONT_CARE: u32 = 1;
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
pub const VK_SUBPASS_CONTENTS_INLINE: u32 = 0;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x02;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x01;
pub const VK_INDEX_TYPE_UINT16: u32 = 0;
pub const VK_INDEX_TYPE_UINT32: u32 = 1;

pub const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0001;
pub const VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT: VkFlags = 0x0080;
pub const VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT: VkFlags = 0x0100;
pub const VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT: VkFlags = 0x0200;
pub const VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT: VkFlags = 0x0400;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x1000;
pub const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x2000;
pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkFlags = 0x1_0000;

pub const VK_ACCESS_INPUT_ATTACHMENT_READ_BIT: VkFlags = 0x0000_0010;
pub const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub const VK_ACCESS_COLOR_ATTACHMENT_READ_BIT: VkFlags = 0x0000_0080;
pub const VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT: VkFlags = 0x0000_0100;
pub const VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT: VkFlags = 0x0000_0200;
pub const VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT: VkFlags = 0x0000_0400;
pub const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
pub const VK_ACCESS_MEMORY_READ_BIT: VkFlags = 0x0000_8000;
pub const VK_ACCESS_MEMORY_WRITE_BIT: VkFlags = 0x0001_0000;
pub const VK_DEPENDENCY_BY_REGION_BIT: VkFlags = 0x0000_0001;

pub fn vk_result_name(r: VkResult) -> &'static str {
    match r {
        0 => "VK_SUCCESS",
        1 => "VK_NOT_READY",
        2 => "VK_TIMEOUT",
        -1 => "VK_ERROR_OUT_OF_HOST_MEMORY",
        -2 => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        -3 => "VK_ERROR_INITIALIZATION_FAILED",
        -4 => "VK_ERROR_DEVICE_LOST",
        -5 => "VK_ERROR_MEMORY_MAP_FAILED",
        -6 => "VK_ERROR_LAYER_NOT_PRESENT",
        -7 => "VK_ERROR_EXTENSION_NOT_PRESENT",
        -8 => "VK_ERROR_FEATURE_NOT_PRESENT",
        -9 => "VK_ERROR_INCOMPATIBLE_DRIVER",
        -10 => "VK_ERROR_TOO_MANY_OBJECTS",
        -11 => "VK_ERROR_FORMAT_NOT_SUPPORTED",
        _ => "VK_ERROR_UNKNOWN",
    }
}

// ---- C Structs ----

#[repr(C)]
pub struct VkApplicationInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}

#[repr(C)]
pub struct VkInstanceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pApplicationInfo: *const VkApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
#[derive(Clone)]
pub struct VkExtensionProperties {
    pub extensionName: [c_char; 256],
    pub specVersion: u32,
}

#[repr(C)]
pub struct VkPhysicalDeviceProperties {
    pub apiVersion: u32,
    pub driverVersion: u32,
    pub vendorID: u32,
    pub deviceID: u32,
    pub deviceType: u32,
    pub deviceName: [c_char; 256],
    pub pipelineCacheUUID: [u8; 16],
    /// C places `VkPhysicalDeviceLimits` (which holds `VkDeviceSize` fields) at an
    /// 8-byte aligned offset (296); without this pad the driver writes past the struct.
    pub _pad_limits: u32,
    pub limits: [u8; 504],
    pub sparseProperties: [u32; 5],
    pub _pad_tail: u32,
}

const _: () = assert!(std::mem::size_of::<VkPhysicalDeviceProperties>() == 824);

impl VkPhysicalDeviceProperties {
    /// Reads a `u32` field of `VkPhysicalDeviceLimits` at its C byte offset.
    pub fn limit_u32(&self, offset: usize) -> u32 {
        u32::from_ne_bytes(self.limits[offset..offset + 4].try_into().unwrap())
    }
}

// Byte offsets inside VkPhysicalDeviceLimits (Vulkan 1.0, LP64).
pub const VK_LIMIT_MAX_IMAGE_DIMENSION_3D: usize = 8;
pub const VK_LIMIT_MAX_PER_STAGE_STORAGE_BUFFERS: usize = 76;
pub const VK_LIMIT_MAX_PER_STAGE_STORAGE_IMAGES: usize = 84;
pub const VK_LIMIT_MAX_COMPUTE_SHARED_MEMORY: usize = 216;
pub const VK_LIMIT_MAX_COMPUTE_WG_COUNT: usize = 220;
pub const VK_LIMIT_MAX_COMPUTE_WG_INVOCATIONS: usize = 232;
pub const VK_LIMIT_MAX_COMPUTE_WG_SIZE: usize = 236;
pub const VK_LIMIT_FRAMEBUFFER_COLOR_SAMPLE_COUNTS: usize = 376;
pub const VK_LIMIT_FRAMEBUFFER_DEPTH_SAMPLE_COUNTS: usize = 380;

// G12 constants (all core Vulkan 1.0)
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER: u32 = 44;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub const VK_FORMAT_D16_UNORM: u32 = 124;
pub const VK_FORMAT_D32_SFLOAT: u32 = 126;
pub const VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK: u32 = 147;
pub const VK_FORMAT_ASTC_4X4_UNORM_BLOCK: u32 = 157;
pub const VK_IMAGE_TYPE_3D: u32 = 2;
pub const VK_IMAGE_VIEW_TYPE_3D: u32 = 2;
pub const VK_SAMPLE_COUNT_4_BIT: u32 = 4;
pub const VK_IMAGE_USAGE_STORAGE_BIT: u32 = 0x8;
pub const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
pub const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x800;
pub const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x40;
pub const VK_QUEUE_COMPUTE_BIT: u32 = 0x2;
pub const VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT: u32 = 0x1;
pub const VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT: u32 = 0x2;
pub const VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT: u32 = 0x1000;

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub basePipelineHandle: VkPipeline,
    pub basePipelineIndex: i32,
}

#[repr(C)]
pub struct VkMemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: VkFlags,
    pub dstAccessMask: VkFlags,
}

/// Indices in `VkPhysicalDeviceFeatures` of features that single commands need.
pub const VK_FEATURE_MULTI_DRAW_INDIRECT: usize = 9;
pub const VK_FEATURE_DRAW_INDIRECT_FIRST_INSTANCE: usize = 10;
pub const VK_FEATURE_DEPTH_BOUNDS: usize = 14;
pub const VK_FEATURE_WIDE_LINES: usize = 15;
pub const VK_FEATURE_LARGE_POINTS: usize = 16;
const VK_FEATURES_OF_COMMANDS: [usize; 5] = [
    VK_FEATURE_MULTI_DRAW_INDIRECT,
    VK_FEATURE_DRAW_INDIRECT_FIRST_INSTANCE,
    VK_FEATURE_DEPTH_BOUNDS,
    VK_FEATURE_WIDE_LINES,
    VK_FEATURE_LARGE_POINTS,
];

// What only the tests of G14 to G16 need.
pub const VK_FORMAT_B4G4R4A4_UNORM_PACK16: u32 = 3;
pub const VK_FORMAT_A1R5G5B5_UNORM_PACK16: u32 = 8;
pub const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
pub const VK_FORMAT_A2B10G10R10_UNORM_PACK32: u32 = 64;
pub const VK_FORMAT_R32_SFLOAT: u32 = 100;
pub const VK_FORMAT_B10G11R11_UFLOAT_PACK32: u32 = 122;
pub const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: u32 = 123;
pub const VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT: VkFlags = 0x100;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x08;
pub const VK_PRIMITIVE_TOPOLOGY_POINT_LIST: u32 = 0;

/// Hardware capabilities probed at device creation for the G12 workloads.
#[derive(Clone, Debug, Default)]
pub struct VkG12Caps {
    /// `textureCompressionETC2` feature (enabled on the device when supported).
    pub feat_etc2: bool,
    /// `textureCompressionASTC_LDR` feature (enabled on the device when supported).
    pub feat_astc_ldr: bool,
    pub etc2_rgb8_features: VkFlags,
    pub astc_4x4_features: VkFlags,
    /// Sampled + depth-attachment shadow format (D16 → D24S8 → D32) and whether LINEAR filtering is supported.
    pub shadow_depth: Option<(u32, bool)>,
    pub framebuffer_color_samples: VkFlags,
    pub framebuffer_depth_samples: VkFlags,
    pub queue_compute: bool,
    pub rgba8_features: VkFlags,
    pub max_image_dim_3d: u32,
    pub max_stage_storage_buffers: u32,
    pub max_stage_storage_images: u32,
    pub max_compute_shared: u32,
    pub max_compute_invocations: u32,
    pub max_compute_wg_size: [u32; 3],
    pub max_compute_wg_count: [u32; 3],
}

pub fn vk_format_name(f: u32) -> &'static str {
    match f {
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => "R4G4B4A4_UNORM_PACK16",
        VK_FORMAT_R5G6B5_UNORM_PACK16 => "R5G6B5_UNORM_PACK16",
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => "R5G5B5A1_UNORM_PACK16",
        VK_FORMAT_R8_UNORM => "R8_UNORM",
        VK_FORMAT_R8G8_UNORM => "R8G8_UNORM",
        VK_FORMAT_R8G8B8A8_SRGB => "R8G8B8A8_SRGB",
        VK_FORMAT_A8B8G8R8_UNORM_PACK32 => "A8B8G8R8_UNORM_PACK32",
        VK_FORMAT_D16_UNORM => "D16_UNORM",
        VK_FORMAT_D24_UNORM_S8_UINT => "D24_UNORM_S8_UINT",
        VK_FORMAT_D32_SFLOAT => "D32_SFLOAT",
        VK_FORMAT_D32_SFLOAT_S8_UINT => "D32_SFLOAT_S8_UINT",
        VK_FORMAT_R8G8B8A8_UNORM => "R8G8B8A8_UNORM",
        VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK => "ETC2_R8G8B8_UNORM_BLOCK",
        VK_FORMAT_ASTC_4X4_UNORM_BLOCK => "ASTC_4x4_UNORM_BLOCK",
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => "B4G4R4A4_UNORM_PACK16",
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => "A1R5G5B5_UNORM_PACK16",
        VK_FORMAT_B8G8R8A8_UNORM => "B8G8R8A8_UNORM",
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => "A2B10G10R10_UNORM_PACK32",
        VK_FORMAT_R16G16B16A16_SFLOAT => "R16G16B16A16_SFLOAT",
        VK_FORMAT_R32_SFLOAT => "R32_SFLOAT",
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => "B10G11R11_UFLOAT_PACK32",
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => "E5B9G9R9_UFLOAT_PACK32",
        _ => "?",
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceFeatures {
    pub raw: [VkBool32; 55],
}

impl Default for VkPhysicalDeviceFeatures {
    fn default() -> Self {
        Self { raw: [0; 55] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkQueueFamilyProperties {
    pub queueFlags: VkFlags,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkFormatProperties {
    pub linearTilingFeatures: VkFlags,
    pub optimalTilingFeatures: VkFlags,
    pub bufferFeatures: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryType {
    pub propertyFlags: VkFlags,
    pub heapIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memoryTypeCount: u32,
    pub memoryTypes: [VkMemoryType; 32],
    pub memoryHeapCount: u32,
    pub memoryHeaps: [VkMemoryHeap; 16],
}

#[repr(C)]
pub struct VkDeviceQueueCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}

#[repr(C)]
pub struct VkDeviceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const VkDeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memoryTypeBits: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub allocationSize: VkDeviceSize,
    pub memoryTypeIndex: u32,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkExtent2D {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkOffset2D {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkOffset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkRect2D {
    pub offset: VkOffset2D,
    pub extent: VkExtent2D,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkViewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub minDepth: f32,
    pub maxDepth: f32,
}

#[repr(C)]
pub struct VkImageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub imageType: u32,
    pub format: u32,
    pub extent: VkExtent3D,
    pub mipLevels: u32,
    pub arrayLayers: u32,
    pub samples: VkFlags,
    pub tiling: u32,
    pub usage: VkFlags,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
    pub initialLayout: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkComponentMapping {
    pub r: u32,
    pub g: u32,
    pub b: u32,
    pub a: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkImageSubresourceRange {
    pub aspectMask: VkFlags,
    pub baseMipLevel: u32,
    pub levelCount: u32,
    pub baseArrayLayer: u32,
    pub layerCount: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkImageSubresourceLayers {
    pub aspectMask: VkFlags,
    pub mipLevel: u32,
    pub baseArrayLayer: u32,
    pub layerCount: u32,
}

#[repr(C)]
pub struct VkImageViewCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub image: VkImage,
    pub viewType: u32,
    pub format: u32,
    pub components: VkComponentMapping,
    pub subresourceRange: VkImageSubresourceRange,
}

#[repr(C)]
pub struct VkSamplerCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub magFilter: u32,
    pub minFilter: u32,
    pub mipmapMode: u32,
    pub addressModeU: u32,
    pub addressModeV: u32,
    pub addressModeW: u32,
    pub mipLodBias: f32,
    pub anisotropyEnable: VkBool32,
    pub maxAnisotropy: f32,
    pub compareEnable: VkBool32,
    pub compareOp: u32,
    pub minLod: f32,
    pub maxLod: f32,
    pub borderColor: u32,
    pub unnormalizedCoordinates: VkBool32,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub codeSize: usize,
    pub pCode: *const u32,
}

#[repr(C)]
pub struct VkAttachmentDescription {
    pub flags: VkFlags,
    pub format: u32,
    pub samples: VkFlags,
    pub loadOp: u32,
    pub storeOp: u32,
    pub stencilLoadOp: u32,
    pub stencilStoreOp: u32,
    pub initialLayout: u32,
    pub finalLayout: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkAttachmentReference {
    pub attachment: u32,
    pub layout: u32,
}

#[repr(C)]
pub struct VkSubpassDescription {
    pub flags: VkFlags,
    pub pipelineBindPoint: u32,
    pub inputAttachmentCount: u32,
    pub pInputAttachments: *const VkAttachmentReference,
    pub colorAttachmentCount: u32,
    pub pColorAttachments: *const VkAttachmentReference,
    pub pResolveAttachments: *const VkAttachmentReference,
    pub pDepthStencilAttachment: *const VkAttachmentReference,
    pub preserveAttachmentCount: u32,
    pub pPreserveAttachments: *const u32,
}

#[repr(C)]
pub struct VkSubpassDependency {
    pub srcSubpass: u32,
    pub dstSubpass: u32,
    pub srcStageMask: VkFlags,
    pub dstStageMask: VkFlags,
    pub srcAccessMask: VkFlags,
    pub dstAccessMask: VkFlags,
    pub dependencyFlags: VkFlags,
}

#[repr(C)]
pub struct VkRenderPassCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub attachmentCount: u32,
    pub pAttachments: *const VkAttachmentDescription,
    pub subpassCount: u32,
    pub pSubpasses: *const VkSubpassDescription,
    pub dependencyCount: u32,
    pub pDependencies: *const VkSubpassDependency,
}

#[repr(C)]
pub struct VkFramebufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub renderPass: VkRenderPass,
    pub attachmentCount: u32,
    pub pAttachments: *const VkImageView,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptorType: u32,
    pub descriptorCount: u32,
    pub stageFlags: VkFlags,
    pub pImmutableSamplers: *const VkSampler,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub bindingCount: u32,
    pub pBindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct VkDescriptorPoolSize {
    pub r#type: u32,
    pub descriptorCount: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub maxSets: u32,
    pub poolSizeCount: u32,
    pub pPoolSizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub descriptorPool: VkDescriptorPool,
    pub descriptorSetCount: u32,
    pub pSetLayouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorImageInfo {
    pub sampler: VkSampler,
    pub imageView: VkImageView,
    pub imageLayout: u32,
}

#[repr(C)]
pub struct VkWriteDescriptorSet {
    pub sType: u32,
    pub pNext: *const c_void,
    pub dstSet: VkDescriptorSet,
    pub dstBinding: u32,
    pub dstArrayElement: u32,
    pub descriptorCount: u32,
    pub descriptorType: u32,
    pub pImageInfo: *const VkDescriptorImageInfo,
    pub pBufferInfo: *const VkDescriptorBufferInfo,
    pub pTexelBufferView: *const u64,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const VkDescriptorSetLayout,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const c_void,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stage: VkFlags,
    pub module: VkShaderModule,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkVertexInputBindingDescription {
    pub binding: u32,
    pub stride: u32,
    pub inputRate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkVertexInputAttributeDescription {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkVertexInputBindingDivisorDescriptionEXT {
    pub binding: u32,
    pub divisor: u32,
}

#[repr(C)]
pub struct VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub vertexAttributeInstanceRateDivisor: VkBool32,
    pub vertexAttributeInstanceRateZeroDivisor: VkBool32,
}

#[repr(C)]
pub struct VkPipelineVertexInputDivisorStateCreateInfoEXT {
    pub sType: u32,
    pub pNext: *const c_void,
    pub vertexBindingDivisorCount: u32,
    pub pVertexBindingDivisors: *const VkVertexInputBindingDivisorDescriptionEXT,
}

#[repr(C)]
pub struct VkPipelineVertexInputStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub vertexBindingDescriptionCount: u32,
    pub pVertexBindingDescriptions: *const VkVertexInputBindingDescription,
    pub vertexAttributeDescriptionCount: u32,
    pub pVertexAttributeDescriptions: *const VkVertexInputAttributeDescription,
}

#[repr(C)]
pub struct VkPipelineInputAssemblyStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub topology: u32,
    pub primitiveRestartEnable: VkBool32,
}

#[repr(C)]
pub struct VkPipelineViewportStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub viewportCount: u32,
    pub pViewports: *const VkViewport,
    pub scissorCount: u32,
    pub pScissors: *const VkRect2D,
}

#[repr(C)]
pub struct VkPipelineRasterizationStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub depthClampEnable: VkBool32,
    pub rasterizerDiscardEnable: VkBool32,
    pub polygonMode: u32,
    pub cullMode: VkFlags,
    pub frontFace: u32,
    pub depthBiasEnable: VkBool32,
    pub depthBiasConstantFactor: f32,
    pub depthBiasClamp: f32,
    pub depthBiasSlopeFactor: f32,
    pub lineWidth: f32,
}

#[repr(C)]
pub struct VkPipelineMultisampleStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub rasterizationSamples: VkFlags,
    pub sampleShadingEnable: VkBool32,
    pub minSampleShading: f32,
    pub pSampleMask: *const u32,
    pub alphaToCoverageEnable: VkBool32,
    pub alphaToOneEnable: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkStencilOpState {
    pub failOp: u32,
    pub passOp: u32,
    pub depthFailOp: u32,
    pub compareOp: u32,
    pub compareMask: u32,
    pub writeMask: u32,
    pub reference: u32,
}

#[repr(C)]
pub struct VkPipelineDepthStencilStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub depthTestEnable: VkBool32,
    pub depthWriteEnable: VkBool32,
    pub depthCompareOp: u32,
    pub depthBoundsTestEnable: VkBool32,
    pub stencilTestEnable: VkBool32,
    pub front: VkStencilOpState,
    pub back: VkStencilOpState,
    pub minDepthBounds: f32,
    pub maxDepthBounds: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineColorBlendAttachmentState {
    pub blendEnable: VkBool32,
    pub srcColorBlendFactor: u32,
    pub dstColorBlendFactor: u32,
    pub colorBlendOp: u32,
    pub srcAlphaBlendFactor: u32,
    pub dstAlphaBlendFactor: u32,
    pub alphaBlendOp: u32,
    pub colorWriteMask: VkFlags,
}

impl Default for VkPipelineColorBlendAttachmentState {
    fn default() -> Self {
        Self {
            blendEnable: VK_FALSE,
            srcColorBlendFactor: VK_BLEND_FACTOR_ONE,
            dstColorBlendFactor: VK_BLEND_FACTOR_ZERO,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_ALL,
        }
    }
}

#[repr(C)]
pub struct VkPipelineColorBlendStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub logicOpEnable: VkBool32,
    pub logicOp: u32,
    pub attachmentCount: u32,
    pub pAttachments: *const VkPipelineColorBlendAttachmentState,
    pub blendConstants: [f32; 4],
}

#[repr(C)]
pub struct VkPipelineDynamicStateCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub dynamicStateCount: u32,
    pub pDynamicStates: *const u32,
}

#[repr(C)]
pub struct VkGraphicsPipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub stageCount: u32,
    pub pStages: *const VkPipelineShaderStageCreateInfo,
    pub pVertexInputState: *const VkPipelineVertexInputStateCreateInfo,
    pub pInputAssemblyState: *const VkPipelineInputAssemblyStateCreateInfo,
    pub pTessellationState: *const c_void,
    pub pViewportState: *const VkPipelineViewportStateCreateInfo,
    pub pRasterizationState: *const VkPipelineRasterizationStateCreateInfo,
    pub pMultisampleState: *const VkPipelineMultisampleStateCreateInfo,
    pub pDepthStencilState: *const VkPipelineDepthStencilStateCreateInfo,
    pub pColorBlendState: *const VkPipelineColorBlendStateCreateInfo,
    pub pDynamicState: *const VkPipelineDynamicStateCreateInfo,
    pub layout: VkPipelineLayout,
    pub renderPass: VkRenderPass,
    pub subpass: u32,
    pub basePipelineHandle: VkPipeline,
    pub basePipelineIndex: i32,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queueFamilyIndex: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub commandPool: VkCommandPool,
    pub level: u32,
    pub commandBufferCount: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub pInheritanceInfo: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union VkClearValue {
    pub color: [f32; 4],
    pub depthStencil: VkClearDepthStencilValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkClearDepthStencilValue {
    pub depth: f32,
    pub stencil: u32,
}

#[repr(C)]
pub struct VkRenderPassBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub renderPass: VkRenderPass,
    pub framebuffer: VkFramebuffer,
    pub renderArea: VkRect2D,
    pub clearValueCount: u32,
    pub pClearValues: *const VkClearValue,
}

#[repr(C)]
pub struct VkImageMemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: VkFlags,
    pub dstAccessMask: VkFlags,
    pub oldLayout: u32,
    pub newLayout: u32,
    pub srcQueueFamilyIndex: u32,
    pub dstQueueFamilyIndex: u32,
    pub image: VkImage,
    pub subresourceRange: VkImageSubresourceRange,
}

#[repr(C)]
pub struct VkBufferImageCopy {
    pub bufferOffset: VkDeviceSize,
    pub bufferRowLength: u32,
    pub bufferImageHeight: u32,
    pub imageSubresource: VkImageSubresourceLayers,
    pub imageOffset: VkOffset3D,
    pub imageExtent: VkExtent3D,
}

#[repr(C)]
pub struct VkImageBlit {
    pub srcSubresource: VkImageSubresourceLayers,
    pub srcOffsets: [VkOffset3D; 2],
    pub dstSubresource: VkImageSubresourceLayers,
    pub dstOffsets: [VkOffset3D; 2],
}

#[repr(C)]
pub struct VkImageCopy {
    pub srcSubresource: VkImageSubresourceLayers,
    pub srcOffset: VkOffset3D,
    pub dstSubresource: VkImageSubresourceLayers,
    pub dstOffset: VkOffset3D,
    pub extent: VkExtent3D,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const VkSemaphore,
    pub pWaitDstStageMask: *const VkFlags,
    pub commandBufferCount: u32,
    pub pCommandBuffers: *const VkCommandBuffer,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const VkSemaphore,
}

// ---- Structs that only the command sweep and the G13 workloads use ----

pub const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
pub const VK_STRUCTURE_TYPE_BIND_SPARSE_INFO: u32 = 7;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
pub const VK_STRUCTURE_TYPE_EVENT_CREATE_INFO: u32 = 10;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub const VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO: u32 = 13;
pub const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
pub const VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET: u32 = 36;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO: u32 = 41;

pub const VK_ERROR_DEVICE_LOST: VkResult = -4;
pub const VK_NOT_READY: VkResult = 1;
pub const VK_TIMEOUT: VkResult = 2;
pub const VK_EVENT_SET: VkResult = 3;
pub const VK_EVENT_RESET: VkResult = 4;

pub const VK_FORMAT_R32G32B32A32_UINT: u32 = 107;
pub const VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT: VkFlags = 0x08;
pub const VK_QUEUE_SPARSE_BINDING_BIT: VkFlags = 0x08;
pub const VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT: VkFlags = 0x10;
pub const VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT: VkFlags = 0x04;
pub const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: VkFlags = 0x100;
pub const VK_IMAGE_TILING_LINEAR: u32 = 1;
pub const VK_FENCE_CREATE_SIGNALED_BIT: VkFlags = 0x01;
pub const VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: u32 = 4;
pub const VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS: u32 = 1;
pub const VK_COMMAND_BUFFER_LEVEL_SECONDARY: u32 = 1;
pub const VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT: VkFlags = 0x02;
pub const VK_QUERY_TYPE_OCCLUSION: u32 = 0;
pub const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 0x02;
pub const VK_PRIMITIVE_TOPOLOGY_LINE_LIST: u32 = 1;
pub const VK_DYNAMIC_STATE_LINE_WIDTH: u32 = 2;
pub const VK_DYNAMIC_STATE_DEPTH_BIAS: u32 = 3;
pub const VK_DYNAMIC_STATE_DEPTH_BOUNDS: u32 = 5;
pub const VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK: u32 = 6;
pub const VK_DYNAMIC_STATE_STENCIL_WRITE_MASK: u32 = 7;
pub const VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT: VkFlags = 0x0002;
pub const VK_PIPELINE_STAGE_VERTEX_INPUT_BIT: VkFlags = 0x0004;
pub const VK_PIPELINE_STAGE_VERTEX_SHADER_BIT: VkFlags = 0x0008;
pub const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x4000;
pub const VK_ACCESS_INDIRECT_COMMAND_READ_BIT: VkFlags = 0x0001;
pub const VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT: VkFlags = 0x0004;
pub const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x2000;
pub const VK_ACCESS_HOST_WRITE_BIT: VkFlags = 0x4000;

#[repr(C)]
pub struct VkLayerProperties {
    pub layerName: [c_char; 256],
    pub specVersion: u32,
    pub implementationVersion: u32,
    pub description: [c_char; 256],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkImageFormatProperties {
    pub maxExtent: VkExtent3D,
    pub maxMipLevels: u32,
    pub maxArrayLayers: u32,
    pub sampleCounts: VkFlags,
    pub maxResourceSize: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkSparseImageFormatProperties {
    pub aspectMask: VkFlags,
    pub imageGranularity: VkExtent3D,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkSparseImageMemoryRequirements {
    pub formatProperties: VkSparseImageFormatProperties,
    pub imageMipTailFirstLod: u32,
    pub imageMipTailSize: VkDeviceSize,
    pub imageMipTailOffset: VkDeviceSize,
    pub imageMipTailStride: VkDeviceSize,
}

#[repr(C)]
pub struct VkBindSparseInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const VkSemaphore,
    pub bufferBindCount: u32,
    pub pBufferBinds: *const c_void,
    pub imageOpaqueBindCount: u32,
    pub pImageOpaqueBinds: *const c_void,
    pub imageBindCount: u32,
    pub pImageBinds: *const c_void,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const VkSemaphore,
}

#[repr(C)]
pub struct VkMappedMemoryRange {
    pub sType: u32,
    pub pNext: *const c_void,
    pub memory: VkDeviceMemory,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

/// Also `VkEventCreateInfo`, which has the same fields.
#[repr(C)]
pub struct VkSemaphoreCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
}
pub type VkEventCreateInfo = VkSemaphoreCreateInfo;

#[repr(C)]
pub struct VkQueryPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub queryType: u32,
    pub queryCount: u32,
    pub pipelineStatistics: VkFlags,
}

#[repr(C)]
pub struct VkBufferViewCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub buffer: VkBuffer,
    pub format: u32,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkImageSubresource {
    pub aspectMask: VkFlags,
    pub mipLevel: u32,
    pub arrayLayer: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkSubresourceLayout {
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
    pub rowPitch: VkDeviceSize,
    pub arrayPitch: VkDeviceSize,
    pub depthPitch: VkDeviceSize,
}

#[repr(C)]
pub struct VkPipelineCacheCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: VkFlags,
    pub initialDataSize: usize,
    pub pInitialData: *const c_void,
}

#[repr(C)]
pub struct VkCopyDescriptorSet {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcSet: VkDescriptorSet,
    pub srcBinding: u32,
    pub srcArrayElement: u32,
    pub dstSet: VkDescriptorSet,
    pub dstBinding: u32,
    pub dstArrayElement: u32,
    pub descriptorCount: u32,
}

#[repr(C)]
pub struct VkCommandBufferInheritanceInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub renderPass: VkRenderPass,
    pub subpass: u32,
    pub framebuffer: VkFramebuffer,
    pub occlusionQueryEnable: VkBool32,
    pub queryFlags: VkFlags,
    pub pipelineStatistics: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPushConstantRange {
    pub stageFlags: VkFlags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkBufferCopy {
    pub srcOffset: VkDeviceSize,
    pub dstOffset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkImageResolve {
    pub srcSubresource: VkImageSubresourceLayers,
    pub srcOffset: VkOffset3D,
    pub dstSubresource: VkImageSubresourceLayers,
    pub dstOffset: VkOffset3D,
    pub extent: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkClearAttachment {
    pub aspectMask: VkFlags,
    pub colorAttachment: u32,
    pub clearValue: VkClearValue,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkClearRect {
    pub rect: VkRect2D,
    pub baseArrayLayer: u32,
    pub layerCount: u32,
}

#[repr(C)]
pub struct VkBufferMemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: VkFlags,
    pub dstAccessMask: VkFlags,
    pub srcQueueFamilyIndex: u32,
    pub dstQueueFamilyIndex: u32,
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

// ---- Function Table ----

pub struct VkFns {
    pub destroy_instance: unsafe extern "system" fn(VkInstance, *const c_void),
    pub destroy_device: unsafe extern "system" fn(VkDevice, *const c_void),
    pub get_device_queue: unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue),
    pub device_wait_idle: unsafe extern "system" fn(VkDevice) -> VkResult,
    pub queue_submit: unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    pub queue_wait_idle: unsafe extern "system" fn(VkQueue) -> VkResult,

    pub allocate_memory: unsafe extern "system" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult,
    pub free_memory: unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void),
    pub map_memory: unsafe extern "system" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult,
    pub unmap_memory: unsafe extern "system" fn(VkDevice, VkDeviceMemory),

    pub create_buffer:
        unsafe extern "system" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult,
    pub destroy_buffer: unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void),
    pub get_buffer_memory_requirements: unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    pub bind_buffer_memory: unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,

    pub create_image:
        unsafe extern "system" fn(VkDevice, *const VkImageCreateInfo, *const c_void, *mut VkImage) -> VkResult,
    pub destroy_image: unsafe extern "system" fn(VkDevice, VkImage, *const c_void),
    pub get_image_memory_requirements: unsafe extern "system" fn(VkDevice, VkImage, *mut VkMemoryRequirements),
    pub bind_image_memory: unsafe extern "system" fn(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult,
    pub create_image_view:
        unsafe extern "system" fn(VkDevice, *const VkImageViewCreateInfo, *const c_void, *mut VkImageView) -> VkResult,
    pub destroy_image_view: unsafe extern "system" fn(VkDevice, VkImageView, *const c_void),
    pub create_sampler:
        unsafe extern "system" fn(VkDevice, *const VkSamplerCreateInfo, *const c_void, *mut VkSampler) -> VkResult,
    pub destroy_sampler: unsafe extern "system" fn(VkDevice, VkSampler, *const c_void),

    pub create_shader_module: unsafe extern "system" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult,
    pub destroy_shader_module: unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void),
    pub create_render_pass: unsafe extern "system" fn(
        VkDevice,
        *const VkRenderPassCreateInfo,
        *const c_void,
        *mut VkRenderPass,
    ) -> VkResult,
    pub destroy_render_pass: unsafe extern "system" fn(VkDevice, VkRenderPass, *const c_void),
    pub create_framebuffer: unsafe extern "system" fn(
        VkDevice,
        *const VkFramebufferCreateInfo,
        *const c_void,
        *mut VkFramebuffer,
    ) -> VkResult,
    pub destroy_framebuffer: unsafe extern "system" fn(VkDevice, VkFramebuffer, *const c_void),

    pub create_descriptor_set_layout: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult,
    pub destroy_descriptor_set_layout: unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    pub create_descriptor_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult,
    pub destroy_descriptor_pool: unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void),
    pub allocate_descriptor_sets:
        unsafe extern "system" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult,
    pub update_descriptor_sets:
        unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),

    pub create_pipeline_layout: unsafe extern "system" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult,
    pub destroy_pipeline_layout: unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void),
    pub create_graphics_pipelines: unsafe extern "system" fn(
        VkDevice,
        VkPipelineCache,
        u32,
        *const VkGraphicsPipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    pub destroy_pipeline: unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void),

    pub create_command_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult,
    pub destroy_command_pool: unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void),
    pub allocate_command_buffers:
        unsafe extern "system" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult,
    pub begin_command_buffer: unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    pub end_command_buffer: unsafe extern "system" fn(VkCommandBuffer) -> VkResult,
    pub reset_command_buffer: unsafe extern "system" fn(VkCommandBuffer, VkFlags) -> VkResult,
    pub create_fence:
        unsafe extern "system" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult,
    pub destroy_fence: unsafe extern "system" fn(VkDevice, VkFence, *const c_void),
    pub wait_for_fences: unsafe extern "system" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult,
    pub reset_fences: unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult,

    pub cmd_begin_render_pass: unsafe extern "system" fn(VkCommandBuffer, *const VkRenderPassBeginInfo, u32),
    pub cmd_next_subpass: Option<unsafe extern "system" fn(VkCommandBuffer, u32)>,
    pub cmd_end_render_pass: unsafe extern "system" fn(VkCommandBuffer),
    pub cmd_bind_pipeline: unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline),
    pub cmd_set_viewport: unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkViewport),
    pub cmd_set_scissor: unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkRect2D),
    pub cmd_set_blend_constants: Option<unsafe extern "system" fn(VkCommandBuffer, *const [f32; 4])>,
    pub cmd_set_stencil_reference: Option<unsafe extern "system" fn(VkCommandBuffer, VkFlags, u32)>,
    pub cmd_bind_descriptor_sets: unsafe extern "system" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    pub cmd_bind_vertex_buffers:
        unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkBuffer, *const VkDeviceSize),
    pub cmd_bind_index_buffer: unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32),
    pub cmd_draw: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32),
    pub cmd_draw_indexed: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, i32, u32),
    pub cmd_pipeline_barrier: unsafe extern "system" fn(
        VkCommandBuffer,
        VkFlags,
        VkFlags,
        VkFlags,
        u32,
        *const c_void,
        u32,
        *const c_void,
        u32,
        *const VkImageMemoryBarrier,
    ),
    pub cmd_copy_buffer_to_image:
        unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkImage, u32, u32, *const VkBufferImageCopy),
    pub cmd_copy_image_to_buffer:
        unsafe extern "system" fn(VkCommandBuffer, VkImage, u32, VkBuffer, u32, *const VkBufferImageCopy),
    pub cmd_copy_image: unsafe extern "system" fn(VkCommandBuffer, VkImage, u32, VkImage, u32, u32, *const VkImageCopy),
    pub cmd_blit_image:
        unsafe extern "system" fn(VkCommandBuffer, VkImage, u32, VkImage, u32, u32, *const VkImageBlit, u32),
    /// Core 1.0 compute entry points, optional so incomplete ICDs fail only the compute test.
    pub create_compute_pipelines: Option<
        unsafe extern "system" fn(
            VkDevice,
            VkPipelineCache,
            u32,
            *const VkComputePipelineCreateInfo,
            *const c_void,
            *mut VkPipeline,
        ) -> VkResult,
    >,
    pub cmd_dispatch: Option<unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32)>,
}

type GetProcAddr = unsafe extern "system" fn(*mut c_void, *const c_char) -> *const c_void;

pub struct VkContext {
    pub vk: VkFns,
    get_instance_proc_addr: GetProcAddr,
    get_device_proc_addr: GetProcAddr,
    pub instance: VkInstance,
    pub physical: VkPhysicalDevice,
    pub device: VkDevice,
    pub queue: VkQueue,
    pub queue_family: u32,
    pub mem_props: VkPhysicalDeviceMemoryProperties,
    pub depth_format: u32,
    pub mrt_rg16f_format: u32,
    pub has_attrib_divisor: bool,
    pub has_dual_src_blend: bool,
    pub fmt_r5g6b5: VkFlags,
    pub fmt_r4g4b4a4: VkFlags,
    pub fmt_r5g5b5a1: VkFlags,
    pub fmt_a8b8g8r8_pack32: VkFlags,
    pub fmt_r8_unorm: VkFlags,
    pub fmt_r8g8_unorm: VkFlags,
    pub fmt_r8g8b8a8_srgb: VkFlags,
    pub g12: VkG12Caps,
    /// The features that are enabled.
    pub features: VkPhysicalDeviceFeatures,
    pub info: ApiInfo,
}

impl VkContext {
    /// The address of any command.
    pub fn load(&self, level: Level, name: &CStr) -> *const c_void {
        unsafe {
            match level {
                Level::global => (self.get_instance_proc_addr)(std::ptr::null_mut(), name.as_ptr()),
                Level::instance => (self.get_instance_proc_addr)(self.instance, name.as_ptr()),
                Level::device => (self.get_device_proc_addr)(self.device, name.as_ptr()),
            }
        }
    }

    /// All commands, for the ones that `vk` does not name.
    pub fn commands(&self) -> Commands {
        Commands::load(&|level, name| self.load(level, name))
    }

    pub fn find_memory_type(&self, type_bits: u32, required: VkFlags) -> Result<u32, String> {
        for i in 0..self.mem_props.memoryTypeCount {
            if (type_bits & (1 << i)) != 0
                && (self.mem_props.memoryTypes[i as usize].propertyFlags & required) == required
            {
                return Ok(i);
            }
        }
        Err(format!("no Vulkan memory type matching bits=0x{type_bits:x} flags=0x{required:x}"))
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.vk.device_wait_idle)(self.device);
            (self.vk.destroy_device)(self.device, std::ptr::null());
            (self.vk.destroy_instance)(self.instance, std::ptr::null());
        }
    }
}

fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x13B5 => "ARM",
        0x1002 => "AMD",
        0x10DE => "NVIDIA",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x5143 => "Qualcomm",
        0x10005 => "Mesa",
        _ => "Vulkan",
    }
}

#[cfg(unix)]
unsafe fn open_vulkan_lib() -> Option<*mut c_void> {
    #[cfg(target_os = "linux")]
    let names: &[&CStr] = &[c"libvulkan.so.1", c"libvulkan.so"];
    #[cfg(target_os = "macos")]
    let names: &[&CStr] = &[
        c"libvulkan.1.dylib",
        c"libvulkan.dylib",
        c"libMoltenVK.dylib",
        c"/opt/homebrew/lib/libvulkan.1.dylib",
        c"/usr/local/lib/libvulkan.1.dylib",
    ];
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let names: &[&CStr] = &[c"libvulkan.so.1", c"libvulkan.so"];

    for name in names {
        let h = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

#[cfg(unix)]
unsafe fn get_vulkan_loader_sym(lib: *mut c_void, name: &CStr) -> *const c_void {
    libc::dlsym(lib, name.as_ptr()) as *const c_void
}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *const c_void;
}

#[cfg(windows)]
unsafe fn open_vulkan_lib() -> Option<*mut c_void> {
    let h = LoadLibraryA(c"vulkan-1.dll".as_ptr());
    (!h.is_null()).then_some(h)
}

#[cfg(windows)]
unsafe fn get_vulkan_loader_sym(lib: *mut c_void, name: &CStr) -> *const c_void {
    GetProcAddress(lib, name.as_ptr())
}

/// The address of `vkGetInstanceProcAddr`, for those who bring tables of their own.
pub fn loader() -> Option<*const c_void> {
    let p = unsafe { get_vulkan_loader_sym(open_vulkan_lib()?, c"vkGetInstanceProcAddr") };
    (!p.is_null()).then_some(p)
}

pub fn probe(allow_software: bool) -> ApiAvailability {
    match create_context(allow_software) {
        Ok(ctx) => ApiAvailability::ok(ctx.info.clone()),
        Err((en, zh)) => ApiAvailability::unavailable(GraphicsApi::Vulkan, en, zh),
    }
}

pub fn create_context(allow_software: bool) -> Result<VkContext, (String, String)> {
    unsafe {
        let Some(lib) = open_vulkan_lib() else {
            return Err((
                "libvulkan.so.1 / vulkan loader library not found".into(),
                "未找到 libvulkan.so.1（系统未安装 Vulkan 加载器）".into(),
            ));
        };
        let get_inst_proc_raw = get_vulkan_loader_sym(lib, c"vkGetInstanceProcAddr");
        if get_inst_proc_raw.is_null() {
            return Err((
                "libvulkan loaded but vkGetInstanceProcAddr symbol is missing".into(),
                "Vulkan 加载器缺少 vkGetInstanceProcAddr 符号".into(),
            ));
        }
        let get_inst_proc: GetProcAddr = std::mem::transmute(get_inst_proc_raw);

        macro_rules! global_fn {
            ($name:literal) => {{
                let p = get_inst_proc(std::ptr::null_mut(), concat!($name, "\0").as_ptr().cast());
                if p.is_null() {
                    return Err((
                        format!("Vulkan loader missing global symbol {}", $name),
                        format!("Vulkan 加载器缺少全局符号 {}", $name),
                    ));
                }
                std::mem::transmute(p)
            }};
        }

        let create_instance: unsafe extern "system" fn(
            *const VkInstanceCreateInfo,
            *const c_void,
            *mut VkInstance,
        ) -> VkResult = global_fn!("vkCreateInstance");

        // Portability enumeration is for MoltenVK on macOS. The other one is what VK_KHR_portability_subset and
        // VK_EXT_vertex_attribute_divisor need to be enabled below.
        let mut has_properties2 = false;
        let mut exts: Vec<*const c_char> = Vec::new();
        let mut inst_flags: VkFlags = 0;
        let enum_inst_ext_raw = get_inst_proc(std::ptr::null_mut(), c"vkEnumerateInstanceExtensionProperties".as_ptr());
        if !enum_inst_ext_raw.is_null() {
            let enum_inst_ext: unsafe extern "system" fn(
                *const c_char,
                *mut u32,
                *mut VkExtensionProperties,
            ) -> VkResult = std::mem::transmute(enum_inst_ext_raw);
            let mut count = 0u32;
            if enum_inst_ext(std::ptr::null(), &mut count, std::ptr::null_mut()) == VK_SUCCESS && count > 0 {
                let mut props = vec![VkExtensionProperties { extensionName: [0; 256], specVersion: 0 }; count as usize];
                if enum_inst_ext(std::ptr::null(), &mut count, props.as_mut_ptr()) == VK_SUCCESS {
                    let offers = |name: &CStr| props.iter().any(|p| CStr::from_ptr(p.extensionName.as_ptr()) == name);
                    if offers(c"VK_KHR_portability_enumeration") {
                        exts.push(c"VK_KHR_portability_enumeration".as_ptr());
                        inst_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
                    }
                    if offers(c"VK_KHR_get_physical_device_properties2") {
                        exts.push(c"VK_KHR_get_physical_device_properties2".as_ptr());
                        has_properties2 = true;
                    }
                }
            }
        }

        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: std::ptr::null(),
            pApplicationName: c"gizlet-gpu-bench".as_ptr(),
            applicationVersion: 2,
            pEngineName: c"gizlet-gpu-bench".as_ptr(),
            engineVersion: 2,
            apiVersion: VK_API_VERSION_1_0,
        };
        let inst_ci = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: inst_flags,
            pApplicationInfo: &app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: std::ptr::null(),
            enabledExtensionCount: exts.len() as u32,
            ppEnabledExtensionNames: if exts.is_empty() { std::ptr::null() } else { exts.as_ptr() },
        };
        let mut instance: VkInstance = std::ptr::null_mut();
        let res = create_instance(&inst_ci, std::ptr::null(), &mut instance);
        if res != VK_SUCCESS || instance.is_null() {
            return Err((
                format!("vkCreateInstance failed: {} ({res})", vk_result_name(res)),
                format!("vkCreateInstance 失败：{} ({res})", vk_result_name(res)),
            ));
        }

        macro_rules! inst_fn {
            ($name:literal) => {{
                let p = get_inst_proc(instance, concat!($name, "\0").as_ptr().cast());
                if p.is_null() {
                    return Err((
                        format!("Vulkan instance missing symbol {}", $name),
                        format!("Vulkan 实例缺少符号 {}", $name),
                    ));
                }
                std::mem::transmute(p)
            }};
        }

        let destroy_instance: unsafe extern "system" fn(VkInstance, *const c_void) = inst_fn!("vkDestroyInstance");
        let enum_phys: unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult =
            inst_fn!("vkEnumeratePhysicalDevices");
        let get_phys_props: unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties) =
            inst_fn!("vkGetPhysicalDeviceProperties");
        let get_phys_feats: unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures) =
            inst_fn!("vkGetPhysicalDeviceFeatures");
        let get_phys_mem: unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties) =
            inst_fn!("vkGetPhysicalDeviceMemoryProperties");
        let get_queue_fams: unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties) =
            inst_fn!("vkGetPhysicalDeviceQueueFamilyProperties");
        let get_fmt_props: unsafe extern "system" fn(VkPhysicalDevice, u32, *mut VkFormatProperties) =
            inst_fn!("vkGetPhysicalDeviceFormatProperties");
        let enum_dev_ext: unsafe extern "system" fn(
            VkPhysicalDevice,
            *const c_char,
            *mut u32,
            *mut VkExtensionProperties,
        ) -> VkResult = inst_fn!("vkEnumerateDeviceExtensionProperties");
        let create_device: unsafe extern "system" fn(
            VkPhysicalDevice,
            *const VkDeviceCreateInfo,
            *const c_void,
            *mut VkDevice,
        ) -> VkResult = inst_fn!("vkCreateDevice");
        let get_dev_proc: GetProcAddr = inst_fn!("vkGetDeviceProcAddr");

        let mut phys_count = 0u32;
        let res = enum_phys(instance, &mut phys_count, std::ptr::null_mut());
        if res != VK_SUCCESS || phys_count == 0 {
            destroy_instance(instance, std::ptr::null());
            return Err((
                format!("no Vulkan physical devices found ({})", vk_result_name(res)),
                format!("未枚举到任何 Vulkan 物理设备（{}）", vk_result_name(res)),
            ));
        }
        let mut phys_devs = vec![std::ptr::null_mut(); phys_count as usize];
        let res = enum_phys(instance, &mut phys_count, phys_devs.as_mut_ptr());
        if res != VK_SUCCESS {
            destroy_instance(instance, std::ptr::null());
            return Err((
                format!("vkEnumeratePhysicalDevices failed: {} ({res})", vk_result_name(res)),
                format!("枚举 Vulkan 物理设备失败：{} ({res})", vk_result_name(res)),
            ));
        }

        // Strict hardware-only device selection (explicitly reject VK_PHYSICAL_DEVICE_TYPE_CPU unless allow_software)
        let mut chosen: Option<(VkPhysicalDevice, VkPhysicalDeviceProperties, u32, bool, i32)> = None;
        let mut sw_names: Vec<String> = Vec::new();

        for pd in phys_devs {
            let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
            get_phys_props(pd, &mut props);
            let name = CStr::from_ptr(props.deviceName.as_ptr()).to_string_lossy().trim().to_string();
            let is_cpu = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU || is_software_renderer(&name);

            let mut qcount = 0u32;
            get_queue_fams(pd, &mut qcount, std::ptr::null_mut());
            let mut qfams = vec![VkQueueFamilyProperties::default(); qcount as usize];
            get_queue_fams(pd, &mut qcount, qfams.as_mut_ptr());
            let Some(gfx_q) =
                qfams.iter().position(|q| q.queueCount > 0 && (q.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0)
            else {
                continue;
            };

            if is_cpu {
                sw_names.push(name.clone());
                if !allow_software {
                    continue;
                }
            }
            let priority = match props.deviceType {
                VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU if !is_cpu => 100,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU if !is_cpu => 90,
                VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU if !is_cpu => 50,
                _ if !is_cpu => 40,
                _ => 10, // CPU software fallback only when allow_software == true
            };
            let take = match &chosen {
                None => true,
                Some((_, _, _, _, best_p)) => priority > *best_p,
            };
            if take {
                chosen = Some((pd, props, gfx_q as u32, is_cpu, priority));
            }
        }

        let Some((physical, props, queue_family, software, _)) = chosen else {
            destroy_instance(instance, std::ptr::null());
            if !sw_names.is_empty() {
                let joined = sw_names.join(", ");
                return Err((
                    format!("only software Vulkan rasterizer ({joined}) found; hardware GPU required (pass --allow-software to override)"),
                    format!("仅检测到软件 Vulkan 光栅化（{joined}），默认仅允许硬件 GPU（CLI 可加 --allow-software 覆盖）"),
                ));
            }
            return Err((
                "no suitable Vulkan hardware GPU with graphics queue found".into(),
                "未找到支持图形队列的硬件 Vulkan GPU".into(),
            ));
        };

        let api_maj = (props.apiVersion >> 22) & 0x7F;
        let api_min = (props.apiVersion >> 12) & 0x3FF;
        let api_patch = props.apiVersion & 0xFFF;
        let min_maj = crate::api::VULKAN_MIN_API_MAJOR;
        let min_min = crate::api::VULKAN_MIN_API_MINOR;
        if (api_maj, api_min) < (min_maj, min_min) {
            destroy_instance(instance, std::ptr::null());
            return Err((
                format!("Vulkan {api_maj}.{api_min}.{api_patch} found, but Vulkan {min_maj}.{min_min}+ is required"),
                format!("设备仅支持 Vulkan {api_maj}.{api_min}.{api_patch}，需要 Vulkan {min_maj}.{min_min}+"),
            ));
        }

        let dev_name = CStr::from_ptr(props.deviceName.as_ptr()).to_string_lossy().trim().to_string();

        // Inspect supported device extensions (portability subset for MoltenVK, vertex attribute divisor)
        let mut dev_ext_count = 0u32;
        let mut dev_exts: Vec<*const c_char> = Vec::new();
        let mut has_attrib_divisor = false;
        if enum_dev_ext(physical, std::ptr::null(), &mut dev_ext_count, std::ptr::null_mut()) == VK_SUCCESS
            && dev_ext_count > 0
        {
            let mut ext_props =
                vec![VkExtensionProperties { extensionName: [0; 256], specVersion: 0 }; dev_ext_count as usize];
            if enum_dev_ext(physical, std::ptr::null(), &mut dev_ext_count, ext_props.as_mut_ptr()) == VK_SUCCESS {
                for ep in &ext_props {
                    if let Ok(s) = CStr::from_ptr(ep.extensionName.as_ptr()).to_str() {
                        if s == "VK_KHR_portability_subset" {
                            dev_exts.push(c"VK_KHR_portability_subset".as_ptr());
                        } else if s == "VK_EXT_vertex_attribute_divisor" && has_properties2 {
                            dev_exts.push(c"VK_EXT_vertex_attribute_divisor".as_ptr());
                            has_attrib_divisor = true;
                        } else if s == "VK_KHR_storage_buffer_storage_class" {
                            // naga's storage buffers use it. Drivers accept them without it, too.
                            dev_exts.push(c"VK_KHR_storage_buffer_storage_class".as_ptr());
                        }
                    }
                }
            }
        }

        // Only enable features that the physical device actually supports
        let mut avail_feats = VkPhysicalDeviceFeatures::default();
        get_phys_feats(physical, &mut avail_feats);
        let mut req_feats = VkPhysicalDeviceFeatures::default();
        // Indices in VkPhysicalDeviceFeatures: 1 = fullDrawIndexUint32, 3 = independentBlend, 7 = dualSrcBlend
        req_feats.raw[1] = avail_feats.raw[1];
        req_feats.raw[3] = avail_feats.raw[3];
        req_feats.raw[7] = avail_feats.raw[7];
        let has_dual_src_blend = avail_feats.raw[7] != 0;
        // 20 = textureCompressionETC2, 21 = textureCompressionASTC_LDR (G12 tex_compressed)
        req_feats.raw[20] = avail_feats.raw[20];
        req_feats.raw[21] = avail_feats.raw[21];
        // For the command sweep, G13 and G15: indirect draws, depthBounds, wideLines and largePoints
        for i in VK_FEATURES_OF_COMMANDS {
            req_feats.raw[i] = avail_feats.raw[i];
        }

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            queueFamilyIndex: queue_family,
            queueCount: 1,
            pQueuePriorities: &prio,
        };
        // Every driver with the extension has this feature.
        let divisor = VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT,
            pNext: std::ptr::null_mut(),
            vertexAttributeInstanceRateDivisor: VK_TRUE,
            vertexAttributeInstanceRateZeroDivisor: VK_FALSE,
        };
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: if has_attrib_divisor { (&divisor as *const _) as *const c_void } else { std::ptr::null() },
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: std::ptr::null(),
            enabledExtensionCount: dev_exts.len() as u32,
            ppEnabledExtensionNames: if dev_exts.is_empty() { std::ptr::null() } else { dev_exts.as_ptr() },
            pEnabledFeatures: &req_feats,
        };
        let mut device: VkDevice = std::ptr::null_mut();
        let res = create_device(physical, &dci, std::ptr::null(), &mut device);
        if res != VK_SUCCESS || device.is_null() {
            destroy_instance(instance, std::ptr::null());
            return Err((
                format!("vkCreateDevice failed for {dev_name}: {} ({res})", vk_result_name(res)),
                format!("为 {dev_name} 创建 Vulkan 逻辑设备失败：{} ({res})", vk_result_name(res)),
            ));
        }

        macro_rules! dev_fn {
            ($name:literal) => {{
                let p = get_dev_proc(device, concat!($name, "\0").as_ptr().cast());
                if p.is_null() {
                    let destroy_dev: Option<unsafe extern "system" fn(VkDevice, *const c_void)> = {
                        let dp = get_dev_proc(device, c"vkDestroyDevice".as_ptr());
                        (!dp.is_null()).then(|| std::mem::transmute(dp))
                    };
                    if let Some(dd) = destroy_dev {
                        dd(device, std::ptr::null());
                    }
                    destroy_instance(instance, std::ptr::null());
                    return Err((
                        format!("Vulkan device missing symbol {}", $name),
                        format!("Vulkan 设备缺少符号 {}", $name),
                    ));
                }
                std::mem::transmute(p)
            }};
        }

        macro_rules! opt_dev_fn {
            ($name:literal) => {{
                let p = get_dev_proc(device, concat!($name, "\0").as_ptr().cast());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute(p))
                }
            }};
        }

        let vk = VkFns {
            destroy_instance,
            destroy_device: dev_fn!("vkDestroyDevice"),
            get_device_queue: dev_fn!("vkGetDeviceQueue"),
            device_wait_idle: dev_fn!("vkDeviceWaitIdle"),
            queue_submit: dev_fn!("vkQueueSubmit"),
            queue_wait_idle: dev_fn!("vkQueueWaitIdle"),

            allocate_memory: dev_fn!("vkAllocateMemory"),
            free_memory: dev_fn!("vkFreeMemory"),
            map_memory: dev_fn!("vkMapMemory"),
            unmap_memory: dev_fn!("vkUnmapMemory"),

            create_buffer: dev_fn!("vkCreateBuffer"),
            destroy_buffer: dev_fn!("vkDestroyBuffer"),
            get_buffer_memory_requirements: dev_fn!("vkGetBufferMemoryRequirements"),
            bind_buffer_memory: dev_fn!("vkBindBufferMemory"),

            create_image: dev_fn!("vkCreateImage"),
            destroy_image: dev_fn!("vkDestroyImage"),
            get_image_memory_requirements: dev_fn!("vkGetImageMemoryRequirements"),
            bind_image_memory: dev_fn!("vkBindImageMemory"),
            create_image_view: dev_fn!("vkCreateImageView"),
            destroy_image_view: dev_fn!("vkDestroyImageView"),
            create_sampler: dev_fn!("vkCreateSampler"),
            destroy_sampler: dev_fn!("vkDestroySampler"),

            create_shader_module: dev_fn!("vkCreateShaderModule"),
            destroy_shader_module: dev_fn!("vkDestroyShaderModule"),
            create_render_pass: dev_fn!("vkCreateRenderPass"),
            destroy_render_pass: dev_fn!("vkDestroyRenderPass"),
            create_framebuffer: dev_fn!("vkCreateFramebuffer"),
            destroy_framebuffer: dev_fn!("vkDestroyFramebuffer"),

            create_descriptor_set_layout: dev_fn!("vkCreateDescriptorSetLayout"),
            destroy_descriptor_set_layout: dev_fn!("vkDestroyDescriptorSetLayout"),
            create_descriptor_pool: dev_fn!("vkCreateDescriptorPool"),
            destroy_descriptor_pool: dev_fn!("vkDestroyDescriptorPool"),
            allocate_descriptor_sets: dev_fn!("vkAllocateDescriptorSets"),
            update_descriptor_sets: dev_fn!("vkUpdateDescriptorSets"),

            create_pipeline_layout: dev_fn!("vkCreatePipelineLayout"),
            destroy_pipeline_layout: dev_fn!("vkDestroyPipelineLayout"),
            create_graphics_pipelines: dev_fn!("vkCreateGraphicsPipelines"),
            destroy_pipeline: dev_fn!("vkDestroyPipeline"),

            create_command_pool: dev_fn!("vkCreateCommandPool"),
            destroy_command_pool: dev_fn!("vkDestroyCommandPool"),
            allocate_command_buffers: dev_fn!("vkAllocateCommandBuffers"),
            begin_command_buffer: dev_fn!("vkBeginCommandBuffer"),
            end_command_buffer: dev_fn!("vkEndCommandBuffer"),
            reset_command_buffer: dev_fn!("vkResetCommandBuffer"),
            create_fence: dev_fn!("vkCreateFence"),
            destroy_fence: dev_fn!("vkDestroyFence"),
            wait_for_fences: dev_fn!("vkWaitForFences"),
            reset_fences: dev_fn!("vkResetFences"),

            cmd_begin_render_pass: dev_fn!("vkCmdBeginRenderPass"),
            cmd_next_subpass: opt_dev_fn!("vkCmdNextSubpass"),
            cmd_end_render_pass: dev_fn!("vkCmdEndRenderPass"),
            cmd_bind_pipeline: dev_fn!("vkCmdBindPipeline"),
            cmd_set_viewport: dev_fn!("vkCmdSetViewport"),
            cmd_set_scissor: dev_fn!("vkCmdSetScissor"),
            cmd_set_blend_constants: opt_dev_fn!("vkCmdSetBlendConstants"),
            cmd_set_stencil_reference: opt_dev_fn!("vkCmdSetStencilReference"),
            cmd_bind_descriptor_sets: dev_fn!("vkCmdBindDescriptorSets"),
            cmd_bind_vertex_buffers: dev_fn!("vkCmdBindVertexBuffers"),
            cmd_bind_index_buffer: dev_fn!("vkCmdBindIndexBuffer"),
            cmd_draw: dev_fn!("vkCmdDraw"),
            cmd_draw_indexed: dev_fn!("vkCmdDrawIndexed"),
            cmd_pipeline_barrier: dev_fn!("vkCmdPipelineBarrier"),
            cmd_copy_buffer_to_image: dev_fn!("vkCmdCopyBufferToImage"),
            cmd_copy_image_to_buffer: dev_fn!("vkCmdCopyImageToBuffer"),
            cmd_copy_image: dev_fn!("vkCmdCopyImage"),
            cmd_blit_image: dev_fn!("vkCmdBlitImage"),
            create_compute_pipelines: opt_dev_fn!("vkCreateComputePipelines"),
            cmd_dispatch: opt_dev_fn!("vkCmdDispatch"),
        };

        let mut queue: VkQueue = std::ptr::null_mut();
        (vk.get_device_queue)(device, queue_family, 0, &mut queue);

        let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
        get_phys_mem(physical, &mut mem_props);

        // Select supported depth-stencil format (D24_UNORM_S8_UINT preferred, fallback D32_SFLOAT_S8_UINT)
        let mut f24 = VkFormatProperties::default();
        get_fmt_props(physical, VK_FORMAT_D24_UNORM_S8_UINT, &mut f24);
        let depth_format = if (f24.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0 {
            VK_FORMAT_D24_UNORM_S8_UINT
        } else {
            VK_FORMAT_D32_SFLOAT_S8_UINT
        };

        let mut frg16 = VkFormatProperties::default();
        get_fmt_props(physical, VK_FORMAT_R16G16_SFLOAT, &mut frg16);
        let mrt_rg16f_format = if (frg16.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0 {
            VK_FORMAT_R16G16_SFLOAT
        } else {
            VK_FORMAT_R16G16B16A16_SFLOAT
        };

        // G12 capability probe (formats, sample counts, compute queue, limits)
        let fmt_feats = |f: u32| {
            let mut fp = VkFormatProperties::default();
            get_fmt_props(physical, f, &mut fp);
            fp.optimalTilingFeatures
        };
        let shadow_need = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        let shadow_depth = [VK_FORMAT_D16_UNORM, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT]
            .into_iter()
            .map(|f| (f, fmt_feats(f)))
            .find(|&(_, ft)| ft & shadow_need == shadow_need)
            .map(|(f, ft)| (f, ft & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT != 0));
        let queue_compute = {
            let mut qcount = 0u32;
            get_queue_fams(physical, &mut qcount, std::ptr::null_mut());
            let mut qfams = vec![VkQueueFamilyProperties::default(); qcount as usize];
            get_queue_fams(physical, &mut qcount, qfams.as_mut_ptr());
            qfams.get(queue_family as usize).is_some_and(|q| q.queueFlags & VK_QUEUE_COMPUTE_BIT != 0)
        };
        let lim3 = |o: usize| [props.limit_u32(o), props.limit_u32(o + 4), props.limit_u32(o + 8)];
        let g12 = VkG12Caps {
            feat_etc2: avail_feats.raw[20] != 0,
            feat_astc_ldr: avail_feats.raw[21] != 0,
            etc2_rgb8_features: fmt_feats(VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK),
            astc_4x4_features: fmt_feats(VK_FORMAT_ASTC_4X4_UNORM_BLOCK),
            shadow_depth,
            framebuffer_color_samples: props.limit_u32(VK_LIMIT_FRAMEBUFFER_COLOR_SAMPLE_COUNTS),
            framebuffer_depth_samples: props.limit_u32(VK_LIMIT_FRAMEBUFFER_DEPTH_SAMPLE_COUNTS),
            queue_compute,
            rgba8_features: fmt_feats(VK_FORMAT_R8G8B8A8_UNORM),
            max_image_dim_3d: props.limit_u32(VK_LIMIT_MAX_IMAGE_DIMENSION_3D),
            max_stage_storage_buffers: props.limit_u32(VK_LIMIT_MAX_PER_STAGE_STORAGE_BUFFERS),
            max_stage_storage_images: props.limit_u32(VK_LIMIT_MAX_PER_STAGE_STORAGE_IMAGES),
            max_compute_shared: props.limit_u32(VK_LIMIT_MAX_COMPUTE_SHARED_MEMORY),
            max_compute_invocations: props.limit_u32(VK_LIMIT_MAX_COMPUTE_WG_INVOCATIONS),
            max_compute_wg_size: lim3(VK_LIMIT_MAX_COMPUTE_WG_SIZE),
            max_compute_wg_count: lim3(VK_LIMIT_MAX_COMPUTE_WG_COUNT),
        };

        let api_version = format!("{api_maj}.{api_min}.{api_patch}");
        let info = ApiInfo {
            api: GraphicsApi::Vulkan,
            dialect: crate::api::VULKAN_TARGET_DIALECT.into(),
            api_version: Some(api_version.clone()),
            driver_vendor: vendor_name(props.vendorID).into(),
            driver_renderer: dev_name,
            driver_version: format!("Vulkan {api_version} (drv 0x{:x})", props.driverVersion),
            shader_version: crate::api::VULKAN_TARGET_SHADER_VERSION.into(),
            software_renderer: software,
        };

        let fmt_r5g6b5 = fmt_feats(VK_FORMAT_R5G6B5_UNORM_PACK16);
        let fmt_r4g4b4a4 = fmt_feats(VK_FORMAT_R4G4B4A4_UNORM_PACK16);
        let fmt_r5g5b5a1 = fmt_feats(VK_FORMAT_R5G5B5A1_UNORM_PACK16);
        let fmt_a8b8g8r8_pack32 = fmt_feats(VK_FORMAT_A8B8G8R8_UNORM_PACK32);
        let fmt_r8_unorm = fmt_feats(VK_FORMAT_R8_UNORM);
        let fmt_r8g8_unorm = fmt_feats(VK_FORMAT_R8G8_UNORM);
        let fmt_r8g8b8a8_srgb = fmt_feats(VK_FORMAT_R8G8B8A8_SRGB);

        Ok(VkContext {
            vk,
            get_instance_proc_addr: get_inst_proc,
            get_device_proc_addr: get_dev_proc,
            instance,
            physical,
            device,
            queue,
            queue_family,
            mem_props,
            depth_format,
            mrt_rg16f_format,
            has_attrib_divisor,
            has_dual_src_blend,
            fmt_r5g6b5,
            fmt_r4g4b4a4,
            fmt_r5g5b5a1,
            fmt_a8b8g8r8_pack32,
            fmt_r8_unorm,
            fmt_r8g8_unorm,
            fmt_r8g8b8a8_srgb,
            g12,
            features: req_feats,
            info,
        })
    }
}
