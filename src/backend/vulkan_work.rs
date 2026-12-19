//! Headless Vulkan 1.0+ off-screen benchmark engine:
//! - 4-Image Ring (`VK_FORMAT_R8G8B8A8_UNORM` + Depth/Stencil) with explicit
//!   `COLOR_ATTACHMENT_WRITE -> FRAGMENT_SHADER_READ` image memory barriers
//! - Same-RenderPass `8×8` feedback chain stamp + staging readback fence
//! - Precompiled SPIR-V 1.0 modules embedded via `build.rs` (zero runtime `glslc`)
//! - All 6 Basic and all 20 Full instruction & pipeline coverage workloads

#![allow(clippy::too_many_arguments, dead_code)]

use crate::api::{ApiInfo, GraphicsApi};
use crate::backend::spv;
use crate::backend::vulkan_ffi::{self, VkContext, *};
use crate::backend::{
    build_pass_or_fail_result, downsample_rgba_to_rgb24_topdown, fail_result, injected_fault, RunCallbacks, WorkerStage,
};
use crate::cpu_ref::{self, Probe, H, W};
use crate::result::TestResult;
use crate::score::{BenchTest, FullTestId, TestId};
use std::ffi::c_void;
use std::time::Instant;

const BATCH_TARGET: f64 = 0.1;
const MAX_BATCH: u32 = 20_000;
const RING_LEN: usize = 4;
const UBO_ALIGN: usize = 256;
const UBO_RING_BYTES: usize = 8 * 1024 * 1024; // 8 MiB dynamic uniform ring
const DYN_VB_BYTES: usize = 4 * 1024 * 1024; // 4 MiB dynamic vertex ring

const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: u32 = 8;

// ============================================================================
// Low-Level Vulkan Resource Helpers
// ============================================================================

struct VkBuf {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    size: u64,
    mapped: *mut u8,
}

impl VkBuf {
    fn new(ctx: &VkContext, size: u64, usage: VkFlags, host_visible: bool) -> Result<Self, String> {
        let vk = &ctx.vk;
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            size: size.max(16),
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: std::ptr::null(),
        };
        let mut buf = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_buffer)(ctx.device, &bci, std::ptr::null(), &mut buf) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateBuffer failed: {}", vk_result_name(r)));
        }
        let mut req = VkMemoryRequirements::default();
        unsafe { (vk.get_buffer_memory_requirements)(ctx.device, buf, &mut req) };
        let props = if host_visible {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        } else {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        };
        let mem_idx = match ctx.find_memory_type(req.memoryTypeBits, props) {
            Ok(i) => i,
            Err(_) => ctx.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)?,
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut mem = VK_NULL_HANDLE;
        let r = unsafe { (vk.allocate_memory)(ctx.device, &mai, std::ptr::null(), &mut mem) };
        if r != VK_SUCCESS {
            unsafe { (vk.destroy_buffer)(ctx.device, buf, std::ptr::null()) };
            return Err(format!("vkAllocateMemory (buffer) failed: {}", vk_result_name(r)));
        }
        let r = unsafe { (vk.bind_buffer_memory)(ctx.device, buf, mem, 0) };
        if r != VK_SUCCESS {
            unsafe {
                (vk.free_memory)(ctx.device, mem, std::ptr::null());
                (vk.destroy_buffer)(ctx.device, buf, std::ptr::null());
            }
            return Err(format!("vkBindBufferMemory failed: {}", vk_result_name(r)));
        }
        let mut mapped = std::ptr::null_mut();
        if host_visible {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let r = unsafe { (vk.map_memory)(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &mut ptr) };
            if r != VK_SUCCESS {
                return Err(format!("vkMapMemory failed: {}", vk_result_name(r)));
            }
            mapped = ptr as *mut u8;
        }
        Ok(Self { buf, mem, size: size.max(16), mapped })
    }

    fn from_slice<T: Copy>(ctx: &VkContext, data: &[T], usage: VkFlags) -> Result<Self, String> {
        let bytes = std::mem::size_of_val(data) as u64;
        let b = Self::new(ctx, bytes.max(16), usage, true)?;
        if bytes > 0 {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.mapped, bytes as usize) };
        }
        Ok(b)
    }

    fn destroy(&self, ctx: &VkContext) {
        unsafe {
            if !self.mapped.is_null() {
                (ctx.vk.unmap_memory)(ctx.device, self.mem);
            }
            (ctx.vk.destroy_buffer)(ctx.device, self.buf, std::ptr::null());
            (ctx.vk.free_memory)(ctx.device, self.mem, std::ptr::null());
        }
    }
}

struct VkTex {
    image: VkImage,
    mem: VkDeviceMemory,
    view: VkImageView,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    aspect: VkFlags,
}

impl VkTex {
    fn new(
        ctx: &VkContext,
        width: u32,
        height: u32,
        format: u32,
        levels: u32,
        layers: u32,
        usage: VkFlags,
        flags: VkFlags,
        view_type: u32,
        aspect: VkFlags,
        swizzle: VkComponentMapping,
    ) -> Result<Self, String> {
        let vk = &ctx.vk;
        let ici = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags,
            imageType: VK_IMAGE_TYPE_2D,
            format,
            extent: VkExtent3D { width, height, depth: 1 },
            mipLevels: levels,
            arrayLayers: layers,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: std::ptr::null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_image)(ctx.device, &ici, std::ptr::null(), &mut image) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateImage failed (fmt={format}): {}", vk_result_name(r)));
        }
        let mut req = VkMemoryRequirements::default();
        unsafe { (vk.get_image_memory_requirements)(ctx.device, image, &mut req) };
        let mem_idx = ctx
            .find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            .or_else(|_| ctx.find_memory_type(req.memoryTypeBits, 0))?;
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut mem = VK_NULL_HANDLE;
        let r = unsafe { (vk.allocate_memory)(ctx.device, &mai, std::ptr::null(), &mut mem) };
        if r != VK_SUCCESS {
            unsafe { (vk.destroy_image)(ctx.device, image, std::ptr::null()) };
            return Err(format!("vkAllocateMemory (image) failed: {}", vk_result_name(r)));
        }
        let r = unsafe { (vk.bind_image_memory)(ctx.device, image, mem, 0) };
        if r != VK_SUCCESS {
            unsafe {
                (vk.free_memory)(ctx.device, mem, std::ptr::null());
                (vk.destroy_image)(ctx.device, image, std::ptr::null());
            }
            return Err(format!("vkBindImageMemory failed: {}", vk_result_name(r)));
        }
        let view_aspect = if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 {
            VK_IMAGE_ASPECT_DEPTH_BIT | (aspect & VK_IMAGE_ASPECT_STENCIL_BIT)
        } else {
            aspect
        };
        let vci = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            image,
            viewType: view_type,
            format,
            components: swizzle,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: view_aspect,
                baseMipLevel: 0,
                levelCount: levels,
                baseArrayLayer: 0,
                layerCount: layers,
            },
        };
        let mut view = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_image_view)(ctx.device, &vci, std::ptr::null(), &mut view) };
        if r != VK_SUCCESS {
            unsafe {
                (vk.free_memory)(ctx.device, mem, std::ptr::null());
                (vk.destroy_image)(ctx.device, image, std::ptr::null());
            }
            return Err(format!("vkCreateImageView failed: {}", vk_result_name(r)));
        }
        Ok(Self { image, mem, view, width, height, levels, layers, aspect })
    }

    fn destroy(&self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_image_view)(ctx.device, self.view, std::ptr::null());
            (ctx.vk.destroy_image)(ctx.device, self.image, std::ptr::null());
            (ctx.vk.free_memory)(ctx.device, self.mem, std::ptr::null());
        }
    }
}

fn identity_swizzle() -> VkComponentMapping {
    VkComponentMapping {
        r: VK_COMPONENT_SWIZZLE_IDENTITY,
        g: VK_COMPONENT_SWIZZLE_IDENTITY,
        b: VK_COMPONENT_SWIZZLE_IDENTITY,
        a: VK_COMPONENT_SWIZZLE_IDENTITY,
    }
}

fn make_sampler(ctx: &VkContext, filter: u32, mip_mode: u32, wrap: u32, max_lod: f32) -> Result<VkSampler, String> {
    let sci = VkSamplerCreateInfo {
        sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        magFilter: filter,
        minFilter: filter,
        mipmapMode: mip_mode,
        addressModeU: wrap,
        addressModeV: wrap,
        addressModeW: wrap,
        mipLodBias: 0.0,
        anisotropyEnable: VK_FALSE,
        maxAnisotropy: 1.0,
        compareEnable: VK_FALSE,
        compareOp: VK_COMPARE_OP_NEVER,
        minLod: 0.0,
        maxLod: max_lod,
        borderColor: 0,
        unnormalizedCoordinates: VK_FALSE,
    };
    let mut s = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_sampler)(ctx.device, &sci, std::ptr::null(), &mut s) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateSampler failed: {}", vk_result_name(r)));
    }
    Ok(s)
}

fn make_shader_module(ctx: &VkContext, words: &[u32]) -> Result<VkShaderModule, String> {
    let smci = VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        codeSize: std::mem::size_of_val(words),
        pCode: words.as_ptr(),
    };
    let mut m = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_shader_module)(ctx.device, &smci, std::ptr::null(), &mut m) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateShaderModule failed: {}", vk_result_name(r)));
    }
    Ok(m)
}

fn cmd_barrier_image(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    image: VkImage,
    aspect: VkFlags,
    levels: u32,
    layers: u32,
    old_layout: u32,
    new_layout: u32,
    src_stage: VkFlags,
    src_access: VkFlags,
    dst_stage: VkFlags,
    dst_access: VkFlags,
) {
    let b = VkImageMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: std::ptr::null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
        oldLayout: old_layout,
        newLayout: new_layout,
        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: aspect,
            baseMipLevel: 0,
            levelCount: levels,
            baseArrayLayer: 0,
            layerCount: layers,
        },
    };
    unsafe {
        (ctx.vk.cmd_pipeline_barrier)(cmd, src_stage, dst_stage, 0, 0, std::ptr::null(), 0, std::ptr::null(), 1, &b);
    }
}

// ============================================================================
// Pipeline Builder Helper
// ============================================================================

#[derive(Clone)]
struct PipelineDesc {
    vs: &'static [u32],
    fs: &'static [u32],
    bindings: Vec<VkVertexInputBindingDescription>,
    attribs: Vec<VkVertexInputAttributeDescription>,
    divisors: Vec<VkVertexInputBindingDivisorDescriptionEXT>,
    topology: u32,
    primitive_restart: bool,
    cull_mode: VkFlags,
    front_face: u32,
    depth_test: bool,
    depth_write: bool,
    depth_op: u32,
    stencil_test: bool,
    stencil_front: VkStencilOpState,
    stencil_back: VkStencilOpState,
    blends: Vec<VkPipelineColorBlendAttachmentState>,
}

impl PipelineDesc {
    fn quad(vs: &'static [u32], fs: &'static [u32]) -> Self {
        Self {
            vs,
            fs,
            bindings: vec![VkVertexInputBindingDescription {
                binding: 0,
                stride: 16,
                inputRate: VK_VERTEX_INPUT_RATE_VERTEX,
            }],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R32G32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 0,
                    format: VK_FORMAT_R32G32_SFLOAT,
                    offset: 8,
                },
            ],
            divisors: Vec::new(),
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart: false,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_CLOCKWISE,
            depth_test: false,
            depth_write: false,
            depth_op: VK_COMPARE_OP_LESS,
            stencil_test: false,
            stencil_front: VkStencilOpState::default(),
            stencil_back: VkStencilOpState::default(),
            blends: vec![VkPipelineColorBlendAttachmentState::default()],
        }
    }

    fn solid_2d() -> Self {
        Self {
            vs: spv::SOLID_2D_VERT,
            fs: spv::SOLID_FRAG,
            bindings: vec![VkVertexInputBindingDescription {
                binding: 0,
                stride: 28,
                inputRate: VK_VERTEX_INPUT_RATE_VERTEX,
            }],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R32G32B32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 0,
                    format: VK_FORMAT_R32G32B32A32_SFLOAT,
                    offset: 12,
                },
            ],
            divisors: Vec::new(),
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart: false,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_CLOCKWISE,
            depth_test: false,
            depth_write: false,
            depth_op: VK_COMPARE_OP_LESS,
            stencil_test: false,
            stencil_front: VkStencilOpState::default(),
            stencil_back: VkStencilOpState::default(),
            blends: vec![VkPipelineColorBlendAttachmentState::default()],
        }
    }
}

fn create_pipeline(
    ctx: &VkContext,
    rp: VkRenderPass,
    layout: VkPipelineLayout,
    desc: &PipelineDesc,
) -> Result<VkPipeline, String> {
    let vsm = make_shader_module(ctx, desc.vs)?;
    let fsm = match make_shader_module(ctx, desc.fs) {
        Ok(m) => m,
        Err(e) => {
            unsafe { (ctx.vk.destroy_shader_module)(ctx.device, vsm, std::ptr::null()) };
            return Err(e);
        }
    };
    let stages = [
        VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: vsm,
            pName: c"main".as_ptr(),
            pSpecializationInfo: std::ptr::null(),
        },
        VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_FRAGMENT_BIT,
            module: fsm,
            pName: c"main".as_ptr(),
            pSpecializationInfo: std::ptr::null(),
        },
    ];
    let div_ci = VkPipelineVertexInputDivisorStateCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
        pNext: std::ptr::null(),
        vertexBindingDivisorCount: desc.divisors.len() as u32,
        pVertexBindingDivisors: desc.divisors.as_ptr(),
    };
    let vi_ci = VkPipelineVertexInputStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        pNext: if desc.divisors.is_empty() {
            std::ptr::null()
        } else {
            (&div_ci as *const VkPipelineVertexInputDivisorStateCreateInfoEXT).cast()
        },
        flags: 0,
        vertexBindingDescriptionCount: desc.bindings.len() as u32,
        pVertexBindingDescriptions: desc.bindings.as_ptr(),
        vertexAttributeDescriptionCount: desc.attribs.len() as u32,
        pVertexAttributeDescriptions: desc.attribs.as_ptr(),
    };
    let ia_ci = VkPipelineInputAssemblyStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        topology: desc.topology,
        primitiveRestartEnable: if desc.primitive_restart { VK_TRUE } else { VK_FALSE },
    };
    let vp_ci = VkPipelineViewportStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        viewportCount: 1,
        pViewports: std::ptr::null(),
        scissorCount: 1,
        pScissors: std::ptr::null(),
    };
    let rs_ci = VkPipelineRasterizationStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        depthClampEnable: VK_FALSE,
        rasterizerDiscardEnable: VK_FALSE,
        polygonMode: VK_POLYGON_MODE_FILL,
        cullMode: desc.cull_mode,
        frontFace: desc.front_face,
        depthBiasEnable: VK_FALSE,
        depthBiasConstantFactor: 0.0,
        depthBiasClamp: 0.0,
        depthBiasSlopeFactor: 0.0,
        lineWidth: 1.0,
    };
    let ms_ci = VkPipelineMultisampleStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        rasterizationSamples: VK_SAMPLE_COUNT_1_BIT,
        sampleShadingEnable: VK_FALSE,
        minSampleShading: 1.0,
        pSampleMask: std::ptr::null(),
        alphaToCoverageEnable: VK_FALSE,
        alphaToOneEnable: VK_FALSE,
    };
    let ds_ci = VkPipelineDepthStencilStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        depthTestEnable: if desc.depth_test { VK_TRUE } else { VK_FALSE },
        depthWriteEnable: if desc.depth_write { VK_TRUE } else { VK_FALSE },
        depthCompareOp: desc.depth_op,
        depthBoundsTestEnable: VK_FALSE,
        stencilTestEnable: if desc.stencil_test { VK_TRUE } else { VK_FALSE },
        front: desc.stencil_front,
        back: desc.stencil_back,
        minDepthBounds: 0.0,
        maxDepthBounds: 1.0,
    };
    let cb_ci = VkPipelineColorBlendStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        logicOpEnable: VK_FALSE,
        logicOp: 0,
        attachmentCount: desc.blends.len() as u32,
        pAttachments: desc.blends.as_ptr(),
        blendConstants: [0.0; 4],
    };
    let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
    let dyn_ci = VkPipelineDynamicStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        dynamicStateCount: dyn_states.len() as u32,
        pDynamicStates: dyn_states.as_ptr(),
    };
    let gpci = VkGraphicsPipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        stageCount: stages.len() as u32,
        pStages: stages.as_ptr(),
        pVertexInputState: &vi_ci,
        pInputAssemblyState: &ia_ci,
        pTessellationState: std::ptr::null(),
        pViewportState: &vp_ci,
        pRasterizationState: &rs_ci,
        pMultisampleState: &ms_ci,
        pDepthStencilState: &ds_ci,
        pColorBlendState: &cb_ci,
        pDynamicState: &dyn_ci,
        layout,
        renderPass: rp,
        subpass: 0,
        basePipelineHandle: VK_NULL_HANDLE,
        basePipelineIndex: -1,
    };
    let mut pipe = VK_NULL_HANDLE;
    let r = unsafe {
        (ctx.vk.create_graphics_pipelines)(ctx.device, VK_NULL_HANDLE, 1, &gpci, std::ptr::null(), &mut pipe)
    };
    unsafe {
        (ctx.vk.destroy_shader_module)(ctx.device, vsm, std::ptr::null());
        (ctx.vk.destroy_shader_module)(ctx.device, fsm, std::ptr::null());
    }
    if r != VK_SUCCESS {
        return Err(format!("vkCreateGraphicsPipelines failed: {}", vk_result_name(r)));
    }
    Ok(pipe)
}

// ============================================================================
// Headless Vulkan Ring Engine (4-Image Ring + Command Buffer + Staging + UBO Ring)
// ============================================================================

struct VkEngine {
    cmd_pool: VkCommandPool,
    cmd: VkCommandBuffer,
    fence: VkFence,
    rp_clear: VkRenderPass,
    rp_load: VkRenderPass,
    colors: Vec<VkTex>,
    depths: Vec<VkTex>,
    fbos: [VkFramebuffer; RING_LEN],
    color_layouts: [u32; RING_LEN],
    staging: VkBuf,
    ubo_ring: VkBuf,
    ubo_cursor: usize,
    dyn_vb: VkBuf,
    dyn_vb_cursor: usize,
    quad_vb: VkBuf,
    quad_ib: VkBuf,
    desc_pool: VkDescriptorPool,
    // Chain stamp pipeline + 4 descriptor sets (sampling prev slot 0..3)
    chain_dsl: VkDescriptorSetLayout,
    chain_layout: VkPipelineLayout,
    chain_pipe: VkPipeline,
    chain_sampler: VkSampler,
    chain_sets: [VkDescriptorSet; RING_LEN],
}

impl VkEngine {
    fn new(ctx: &VkContext) -> Result<Self, String> {
        let vk = &ctx.vk;
        let cpci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: ctx.queue_family,
        };
        let mut cmd_pool = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_command_pool)(ctx.device, &cpci, std::ptr::null(), &mut cmd_pool) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateCommandPool failed: {}", vk_result_name(r)));
        }
        let cbai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            commandPool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd: VkCommandBuffer = std::ptr::null_mut();
        let r = unsafe { (vk.allocate_command_buffers)(ctx.device, &cbai, &mut cmd) };
        if r != VK_SUCCESS {
            return Err(format!("vkAllocateCommandBuffers failed: {}", vk_result_name(r)));
        }
        let fci = VkFenceCreateInfo { sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: std::ptr::null(), flags: 0 };
        let mut fence = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_fence)(ctx.device, &fci, std::ptr::null(), &mut fence) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateFence failed: {}", vk_result_name(r)));
        }

        let rp_clear = Self::make_render_pass(ctx, true)?;
        let rp_load = Self::make_render_pass(ctx, false)?;

        let mut colors = Vec::with_capacity(RING_LEN);
        let mut depths = Vec::with_capacity(RING_LEN);
        let mut fbos = [VK_NULL_HANDLE; RING_LEN];
        for (i, fbo_slot) in fbos.iter_mut().enumerate() {
            let col = VkTex::new(
                ctx,
                W as u32,
                H as u32,
                VK_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                    | VK_IMAGE_USAGE_SAMPLED_BIT
                    | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                    | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )?;
            let dep = VkTex::new(
                ctx,
                W as u32,
                H as u32,
                ctx.depth_format,
                1,
                1,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                identity_swizzle(),
            )?;
            let atts = [col.view, dep.view];
            let fbci = VkFramebufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                renderPass: rp_clear,
                attachmentCount: 2,
                pAttachments: atts.as_ptr(),
                width: W as u32,
                height: H as u32,
                layers: 1,
            };
            let r = unsafe { (vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), fbo_slot) };
            if r != VK_SUCCESS {
                return Err(format!("vkCreateFramebuffer ring {i} failed: {}", vk_result_name(r)));
            }
            colors.push(col);
            depths.push(dep);
        }

        let staging = VkBuf::new(
            ctx,
            (W * H * 4) as u64,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            true,
        )?;
        let ubo_ring = VkBuf::new(ctx, UBO_RING_BYTES as u64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true)?;
        let dyn_vb = VkBuf::new(ctx, DYN_VB_BYTES as u64, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true)?;
        const QVERTS: [f32; 16] = [-1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0];
        const QIDX: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let quad_vb = VkBuf::from_slice(ctx, &QVERTS, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let quad_ib = VkBuf::from_slice(ctx, &QIDX, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;

        let pool_sizes = [
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, descriptorCount: 64 },
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, descriptorCount: 128 },
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_SAMPLER, descriptorCount: 128 },
        ];
        let dpci = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            maxSets: 64,
            poolSizeCount: pool_sizes.len() as u32,
            pPoolSizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_descriptor_pool)(ctx.device, &dpci, std::ptr::null(), &mut desc_pool) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorPool failed: {}", vk_result_name(r)));
        }

        // Chain stamp descriptor set layout: binding 0 (UBO dynamic), binding 1 (prev image), binding 9 (sampler)
        let chain_dsl = Self::make_dsl(ctx, 1, 1)?;
        let chain_layout = Self::make_pipe_layout(ctx, chain_dsl)?;
        let chain_pipe =
            create_pipeline(ctx, rp_clear, chain_layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::CHAIN_FRAG))?;
        let chain_sampler = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let mut chain_sets = [VK_NULL_HANDLE; RING_LEN];
        for i in 0..RING_LEN {
            let ds = Self::alloc_ds(ctx, desc_pool, chain_dsl)?;
            Self::write_ds(ctx, ds, ubo_ring.buf, 256, &[(1, colors[i].view)], &[(9, chain_sampler)]);
            chain_sets[i] = ds;
        }

        let mut engine = Self {
            cmd_pool,
            cmd,
            fence,
            rp_clear,
            rp_load,
            colors,
            depths,
            fbos,
            color_layouts: [VK_IMAGE_LAYOUT_UNDEFINED; RING_LEN],
            staging,
            ubo_ring,
            ubo_cursor: 0,
            dyn_vb,
            dyn_vb_cursor: 0,
            quad_vb,
            quad_ib,
            desc_pool,
            chain_dsl,
            chain_layout,
            chain_pipe,
            chain_sampler,
            chain_sets,
        };

        // Initialize all 4 ring images to SHADER_READ_ONLY_OPTIMAL with deterministic seed color
        engine.begin_cmd(ctx)?;
        for i in 0..RING_LEN {
            engine.begin_ring_pass(ctx, i, true, [0.2, 0.3, 0.4, 1.0]);
            unsafe { (ctx.vk.cmd_end_render_pass)(engine.cmd) };
            engine.transition_ring(ctx, i, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        engine.submit_and_wait(ctx)?;
        Ok(engine)
    }

    fn make_render_pass(ctx: &VkContext, clear: bool) -> Result<VkRenderPass, String> {
        let load_op = if clear { VK_ATTACHMENT_LOAD_OP_CLEAR } else { VK_ATTACHMENT_LOAD_OP_LOAD };
        let col_init = if clear { VK_IMAGE_LAYOUT_UNDEFINED } else { VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let dep_init = if clear { VK_IMAGE_LAYOUT_UNDEFINED } else { VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let atts = [
            VkAttachmentDescription {
                flags: 0,
                format: VK_FORMAT_R8G8B8A8_UNORM,
                samples: VK_SAMPLE_COUNT_1_BIT,
                loadOp: load_op,
                storeOp: VK_ATTACHMENT_STORE_OP_STORE,
                stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initialLayout: col_init,
                finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            },
            VkAttachmentDescription {
                flags: 0,
                format: ctx.depth_format,
                samples: VK_SAMPLE_COUNT_1_BIT,
                loadOp: load_op,
                storeOp: VK_ATTACHMENT_STORE_OP_STORE,
                stencilLoadOp: load_op,
                stencilStoreOp: VK_ATTACHMENT_STORE_OP_STORE,
                initialLayout: dep_init,
                finalLayout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            },
        ];
        let col_ref = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let dep_ref = VkAttachmentReference { attachment: 1, layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let sub = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: std::ptr::null(),
            colorAttachmentCount: 1,
            pColorAttachments: &col_ref,
            pResolveAttachments: std::ptr::null(),
            pDepthStencilAttachment: &dep_ref,
            preserveAttachmentCount: 0,
            pPreserveAttachments: std::ptr::null(),
        };
        let rpci = VkRenderPassCreateInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            attachmentCount: 2,
            pAttachments: atts.as_ptr(),
            subpassCount: 1,
            pSubpasses: &sub,
            dependencyCount: 0,
            pDependencies: std::ptr::null(),
        };
        let mut rp = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_render_pass)(ctx.device, &rpci, std::ptr::null(), &mut rp) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateRenderPass failed: {}", vk_result_name(r)));
        }
        Ok(rp)
    }

    fn make_dsl(ctx: &VkContext, num_images: u32, num_samplers: u32) -> Result<VkDescriptorSetLayout, String> {
        let mut bindings = vec![VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_ALL_GRAPHICS,
            pImmutableSamplers: std::ptr::null(),
        }];
        for i in 0..num_images {
            bindings.push(VkDescriptorSetLayoutBinding {
                binding: 1 + i,
                descriptorType: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: std::ptr::null(),
            });
        }
        for i in 0..num_samplers {
            bindings.push(VkDescriptorSetLayoutBinding {
                binding: 9 + i,
                descriptorType: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: std::ptr::null(),
            });
        }
        let ci = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut dsl = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_set_layout)(ctx.device, &ci, std::ptr::null(), &mut dsl) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorSetLayout failed: {}", vk_result_name(r)));
        }
        Ok(dsl)
    }

    fn make_pipe_layout(ctx: &VkContext, dsl: VkDescriptorSetLayout) -> Result<VkPipelineLayout, String> {
        let ci = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            setLayoutCount: if dsl == VK_NULL_HANDLE { 0 } else { 1 },
            pSetLayouts: if dsl == VK_NULL_HANDLE { std::ptr::null() } else { &dsl },
            pushConstantRangeCount: 0,
            pPushConstantRanges: std::ptr::null(),
        };
        let mut pl = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_pipeline_layout)(ctx.device, &ci, std::ptr::null(), &mut pl) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreatePipelineLayout failed: {}", vk_result_name(r)));
        }
        Ok(pl)
    }

    fn alloc_ds(
        ctx: &VkContext,
        pool: VkDescriptorPool,
        dsl: VkDescriptorSetLayout,
    ) -> Result<VkDescriptorSet, String> {
        let ai = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            descriptorPool: pool,
            descriptorSetCount: 1,
            pSetLayouts: &dsl,
        };
        let mut ds = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.allocate_descriptor_sets)(ctx.device, &ai, &mut ds) };
        if r != VK_SUCCESS {
            return Err(format!("vkAllocateDescriptorSets failed: {}", vk_result_name(r)));
        }
        Ok(ds)
    }

    fn write_ds(
        ctx: &VkContext,
        ds: VkDescriptorSet,
        ubo: VkBuffer,
        ubo_range: u64,
        images: &[(u32, VkImageView)],
        samplers: &[(u32, VkSampler)],
    ) {
        let bi = VkDescriptorBufferInfo { buffer: ubo, offset: 0, range: ubo_range };
        let img_infos: Vec<VkDescriptorImageInfo> = images
            .iter()
            .map(|&(_, view)| VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                imageView: view,
                imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            })
            .collect();
        let samp_infos: Vec<VkDescriptorImageInfo> = samplers
            .iter()
            .map(|&(_, sampler)| VkDescriptorImageInfo {
                sampler,
                imageView: VK_NULL_HANDLE,
                imageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            })
            .collect();
        let mut writes = vec![VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: ds,
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            pImageInfo: std::ptr::null(),
            pBufferInfo: &bi,
            pTexelBufferView: std::ptr::null(),
        }];
        for (idx, &(binding, _)) in images.iter().enumerate() {
            writes.push(VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: std::ptr::null(),
                dstSet: ds,
                dstBinding: binding,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                pImageInfo: &img_infos[idx],
                pBufferInfo: std::ptr::null(),
                pTexelBufferView: std::ptr::null(),
            });
        }
        for (idx, &(binding, _)) in samplers.iter().enumerate() {
            writes.push(VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: std::ptr::null(),
                dstSet: ds,
                dstBinding: binding,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_SAMPLER,
                pImageInfo: &samp_infos[idx],
                pBufferInfo: std::ptr::null(),
                pTexelBufferView: std::ptr::null(),
            });
        }
        unsafe {
            (ctx.vk.update_descriptor_sets)(ctx.device, writes.len() as u32, writes.as_ptr(), 0, std::ptr::null())
        };
    }

    fn begin_cmd(&mut self, ctx: &VkContext) -> Result<(), String> {
        self.ubo_cursor = 0;
        self.dyn_vb_cursor = 0;
        unsafe {
            let r = (ctx.vk.reset_command_buffer)(self.cmd, 0);
            if r != VK_SUCCESS {
                return Err(format!("vkResetCommandBuffer failed: {}", vk_result_name(r)));
            }
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                pNext: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                pInheritanceInfo: std::ptr::null(),
            };
            let r = (ctx.vk.begin_command_buffer)(self.cmd, &bi);
            if r != VK_SUCCESS {
                return Err(format!("vkBeginCommandBuffer failed: {}", vk_result_name(r)));
            }
        }
        Ok(())
    }

    fn submit_and_wait(&self, ctx: &VkContext) -> Result<(), String> {
        unsafe {
            let r = (ctx.vk.end_command_buffer)(self.cmd);
            if r != VK_SUCCESS {
                return Err(format!("vkEndCommandBuffer failed: {}", vk_result_name(r)));
            }
            let _ = (ctx.vk.reset_fences)(ctx.device, 1, &self.fence);
            let si = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: std::ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: std::ptr::null(),
                pWaitDstStageMask: std::ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &self.cmd,
                signalSemaphoreCount: 0,
                pSignalSemaphores: std::ptr::null(),
            };
            let r = (ctx.vk.queue_submit)(ctx.queue, 1, &si, self.fence);
            if r != VK_SUCCESS {
                return Err(format!("vkQueueSubmit failed: {}", vk_result_name(r)));
            }
            let r = (ctx.vk.wait_for_fences)(ctx.device, 1, &self.fence, VK_TRUE, 15_000_000_000);
            if r != VK_SUCCESS {
                return Err(format!("vkWaitForFences failed: {}", vk_result_name(r)));
            }
        }
        Ok(())
    }

    fn alloc_ubo(&mut self, bytes: &[u8]) -> u32 {
        let aligned = (bytes.len() + UBO_ALIGN - 1) & !(UBO_ALIGN - 1);
        let off = self.ubo_cursor;
        debug_assert!(off + aligned <= UBO_RING_BYTES);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ubo_ring.mapped.add(off), bytes.len()) };
        self.ubo_cursor += aligned;
        off as u32
    }

    fn alloc_ubo_f32(&mut self, data: &[f32]) -> u32 {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };
        self.alloc_ubo(bytes)
    }

    fn alloc_dyn_verts(&mut self, verts: &[f32]) -> VkDeviceSize {
        let bytes = std::mem::size_of_val(verts);
        let aligned = (bytes + 15) & !15;
        let off = self.dyn_vb_cursor;
        debug_assert!(off + aligned <= DYN_VB_BYTES);
        unsafe { std::ptr::copy_nonoverlapping(verts.as_ptr() as *const u8, self.dyn_vb.mapped.add(off), bytes) };
        self.dyn_vb_cursor += aligned;
        off as VkDeviceSize
    }

    fn transition_ring(&mut self, ctx: &VkContext, slot: usize, new_layout: u32) {
        let slot = slot % RING_LEN;
        let old = self.color_layouts[slot];
        if old == new_layout {
            return;
        }
        let (src_stage, src_access) = match old {
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => {
                (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
            }
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => {
                (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT)
            }
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT),
            _ => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
        };
        let (dst_stage, dst_access) = match new_layout {
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => (
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            ),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => {
                (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT)
            }
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT),
            _ => (VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0),
        };
        cmd_barrier_image(
            ctx,
            self.cmd,
            self.colors[slot].image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
            1,
            old,
            new_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        );
        self.color_layouts[slot] = new_layout;
    }

    fn set_full_viewport_scissor(&self, ctx: &VkContext, w: i32, h: i32) {
        let vp = VkViewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, minDepth: 0.0, maxDepth: 1.0 };
        let sc =
            VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: w as u32, height: h as u32 } };
        unsafe {
            (ctx.vk.cmd_set_viewport)(self.cmd, 0, 1, &vp);
            (ctx.vk.cmd_set_scissor)(self.cmd, 0, 1, &sc);
        }
    }

    fn begin_ring_pass(&mut self, ctx: &VkContext, slot: usize, clear: bool, clear_col: [f32; 4]) {
        let slot = slot % RING_LEN;
        if !clear {
            self.transition_ring(ctx, slot, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
        let clears = [
            VkClearValue { color: clear_col },
            VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: if clear { self.rp_clear } else { self.rp_load },
            framebuffer: self.fbos[slot],
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: if clear { 2 } else { 0 },
            pClearValues: if clear { clears.as_ptr() } else { std::ptr::null() },
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(self.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE) };
        self.color_layouts[slot] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        self.set_full_viewport_scissor(ctx, W, H);
    }

    fn cmd_draw_unit_quad(&self, ctx: &VkContext) {
        let off = 0u64;
        unsafe {
            (ctx.vk.cmd_bind_vertex_buffers)(self.cmd, 0, 1, &self.quad_vb.buf, &off);
            (ctx.vk.cmd_bind_index_buffer)(self.cmd, self.quad_ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(self.cmd, 6, 1, 0, 0, 0);
        }
    }

    /// Draws the `8×8` feedback chain stamp INSIDE the currently active RenderPass.
    fn cmd_stamp_in_pass(&mut self, ctx: &VkContext, slot: usize, seq: u64) {
        let prev_slot = (slot + RING_LEN - 1) % RING_LEN;
        let uvs = cpu_ref::chain_sample_uvs(seq);
        let mix_v = cpu_ref::chain_seq_mix(seq);
        let sx = 8.0 / W as f32;
        let sy = 8.0 / H as f32;
        let ubo: [f32; 24] = [
            sx,
            sy,
            -1.0 + sx,
            -1.0 + sy,
            0.0,
            0.0,
            1.0,
            1.0,
            uvs[0][0],
            uvs[0][1],
            uvs[1][0],
            uvs[1][1],
            uvs[2][0],
            uvs[2][1],
            0.0,
            0.0,
            mix_v[0],
            mix_v[1],
            mix_v[2],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let dyn_off = self.alloc_ubo_f32(&ubo);
        self.set_full_viewport_scissor(ctx, W, H);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(self.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.chain_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                self.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.chain_layout,
                0,
                1,
                &self.chain_sets[prev_slot],
                1,
                &dyn_off,
            );
        }
        self.cmd_draw_unit_quad(ctx);
    }

    fn upload_image_2d(
        &mut self,
        ctx: &VkContext,
        tex: &VkTex,
        mip_level: u32,
        layer: u32,
        w: u32,
        h: u32,
        data: &[u8],
    ) -> Result<(), String> {
        let st = VkBuf::from_slice(ctx, data, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
        self.begin_cmd(ctx)?;
        let old =
            if mip_level == 0 && layer == 0 { VK_IMAGE_LAYOUT_UNDEFINED } else { VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL };
        if mip_level == 0 && layer == 0 {
            cmd_barrier_image(
                ctx,
                self.cmd,
                tex.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                tex.levels,
                tex.layers,
                old,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
            );
        }
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: mip_level,
                baseArrayLayer: layer,
                layerCount: 1,
            },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: w, height: h, depth: 1 },
        };
        unsafe {
            (ctx.vk.cmd_copy_buffer_to_image)(
                self.cmd,
                st.buf,
                tex.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &region,
            );
        }
        if mip_level + 1 == tex.levels && layer + 1 == tex.layers {
            cmd_barrier_image(
                ctx,
                self.cmd,
                tex.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                tex.levels,
                tex.layers,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
            );
        }
        let res = self.submit_and_wait(ctx);
        st.destroy(ctx);
        res
    }

    fn upload_rgba_with_mipmaps(&mut self, ctx: &VkContext, tex: &VkTex, base_rgba: &[u8]) -> Result<(), String> {
        let mut cur_w = tex.width;
        let mut cur_h = tex.height;
        let mut cur = base_rgba.to_vec();
        for lvl in 0..tex.levels {
            self.upload_image_2d(ctx, tex, lvl, 0, cur_w, cur_h, &cur)?;
            if lvl + 1 < tex.levels {
                let nw = (cur_w / 2).max(1);
                let nh = (cur_h / 2).max(1);
                let mut next = vec![0u8; (nw * nh * 4) as usize];
                for y in 0..nh {
                    for x in 0..nw {
                        let sx = (x * 2).min(cur_w - 1);
                        let sy = (y * 2).min(cur_h - 1);
                        let sx1 = (sx + 1).min(cur_w - 1);
                        let sy1 = (sy + 1).min(cur_h - 1);
                        let idxs = [
                            (sy * cur_w + sx) as usize * 4,
                            (sy * cur_w + sx1) as usize * 4,
                            (sy1 * cur_w + sx) as usize * 4,
                            (sy1 * cur_w + sx1) as usize * 4,
                        ];
                        let dst = (y * nw + x) as usize * 4;
                        for c in 0..4 {
                            let s: u32 = idxs.iter().map(|&i| cur[i + c] as u32).sum();
                            next[dst + c] = (s / 4) as u8;
                        }
                    }
                }
                cur_w = nw;
                cur_h = nh;
                cur = next;
            }
        }
        Ok(())
    }

    fn readback_ring_rect(
        &mut self,
        ctx: &VkContext,
        slot: usize,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    ) -> Result<Vec<u8>, String> {
        let slot = slot % RING_LEN;
        self.begin_cmd(ctx)?;
        self.transition_ring(ctx, slot, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            imageOffset: VkOffset3D { x, y, z: 0 },
            imageExtent: VkExtent3D { width: w, height: h, depth: 1 },
        };
        unsafe {
            (ctx.vk.cmd_copy_image_to_buffer)(
                self.cmd,
                self.colors[slot].image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                self.staging.buf,
                1,
                &region,
            );
        }
        self.transition_ring(ctx, slot, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        self.submit_and_wait(ctx)?;
        let len = (w * h * 4) as usize;
        let mut out = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(self.staging.mapped, out.as_mut_ptr(), len) };
        Ok(out)
    }

    fn read_stamp(&mut self, ctx: &VkContext, slot: usize) -> Result<[u8; 3], String> {
        let px = self.readback_ring_rect(ctx, slot, 0, 0, 8, 8)?;
        let i = (4 * 8 + 4) * 4;
        Ok([px[i], px[i + 1], px[i + 2]])
    }

    fn verify_ring_link(&mut self, ctx: &VkContext, last_slot: usize, last_seq: u64) -> Result<bool, String> {
        let links = (last_seq as usize).min(RING_LEN - 1);
        for back in 0..links {
            let cur_seq = last_seq - back as u64;
            let cur_slot = (last_slot + RING_LEN - back) % RING_LEN;
            let prev_slot = (cur_slot + RING_LEN - 1) % RING_LEN;
            let actual = self.read_stamp(ctx, cur_slot)?;
            let prev_img = self.readback_ring_rect(ctx, prev_slot, 0, 0, W as u32, H as u32)?;
            let px_at = |x: i32, y: i32| {
                let x = x.clamp(0, W - 1) as usize;
                let y = y.clamp(0, H - 1) as usize;
                let i = (y * W as usize + x) * 4;
                [prev_img[i], prev_img[i + 1], prev_img[i + 2]]
            };
            let prev_stamp = px_at(4, 4);
            let uvs = cpu_ref::chain_sample_uvs(cur_seq);
            let p1 = px_at((uvs[0][0] * W as f32) as i32, (uvs[0][1] * H as f32) as i32);
            let p2 = px_at((uvs[1][0] * W as f32) as i32, (uvs[1][1] * H as f32) as i32);
            let p3 = px_at((uvs[2][0] * W as f32) as i32, (uvs[2][1] * H as f32) as i32);
            if !cpu_ref::chain_link_valid(actual, prev_stamp, p1, p2, p3, cur_seq) {
                return Ok(false);
            }
        }
        Ok(links > 0)
    }

    fn destroy(&self, ctx: &VkContext) {
        let vk = &ctx.vk;
        unsafe {
            let _ = (vk.device_wait_idle)(ctx.device);
            (vk.destroy_pipeline)(ctx.device, self.chain_pipe, std::ptr::null());
            (vk.destroy_pipeline_layout)(ctx.device, self.chain_layout, std::ptr::null());
            (vk.destroy_descriptor_set_layout)(ctx.device, self.chain_dsl, std::ptr::null());
            (vk.destroy_sampler)(ctx.device, self.chain_sampler, std::ptr::null());
            (vk.destroy_descriptor_pool)(ctx.device, self.desc_pool, std::ptr::null());
            self.quad_vb.destroy(ctx);
            self.quad_ib.destroy(ctx);
            self.dyn_vb.destroy(ctx);
            self.ubo_ring.destroy(ctx);
            self.staging.destroy(ctx);
            for &fb in &self.fbos {
                (vk.destroy_framebuffer)(ctx.device, fb, std::ptr::null());
            }
            for t in &self.colors {
                t.destroy(ctx);
            }
            for t in &self.depths {
                t.destroy(ctx);
            }
            (vk.destroy_render_pass)(ctx.device, self.rp_clear, std::ptr::null());
            (vk.destroy_render_pass)(ctx.device, self.rp_load, std::ptr::null());
            (vk.destroy_fence)(ctx.device, self.fence, std::ptr::null());
            (vk.destroy_command_pool)(ctx.device, self.cmd_pool, std::ptr::null());
        }
    }
}

// ============================================================================
// Vulkan Workload Trait & Public Entry Points
// ============================================================================

trait VkWorkload {
    fn per_pass(&self) -> f64;
    /// Maximum number of passes safely fitting in one UBO/dyn-VB command buffer submission.
    fn max_chunk(&self) -> u32 {
        64
    }
    /// Records one complete pass into `ring.colors[slot]`, leaving the final RenderPass
    /// OPEN on `ring.fbos[slot]` so `engine.cmd_stamp_in_pass` executes in the SAME RenderPass!
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool);
    fn probes(&self) -> Vec<Probe>;
    fn destroy(&mut self, ctx: &VkContext);
}

pub fn run_single(
    test: BenchTest,
    seconds: f64,
    warmup: f64,
    allow_software: bool,
    cb: &mut RunCallbacks<'_>,
) -> (Option<ApiInfo>, TestResult) {
    (cb.on_stage)(WorkerStage::Load);
    let mode = test.mode_for(GraphicsApi::Vulkan);
    let ctx = match vulkan_ffi::create_context(allow_software) {
        Ok(c) => c,
        Err((en, _)) => return (None, fail_result(test, mode, "api_error", "Load", en, None)),
    };
    let info = ctx.info.clone();
    let mut eng = match VkEngine::new(&ctx) {
        Ok(e) => e,
        Err(e) => return (Some(info), fail_result(test, mode, "api_error", "Load", e, None)),
    };
    let mut work = match create_vk_workload(&ctx, &mut eng, test) {
        Ok(w) => w,
        Err(e) => {
            eng.destroy(&ctx);
            return (Some(info), fail_result(test, mode, "shader_error", "Load", e, None));
        }
    };
    let skip_pass_fault = injected_fault().as_deref() == Some("skip_pass");

    // Warm-up
    (cb.on_stage)(WorkerStage::Warmup);
    let warm_start = Instant::now();
    let mut batch = 1u32;
    let mut seq = 0u64;
    let mut last_slot = 0usize;
    let mut last_preview = Instant::now();

    loop {
        let t = match run_vk_batch(&ctx, &mut eng, work.as_mut(), batch, &mut seq, &mut last_slot, false) {
            Ok((dt, _)) => dt,
            Err(e) => {
                work.destroy(&ctx);
                eng.destroy(&ctx);
                return (Some(info), fail_result(test, mode, "api_error", "Warmup", e, None));
            }
        };
        if last_preview.elapsed().as_millis() >= 250 {
            if let Ok(img) = eng.readback_ring_rect(&ctx, last_slot, 0, 0, W as u32, H as u32) {
                (cb.on_preview)(&downsample_rgba_to_rgb24_topdown(&img, W as usize, H as usize));
            }
            last_preview = Instant::now();
        }
        if t < BATCH_TARGET * 0.5 && batch < MAX_BATCH && warm_start.elapsed().as_secs_f64() < warmup {
            batch = (batch * 2).min(MAX_BATCH);
        } else if warm_start.elapsed().as_secs_f64() >= warmup {
            let n = (batch as f64 * BATCH_TARGET / t.max(1e-6)).round();
            batch = n.clamp(1.0, MAX_BATCH as f64) as u32;
            break;
        }
    }

    // Measure
    (cb.on_stage)(WorkerStage::Measure);
    let mut timed = 0.0f64;
    let mut passes = 0u64;
    let mut batch_ms = Vec::new();
    let mut batch_stamps = Vec::new();

    while timed < seconds {
        let n = batch;
        let (t, stamp) = match run_vk_batch(&ctx, &mut eng, work.as_mut(), n, &mut seq, &mut last_slot, skip_pass_fault)
        {
            Ok(v) => v,
            Err(e) => {
                work.destroy(&ctx);
                eng.destroy(&ctx);
                return (Some(info), fail_result(test, mode, "api_error", "Measure", e, None));
            }
        };
        batch_stamps.push(stamp);
        timed += t;
        passes += n as u64;
        batch_ms.push(t * 1000.0 / n as f64);

        let prog = (timed / seconds.max(1e-6)).min(1.0) as f32;
        let live = Some(work.per_pass() * passes as f64 / timed.max(1e-9));
        (cb.on_progress)(prog, live, batch, seq);
        if last_preview.elapsed().as_millis() >= 250 {
            if let Ok(img) = eng.readback_ring_rect(&ctx, last_slot, 0, 0, W as u32, H as u32) {
                (cb.on_preview)(&downsample_rgba_to_rgb24_topdown(&img, W as usize, H as usize));
            }
            last_preview = Instant::now();
        }
    }

    // Anti-cheat chain verification
    let chain_live = cpu_ref::chain_batches_live(&batch_stamps);
    let ring_link_ok = seq >= 2 && eng.verify_ring_link(&ctx, last_slot, seq - 1).unwrap_or(false);
    let chain_ok = chain_live && ring_link_ok;

    // Clean Probe pass (no 8×8 chain stamp)
    (cb.on_stage)(WorkerStage::Probe);
    let probe_slot = (last_slot + 1) % RING_LEN;
    let probe_res = (|| -> Result<Vec<u8>, String> {
        eng.begin_cmd(&ctx)?;
        work.record_pass(&ctx, &mut eng, probe_slot, 0, true);
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };
        eng.transition_ring(&ctx, probe_slot, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: W as u32, height: H as u32, depth: 1 },
        };
        unsafe {
            (ctx.vk.cmd_copy_image_to_buffer)(
                eng.cmd,
                eng.colors[probe_slot].image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                eng.staging.buf,
                1,
                &region,
            );
        }
        eng.transition_ring(&ctx, probe_slot, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        eng.submit_and_wait(&ctx)?;
        let len = (W * H * 4) as usize;
        let mut img = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(eng.staging.mapped, img.as_mut_ptr(), len) };
        Ok(img)
    })();

    let probe_img = match probe_res {
        Ok(img) => img,
        Err(e) => {
            work.destroy(&ctx);
            eng.destroy(&ctx);
            return (Some(info), fail_result(test, mode, "api_error", "Probe", e, None));
        }
    };
    let probes = work.probes();
    let check = cpu_ref::evaluate_probes(&probes, chain_ok, |x, y| {
        let i = (y.clamp(0, H - 1) as usize * W as usize + x.clamp(0, W - 1) as usize) * 4;
        [probe_img[i], probe_img[i + 1], probe_img[i + 2]]
    });
    (cb.on_preview)(&downsample_rgba_to_rgb24_topdown(&probe_img, W as usize, H as usize));

    let per_pass = work.per_pass();
    work.destroy(&ctx);
    eng.destroy(&ctx);
    (cb.on_stage)(WorkerStage::Done);
    (Some(info), build_pass_or_fail_result(test, mode, per_pass, passes, timed, &batch_ms, check))
}

fn run_vk_batch(
    ctx: &VkContext,
    eng: &mut VkEngine,
    work: &mut dyn VkWorkload,
    n: u32,
    seq: &mut u64,
    last_slot: &mut usize,
    skip_pass_fault: bool,
) -> Result<(f64, [u8; 3]), String> {
    unsafe { (ctx.vk.queue_wait_idle)(ctx.queue) };
    let start = Instant::now();
    let chunk_max = work.max_chunk().max(1);
    let mut done = 0u32;
    while done < n {
        let chunk = (n - done).min(chunk_max);
        eng.begin_cmd(ctx)?;
        let mut recorded_any = false;
        for j in 0..chunk {
            let k = done + j;
            let cur_seq = *seq;
            let slot = (cur_seq as usize) % RING_LEN;
            *last_slot = slot;
            *seq += 1;
            if skip_pass_fault && ((n > 1 && k + 1 < n) || (n == 1 && cur_seq % 2 == 1)) {
                continue;
            }
            work.record_pass(ctx, eng, slot, cur_seq, false);
            eng.cmd_stamp_in_pass(ctx, slot, cur_seq);
            unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };
            // Explicit COLOR_ATTACHMENT_WRITE -> FRAGMENT_SHADER_READ image memory barrier!
            eng.transition_ring(ctx, slot, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            recorded_any = true;
        }
        if done + chunk >= n && recorded_any {
            // Copy final 8×8 chain stamp into staging buffer as batch-end fence
            let s = *last_slot;
            eng.transition_ring(ctx, s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            let region = VkBufferImageCopy {
                bufferOffset: 0,
                bufferRowLength: 0,
                bufferImageHeight: 0,
                imageSubresource: VkImageSubresourceLayers {
                    aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mipLevel: 0,
                    baseArrayLayer: 0,
                    layerCount: 1,
                },
                imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                imageExtent: VkExtent3D { width: 8, height: 8, depth: 1 },
            };
            unsafe {
                (ctx.vk.cmd_copy_image_to_buffer)(
                    eng.cmd,
                    eng.colors[s].image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    eng.staging.buf,
                    1,
                    &region,
                );
            }
            eng.transition_ring(ctx, s, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        eng.submit_and_wait(ctx)?;
        done += chunk;
    }
    let dt = start.elapsed().as_secs_f64();
    let i = (4 * 8 + 4) * 4;
    let stamp = unsafe { [*eng.staging.mapped.add(i), *eng.staging.mapped.add(i + 1), *eng.staging.mapped.add(i + 2)] };
    Ok((dt, stamp))
}

pub fn run_stress(
    seconds: f64,
    allow_software: bool,
    on_sample: &mut dyn FnMut(f64, f64),
    on_preview: &mut dyn FnMut(&[u8]),
) -> Result<(ApiInfo, f64, u64), String> {
    let ctx = vulkan_ffi::create_context(allow_software).map_err(|(en, _)| en)?;
    let info = ctx.info.clone();
    let mut eng = VkEngine::new(&ctx)?;
    let mut work = create_vk_workload(&ctx, &mut eng, BenchTest::Basic(TestId::Scene))?;
    let mut seq = 0u64;
    let mut last_slot = 0usize;
    let mut batch = 2u32;
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < 0.8 {
        let (t, _) = run_vk_batch(&ctx, &mut eng, work.as_mut(), batch, &mut seq, &mut last_slot, false)?;
        if t < 0.05 && batch < 128 {
            batch *= 2;
        }
    }
    let mut timed = 0.0;
    let mut total_passes = 0u64;
    let mut win_t = 0.0;
    let mut win_p = 0u64;
    let mut last_prev = Instant::now();
    while timed < seconds {
        let (t, _) = run_vk_batch(&ctx, &mut eng, work.as_mut(), batch, &mut seq, &mut last_slot, false)?;
        timed += t;
        total_passes += batch as u64;
        win_t += t;
        win_p += batch as u64;
        if win_t >= 5.0 || timed >= seconds {
            on_sample(timed, win_p as f64 / win_t.max(1e-9));
            win_t = 0.0;
            win_p = 0;
        }
        if last_prev.elapsed().as_millis() >= 250 {
            if let Ok(img) = eng.readback_ring_rect(&ctx, last_slot, 0, 0, W as u32, H as u32) {
                on_preview(&downsample_rgba_to_rgb24_topdown(&img, W as usize, H as usize));
            }
            last_prev = Instant::now();
        }
    }
    work.destroy(&ctx);
    eng.destroy(&ctx);
    Ok((info, timed, total_passes))
}

fn create_vk_workload(ctx: &VkContext, eng: &mut VkEngine, test: BenchTest) -> Result<Box<dyn VkWorkload>, String> {
    match test {
        BenchTest::Basic(TestId::Fill) => Ok(Box::new(VkFill::new(ctx, eng)?)),
        BenchTest::Basic(TestId::Alu) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::BASIC_ALU_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 512) as f32 * 0.05, W as f32 / H as f32, 0.0, 0.0],
            [0.0, W as f32 / H as f32, 0.0, 0.0],
            cpu_ref::basic_alu_probes(),
        )?)),
        BenchTest::Basic(TestId::Geom) => Ok(Box::new(VkGeom::new(ctx, eng)?)),
        BenchTest::Basic(TestId::Batch) => Ok(Box::new(VkBatch::new(ctx, eng)?)),
        BenchTest::Basic(TestId::Tex) => Ok(Box::new(VkTexBw::new(ctx, eng)?)),
        BenchTest::Basic(TestId::Scene) => Ok(Box::new(VkScene::new(ctx, eng)?)),

        BenchTest::Full(FullTestId::AluFp32Trans) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::G1_TRANS_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.01, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g1_fp32_trans_probes(GraphicsApi::Vulkan),
        )?)),
        BenchTest::Full(FullTestId::AluFp32Special) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::G1_SPECIAL_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.01, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g1_fp32_special_probes(),
        )?)),
        BenchTest::Full(FullTestId::CfBranchDiv) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::G2_BRANCH_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.013, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g2_branch_div_probes(),
        )?)),
        BenchTest::Full(FullTestId::CfLoopDynamic) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::G2_LOOP_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [20.0 + (seq % 9) as f32, 0.0, 0.0, 0.0],
            [24.0, 0.0, 0.0, 0.0],
            cpu_ref::g2_loop_dynamic_probes(),
        )?)),
        BenchTest::Full(FullTestId::CfFuncInout) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::G3_FUNC_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.017, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g3_func_inout_probes(),
        )?)),
        BenchTest::Full(FullTestId::CfTernarySelect) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::G3_TERNARY_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.019, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g3_ternary_select_probes(),
        )?)),
        BenchTest::Full(FullTestId::CfPreprocessor) => {
            Err("cf_preprocessor is not applicable on Vulkan (shaders are precompiled to SPIR-V at build time)".into())
        }
        BenchTest::Full(FullTestId::AluIntArith) => Ok(Box::new(VkG4Int::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::AluBitwisePack) => Ok(Box::new(VkSimpleQuad::new(
            ctx,
            eng,
            spv::G4_BITWISE_FRAG,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 64) as f32, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g4_bitwise_pack_probes(),
        )?)),
        BenchTest::Full(FullTestId::MemUboStd140) => Ok(Box::new(VkG5Ubo::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::MemSkinningBones) => Ok(Box::new(VkG5Skin::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::TexMultiSampler) => Ok(Box::new(VkG6Multi::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::TexFormatsSwizzle) => Ok(Box::new(VkG6Formats::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::TexMipmapLod) => Ok(Box::new(VkG6Mipmap::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::RopBlendModes) => Ok(Box::new(VkG7Blend::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::RopStencilScissor) => Ok(Box::new(VkG7Stencil::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::RopDiscardDeriv) => Ok(Box::new(VkG7DiscardDeriv::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::FboMrtBlit) => Ok(Box::new(VkG8MrtBlit::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::FboKeepLoad) => Ok(Box::new(VkG8KeepLoad::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::GeomInstancingId) => Ok(Box::new(VkG9Inst::new(ctx, eng)?)),
        BenchTest::Full(FullTestId::GeomIndexedRestart) => Ok(Box::new(VkG9Restart::new(ctx, eng)?)),
    }
}

fn clear_col_f32(c: [u8; 4]) -> [f32; 4] {
    c.map(|v| v as f32 / 255.0)
}

// ============================================================================
// Reusable Full-Screen Quad Workload (Basic ALU, G1, G2, G3, G4.2)
// ============================================================================

struct VkSimpleQuad {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    per_pass: f64,
    param_fn: fn(u64) -> [f32; 4],
    probe_params: [f32; 4],
    probes: Vec<Probe>,
}

impl VkSimpleQuad {
    fn new(
        ctx: &VkContext,
        eng: &mut VkEngine,
        fs: &'static [u32],
        per_pass: f64,
        param_fn: fn(u64) -> [f32; 4],
        probe_params: [f32; 4],
        probes: Vec<Probe>,
    ) -> Result<Self, String> {
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, fs))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[], &[]);
        Ok(Self { dsl, layout, pipe, ds, per_pass, param_fn, probe_params, probes })
    }
}

impl VkWorkload for VkSimpleQuad {
    fn per_pass(&self) -> f64 {
        self.per_pass
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let p = if probe { self.probe_params } else { (self.param_fn)(seq) };
        let ubo: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        let off = eng.alloc_ubo_f32(&ubo);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        self.probes.clone()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
    }
}

// ============================================================================
// Basic 1: Fill Rate
// ============================================================================

struct VkFill {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    tex: VkTex,
    sampler: VkSampler,
}

impl VkFill {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let mut data = Vec::with_capacity((cpu_ref::FILL_SIZE * cpu_ref::FILL_SIZE * 4) as usize);
        for y in 0..cpu_ref::FILL_SIZE {
            for x in 0..cpu_ref::FILL_SIZE {
                data.extend_from_slice(&cpu_ref::fill_texel(x, y));
            }
        }
        let tex = VkTex::new(
            ctx,
            cpu_ref::FILL_SIZE,
            cpu_ref::FILL_SIZE,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        eng.upload_image_2d(ctx, &tex, 0, 0, cpu_ref::FILL_SIZE, cpu_ref::FILL_SIZE, &data)?;
        let sampler =
            make_sampler(ctx, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0.0)?;
        let dsl = VkEngine::make_dsl(ctx, 1, 1)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let mut desc = PipelineDesc::quad(spv::QUAD_VERT, spv::BASIC_FILL_FRAG);
        desc.blends[0] = VkPipelineColorBlendAttachmentState {
            blendEnable: VK_TRUE,
            srcColorBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_ALL,
        };
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &desc)?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[(1, tex.view)], &[(9, sampler)]);
        Ok(Self { dsl, layout, pipe, ds, tex, sampler })
    }
}

impl VkWorkload for VkFill {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * cpu_ref::FILL_LAYERS as f64 / 1e6
    }
    fn max_chunk(&self) -> u32 {
        32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let size = cpu_ref::FILL_SIZE as f32;
        let t = (seq % 4096) as f32 / 4096.0;
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe { (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe) };
        for l in 0..cpu_ref::FILL_LAYERS {
            let layer = if probe {
                let (ox, oy) = cpu_ref::fill_probe_offsets(l);
                [ox as f32 / size, oy as f32 / size, W as f32 / size, H as f32 / size]
            } else {
                let lf = l as f32;
                [
                    cpu_ref::hash(l * 31 + 1) + t * (1.3 + 0.21 * lf),
                    cpu_ref::hash(l * 17 + 5) - t * (0.7 + 0.17 * lf),
                    1.6 + 0.12 * lf,
                    1.2 + 0.09 * lf,
                ]
            };
            let tint = cpu_ref::fill_layer_tint(l);
            let ubo: [f32; 24] = [
                1.0,
                1.0,
                0.0,
                0.0,
                layer[0],
                layer[1],
                layer[2],
                layer[3],
                tint[0],
                tint[1],
                tint[2],
                cpu_ref::FILL_ALPHA,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let off = eng.alloc_ubo_f32(&ubo);
            unsafe {
                (ctx.vk.cmd_bind_descriptor_sets)(
                    eng.cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    self.layout,
                    0,
                    1,
                    &self.ds,
                    1,
                    &off,
                );
            }
            eng.cmd_draw_unit_quad(ctx);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::fill_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler, std::ptr::null());
        }
        self.tex.destroy(ctx);
    }
}

// ============================================================================
// Basic 3: 3D Instanced Geometry (+ Shared VkRocks)
// ============================================================================

struct VkRocks {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    pos_vb: VkBuf,
    nrm_vb: VkBuf,
    off_vb: VkBuf,
    col_vb: VkBuf,
    ib: VkBuf,
    idx_count: u32,
    instances: Vec<cpu_ref::RockInstance>,
    tris: usize,
}

impl VkRocks {
    fn new(
        ctx: &VkContext,
        eng: &mut VkEngine,
        segs: u32,
        rings: u32,
        instances: Vec<cpu_ref::RockInstance>,
    ) -> Result<Self, String> {
        let (pos, nrm, idx) = cpu_ref::rock_mesh(segs, rings, 7);
        let offsets: Vec<f32> = instances.iter().flat_map(|i| i.0).collect();
        let colors: Vec<f32> = instances.iter().flat_map(|i| i.1).collect();
        let pos_vb = VkBuf::from_slice(ctx, &pos, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let nrm_vb = VkBuf::from_slice(ctx, &nrm, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let off_vb = VkBuf::from_slice(ctx, &offsets, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let col_vb = VkBuf::from_slice(ctx, &colors, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let ib = VkBuf::from_slice(ctx, &idx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;

        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let desc = PipelineDesc {
            vs: spv::ROCK_VERT,
            fs: spv::BASIC_ROCK_FRAG,
            bindings: vec![
                VkVertexInputBindingDescription { binding: 0, stride: 12, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 1, stride: 12, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 2, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_INSTANCE },
                VkVertexInputBindingDescription { binding: 3, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_INSTANCE },
            ],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R32G32B32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 1,
                    format: VK_FORMAT_R32G32B32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 2,
                    binding: 2,
                    format: VK_FORMAT_R32G32B32A32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 3,
                    binding: 3,
                    format: VK_FORMAT_R32G32B32A32_SFLOAT,
                    offset: 0,
                },
            ],
            divisors: Vec::new(),
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart: false,
            cull_mode: VK_CULL_MODE_BACK_BIT,
            front_face: VK_FRONT_FACE_CLOCKWISE,
            depth_test: true,
            depth_write: true,
            depth_op: VK_COMPARE_OP_LESS,
            stencil_test: false,
            stencil_front: VkStencilOpState::default(),
            stencil_back: VkStencilOpState::default(),
            blends: vec![VkPipelineColorBlendAttachmentState::default()],
        };
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &desc)?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[], &[]);
        let tris = idx.len() / 3 * instances.len();
        Ok(Self {
            dsl,
            layout,
            pipe,
            ds,
            pos_vb,
            nrm_vb,
            off_vb,
            col_vb,
            ib,
            idx_count: idx.len() as u32,
            instances,
            tris,
        })
    }

    fn record(&self, ctx: &VkContext, eng: &mut VkEngine, vp: &cpu_ref::Mat4, eye: [f32; 3], angle: f32, fog: f32) {
        let sky = clear_col_f32(cpu_ref::SKY_BG);
        let mut ubo = [0.0f32; 28];
        ubo[0..16].copy_from_slice(vp);
        ubo[16..20].copy_from_slice(&[angle, 0.0, 0.0, 0.0]);
        ubo[20..24].copy_from_slice(&[eye[0], eye[1], eye[2], fog]);
        ubo[24..28].copy_from_slice(&sky);
        let off = eng.alloc_ubo_f32(&ubo);
        let vbs = [self.pos_vb.buf, self.nrm_vb.buf, self.off_vb.buf, self.col_vb.buf];
        let voffs = [0u64; 4];
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 4, vbs.as_ptr(), voffs.as_ptr());
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, self.idx_count, self.instances.len() as u32, 0, 0, 0);
        }
    }

    fn destroy(&self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
        self.pos_vb.destroy(ctx);
        self.nrm_vb.destroy(ctx);
        self.off_vb.destroy(ctx);
        self.col_vb.destroy(ctx);
        self.ib.destroy(ctx);
    }
}

struct VkGeom {
    rocks: VkRocks,
}

impl VkGeom {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        Ok(Self { rocks: VkRocks::new(ctx, eng, 16, 12, cpu_ref::geom_instances())? })
    }
}

impl VkWorkload for VkGeom {
    fn per_pass(&self) -> f64 {
        self.rocks.tris as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let vp = cpu_ref::view_proj_vk(cpu_ref::GEOM_EYE, cpu_ref::GEOM_TARGET, cpu_ref::GEOM_FOV, W as f32 / H as f32);
        let ang = if probe { 0.0 } else { (seq % 720) as f32 * std::f32::consts::TAU / 720.0 };
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::SKY_BG));
        self.rocks.record(ctx, eng, &vp, cpu_ref::GEOM_EYE, ang, 0.0);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::geom_probes(&self.rocks.instances)
    }
    fn destroy(&mut self, ctx: &VkContext) {
        self.rocks.destroy(ctx);
    }
}

// ============================================================================
// Basic 4: 2D Batching (3,584 dynamic verts, 32 scissor regions)
// ============================================================================

struct VkBatch {
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ib: VkBuf,
    scratch: Vec<f32>,
}

impl VkBatch {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::solid_2d())?;
        let mut idx = Vec::with_capacity((cpu_ref::BATCH_QUADS * 6) as usize);
        for q in 0..cpu_ref::BATCH_QUADS as u16 {
            let b = q * 4;
            idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let ib = VkBuf::from_slice(ctx, &idx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        Ok(Self { layout, pipe, ib, scratch: Vec::with_capacity((cpu_ref::BATCH_QUADS * 4 * 7) as usize) })
    }
}

impl VkWorkload for VkBatch {
    fn per_pass(&self) -> f64 {
        (cpu_ref::BATCH_REGIONS * cpu_ref::BATCH_QUADS * 4) as f64 / 1000.0
    }
    fn max_chunk(&self) -> u32 {
        // 3584 verts * 28 bytes = ~100 KiB per pass -> 32 passes fit easily in 4 MiB dyn_vb
        32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let seed = if probe { 0 } else { (seq % 65_536) as u32 };
        let nx = |x: f32| x / W as f32 * 2.0 - 1.0;
        let ny = |y: f32| 1.0 - y / H as f32 * 2.0;
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT16);
        }
        for r in 0..cpu_ref::BATCH_REGIONS {
            let (rx, ry, rw, rh) = cpu_ref::batch_region(r);
            let sc = VkRect2D {
                offset: VkOffset2D { x: rx, y: H - ry - rh },
                extent: VkExtent2D { width: rw as u32, height: rh as u32 },
            };
            self.scratch.clear();
            for q in 0..cpu_ref::BATCH_QUADS {
                let (x, y, w, h, c) = cpu_ref::batch_quad(seed, r, q);
                let [cr, cg, cb] = c.map(|v| v as f32 / 255.0);
                let (x0, y0, x1, y1) = (nx(x), ny(y), nx(x + w), ny(y + h));
                for (px, py) in [(x0, y0), (x0, y1), (x1, y1), (x1, y0)] {
                    self.scratch.extend_from_slice(&[px, py, 0.0, cr, cg, cb, 1.0]);
                }
            }
            let voff = eng.alloc_dyn_verts(&self.scratch);
            unsafe {
                (ctx.vk.cmd_set_scissor)(eng.cmd, 0, 1, &sc);
                (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &eng.dyn_vb.buf, &voff);
                (ctx.vk.cmd_draw_indexed)(eng.cmd, cpu_ref::BATCH_QUADS * 6, 1, 0, 0, 0);
            }
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::batch_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
        }
        self.ib.destroy(ctx);
    }
}

// ============================================================================
// Basic 5: Texture Bandwidth (2× 1024² mipmapped, 4 trilinear samples/px)
// ============================================================================

struct VkTexBw {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    ta: VkTex,
    tb: VkTex,
    sa: VkSampler,
    sb: VkSampler,
}

impl VkTexBw {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let levels = 11u32; // 1024 -> 1
        let mut make_t = |f: fn(u32, u32) -> [u8; 4]| -> Result<VkTex, String> {
            let mut d = Vec::with_capacity((cpu_ref::TEX_SIZE * cpu_ref::TEX_SIZE * 4) as usize);
            for y in 0..cpu_ref::TEX_SIZE {
                for x in 0..cpu_ref::TEX_SIZE {
                    d.extend_from_slice(&f(x, y));
                }
            }
            let t = VkTex::new(
                ctx,
                cpu_ref::TEX_SIZE,
                cpu_ref::TEX_SIZE,
                VK_FORMAT_R8G8B8A8_UNORM,
                levels,
                1,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )?;
            eng.upload_rgba_with_mipmaps(ctx, &t, &d)?;
            Ok(t)
        };
        let ta = make_t(cpu_ref::tex_a_texel)?;
        let tb = make_t(cpu_ref::tex_b_texel)?;
        let sa =
            make_sampler(ctx, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 10.0)?;
        let sb =
            make_sampler(ctx, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 10.0)?;
        let dsl = VkEngine::make_dsl(ctx, 2, 2)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe =
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::BASIC_TEX_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[(1, ta.view), (2, tb.view)], &[(9, sa), (10, sb)]);
        Ok(Self { dsl, layout, pipe, ds, ta, tb, sa, sb })
    }
}

impl VkWorkload for VkTexBw {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * 4.0 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let size = cpu_ref::TEX_SIZE as f32;
        let (scale, off_a, off_b) = if probe {
            let o = |i: usize| [cpu_ref::TEX_PROBE_OFFS[i].0 as f32 / size, cpu_ref::TEX_PROBE_OFFS[i].1 as f32 / size];
            let (sx, sy) = (W as f32 / size, H as f32 / size);
            ([sx, sy, sx, sy], [o(0)[0], o(0)[1], o(1)[0], o(1)[1]], [o(2)[0], o(2)[1], o(3)[0], o(3)[1]])
        } else {
            let t = (seq % 997) as f32;
            let (sx, sy) = (W as f32 * 1.6 / size, H as f32 * 1.6 / size);
            (
                [sx, sy, sx * 1.07, sy * 1.07],
                [t * 0.0137, t * 0.0071, 0.31 + t * 0.0093, 0.62 - t * 0.0057],
                [0.17 - t * 0.0061, 0.44 + t * 0.0113, 0.83 + t * 0.0049, 0.08 + t * 0.0089],
            )
        };
        let ubo: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, scale[0], scale[1], scale[2], scale[3], off_a[0], off_a[1],
            off_a[2], off_a[3], off_b[0], off_b[1], off_b[2], off_b[3], 0.0, 0.0, 0.0, 0.0,
        ];
        let off = eng.alloc_ubo_f32(&ubo);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::tex_bw_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sa, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sb, std::ptr::null());
        }
        self.ta.destroy(ctx);
        self.tb.destroy(ctx);
    }
}

// ============================================================================
// Basic 6: Combined Scene
// ============================================================================

struct VkScene {
    rocks: VkRocks,
    ground_pipe: VkPipeline,
    ground_vb: VkBuf,
    ground_ib: VkBuf,
    solid_layout: VkPipelineLayout,
    add_pipe: VkPipeline,
    alpha_pipe: VkPipeline,
    quads_ib: VkBuf,
    scratch: Vec<f32>,
}

impl VkScene {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let rocks = VkRocks::new(ctx, eng, 14, 10, cpu_ref::scene_instances())?;
        let s = 40.0f32;
        let gpos: [f32; 12] = [-s, 0.0, -s, s, 0.0, -s, s, 0.0, s, -s, 0.0, s];
        let gidx: [u16; 6] = [0, 2, 1, 0, 3, 2];
        let ground_vb = VkBuf::from_slice(ctx, &gpos, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let ground_ib = VkBuf::from_slice(ctx, &gidx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        let gdesc = PipelineDesc {
            vs: spv::GROUND_VERT,
            fs: spv::BASIC_GROUND_FRAG,
            bindings: vec![VkVertexInputBindingDescription {
                binding: 0,
                stride: 12,
                inputRate: VK_VERTEX_INPUT_RATE_VERTEX,
            }],
            attribs: vec![VkVertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: VK_FORMAT_R32G32B32_SFLOAT,
                offset: 0,
            }],
            divisors: Vec::new(),
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart: false,
            cull_mode: VK_CULL_MODE_BACK_BIT,
            front_face: VK_FRONT_FACE_CLOCKWISE,
            depth_test: true,
            depth_write: true,
            depth_op: VK_COMPARE_OP_LESS,
            stencil_test: false,
            stencil_front: VkStencilOpState::default(),
            stencil_back: VkStencilOpState::default(),
            blends: vec![VkPipelineColorBlendAttachmentState::default()],
        };
        let ground_pipe = create_pipeline(ctx, eng.rp_clear, rocks.layout, &gdesc)?;

        let solid_layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let mut ad = PipelineDesc::solid_2d();
        ad.blends[0] = VkPipelineColorBlendAttachmentState {
            blendEnable: VK_TRUE,
            srcColorBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_ALL,
        };
        let add_pipe = create_pipeline(ctx, eng.rp_clear, solid_layout, &ad)?;
        let mut al = PipelineDesc::solid_2d();
        al.blends[0] = VkPipelineColorBlendAttachmentState {
            blendEnable: VK_TRUE,
            srcColorBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_ALL,
        };
        let alpha_pipe = create_pipeline(ctx, eng.rp_clear, solid_layout, &al)?;

        let max_q = (cpu_ref::SCENE_PARTICLES + 20) as u16;
        let mut qidx = Vec::with_capacity(max_q as usize * 6);
        for q in 0..max_q {
            let b = q * 4;
            qidx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let quads_ib = VkBuf::from_slice(ctx, &qidx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        Ok(Self {
            rocks,
            ground_pipe,
            ground_vb,
            ground_ib,
            solid_layout,
            add_pipe,
            alpha_pipe,
            quads_ib,
            scratch: Vec::with_capacity(max_q as usize * 4 * 7),
        })
    }

    fn push_rect(verts: &mut Vec<f32>, x: f32, y_top: f32, rw: f32, rh: f32, c: [f32; 4]) {
        let x0 = x / W as f32 * 2.0 - 1.0;
        let x1 = (x + rw) / W as f32 * 2.0 - 1.0;
        let y0 = 1.0 - y_top / H as f32 * 2.0;
        let y1 = 1.0 - (y_top + rh) / H as f32 * 2.0;
        for (px, py) in [(x0, y0), (x0, y1), (x1, y1), (x1, y0)] {
            verts.extend_from_slice(&[px, py, 0.0, c[0], c[1], c[2], c[3]]);
        }
    }
}

impl VkWorkload for VkScene {
    fn per_pass(&self) -> f64 {
        1.0
    }
    fn max_chunk(&self) -> u32 {
        32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let fseq = if probe { 0 } else { seq };
        let (eye, target) = cpu_ref::scene_camera(fseq);
        let vp = cpu_ref::view_proj_vk(eye, target, cpu_ref::SCENE_FOV, W as f32 / H as f32);
        let sky = clear_col_f32(cpu_ref::SKY_BG);
        let mut gubo = [0.0f32; 28];
        gubo[0..16].copy_from_slice(&vp);
        gubo[20..24].copy_from_slice(&[eye[0], eye[1], eye[2], 1.0]);
        gubo[24..28].copy_from_slice(&sky);
        let goff = eng.alloc_ubo_f32(&gubo);

        eng.begin_ring_pass(ctx, slot, true, sky);
        let zero = 0u64;
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.ground_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.rocks.layout,
                0,
                1,
                &self.rocks.ds,
                1,
                &goff,
            );
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.ground_vb.buf, &zero);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ground_ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 6, 1, 0, 0, 0);
        }
        self.rocks.record(ctx, eng, &vp, eye, (fseq % 720) as f32 * 0.004, 1.0);

        // Sparks (additive)
        self.scratch.clear();
        for n in 0..cpu_ref::SCENE_PARTICLES {
            let speed = 0.6 + 1.4 * cpu_ref::hash3(n, 51, 0);
            let x = (cpu_ref::hash3(n, 52, 0) * 560.0 + fseq as f32 * speed) % 560.0;
            let y = 30.0 + (cpu_ref::hash3(n, 53, 0) * 190.0 + fseq as f32 * 0.35 * speed) % 190.0;
            let s = 3.0 + 4.0 * cpu_ref::hash3(n, 54, 0);
            let g = (170.0 + 70.0 * cpu_ref::hash3(n, 55, 0)) / 255.0;
            let b = (80.0 + 70.0 * cpu_ref::hash3(n, 56, 0)) / 255.0;
            Self::push_rect(&mut self.scratch, x, y, s, s, [1.0, g, b, 150.0 / 255.0]);
        }
        let poff = eng.alloc_dyn_verts(&self.scratch);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.add_pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &eng.dyn_vb.buf, &poff);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.quads_ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, cpu_ref::SCENE_PARTICLES * 6, 1, 0, 0, 0);
        }

        // HUD (alpha blend)
        self.scratch.clear();
        let [pr, pg, pb] = cpu_ref::HUD_PANEL.map(|c| c as f32 / 255.0);
        Self::push_rect(&mut self.scratch, 12.0, H as f32 - 64.0, 220.0, 52.0, [pr, pg, pb, 1.0]);
        Self::push_rect(
            &mut self.scratch,
            24.0,
            H as f32 - 52.0,
            120.0,
            10.0,
            [163.0 / 255.0, 230.0 / 255.0, 53.0 / 255.0, 1.0],
        );
        Self::push_rect(&mut self.scratch, 12.0, 12.0, 150.0, 30.0, [0.0, 0.0, 0.0, 120.0 / 255.0]);
        for b in 0..10u32 {
            let bh = 8.0 + 34.0 * cpu_ref::hash3(b, (fseq / 6) as u32, 61);
            Self::push_rect(
                &mut self.scratch,
                440.0 + b as f32 * 19.0,
                H as f32 - 14.0 - bh,
                14.0,
                bh,
                [34.0 / 255.0, 211.0 / 255.0, 238.0 / 255.0, 200.0 / 255.0],
            );
        }
        let hoff = eng.alloc_dyn_verts(&self.scratch);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.alpha_pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &eng.dyn_vb.buf, &hoff);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 13 * 6, 1, 0, 0, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::scene_probes(&self.rocks.instances)
    }
    fn destroy(&mut self, ctx: &VkContext) {
        self.rocks.destroy(ctx);
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.ground_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.add_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.alpha_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.solid_layout, std::ptr::null());
        }
        self.ground_vb.destroy(ctx);
        self.ground_ib.destroy(ctx);
        self.quads_ib.destroy(ctx);
    }
}

// ============================================================================
// G4.1: 32-bit Int ALU + Flat VS->FS Int Varying
// ============================================================================

struct VkG4Int {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    pos_vb: VkBuf,
    cell_vb: VkBuf,
    ib: VkBuf,
}

impl VkG4Int {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let mut pos = Vec::new();
        let mut cell = Vec::new();
        let mut idx = Vec::new();
        for r in 0..4i32 {
            for c in 0..4i32 {
                let x0 = c as f32 * 0.5 - 1.0;
                let y0 = r as f32 * 0.5 - 1.0;
                let base = (pos.len() / 2) as u16;
                let flat_id = r * 4 + c;
                for (px, py) in [(x0, y0), (x0 + 0.5, y0), (x0 + 0.5, y0 + 0.5), (x0, y0 + 0.5)] {
                    pos.extend_from_slice(&[px, py]);
                    cell.extend_from_slice(&[c, r, flat_id, 0]);
                }
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        let pos_vb = VkBuf::from_slice(ctx, &pos, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let cell_vb = VkBuf::from_slice(ctx, &cell, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let ib = VkBuf::from_slice(ctx, &idx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let desc = PipelineDesc {
            vs: spv::G4_INT_VERT,
            fs: spv::G4_INT_FRAG,
            bindings: vec![
                VkVertexInputBindingDescription { binding: 0, stride: 8, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 1, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
            ],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R32G32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 1,
                    format: VK_FORMAT_R32G32B32A32_SINT,
                    offset: 0,
                },
            ],
            divisors: Vec::new(),
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart: false,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_CLOCKWISE,
            depth_test: false,
            depth_write: false,
            depth_op: VK_COMPARE_OP_LESS,
            stencil_test: false,
            stencil_front: VkStencilOpState::default(),
            stencil_back: VkStencilOpState::default(),
            blends: vec![VkPipelineColorBlendAttachmentState::default()],
        };
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &desc)?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[], &[]);
        Ok(Self { dsl, layout, pipe, ds, pos_vb, cell_vb, ib })
    }
}

impl VkWorkload for VkG4Int {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let seed = if probe { 0.0 } else { (seq % 64) as f32 };
        let ubo: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, seed, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let off = eng.alloc_ubo_f32(&ubo);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        let vbs = [self.pos_vb.buf, self.cell_vb.buf];
        let voffs = [0u64, 0];
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 2, vbs.as_ptr(), voffs.as_ptr());
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 16 * 6, 1, 0, 0, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g4_int_arith_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
        self.pos_vb.destroy(ctx);
        self.cell_vb.destroy(ctx);
        self.ib.destroy(ctx);
    }
}

// ============================================================================
// G5.1: 4 KiB std140 UBO Dynamic Indexing
// ============================================================================

struct VkG5Ubo {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
}

impl VkG5Ubo {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::G5_UBO_VERT, spv::G5_UBO_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 4096, &[], &[]);
        Ok(Self { dsl, layout, pipe, ds })
    }
}

impl VkWorkload for VkG5Ubo {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let data = cpu_ref::g5_ubo_buffer(if probe { 0 } else { (seq % 16) as u32 });
        let off = eng.alloc_ubo_f32(&data);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g5_ubo_probes(GraphicsApi::Vulkan)
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
    }
}

// ============================================================================
// G5.2: 64-Bone 4-Weight Skinning (8,000 skinned triangles + depth)
// ============================================================================

struct VkG5Skin {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    vbs: Vec<VkBuf>,
    ib: VkBuf,
    idx_count: u32,
}

impl VkG5Skin {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let mesh = cpu_ref::build_skin_mesh(64);
        let vbs = vec![
            VkBuf::from_slice(ctx, &mesh.pos, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &mesh.nrm, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &mesh.bone_idx, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &mesh.bone_w, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &mesh.color, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
        ];
        let ib = VkBuf::from_slice(ctx, &mesh.indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let desc = PipelineDesc {
            vs: spv::G5_SKIN_VERT,
            fs: spv::G5_SKIN_FRAG,
            bindings: vec![
                VkVertexInputBindingDescription { binding: 0, stride: 12, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 1, stride: 12, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 2, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 3, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 4, stride: 12, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
            ],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R32G32B32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 1,
                    format: VK_FORMAT_R32G32B32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 2,
                    binding: 2,
                    format: VK_FORMAT_R32G32B32A32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 3,
                    binding: 3,
                    format: VK_FORMAT_R32G32B32A32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 4,
                    binding: 4,
                    format: VK_FORMAT_R32G32B32_SFLOAT,
                    offset: 0,
                },
            ],
            divisors: Vec::new(),
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart: false,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_CLOCKWISE,
            depth_test: true,
            depth_write: true,
            depth_op: VK_COMPARE_OP_LESS,
            stencil_test: false,
            stencil_front: VkStencilOpState::default(),
            stencil_back: VkStencilOpState::default(),
            blends: vec![VkPipelineColorBlendAttachmentState::default()],
        };
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &desc)?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 4096, &[], &[]);
        Ok(Self { dsl, layout, pipe, ds, vbs, ib, idx_count: mesh.indices.len() as u32 })
    }
}

impl VkWorkload for VkG5Skin {
    fn per_pass(&self) -> f64 {
        (self.idx_count / 3) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let mats = cpu_ref::skin_bones(64, if probe { 0.0 } else { (seq % 256) as f32 * 0.04 });
        let flat: Vec<f32> = mats.iter().flat_map(|m| *m).collect();
        let off = eng.alloc_ubo_f32(&flat);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::SKY_BG));
        let vbs: Vec<VkBuffer> = self.vbs.iter().map(|b| b.buf).collect();
        let voffs = [0u64; 5];
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 5, vbs.as_ptr(), voffs.as_ptr());
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, self.idx_count, 1, 0, 0, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g5_skinning_probes(64)
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
        for b in &self.vbs {
            b.destroy(ctx);
        }
        self.ib.destroy(ctx);
    }
}

// ============================================================================
// G6.1: 8-Unit Multi-Sampler + NPOT Wrap Modes
// ============================================================================

struct VkG6Multi {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    texs: Vec<VkTex>,
    samps: Vec<VkSampler>,
}

impl VkG6Multi {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let mut texs = Vec::with_capacity(8);
        let mut samps = Vec::with_capacity(8);
        for u in 0..8u32 {
            let (tw, th, wrap) = match u {
                0 | 1 => (cpu_ref::MULTI_POT, cpu_ref::MULTI_POT, VK_SAMPLER_ADDRESS_MODE_REPEAT),
                2 | 3 => (cpu_ref::MULTI_POT, cpu_ref::MULTI_POT, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT),
                4 | 5 => (cpu_ref::MULTI_POT, cpu_ref::MULTI_POT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE),
                _ => (cpu_ref::MULTI_NPOT_W, cpu_ref::MULTI_NPOT_H, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE),
            };
            let mut data = Vec::with_capacity((tw * th * 4) as usize);
            for y in 0..th {
                for x in 0..tw {
                    data.extend_from_slice(&cpu_ref::multi_sampler_texel(u, x, y));
                }
            }
            let t = VkTex::new(
                ctx,
                tw,
                th,
                VK_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )?;
            eng.upload_image_2d(ctx, &t, 0, 0, tw, th, &data)?;
            texs.push(t);
            samps.push(make_sampler(ctx, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, wrap, 0.0)?);
        }
        let dsl = VkEngine::make_dsl(ctx, 8, 8)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G6_MULTI_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        let imgs: Vec<(u32, VkImageView)> = (0..8).map(|i| (1 + i as u32, texs[i].view)).collect();
        let sms: Vec<(u32, VkSampler)> = (0..8).map(|i| (9 + i as u32, samps[i])).collect();
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &imgs, &sms);
        Ok(Self { dsl, layout, pipe, ds, texs, samps })
    }
}

impl VkWorkload for VkG6Multi {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * 8.0 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let ph = if probe { 0.0 } else { (seq % 256) as f32 * 0.015 };
        let ubo: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, ph, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let off = eng.alloc_ubo_f32(&ubo);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g6_multi_sampler_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            for &s in &self.samps {
                (ctx.vk.destroy_sampler)(ctx.device, s, std::ptr::null());
            }
        }
        for t in &self.texs {
            t.destroy(ctx);
        }
    }
}

// ============================================================================
// G6.2: Multi Formats (R8/RG8/RGBA8/SRGB/RGBA16F) + Hardware Swizzle
// ============================================================================

struct VkG6Formats {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    texs: Vec<VkTex>,
    sampler: VkSampler,
}

impl VkG6Formats {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let s = cpu_ref::FMT_SIZE;
        let mut texs = Vec::with_capacity(5);
        // 0: R8 with R001 swizzle
        let mut d0 = Vec::with_capacity((s * s) as usize);
        for y in 0..s {
            for x in 0..s {
                d0.push(cpu_ref::fmt_r8_texel(x, y));
            }
        }
        let t0 = VkTex::new(
            ctx,
            s,
            s,
            VK_FORMAT_R8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VkComponentMapping {
                r: VK_COMPONENT_SWIZZLE_R,
                g: VK_COMPONENT_SWIZZLE_ZERO,
                b: VK_COMPONENT_SWIZZLE_ZERO,
                a: VK_COMPONENT_SWIZZLE_ONE,
            },
        )?;
        eng.upload_image_2d(ctx, &t0, 0, 0, s, s, &d0)?;
        texs.push(t0);

        // 1: RG8 with GR01 swizzle
        let mut d1 = Vec::with_capacity((s * s * 2) as usize);
        for y in 0..s {
            for x in 0..s {
                d1.extend_from_slice(&cpu_ref::fmt_rg8_texel(x, y));
            }
        }
        let t1 = VkTex::new(
            ctx,
            s,
            s,
            VK_FORMAT_R8G8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VkComponentMapping {
                r: VK_COMPONENT_SWIZZLE_G,
                g: VK_COMPONENT_SWIZZLE_R,
                b: VK_COMPONENT_SWIZZLE_ZERO,
                a: VK_COMPONENT_SWIZZLE_ONE,
            },
        )?;
        eng.upload_image_2d(ctx, &t1, 0, 0, s, s, &d1)?;
        texs.push(t1);

        // 2: RGBA8 with BGRA swizzle
        let mut d2 = Vec::with_capacity((s * s * 4) as usize);
        for y in 0..s {
            for x in 0..s {
                d2.extend_from_slice(&cpu_ref::fmt_rgba8_texel(x, y));
            }
        }
        let t2 = VkTex::new(
            ctx,
            s,
            s,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VkComponentMapping {
                r: VK_COMPONENT_SWIZZLE_B,
                g: VK_COMPONENT_SWIZZLE_G,
                b: VK_COMPONENT_SWIZZLE_R,
                a: VK_COMPONENT_SWIZZLE_A,
            },
        )?;
        eng.upload_image_2d(ctx, &t2, 0, 0, s, s, &d2)?;
        texs.push(t2);

        // 3: SRGB8_ALPHA8
        let mut d3 = Vec::with_capacity((s * s * 4) as usize);
        for y in 0..s {
            for x in 0..s {
                d3.extend_from_slice(&cpu_ref::fmt_srgb_texel(x, y));
            }
        }
        let t3 = VkTex::new(
            ctx,
            s,
            s,
            VK_FORMAT_R8G8B8A8_SRGB,
            1,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        eng.upload_image_2d(ctx, &t3, 0, 0, s, s, &d3)?;
        texs.push(t3);

        // 4: RGBA16F HDR
        let mut d4 = Vec::with_capacity((s * s * 8) as usize);
        for y in 0..s {
            for x in 0..s {
                for c in cpu_ref::fmt_rgba16f_texel(x, y) {
                    d4.extend_from_slice(&cpu_ref::f32_to_f16(c).to_le_bytes());
                }
            }
        }
        let t4 = VkTex::new(
            ctx,
            s,
            s,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            1,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        eng.upload_image_2d(ctx, &t4, 0, 0, s, s, &d4)?;
        texs.push(t4);

        let sampler = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let dsl = VkEngine::make_dsl(ctx, 5, 1)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe =
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G6_FORMATS_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        let imgs: Vec<(u32, VkImageView)> = (0..5).map(|i| (1 + i as u32, texs[i].view)).collect();
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &imgs, &[(9, sampler)]);
        Ok(Self { dsl, layout, pipe, ds, texs, sampler })
    }
}

impl VkWorkload for VkG6Formats {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let ph = if probe { 0.0 } else { (seq % 256) as f32 * 0.01 };
        let ubo: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, ph, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let off = eng.alloc_ubo_f32(&ubo);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g6_formats_swizzle_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler, std::ptr::null());
        }
        for t in &self.texs {
            t.destroy(ctx);
        }
    }
}

// ============================================================================
// G6.3: Mipmap LOD/Grad + 2D Array + Cubemap + texelFetch
// ============================================================================

struct VkG6Mipmap {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    tex_mip: VkTex,
    tex_arr: VkTex,
    tex_cube: VkTex,
    samps: [VkSampler; 3],
}

impl VkG6Mipmap {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let tex_mip = VkTex::new(
            ctx,
            32,
            32,
            VK_FORMAT_R8G8B8A8_UNORM,
            6,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        for lvl in 0..6u32 {
            let sz = (32u32 >> lvl).max(1);
            let col = cpu_ref::MIP_LEVEL_COLORS[(lvl as usize).min(4)];
            let mut d = Vec::with_capacity((sz * sz * 4) as usize);
            for _ in 0..(sz * sz) {
                d.extend_from_slice(&col);
            }
            eng.upload_image_2d(ctx, &tex_mip, lvl, 0, sz, sz, &d)?;
        }

        let tex_arr = VkTex::new(
            ctx,
            16,
            16,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            4,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        for layer in 0..4u32 {
            let col = cpu_ref::ARRAY_LAYER_COLORS[layer as usize];
            let mut d = Vec::with_capacity(16 * 16 * 4);
            for _ in 0..(16 * 16) {
                d.extend_from_slice(&col);
            }
            eng.upload_image_2d(ctx, &tex_arr, 0, layer, 16, 16, &d)?;
        }

        let tex_cube = VkTex::new(
            ctx,
            16,
            16,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            6,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            VK_IMAGE_VIEW_TYPE_CUBE,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        for face in 0..6u32 {
            let col = cpu_ref::CUBE_FACE_COLORS[face as usize];
            let mut d = Vec::with_capacity(16 * 16 * 4);
            for _ in 0..(16 * 16) {
                d.extend_from_slice(&col);
            }
            eng.upload_image_2d(ctx, &tex_cube, 0, face, 16, 16, &d)?;
        }

        let s_mip =
            make_sampler(ctx, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 5.0)?;
        let s_arr = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let s_cube = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;

        let dsl = VkEngine::make_dsl(ctx, 3, 3)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe =
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G6_MIPMAP_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(
            ctx,
            ds,
            eng.ubo_ring.buf,
            256,
            &[(1, tex_mip.view), (2, tex_arr.view), (3, tex_cube.view)],
            &[(9, s_mip), (10, s_arr), (11, s_cube)],
        );
        Ok(Self { dsl, layout, pipe, ds, tex_mip, tex_arr, tex_cube, samps: [s_mip, s_arr, s_cube] })
    }
}

impl VkWorkload for VkG6Mipmap {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let ph = if probe { 0.0 } else { (seq % 256) as f32 * 0.02 };
        let ubo: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, ph, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let off = eng.alloc_ubo_f32(&ubo);
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g6_mipmap_lod_probes(GraphicsApi::Vulkan)
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            for &s in &self.samps {
                (ctx.vk.destroy_sampler)(ctx.device, s, std::ptr::null());
            }
        }
        self.tex_mip.destroy(ctx);
        self.tex_arr.destroy(ctx);
        self.tex_cube.destroy(ctx);
    }
}

// ============================================================================
// G7.1: Blend Equations, Separate RGB/A Blend & ColorMask
// ============================================================================

struct VkG7Blend {
    layout: VkPipelineLayout,
    pipes: Vec<VkPipeline>, // 12 cell pipelines + 1 DST_ALPHA resolve pipeline
    ib: VkBuf,
}

impl VkG7Blend {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let mk = |b: VkPipelineColorBlendAttachmentState| -> Result<VkPipeline, String> {
            let mut d = PipelineDesc::solid_2d();
            d.blends[0] = b;
            create_pipeline(ctx, eng.rp_clear, layout, &d)
        };
        let bs = |en, sc, dc, cop, sa, da, aop, mask| VkPipelineColorBlendAttachmentState {
            blendEnable: if en { VK_TRUE } else { VK_FALSE },
            srcColorBlendFactor: sc,
            dstColorBlendFactor: dc,
            colorBlendOp: cop,
            srcAlphaBlendFactor: sa,
            dstAlphaBlendFactor: da,
            alphaBlendOp: aop,
            colorWriteMask: mask,
        };
        let specs = [
            bs(
                true,
                VK_BLEND_FACTOR_SRC_ALPHA,
                VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                true,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                true,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_OP_SUBTRACT,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                true,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_OP_REVERSE_SUBTRACT,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                true,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_OP_MIN,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                true,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_OP_MAX,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                true,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_OP_REVERSE_SUBTRACT,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                true,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
            bs(
                false,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_A_BIT,
            ),
            bs(
                false,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_A_BIT,
            ),
            bs(
                false,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            ),
            bs(
                false,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_A_BIT,
            ),
            // 12: DST_ALPHA resolve for cells 6 & 7
            bs(
                true,
                VK_BLEND_FACTOR_DST_ALPHA,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_BLEND_FACTOR_ONE,
                VK_BLEND_FACTOR_ZERO,
                VK_BLEND_OP_ADD,
                VK_COLOR_COMPONENT_ALL,
            ),
        ];
        let mut pipes = Vec::with_capacity(specs.len());
        for s in specs {
            pipes.push(mk(s)?);
        }
        let ib = VkBuf::from_slice(ctx, &[0u16, 1, 2, 0, 2, 3], VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        Ok(Self { layout, pipes, ib })
    }

    fn draw_cell(ctx: &VkContext, eng: &mut VkEngine, ib: VkBuffer, pipe: VkPipeline, cell: usize, col: [f32; 4]) {
        let c = (cell % 4) as f32;
        let r = (cell / 4) as f32;
        let x0 = c * 0.5 - 1.0;
        let x1 = x0 + 0.5;
        let y0 = r * (2.0 / 3.0) - 1.0;
        let y1 = y0 + (2.0 / 3.0);
        let verts: [f32; 28] = [
            x0, y0, 0.0, col[0], col[1], col[2], col[3], x1, y0, 0.0, col[0], col[1], col[2], col[3], x1, y1, 0.0,
            col[0], col[1], col[2], col[3], x0, y1, 0.0, col[0], col[1], col[2], col[3],
        ];
        let off = eng.alloc_dyn_verts(&verts);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &eng.dyn_vb.buf, &off);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, ib, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 6, 1, 0, 0, 0);
        }
    }
}

impl VkWorkload for VkG7Blend {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let jit = if probe { 0.0 } else { (seq % 32) as f32 * 0.004 };
        let src = [
            (cpu_ref::BLEND_SRC[0] as f32 / 255.0 + jit).clamp(0.0, 1.0),
            cpu_ref::BLEND_SRC[1] as f32 / 255.0,
            cpu_ref::BLEND_SRC[2] as f32 / 255.0,
            cpu_ref::BLEND_SRC[3] as f32 / 255.0,
        ];
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::BLEND_BG));
        for cell in 0..12 {
            Self::draw_cell(ctx, eng, self.ib.buf, self.pipes[cell], cell, src);
            if cell == 6 {
                Self::draw_cell(ctx, eng, self.ib.buf, self.pipes[12], cell, [1.0, 1.0, 1.0, 1.0]);
            } else if cell == 7 {
                Self::draw_cell(ctx, eng, self.ib.buf, self.pipes[12], cell, [0.6, 0.8, 0.4, 1.0]);
            }
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g7_blend_modes_probes(GraphicsApi::Vulkan)
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            for &p in &self.pipes {
                (ctx.vk.destroy_pipeline)(ctx.device, p, std::ptr::null());
            }
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
        }
        self.ib.destroy(ctx);
    }
}

// ============================================================================
// G7.2: Two-Sided Stencil (REPLACE / INCR / INVERT) + 16 Scissor Regions
// ============================================================================

struct VkG7Stencil {
    layout: VkPipelineLayout,
    w_rep1: VkPipeline,
    w_incr: VkPipeline,
    w_inv: VkPipeline,
    w_twoside: VkPipeline,
    r_eq: [VkPipeline; 4], // refs: 1, 2, 0xFE, 3
    ib_ccw: VkBuf,
    ib_cw: VkBuf,
}

impl VkG7Stencil {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let st_op = |pass_op, cmp_op, wmask, rval| VkStencilOpState {
            failOp: VK_STENCIL_OP_KEEP,
            passOp: pass_op,
            depthFailOp: VK_STENCIL_OP_KEEP,
            compareOp: cmp_op,
            compareMask: 0xFF,
            writeMask: wmask,
            reference: rval,
        };
        let mk = |front, back, color_mask| -> Result<VkPipeline, String> {
            let mut d = PipelineDesc::solid_2d();
            d.depth_test = true;
            d.depth_write = true;
            d.depth_op = VK_COMPARE_OP_LESS_OR_EQUAL;
            d.stencil_test = true;
            d.stencil_front = front;
            d.stencil_back = back;
            d.blends[0].colorWriteMask = color_mask;
            create_pipeline(ctx, eng.rp_clear, layout, &d)
        };
        let rep1 = st_op(VK_STENCIL_OP_REPLACE, VK_COMPARE_OP_ALWAYS, 0xFF, 1);
        let incr = st_op(VK_STENCIL_OP_INCREMENT_AND_CLAMP, VK_COMPARE_OP_ALWAYS, 0xFF, 1);
        let inv = st_op(VK_STENCIL_OP_INVERT, VK_COMPARE_OP_ALWAYS, 0xFF, 1);
        let rep3 = st_op(VK_STENCIL_OP_REPLACE, VK_COMPARE_OP_ALWAYS, 0xFF, 3);
        let w_rep1 = mk(rep1, rep1, 0)?;
        let w_incr = mk(incr, incr, 0)?;
        let w_inv = mk(inv, inv, 0)?;
        let w_twoside = mk(rep1, rep3, 0)?;
        let r_eq = [
            mk(
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 1),
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 1),
                VK_COLOR_COMPONENT_ALL,
            )?,
            mk(
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 2),
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 2),
                VK_COLOR_COMPONENT_ALL,
            )?,
            mk(
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 0xFE),
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 0xFE),
                VK_COLOR_COMPONENT_ALL,
            )?,
            mk(
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 3),
                st_op(VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0, 3),
                VK_COLOR_COMPONENT_ALL,
            )?,
        ];
        let ib_ccw = VkBuf::from_slice(ctx, &[0u16, 1, 2, 0, 2, 3], VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        let ib_cw = VkBuf::from_slice(ctx, &[0u16, 2, 1, 0, 3, 2], VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        Ok(Self { layout, w_rep1, w_incr, w_inv, w_twoside, r_eq, ib_ccw, ib_cw })
    }

    fn draw_q(
        ctx: &VkContext,
        eng: &mut VkEngine,
        ib: VkBuffer,
        pipe: VkPipeline,
        nx0: f32,
        ny0: f32,
        nx1: f32,
        ny1: f32,
        col: [f32; 4],
    ) {
        let verts: [f32; 28] = [
            nx0, ny0, 0.5, col[0], col[1], col[2], col[3], nx1, ny0, 0.5, col[0], col[1], col[2], col[3], nx1, ny1,
            0.5, col[0], col[1], col[2], col[3], nx0, ny1, 0.5, col[0], col[1], col[2], col[3],
        ];
        let off = eng.alloc_dyn_verts(&verts);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &eng.dyn_vb.buf, &off);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, ib, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 6, 1, 0, 0, 0);
        }
    }
}

impl VkWorkload for VkG7Stencil {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn max_chunk(&self) -> u32 {
        32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let jit = if probe { 0.0 } else { (seq % 32) as f32 * 0.002 };
        let to_f = |rgb: [u8; 3]| [rgb[0] as f32 / 255.0 + jit, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0, 1.0];
        let cols = [
            to_f(cpu_ref::STENCIL_C_REF1),
            to_f(cpu_ref::STENCIL_C_REF2),
            to_f(cpu_ref::STENCIL_C_INV),
            to_f(cpu_ref::STENCIL_C_BACK),
        ];
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        for r in 0..4i32 {
            for c in 0..4i32 {
                let x0 = c * 160;
                let y0 = r * 120;
                let sc = VkRect2D {
                    offset: VkOffset2D { x: x0 + 10, y: y0 + 10 },
                    extent: VkExtent2D { width: 140, height: 100 },
                };
                unsafe { (ctx.vk.cmd_set_scissor)(eng.cmd, 0, 1, &sc) };
                let nx0 = x0 as f32 / W as f32 * 2.0 - 1.0;
                let nx1 = (x0 + 160) as f32 / W as f32 * 2.0 - 1.0;
                let ny0 = y0 as f32 / H as f32 * 2.0 - 1.0;
                let ny1 = (y0 + 120) as f32 / H as f32 * 2.0 - 1.0;
                match r {
                    0 => Self::draw_q(ctx, eng, self.ib_ccw.buf, self.w_rep1, nx0, ny0, nx1, ny1, [1.0; 4]),
                    1 => {
                        Self::draw_q(ctx, eng, self.ib_ccw.buf, self.w_rep1, nx0, ny0, nx1, ny1, [1.0; 4]);
                        Self::draw_q(ctx, eng, self.ib_ccw.buf, self.w_incr, nx0, ny0, nx1, ny1, [1.0; 4]);
                    }
                    2 => {
                        Self::draw_q(ctx, eng, self.ib_ccw.buf, self.w_rep1, nx0, ny0, nx1, ny1, [1.0; 4]);
                        Self::draw_q(ctx, eng, self.ib_ccw.buf, self.w_inv, nx0, ny0, nx1, ny1, [1.0; 4]);
                    }
                    _ => {
                        Self::draw_q(ctx, eng, self.ib_cw.buf, self.w_twoside, nx0, ny0, nx1, ny1, [1.0; 4]);
                    }
                }
                Self::draw_q(ctx, eng, self.ib_ccw.buf, self.r_eq[r as usize], nx0, ny0, nx1, ny1, cols[r as usize]);
            }
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g7_stencil_scissor_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            for p in [
                self.w_rep1,
                self.w_incr,
                self.w_inv,
                self.w_twoside,
                self.r_eq[0],
                self.r_eq[1],
                self.r_eq[2],
                self.r_eq[3],
            ] {
                (ctx.vk.destroy_pipeline)(ctx.device, p, std::ptr::null());
            }
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
        }
        self.ib_ccw.destroy(ctx);
        self.ib_cw.destroy(ctx);
    }
}

// ============================================================================
// G7.3: Discard + Early-Z Safety + dFdx/dFdy/fwidth
// ============================================================================

struct VkG7DiscardDeriv {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    solid_layout: VkPipelineLayout,
    disc_pipe: VkPipeline,
    bg_pipe: VkPipeline,
    deriv_pipe: VkPipeline,
    ds: VkDescriptorSet,
    bg_vb: VkBuf,
}

impl VkG7DiscardDeriv {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let solid_layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let mut dd = PipelineDesc::quad(spv::QUAD_VERT, spv::G7_DISCARD_FRAG);
        dd.depth_test = true;
        dd.depth_write = true;
        dd.depth_op = VK_COMPARE_OP_LESS;
        let disc_pipe = create_pipeline(ctx, eng.rp_clear, layout, &dd)?;

        let mut bd = PipelineDesc::solid_2d();
        bd.depth_test = true;
        bd.depth_write = true;
        bd.depth_op = VK_COMPARE_OP_LESS;
        let bg_pipe = create_pipeline(ctx, eng.rp_clear, solid_layout, &bd)?;

        let deriv_pipe =
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G7_DERIV_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[], &[]);

        let [r, g, b] = cpu_ref::DISCARD_BG.map(|v| v as f32 / 255.0);
        // Vulkan depth = 0.7 (behind cutout depth 0.2)
        let verts: [f32; 28] = [
            -1.0, -1.0, 0.7, r, g, b, 1.0, 0.0, -1.0, 0.7, r, g, b, 1.0, 0.0, 1.0, 0.7, r, g, b, 1.0, -1.0, 1.0, 0.7,
            r, g, b, 1.0,
        ];
        let bg_vb = VkBuf::from_slice(ctx, &verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        Ok(Self { dsl, layout, solid_layout, disc_pipe, bg_pipe, deriv_pipe, ds, bg_vb })
    }
}

impl VkWorkload for VkG7DiscardDeriv {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let ph = if probe { 0.0 } else { (seq % 64) as f32 * 4.0 };
        let ubo_disc: [f32; 24] = [
            0.5, 1.0, -0.5, 0.0, 0.0, 0.0, 1.0, 1.0, ph, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.2, // z = 0.2 (front cutout)
        ];
        let ubo_deriv: [f32; 24] = [
            0.5,
            1.0,
            0.5,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            ph * 0.1,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let off_disc = eng.alloc_ubo_f32(&ubo_disc);
        let off_deriv = eng.alloc_ubo_f32(&ubo_deriv);
        let zero = 0u64;
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.disc_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off_disc,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.bg_pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.bg_vb.buf, &zero);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, eng.quad_ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 6, 1, 0, 0, 0);

            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.deriv_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off_deriv,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g7_discard_deriv_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.disc_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.bg_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.deriv_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.solid_layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
        self.bg_vb.destroy(ctx);
    }
}

// ============================================================================
// G8.1: 4-MRT (3×RGBA8 + 1×RG16F) Resolve + vkCmdBlitImage 2× Scale
// ============================================================================

struct VkG8MrtBlit {
    mrt_rp: VkRenderPass,
    mrt_fb: VkFramebuffer,
    mrt_texs: Vec<VkTex>,
    res_rp: VkRenderPass,
    res_fb: VkFramebuffer,
    res_tex: VkTex,
    w_dsl: VkDescriptorSetLayout,
    w_layout: VkPipelineLayout,
    w_pipe: VkPipeline,
    w_ds: VkDescriptorSet,
    r_dsl: VkDescriptorSetLayout,
    r_layout: VkPipelineLayout,
    r_pipe: VkPipeline,
    r_ds: VkDescriptorSet,
    sampler: VkSampler,
}

impl VkG8MrtBlit {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let vk = &ctx.vk;
        let (mw, mh) = ((W / 2) as u32, (H / 2) as u32);
        let mut mrt_texs = Vec::with_capacity(4);
        let fmts = [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, ctx.mrt_rg16f_format];
        for &fmt in &fmts {
            mrt_texs.push(VkTex::new(
                ctx,
                mw,
                mh,
                fmt,
                1,
                1,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )?);
        }
        let att_descs: Vec<VkAttachmentDescription> = fmts
            .iter()
            .map(|&fmt| VkAttachmentDescription {
                flags: 0,
                format: fmt,
                samples: VK_SAMPLE_COUNT_1_BIT,
                loadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                storeOp: VK_ATTACHMENT_STORE_OP_STORE,
                stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                finalLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            })
            .collect();
        let refs: Vec<VkAttachmentReference> = (0..4)
            .map(|i| VkAttachmentReference { attachment: i, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL })
            .collect();
        let sub = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: std::ptr::null(),
            colorAttachmentCount: 4,
            pColorAttachments: refs.as_ptr(),
            pResolveAttachments: std::ptr::null(),
            pDepthStencilAttachment: std::ptr::null(),
            preserveAttachmentCount: 0,
            pPreserveAttachments: std::ptr::null(),
        };
        let rpci = VkRenderPassCreateInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            attachmentCount: 4,
            pAttachments: att_descs.as_ptr(),
            subpassCount: 1,
            pSubpasses: &sub,
            dependencyCount: 0,
            pDependencies: std::ptr::null(),
        };
        let mut mrt_rp = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_render_pass)(ctx.device, &rpci, std::ptr::null(), &mut mrt_rp) };
        if r != VK_SUCCESS {
            return Err(format!("MRT vkCreateRenderPass failed: {}", vk_result_name(r)));
        }
        let views: Vec<VkImageView> = mrt_texs.iter().map(|t| t.view).collect();
        let fbci = VkFramebufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderPass: mrt_rp,
            attachmentCount: 4,
            pAttachments: views.as_ptr(),
            width: mw,
            height: mh,
            layers: 1,
        };
        let mut mrt_fb = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), &mut mrt_fb) };
        if r != VK_SUCCESS {
            return Err(format!("MRT vkCreateFramebuffer failed: {}", vk_result_name(r)));
        }

        // Resolve renderpass & image (320×240 RGBA8, TRANSFER_SRC for vkCmdBlitImage)
        let res_tex = VkTex::new(
            ctx,
            mw,
            mh,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        let res_att = VkAttachmentDescription {
            flags: 0,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        };
        let rref = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let rsub = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: std::ptr::null(),
            colorAttachmentCount: 1,
            pColorAttachments: &rref,
            pResolveAttachments: std::ptr::null(),
            pDepthStencilAttachment: std::ptr::null(),
            preserveAttachmentCount: 0,
            pPreserveAttachments: std::ptr::null(),
        };
        let rrpci = VkRenderPassCreateInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            attachmentCount: 1,
            pAttachments: &res_att,
            subpassCount: 1,
            pSubpasses: &rsub,
            dependencyCount: 0,
            pDependencies: std::ptr::null(),
        };
        let mut res_rp = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_render_pass)(ctx.device, &rrpci, std::ptr::null(), &mut res_rp) };
        if r != VK_SUCCESS {
            return Err(format!("MRT resolve renderpass failed: {}", vk_result_name(r)));
        }
        let rfbci = VkFramebufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderPass: res_rp,
            attachmentCount: 1,
            pAttachments: &res_tex.view,
            width: mw,
            height: mh,
            layers: 1,
        };
        let mut res_fb = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_framebuffer)(ctx.device, &rfbci, std::ptr::null(), &mut res_fb) };
        if r != VK_SUCCESS {
            return Err(format!("MRT resolve framebuffer failed: {}", vk_result_name(r)));
        }

        let w_dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let w_layout = VkEngine::make_pipe_layout(ctx, w_dsl)?;
        let mut wd = PipelineDesc::quad(spv::QUAD_VERT, spv::G8_MRT_WRITE_FRAG);
        wd.blends = vec![VkPipelineColorBlendAttachmentState::default(); 4];
        let w_pipe = create_pipeline(ctx, mrt_rp, w_layout, &wd)?;
        let w_ds = VkEngine::alloc_ds(ctx, eng.desc_pool, w_dsl)?;
        VkEngine::write_ds(ctx, w_ds, eng.ubo_ring.buf, 256, &[], &[]);

        let sampler = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let r_dsl = VkEngine::make_dsl(ctx, 4, 1)?;
        let r_layout = VkEngine::make_pipe_layout(ctx, r_dsl)?;
        let r_pipe =
            create_pipeline(ctx, res_rp, r_layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G8_MRT_RESOLVE_FRAG))?;
        let r_ds = VkEngine::alloc_ds(ctx, eng.desc_pool, r_dsl)?;
        let imgs: Vec<(u32, VkImageView)> = (0..4).map(|i| (1 + i as u32, mrt_texs[i].view)).collect();
        VkEngine::write_ds(ctx, r_ds, eng.ubo_ring.buf, 256, &imgs, &[(9, sampler)]);

        Ok(Self {
            mrt_rp,
            mrt_fb,
            mrt_texs,
            res_rp,
            res_fb,
            res_tex,
            w_dsl,
            w_layout,
            w_pipe,
            w_ds,
            r_dsl,
            r_layout,
            r_pipe,
            r_ds,
            sampler,
        })
    }
}

impl VkWorkload for VkG8MrtBlit {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let ph = if probe { 0.0 } else { (seq % 256) as f32 * 0.013 };
        let ubo: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, ph, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let off = eng.alloc_ubo_f32(&ubo);
        let (mw, mh) = (W / 2, H / 2);

        // Pass 1: 4-MRT write
        let rpbi1 = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.mrt_rp,
            framebuffer: self.mrt_fb,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: mw as u32, height: mh as u32 },
            },
            clearValueCount: 0,
            pClearValues: std::ptr::null(),
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi1, VK_SUBPASS_CONTENTS_INLINE) };
        eng.set_full_viewport_scissor(ctx, mw, mh);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.w_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.w_layout,
                0,
                1,
                &self.w_ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };

        // Barrier MRT writes -> Fragment shader reads
        for t in &self.mrt_texs {
            cmd_barrier_image(
                ctx,
                eng.cmd,
                t.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
            );
        }

        // Pass 2: Resolve 4 MRTs to 320×240
        let rpbi2 = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.res_rp,
            framebuffer: self.res_fb,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: mw as u32, height: mh as u32 },
            },
            clearValueCount: 0,
            pClearValues: std::ptr::null(),
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi2, VK_SUBPASS_CONTENTS_INLINE) };
        eng.set_full_viewport_scissor(ctx, mw, mh);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.r_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.r_layout,
                0,
                1,
                &self.r_ds,
                1,
                &off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };

        // Pass 3: vkCmdBlitImage 320×240 -> 640×480 ring image
        cmd_barrier_image(
            ctx,
            eng.cmd,
            self.res_tex.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
            1,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
        );
        eng.transition_ring(ctx, slot, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        let blit = VkImageBlit {
            srcSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            srcOffsets: [VkOffset3D { x: 0, y: 0, z: 0 }, VkOffset3D { x: mw, y: mh, z: 1 }],
            dstSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            dstOffsets: [VkOffset3D { x: 0, y: 0, z: 0 }, VkOffset3D { x: W, y: H, z: 1 }],
        };
        unsafe {
            (ctx.vk.cmd_blit_image)(
                eng.cmd,
                self.res_tex.image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                eng.colors[slot].image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &blit,
                VK_FILTER_LINEAR,
            );
        }
        // Re-open ring slot with LOAD_OP_LOAD so the 8×8 chain stamp executes cleanly without overwriting the blit!
        eng.begin_ring_pass(ctx, slot, false, [0.0; 4]);
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g8_mrt_blit_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.w_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.r_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.w_layout, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.r_layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.w_dsl, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.r_dsl, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.mrt_fb, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.res_fb, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.mrt_rp, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.res_rp, std::ptr::null());
        }
        for t in &self.mrt_texs {
            t.destroy(ctx);
        }
        self.res_tex.destroy(ctx);
    }
}

// ============================================================================
// G8.2: TBDR Keep-Load (VK_ATTACHMENT_LOAD_OP_LOAD Color + Depth Preserved!)
// ============================================================================

struct VkG8KeepLoad {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    solid_layout: VkPipelineLayout,
    base_pipe: VkPipeline,
    scratch_pipe: VkPipeline,
    ov_pipe: VkPipeline,
    ds: VkDescriptorSet,
    scratch_tex: VkTex,
    scratch_rp: VkRenderPass,
    scratch_fb: VkFramebuffer,
    ov_vb: VkBuf,
}

impl VkG8KeepLoad {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let vk = &ctx.vk;
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let solid_layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;

        let mut bd = PipelineDesc::quad(spv::QUAD_VERT, spv::G8_KEEP_BASE_FRAG);
        bd.depth_test = true;
        bd.depth_write = true;
        bd.depth_op = VK_COMPARE_OP_ALWAYS;
        let base_pipe = create_pipeline(ctx, eng.rp_clear, layout, &bd)?;

        let scratch_tex = VkTex::new(
            ctx,
            W as u32,
            H as u32,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        let satt = VkAttachmentDescription {
            flags: 0,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        let sref = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let ssub = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: std::ptr::null(),
            colorAttachmentCount: 1,
            pColorAttachments: &sref,
            pResolveAttachments: std::ptr::null(),
            pDepthStencilAttachment: std::ptr::null(),
            preserveAttachmentCount: 0,
            pPreserveAttachments: std::ptr::null(),
        };
        let srpci = VkRenderPassCreateInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            attachmentCount: 1,
            pAttachments: &satt,
            subpassCount: 1,
            pSubpasses: &ssub,
            dependencyCount: 0,
            pDependencies: std::ptr::null(),
        };
        let mut scratch_rp = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_render_pass)(ctx.device, &srpci, std::ptr::null(), &mut scratch_rp) };
        if r != VK_SUCCESS {
            return Err(format!("KeepLoad scratch renderpass failed: {}", vk_result_name(r)));
        }
        let sfbci = VkFramebufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderPass: scratch_rp,
            attachmentCount: 1,
            pAttachments: &scratch_tex.view,
            width: W as u32,
            height: H as u32,
            layers: 1,
        };
        let mut scratch_fb = VK_NULL_HANDLE;
        let r = unsafe { (vk.create_framebuffer)(ctx.device, &sfbci, std::ptr::null(), &mut scratch_fb) };
        if r != VK_SUCCESS {
            return Err(format!("KeepLoad scratch framebuffer failed: {}", vk_result_name(r)));
        }
        let scratch_pipe =
            create_pipeline(ctx, scratch_rp, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G8_KEEP_BASE_FRAG))?;

        let mut od = PipelineDesc::solid_2d();
        od.depth_test = true;
        od.depth_write = false;
        od.depth_op = VK_COMPARE_OP_LESS;
        od.blends[0] = VkPipelineColorBlendAttachmentState {
            blendEnable: VK_TRUE,
            srcColorBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_ALL,
        };
        let ov_pipe = create_pipeline(ctx, eng.rp_load, solid_layout, &od)?;

        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[], &[]);

        let [or, og, ob] = cpu_ref::KEEP_LOAD_OVERLAY.map(|c| c as f32 / 255.0);
        let ov_verts: [f32; 28] = [
            -0.5, -1.0, 0.5, or, og, ob, 0.5, 0.5, -1.0, 0.5, or, og, ob, 0.5, 0.5, 1.0, 0.5, or, og, ob, 0.5, -0.5,
            1.0, 0.5, or, og, ob, 0.5,
        ];
        let ov_vb = VkBuf::from_slice(ctx, &ov_verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        Ok(Self {
            dsl,
            layout,
            solid_layout,
            base_pipe,
            scratch_pipe,
            ov_pipe,
            ds,
            scratch_tex,
            scratch_rp,
            scratch_fb,
            ov_vb,
        })
    }
}

impl VkWorkload for VkG8KeepLoad {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let jit = if probe { 0.0 } else { (seq % 128) as f32 * 0.01 };
        let u_bot: [f32; 24] = [
            1.0, 0.5, 0.0, -0.5, 0.0, 0.0, 1.0, 0.5, 0.0, jit, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.75, // depth 0.75 on bottom half
        ];
        let u_top: [f32; 24] = [
            1.0, 0.5, 0.0, 0.5, 0.0, 0.5, 1.0, 0.5, 0.0, jit, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.25, // depth 0.25 on top half
        ];
        let u_scr: [f32; 24] = [
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, jit, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ];
        let o_bot = eng.alloc_ubo_f32(&u_bot);
        let o_top = eng.alloc_ubo_f32(&u_top);
        let o_scr = eng.alloc_ubo_f32(&u_scr);

        // Pass 1: FBO A clear + 4×4 color tiles + depth staircase
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.base_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &o_bot,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe {
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &o_top,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };

        // Pass 2: Switch to FBO B (separate RenderPass -> forces TBDR flush of FBO A tiles!)
        let sclear = VkClearValue { color: [0.1, 0.15, 0.2, 1.0] };
        let srpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.scratch_rp,
            framebuffer: self.scratch_fb,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 1,
            pClearValues: &sclear,
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(eng.cmd, &srpbi, VK_SUBPASS_CONTENTS_INLINE) };
        eng.set_full_viewport_scissor(ctx, W, H);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.scratch_pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &o_scr,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };

        // Explicit color + depth barrier on FBO A before LOAD_OP_LOAD Pass 3
        cmd_barrier_image(
            ctx,
            eng.cmd,
            eng.colors[slot].image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
            1,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        );
        cmd_barrier_image(
            ctx,
            eng.cmd,
            eng.depths[slot].image,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
            1,
            1,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
        );

        // Pass 3: Rebind FBO A with VK_ATTACHMENT_LOAD_OP_LOAD (NO CLEAR!)
        eng.begin_ring_pass(ctx, slot, false, [0.0; 4]);
        let zero = 0u64;
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.ov_pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.ov_vb.buf, &zero);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, eng.quad_ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 6, 1, 0, 0, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g8_keep_load_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.base_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.scratch_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.ov_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.solid_layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.scratch_fb, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.scratch_rp, std::ptr::null());
        }
        self.scratch_tex.destroy(ctx);
        self.ov_vb.destroy(ctx);
    }
}

// ============================================================================
// G9.1: Hardware Instancing (gl_InstanceIndex, divisor 1 & 2, HALF_FLOAT/UNORM8)
// ============================================================================

struct VkG9Inst {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    pos_vb: VkBuf,
    half_vb: VkBuf,
    col_vb: VkBuf,
    pair_vb: VkBuf,
    ib: VkBuf,
    idx_count: u32,
    ubo_data: Vec<f32>,
}

impl VkG9Inst {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        const SLICES: usize = 32;
        let mut pos = vec![0.0f32, 0.0];
        let mut half_off = vec![cpu_ref::f32_to_f16(0.0), cpu_ref::f32_to_f16(0.0)];
        for s in 0..SLICES {
            let a = s as f32 * std::f32::consts::TAU / SLICES as f32;
            pos.extend_from_slice(&[a.cos() * 0.85, a.sin() * 0.85]);
            half_off.extend_from_slice(&[cpu_ref::f32_to_f16(0.05 * a.cos()), cpu_ref::f32_to_f16(0.05 * a.sin())]);
        }
        let mut idx = Vec::with_capacity(SLICES * 3);
        for s in 0..SLICES as u16 {
            idx.extend_from_slice(&[0, 1 + s, 1 + ((s + 1) % SLICES as u16)]);
        }
        let mut inst_col = Vec::with_capacity(cpu_ref::INST_TOTAL * 4);
        for i in 0..cpu_ref::INST_TOTAL {
            inst_col.extend_from_slice(&cpu_ref::g9_inst_color_unorm8(i));
        }
        let mut pair_tint = Vec::with_capacity((cpu_ref::INST_TOTAL / 2) * 4);
        for p in 0..(cpu_ref::INST_TOTAL / 2) {
            pair_tint.extend_from_slice(&cpu_ref::g9_inst_pair_tint(p));
        }
        // Build pair_vb (duplicate pairs if hardware divisor=2 unavailable, though shader uses uPairTable then!)
        let pair_vb_data = if ctx.has_attrib_divisor {
            pair_tint.clone()
        } else {
            let mut dup = Vec::with_capacity(cpu_ref::INST_TOTAL * 4);
            for i in 0..cpu_ref::INST_TOTAL {
                dup.extend_from_slice(&cpu_ref::g9_inst_pair_tint(i / 2));
            }
            dup
        };
        let pos_vb = VkBuf::from_slice(ctx, &pos, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let half_vb = VkBuf::from_slice(ctx, &half_off, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let col_vb = VkBuf::from_slice(ctx, &inst_col, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let pair_vb = VkBuf::from_slice(ctx, &pair_vb_data, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let ib = VkBuf::from_slice(ctx, &idx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;

        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let divisors = if ctx.has_attrib_divisor {
            vec![VkVertexInputBindingDivisorDescriptionEXT { binding: 3, divisor: 2 }]
        } else {
            Vec::new()
        };
        let desc = PipelineDesc {
            vs: spv::G9_INST_VERT,
            fs: spv::G9_INST_FRAG,
            bindings: vec![
                VkVertexInputBindingDescription { binding: 0, stride: 8, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 1, stride: 4, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 2, stride: 4, inputRate: VK_VERTEX_INPUT_RATE_INSTANCE },
                VkVertexInputBindingDescription { binding: 3, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_INSTANCE },
            ],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R32G32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 1,
                    format: VK_FORMAT_R16G16_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 2,
                    binding: 2,
                    format: VK_FORMAT_R8G8B8A8_UNORM,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 3,
                    binding: 3,
                    format: VK_FORMAT_R32G32B32A32_SFLOAT,
                    offset: 0,
                },
            ],
            divisors,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart: false,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_CLOCKWISE,
            depth_test: false,
            depth_write: false,
            depth_op: VK_COMPARE_OP_LESS,
            stencil_test: false,
            stencil_front: VkStencilOpState::default(),
            stencil_back: VkStencilOpState::default(),
            blends: vec![VkPipelineColorBlendAttachmentState::default()],
        };
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &desc)?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        let mut ubo_data = pair_tint;
        ubo_data.extend_from_slice(&[if ctx.has_attrib_divisor { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]);
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 1024, &[], &[]);
        Ok(Self { dsl, layout, pipe, ds, pos_vb, half_vb, col_vb, pair_vb, ib, idx_count: idx.len() as u32, ubo_data })
    }
}

impl VkWorkload for VkG9Inst {
    fn per_pass(&self) -> f64 {
        (self.idx_count as f64 / 3.0) * cpu_ref::INST_TOTAL as f64 * 4.0 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, _seq: u64, probe: bool) {
        let off = eng.alloc_ubo_f32(&self.ubo_data);
        let reps = if probe { 1 } else { 4 };
        let vbs = [self.pos_vb.buf, self.half_vb.buf, self.col_vb.buf, self.pair_vb.buf];
        let voffs = [0u64; 4];
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &off,
            );
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 4, vbs.as_ptr(), voffs.as_ptr());
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT16);
            for _ in 0..reps {
                (ctx.vk.cmd_draw_indexed)(eng.cmd, self.idx_count, cpu_ref::INST_TOTAL as u32, 0, 0, 0);
            }
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g9_instancing_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
        self.pos_vb.destroy(ctx);
        self.half_vb.destroy(ctx);
        self.col_vb.destroy(ctx);
        self.pair_vb.destroy(ctx);
        self.ib.destroy(ctx);
    }
}

// ============================================================================
// G9.2: 32-Bit Indexed Geometry + Primitive Restart + CW/CCW Backface Culling
// ============================================================================

struct VkG9Restart {
    layout: VkPipelineLayout,
    strip_pipe: VkPipeline,
    cull_ccw_pipe: VkPipeline,
    cull_cw_pipe: VkPipeline,
    strip_vb: VkBuf,
    strip_ib32: VkBuf,
    cull_vb: VkBuf,
    cull_ib: VkBuf,
    strip_idx_count: u32,
    strip_segs: usize,
}

impl VkG9Restart {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let mut sd = PipelineDesc::solid_2d();
        sd.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        sd.primitive_restart = true;
        let strip_pipe = create_pipeline(ctx, eng.rp_clear, layout, &sd)?;

        let mut c1 = PipelineDesc::solid_2d();
        c1.cull_mode = VK_CULL_MODE_BACK_BIT;
        c1.front_face = VK_FRONT_FACE_CLOCKWISE; // matches OpenGL GL_CCW
        let cull_ccw_pipe = create_pipeline(ctx, eng.rp_clear, layout, &c1)?;

        let mut c2 = PipelineDesc::solid_2d();
        c2.cull_mode = VK_CULL_MODE_BACK_BIT;
        c2.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE; // matches OpenGL GL_CW
        let cull_cw_pipe = create_pipeline(ctx, eng.rp_clear, layout, &c2)?;

        let nx = |x: f32| x / W as f32 * 2.0 - 1.0;
        let ny = |y: f32| y / H as f32 * 2.0 - 1.0;
        let [sr, sg, sb] = cpu_ref::STRIP_COLOR.map(|v| v as f32 / 255.0);
        const SEGS: usize = 64;
        let bands = [(30.0f32, 90.0f32), (140.0, 200.0), (250.0, 310.0), (360.0, 420.0)];
        let mut s_verts = Vec::new();
        let mut s_idx32: Vec<u32> = Vec::new();
        for (bi, &(y0, y1)) in bands.iter().enumerate() {
            let base = (s_verts.len() / 7) as u32;
            for i in 0..=SEGS {
                let x = 20.0 + (280.0 * i as f32 / SEGS as f32);
                s_verts.extend_from_slice(&[nx(x), ny(y0), 0.0, sr, sg, sb, 1.0]);
                s_verts.extend_from_slice(&[nx(x), ny(y1), 0.0, sr, sg, sb, 1.0]);
                let v0 = base + (i * 2) as u32;
                s_idx32.push(v0);
                s_idx32.push(v0 + 1);
            }
            if bi + 1 < bands.len() {
                s_idx32.push(0xFFFF_FFFF);
            }
        }

        let [cr, cg, cb] = cpu_ref::CULL_SURVIVE_COLOR.map(|v| v as f32 / 255.0);
        let mut c_verts = Vec::new();
        let mut c_idx: Vec<u16> = Vec::new();
        let mut add_quad = |x0: f32, y0: f32, x1: f32, y1: f32, ccw: bool| {
            let b = (c_verts.len() / 7) as u16;
            for (px, py) in [(nx(x0), ny(y0)), (nx(x1), ny(y0)), (nx(x1), ny(y1)), (nx(x0), ny(y1))] {
                c_verts.extend_from_slice(&[px, py, 0.0, cr, cg, cb, 1.0]);
            }
            if ccw {
                c_idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            } else {
                c_idx.extend_from_slice(&[b, b + 2, b + 1, b, b + 3, b + 2]);
            }
        };
        add_quad(350.0, 40.0, 460.0, 200.0, true);
        add_quad(490.0, 40.0, 600.0, 200.0, false);
        add_quad(350.0, 260.0, 460.0, 420.0, false);
        add_quad(490.0, 260.0, 600.0, 420.0, true);

        let strip_vb = VkBuf::from_slice(ctx, &s_verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let strip_ib32 = VkBuf::from_slice(ctx, &s_idx32, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        let cull_vb = VkBuf::from_slice(ctx, &c_verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let cull_ib = VkBuf::from_slice(ctx, &c_idx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        Ok(Self {
            layout,
            strip_pipe,
            cull_ccw_pipe,
            cull_cw_pipe,
            strip_vb,
            strip_ib32,
            cull_vb,
            cull_ib,
            strip_idx_count: s_idx32.len() as u32,
            strip_segs: SEGS,
        })
    }
}

impl VkWorkload for VkG9Restart {
    fn per_pass(&self) -> f64 {
        ((self.strip_segs * 2 * 4) * 16 + 8) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, _seq: u64, probe: bool) {
        let reps = if probe { 1 } else { 16 };
        let zero = 0u64;
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.strip_pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.strip_vb.buf, &zero);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.strip_ib32.buf, 0, VK_INDEX_TYPE_UINT32);
            for _ in 0..reps {
                (ctx.vk.cmd_draw_indexed)(eng.cmd, self.strip_idx_count, 1, 0, 0, 0);
            }
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.cull_vb.buf, &zero);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.cull_ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.cull_ccw_pipe);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 12, 1, 0, 0, 0);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.cull_cw_pipe);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 12, 1, 12, 0, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        cpu_ref::g9_indexed_restart_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.strip_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.cull_ccw_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.cull_cw_pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
        }
        self.strip_vb.destroy(ctx);
        self.strip_ib32.destroy(ctx);
        self.cull_vb.destroy(ctx);
        self.cull_ib.destroy(ctx);
    }
}
