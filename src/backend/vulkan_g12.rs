//! G12 Vulkan 1.0 workloads (child module of `vulkan_work`): banded register
//! pressure, 4x MSAA with in-render-pass resolve, ETC2/ASTC hardware sampling,
//! 3D/array/cube + depth-compare shadow PCF, and compute + SSBO + storage image.
//! Missing capabilities return `CAP_PREFIX` errors (reported as a
//! `capability_missing` FAIL); there are no software or reduced substitutes.

use super::*;
use crate::cpu_ref_g12::{self as g12, CAP_PREFIX};
use crate::result::{DepthFormat, ResolveRoute, SampleFilter};

fn depth_format_of(f: u32) -> Option<DepthFormat> {
    match f {
        VK_FORMAT_D16_UNORM => Some(DepthFormat::D16Unorm),
        VK_FORMAT_D24_UNORM_S8_UINT => Some(DepthFormat::D24UnormS8Uint),
        VK_FORMAT_D32_SFLOAT => Some(DepthFormat::D32Sfloat),
        VK_FORMAT_D32_SFLOAT_S8_UINT => Some(DepthFormat::D32SfloatS8Uint),
        _ => None,
    }
}

fn filter_of(linear: bool) -> SampleFilter {
    if linear {
        SampleFilter::Linear
    } else {
        SampleFilter::Nearest
    }
}

pub(super) fn cap(msg: impl Into<String>) -> String {
    format!("{CAP_PREFIX}{}", msg.into())
}

fn vk_label(ctx: &VkContext) -> String {
    format!("Vulkan {}", ctx.info.api_version.clone().unwrap_or_default())
}

pub(super) fn create(ctx: &VkContext, eng: &mut VkEngine, id: FullTestId) -> Result<Box<dyn VkWorkload>, String> {
    match id {
        FullTestId::ShaderRegPressure => Ok(Box::new(VkG12RegP::new(ctx, eng)?)),
        FullTestId::FboMsaaResolve => Ok(Box::new(VkG12Msaa::new(ctx, eng)?)),
        FullTestId::TexCompressed => Ok(Box::new(VkG12TexC::new(ctx, eng)?)),
        FullTestId::Tex3dArrayCube => Ok(Box::new(VkG12Tex3d::new(ctx, eng)?)),
        FullTestId::ComputeSsbo => Ok(Box::new(VkG12Compute::new(ctx, eng)?)),
        _ => Err(format!("{} is not a G12 test", id.key())),
    }
}

// ============================================================================
// Small helpers
// ============================================================================

/// Generic image (any type / sample count) with one or two views.
pub(super) struct G12Img {
    pub(super) image: VkImage,
    mem: VkDeviceMemory,
    pub(super) view: VkImageView,
    /// Optional second view (depth-only sampled view of a depth/stencil image).
    view2: VkImageView,
}

impl G12Img {
    pub(super) fn new(
        ctx: &VkContext,
        image_type: u32,
        format: u32,
        extent: (u32, u32, u32),
        layers: u32,
        samples: VkFlags,
        usage: VkFlags,
        flags: VkFlags,
    ) -> Result<Self, String> {
        let vk = &ctx.vk;
        let ici = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags,
            imageType: image_type,
            format,
            extent: VkExtent3D { width: extent.0, height: extent.1, depth: extent.2 },
            mipLevels: 1,
            arrayLayers: layers,
            samples,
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
            return Err(format!(
                "vkCreateImage({}, {}x{}x{}, {samples} samples) failed: {}",
                vk_format_name(format),
                extent.0,
                extent.1,
                extent.2,
                vk_result_name(r)
            ));
        }
        let mut req = VkMemoryRequirements::default();
        unsafe { (vk.get_image_memory_requirements)(ctx.device, image, &mut req) };
        let mem_idx = ctx
            .find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            .or_else(|_| ctx.find_memory_type(req.memoryTypeBits, 0));
        let mem_idx = match mem_idx {
            Ok(i) => i,
            Err(e) => {
                unsafe { (vk.destroy_image)(ctx.device, image, std::ptr::null()) };
                return Err(e);
            }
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
            unsafe { (vk.destroy_image)(ctx.device, image, std::ptr::null()) };
            return Err(format!("vkAllocateMemory (G12 image) failed: {}", vk_result_name(r)));
        }
        let r = unsafe { (vk.bind_image_memory)(ctx.device, image, mem, 0) };
        if r != VK_SUCCESS {
            unsafe {
                (vk.free_memory)(ctx.device, mem, std::ptr::null());
                (vk.destroy_image)(ctx.device, image, std::ptr::null());
            }
            return Err(format!("vkBindImageMemory (G12 image) failed: {}", vk_result_name(r)));
        }
        Ok(Self { image, mem, view: VK_NULL_HANDLE, view2: VK_NULL_HANDLE })
    }

    pub(super) fn make_view(
        &self,
        ctx: &VkContext,
        view_type: u32,
        format: u32,
        aspect: VkFlags,
        layers: u32,
    ) -> Result<VkImageView, String> {
        let vci = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            image: self.image,
            viewType: view_type,
            format,
            components: identity_swizzle(),
            subresourceRange: VkImageSubresourceRange {
                aspectMask: aspect,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: layers,
            },
        };
        let mut view = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_image_view)(ctx.device, &vci, std::ptr::null(), &mut view) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateImageView ({}) failed: {}", vk_format_name(format), vk_result_name(r)));
        }
        Ok(view)
    }

    pub(super) fn destroy(&self, ctx: &VkContext) {
        unsafe {
            if self.view2 != VK_NULL_HANDLE {
                (ctx.vk.destroy_image_view)(ctx.device, self.view2, std::ptr::null());
            }
            if self.view != VK_NULL_HANDLE {
                (ctx.vk.destroy_image_view)(ctx.device, self.view, std::ptr::null());
            }
            (ctx.vk.destroy_image)(ctx.device, self.image, std::ptr::null());
            (ctx.vk.free_memory)(ctx.device, self.mem, std::ptr::null());
        }
    }
}

pub(super) fn make_render_pass_g12(
    ctx: &VkContext,
    atts: &[VkAttachmentDescription],
    sub: &VkSubpassDescription,
    deps: &[VkSubpassDependency],
) -> Result<VkRenderPass, String> {
    let rpci = VkRenderPassCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        attachmentCount: atts.len() as u32,
        pAttachments: atts.as_ptr(),
        subpassCount: 1,
        pSubpasses: sub,
        dependencyCount: deps.len() as u32,
        pDependencies: if deps.is_empty() { std::ptr::null() } else { deps.as_ptr() },
    };
    let mut rp = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_render_pass)(ctx.device, &rpci, std::ptr::null(), &mut rp) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateRenderPass (G12) failed: {}", vk_result_name(r)));
    }
    Ok(rp)
}

pub(super) fn make_framebuffer_g12(
    ctx: &VkContext,
    rp: VkRenderPass,
    views: &[VkImageView],
    w: u32,
    h: u32,
) -> Result<VkFramebuffer, String> {
    let fbci = VkFramebufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        renderPass: rp,
        attachmentCount: views.len() as u32,
        pAttachments: views.as_ptr(),
        width: w,
        height: h,
        layers: 1,
    };
    let mut fb = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), &mut fb) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateFramebuffer (G12) failed: {}", vk_result_name(r)));
    }
    Ok(fb)
}

pub(super) fn cmd_memory_barrier(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    src_stage: VkFlags,
    src_access: VkFlags,
    dst_stage: VkFlags,
    dst_access: VkFlags,
    image: Option<&VkImageMemoryBarrier>,
) {
    let mb = VkMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        pNext: std::ptr::null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
    };
    unsafe {
        (ctx.vk.cmd_pipeline_barrier)(
            cmd,
            src_stage,
            dst_stage,
            0,
            1,
            (&mb as *const VkMemoryBarrier).cast(),
            0,
            std::ptr::null(),
            if image.is_some() { 1 } else { 0 },
            image.map_or(std::ptr::null(), |b| b as *const VkImageMemoryBarrier),
        );
    }
}

fn color_image_barrier(
    image: VkImage,
    old: u32,
    new: u32,
    src_access: VkFlags,
    dst_access: VkFlags,
) -> VkImageMemoryBarrier {
    VkImageMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: std::ptr::null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
        oldLayout: old,
        newLayout: new,
        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    }
}

pub(super) fn set_viewport_scissor(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    vp: (i32, i32, i32, i32),
    sc: (i32, i32, i32, i32),
) {
    let v = VkViewport {
        x: vp.0 as f32,
        y: vp.1 as f32,
        width: vp.2 as f32,
        height: vp.3 as f32,
        minDepth: 0.0,
        maxDepth: 1.0,
    };
    let s = VkRect2D {
        offset: VkOffset2D { x: sc.0, y: sc.1 },
        extent: VkExtent2D { width: sc.2 as u32, height: sc.3 as u32 },
    };
    unsafe {
        (ctx.vk.cmd_set_viewport)(cmd, 0, 1, &v);
        (ctx.vk.cmd_set_scissor)(cmd, 0, 1, &s);
    }
}

pub(super) fn quad_ubo(params: [f32; 4], extra: [f32; 4], refs: [f32; 4]) -> [f32; 24] {
    let mut u = [0.0f32; 24];
    u[..8].copy_from_slice(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
    u[8..12].copy_from_slice(&params);
    u[12..16].copy_from_slice(&extra);
    u[16..20].copy_from_slice(&refs);
    u
}

pub(super) fn destroy_pipe_objs(
    ctx: &VkContext,
    pipes: &[VkPipeline],
    layout: VkPipelineLayout,
    dsl: VkDescriptorSetLayout,
) {
    unsafe {
        for &p in pipes {
            if p != VK_NULL_HANDLE {
                (ctx.vk.destroy_pipeline)(ctx.device, p, std::ptr::null());
            }
        }
        if layout != VK_NULL_HANDLE {
            (ctx.vk.destroy_pipeline_layout)(ctx.device, layout, std::ptr::null());
        }
        if dsl != VK_NULL_HANDLE {
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, dsl, std::ptr::null());
        }
    }
}

// ============================================================================
// G12.1 shader_reg_pressure — one render pass per 16-row band
// ============================================================================

struct VkG12RegP {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    probes: Vec<Probe>,
}

impl VkG12RegP {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G12_REGP_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[], &[]);
        eprintln!(
            "[g12] shader_reg_pressure: Vulkan {} bands x {} rows, one render pass per band, full viewport",
            g12::regp_bands().len(),
            g12::REGP_BAND_ROWS
        );
        Ok(Self { dsl, layout, pipe, ds, probes: g12::g12_regp_probes(GraphicsApi::Vulkan) })
    }

    fn begin_band(&self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, clear: bool, y0: i32, rows: i32) {
        let clears = [
            VkClearValue { color: clear_col_f32(cpu_ref::CLEAR_BG) },
            VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: if clear { eng.rp_clear } else { eng.rp_load },
            framebuffer: eng.fbos[slot],
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: y0 },
                extent: VkExtent2D { width: W as u32, height: rows as u32 },
            },
            clearValueCount: if clear { 2 } else { 0 },
            pClearValues: if clear { clears.as_ptr() } else { std::ptr::null() },
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE) };
        eng.color_layouts[slot] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
}

impl VkWorkload for VkG12RegP {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute { bands: Some(g12::regp_bands().len() as u32), ..Default::default() })
    }
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let slot = slot % RING_LEN;
        let phase = if probe { 0.0 } else { g12::regp_phase(seq) };
        let off = eng.alloc_ubo_f32(&quad_ubo([phase, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4]));
        let bands = g12::regp_bands();
        let band_barrier = |eng: &VkEngine| {
            cmd_memory_barrier(
                ctx,
                eng.cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
                    | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                None,
            );
        };
        // 1) Full-surface clear pass with no draws (no partial-area CLEAR anywhere)
        self.begin_band(ctx, eng, slot, true, 0, H);
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };
        // 2) One LOAD/STORE render pass per band, bottom band first and band 0
        //    (rows 0..16) last so the chain stamp lands inside its render area.
        for (i, &(y0, rows)) in bands.iter().rev().enumerate() {
            if i > 0 {
                unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };
            }
            band_barrier(eng);
            self.begin_band(ctx, eng, slot, false, y0, rows);
            set_viewport_scissor(ctx, eng.cmd, (0, 0, W, H), (0, y0, W, rows));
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
    }
    fn probes(&self) -> Vec<Probe> {
        self.probes.clone()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, self.dsl);
    }
}

// ============================================================================
// G12.2 fbo_msaa_resolve — 4x colour + depth, resolve attachment = ring image
// ============================================================================

struct VkG12Msaa {
    color: G12Img,
    depth: G12Img,
    rp: VkRenderPass,
    fbs: [VkFramebuffer; RING_LEN],
    layout: VkPipelineLayout,
    pipe_opaque: VkPipeline,
    pipe_alpha: VkPipeline,
    pipe_stamp: VkPipeline,
    vb: VkBuf,
    n_opaque: u32,
    n_alpha: u32,
    depth_format: u32,
}

impl VkG12Msaa {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let c = &ctx.g12;
        let s4 = VK_SAMPLE_COUNT_4_BIT;
        if c.framebuffer_color_samples & s4 == 0 || c.framebuffer_depth_samples & s4 == 0 {
            return Err(cap(format!(
                "{} framebufferColorSampleCounts=0x{:x} framebufferDepthSampleCounts=0x{:x} lack 4x",
                vk_label(ctx),
                c.framebuffer_color_samples,
                c.framebuffer_depth_samples
            )));
        }
        let dfmt = ctx.depth_format;
        let mut color = G12Img::new(
            ctx,
            VK_IMAGE_TYPE_2D,
            VK_FORMAT_R8G8B8A8_UNORM,
            (W as u32, H as u32, 1),
            1,
            s4,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
            0,
        )
        .map_err(cap)?;
        color.view =
            color.make_view(ctx, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1)?;
        let mut depth = G12Img::new(
            ctx,
            VK_IMAGE_TYPE_2D,
            dfmt,
            (W as u32, H as u32, 1),
            1,
            s4,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
            0,
        )
        .map_err(cap)?;
        depth.view = depth.make_view(
            ctx,
            VK_IMAGE_VIEW_TYPE_2D,
            dfmt,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
            1,
        )?;

        let atts = [
            VkAttachmentDescription {
                flags: 0,
                format: VK_FORMAT_R8G8B8A8_UNORM,
                samples: s4,
                loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
                storeOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            },
            VkAttachmentDescription {
                flags: 0,
                format: dfmt,
                samples: s4,
                loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
                storeOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                stencilLoadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
                stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                finalLayout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            },
            VkAttachmentDescription {
                flags: 0,
                format: VK_FORMAT_R8G8B8A8_UNORM,
                samples: VK_SAMPLE_COUNT_1_BIT,
                loadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                storeOp: VK_ATTACHMENT_STORE_OP_STORE,
                stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            },
        ];
        let col_ref = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let dep_ref = VkAttachmentReference { attachment: 1, layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let res_ref = VkAttachmentReference { attachment: 2, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let sub = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: std::ptr::null(),
            colorAttachmentCount: 1,
            pColorAttachments: &col_ref,
            pResolveAttachments: &res_ref,
            pDepthStencilAttachment: &dep_ref,
            preserveAttachmentCount: 0,
            pPreserveAttachments: std::ptr::null(),
        };
        let att_stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
            | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
            | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        let att_access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
            | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
            | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
            | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        let deps = [VkSubpassDependency {
            srcSubpass: VK_SUBPASS_EXTERNAL,
            dstSubpass: 0,
            srcStageMask: att_stages | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            dstStageMask: att_stages,
            srcAccessMask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            dstAccessMask: att_access,
            dependencyFlags: 0,
        }];
        let rp = make_render_pass_g12(ctx, &atts, &sub, &deps).map_err(cap)?;
        let mut fbs = [VK_NULL_HANDLE; RING_LEN];
        for (i, fb) in fbs.iter_mut().enumerate() {
            *fb = make_framebuffer_g12(ctx, rp, &[color.view, depth.view, eng.colors[i].view], W as u32, H as u32)?;
        }
        let layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let mut opaque = PipelineDesc::solid_2d();
        opaque.depth_test = true;
        opaque.depth_write = true;
        opaque.depth_op = VK_COMPARE_OP_LESS;
        let mut alpha = opaque.clone();
        alpha.depth_write = false;
        alpha.blends = vec![VkPipelineColorBlendAttachmentState {
            blendEnable: VK_TRUE,
            srcColorBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_ALL,
        }];
        let pipe_opaque = create_pipeline_samples(ctx, rp, 0, layout, &opaque, s4)?;
        let pipe_alpha = create_pipeline_samples(ctx, rp, 0, layout, &alpha, s4)?;
        let pipe_stamp = create_pipeline_samples(
            ctx,
            rp,
            0,
            eng.chain_layout,
            &PipelineDesc::quad(spv::QUAD_VERT, spv::CHAIN_FRAG),
            s4,
        )?;
        let (verts, n_opaque, n_alpha) = g12::g12_msaa_verts(true);
        let vb = VkBuf::from_slice(ctx, &verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        eprintln!(
            "[g12] fbo_msaa_resolve: Vulkan 4x R8G8B8A8_UNORM + 4x {} (transient), subpass resolve into ring image",
            vk_format_name(dfmt)
        );
        Ok(Self {
            color,
            depth,
            rp,
            fbs,
            layout,
            pipe_opaque,
            pipe_alpha,
            pipe_stamp,
            vb,
            n_opaque,
            n_alpha,
            depth_format: dfmt,
        })
    }
}

impl VkWorkload for VkG12Msaa {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute {
            resolve: Some(ResolveRoute::SubpassResolve),
            samples: Some(4),
            depth_format: depth_format_of(self.depth_format),
            ..Default::default()
        })
    }
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn stamp_pipeline(&self) -> Option<VkPipeline> {
        Some(self.pipe_stamp)
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, _seq: u64, _probe: bool) {
        let slot = slot % RING_LEN;
        let clears = [
            VkClearValue { color: clear_col_f32(g12::MSAA_BG) },
            VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } },
            VkClearValue { color: [0.0; 4] },
        ];
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.rp,
            framebuffer: self.fbs[slot],
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 3,
            pClearValues: clears.as_ptr(),
        };
        let off = 0u64;
        unsafe {
            (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            eng.color_layouts[slot] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            eng.set_full_viewport_scissor(ctx, W, H);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.vb.buf, &off);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_opaque);
            (ctx.vk.cmd_draw)(eng.cmd, self.n_opaque, 1, 0, 0);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_alpha);
            (ctx.vk.cmd_draw)(eng.cmd, self.n_alpha, 1, self.n_opaque, 0);
        }
        // Render pass left open: the chain stamp (pipe_stamp, 4x) is drawn into the
        // MSAA colour and lands in the ring image through the same subpass resolve.
    }
    fn probes(&self) -> Vec<Probe> {
        g12::g12_msaa_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe_opaque, self.pipe_alpha, self.pipe_stamp], self.layout, VK_NULL_HANDLE);
        unsafe {
            for &fb in &self.fbs {
                (ctx.vk.destroy_framebuffer)(ctx.device, fb, std::ptr::null());
            }
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp, std::ptr::null());
        }
        self.vb.destroy(ctx);
        self.color.destroy(ctx);
        self.depth.destroy(ctx);
    }
}

// ============================================================================
// G12.3 tex_compressed — ETC2 RGB8 + ASTC 4x4 LDR sampled by hardware
// ============================================================================

struct VkG12TexC {
    texs: [VkTex; 2],
    sampler: VkSampler,
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    linear: bool,
}

impl VkG12TexC {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let c = &ctx.g12;
        let mut missing = Vec::new();
        if !c.feat_etc2 {
            missing.push("textureCompressionETC2 feature".to_string());
        } else if c.etc2_rgb8_features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT == 0 {
            missing.push(format!("ETC2_R8G8B8_UNORM_BLOCK sampling (features 0x{:x})", c.etc2_rgb8_features));
        }
        if !c.feat_astc_ldr {
            missing.push("textureCompressionASTC_LDR feature".to_string());
        } else if c.astc_4x4_features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT == 0 {
            missing.push(format!("ASTC_4x4_UNORM_BLOCK sampling (features 0x{:x})", c.astc_4x4_features));
        }
        if !missing.is_empty() {
            return Err(cap(format!("{} lacks {}", vk_label(ctx), missing.join(" and "))));
        }
        let linear =
            c.etc2_rgb8_features & c.astc_4x4_features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT != 0;
        let mk = |fmt: u32| {
            VkTex::new(
                ctx,
                g12::TEXC_SIZE,
                g12::TEXC_SIZE,
                fmt,
                1,
                1,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )
            .map_err(cap)
        };
        let etc = mk(VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK)?;
        let astc = mk(VK_FORMAT_ASTC_4X4_UNORM_BLOCK)?;
        eng.upload_image_2d(ctx, &etc, 0, 0, g12::TEXC_SIZE, g12::TEXC_SIZE, g12::etc2_texture_bytes())?;
        eng.upload_image_2d(ctx, &astc, 0, 0, g12::TEXC_SIZE, g12::TEXC_SIZE, g12::astc_texture_bytes())?;
        let filter = if linear { VK_FILTER_LINEAR } else { VK_FILTER_NEAREST };
        let sampler = make_sampler(ctx, filter, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0.0)?;
        let dsl = VkEngine::make_dsl(ctx, 2, 1)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G12_TEXC_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[(1, etc.view), (2, astc.view)], &[(9, sampler)]);
        eprintln!(
            "[g12] tex_compressed: Vulkan ETC2_R8G8B8_UNORM_BLOCK + ASTC_4x4_UNORM_BLOCK {0}x{0}, filter {1}",
            g12::TEXC_SIZE,
            if linear { "LINEAR" } else { "NEAREST" }
        );
        Ok(Self { texs: [etc, astc], sampler, dsl, layout, pipe, ds, linear })
    }
}

impl VkWorkload for VkG12TexC {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute { filter: Some(filter_of(self.linear)), ..Default::default() })
    }
    fn per_pass(&self) -> f64 {
        g12::texc_taps_per_pass() / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0.0 } else { (seq % 7) as f32 };
        let off = eng.alloc_ubo_f32(&quad_ubo([0.0, shift, 0.0, 0.0], [0.0; 4], [0.0; 4]));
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
        g12::g12_texc_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, self.dsl);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, std::ptr::null()) };
        for t in &self.texs {
            t.destroy(ctx);
        }
    }
}

// ============================================================================
// G12.4 tex_3d_array_cube — 3D, 2D array, cube and depth-compare 3x3 PCF
// ============================================================================

struct VkG12Tex3d {
    tex3d: G12Img,
    arr: VkTex,
    cube: VkTex,
    shadow: G12Img,
    shadow_format: u32,
    shadow_linear: bool,
    shadow_rp: VkRenderPass,
    shadow_fb: VkFramebuffer,
    caster_layout: VkPipelineLayout,
    caster_pipe: VkPipeline,
    caster_vb: VkBuf,
    samplers: [VkSampler; 3],
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
}

pub(super) fn make_compare_sampler(ctx: &VkContext, filter: u32) -> Result<VkSampler, String> {
    let sci = VkSamplerCreateInfo {
        sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        magFilter: filter,
        minFilter: filter,
        mipmapMode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
        addressModeU: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeV: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeW: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        mipLodBias: 0.0,
        anisotropyEnable: VK_FALSE,
        maxAnisotropy: 1.0,
        compareEnable: VK_TRUE,
        compareOp: VK_COMPARE_OP_LESS_OR_EQUAL,
        minLod: 0.0,
        maxLod: 0.0,
        borderColor: 0,
        unnormalizedCoordinates: VK_FALSE,
    };
    let mut s = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_sampler)(ctx.device, &sci, std::ptr::null(), &mut s) };
    if r != VK_SUCCESS {
        return Err(cap(format!("depth-compare sampler rejected: {}", vk_result_name(r))));
    }
    Ok(s)
}

impl VkG12Tex3d {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let c = &ctx.g12;
        let Some((sfmt, s_linear)) = c.shadow_depth else {
            return Err(cap(format!(
                "{} has no sampled + depth-attachment format among D16_UNORM / D24_UNORM_S8_UINT / D32_SFLOAT",
                vk_label(ctx)
            )));
        };
        if c.max_image_dim_3d < g12::T3D_W {
            return Err(cap(format!("maxImageDimension3D = {} < {}", c.max_image_dim_3d, g12::T3D_W)));
        }
        if c.rgba8_features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT == 0 {
            return Err(cap("R8G8B8A8_UNORM lacks SAMPLED_IMAGE_FILTER_LINEAR"));
        }
        let usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        // --- 3D 32x32x16
        let mut tex3d = G12Img::new(
            ctx,
            VK_IMAGE_TYPE_3D,
            VK_FORMAT_R8G8B8A8_UNORM,
            (g12::T3D_W, g12::T3D_W, g12::T3D_D),
            1,
            VK_SAMPLE_COUNT_1_BIT,
            usage,
            0,
        )
        .map_err(cap)?;
        tex3d.view =
            tex3d.make_view(ctx, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1)?;
        let mut d3 = Vec::with_capacity((g12::T3D_W * g12::T3D_W * g12::T3D_D * 4) as usize);
        for z in 0..g12::T3D_D {
            for y in 0..g12::T3D_W {
                for x in 0..g12::T3D_W {
                    d3.extend_from_slice(&g12::t3d_texel(x, y, z));
                }
            }
        }
        upload_3d(ctx, eng, &tex3d, (g12::T3D_W, g12::T3D_W, g12::T3D_D), &d3)?;
        // --- 2D array 64x64x8
        let arr = VkTex::new(
            ctx,
            g12::TARR_W,
            g12::TARR_W,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            g12::TARR_LAYERS,
            usage,
            0,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )
        .map_err(cap)?;
        for l in 0..g12::TARR_LAYERS {
            let mut da = Vec::with_capacity((g12::TARR_W * g12::TARR_W * 4) as usize);
            for y in 0..g12::TARR_W {
                for x in 0..g12::TARR_W {
                    da.extend_from_slice(&g12::tarr_texel(x, y, l));
                }
            }
            eng.upload_image_2d(ctx, &arr, 0, l, g12::TARR_W, g12::TARR_W, &da)?;
        }
        // --- cube 6 x 32x32
        let cube = VkTex::new(
            ctx,
            g12::TCUBE_W,
            g12::TCUBE_W,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            6,
            usage,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            VK_IMAGE_VIEW_TYPE_CUBE,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )
        .map_err(cap)?;
        for f in 0..6u32 {
            let mut dc = Vec::with_capacity((g12::TCUBE_W * g12::TCUBE_W * 4) as usize);
            for j in 0..g12::TCUBE_W {
                for i in 0..g12::TCUBE_W {
                    dc.extend_from_slice(&g12::tcube_texel(f, i, j));
                }
            }
            eng.upload_image_2d(ctx, &cube, 0, f, g12::TCUBE_W, g12::TCUBE_W, &dc)?;
        }
        // --- shadow map: native sampled + renderable depth format
        let has_stencil = sfmt == VK_FORMAT_D24_UNORM_S8_UINT;
        let shadow_aspect = if has_stencil {
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
        } else {
            VK_IMAGE_ASPECT_DEPTH_BIT
        };
        let sw = g12::SHADOW_W;
        let mut shadow = G12Img::new(
            ctx,
            VK_IMAGE_TYPE_2D,
            sfmt,
            (sw, sw, 1),
            1,
            VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
        )
        .map_err(cap)?;
        shadow.view = shadow.make_view(ctx, VK_IMAGE_VIEW_TYPE_2D, sfmt, shadow_aspect, 1)?;
        shadow.view2 = shadow.make_view(ctx, VK_IMAGE_VIEW_TYPE_2D, sfmt, VK_IMAGE_ASPECT_DEPTH_BIT, 1)?;
        let att = VkAttachmentDescription {
            flags: 0,
            format: sfmt,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let dep_ref = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let sub = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: std::ptr::null(),
            colorAttachmentCount: 0,
            pColorAttachments: std::ptr::null(),
            pResolveAttachments: std::ptr::null(),
            pDepthStencilAttachment: &dep_ref,
            preserveAttachmentCount: 0,
            pPreserveAttachments: std::ptr::null(),
        };
        let tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        let deps = [
            VkSubpassDependency {
                srcSubpass: VK_SUBPASS_EXTERNAL,
                dstSubpass: 0,
                srcStageMask: VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                dstStageMask: tests,
                srcAccessMask: VK_ACCESS_SHADER_READ_BIT,
                dstAccessMask: VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                dependencyFlags: 0,
            },
            VkSubpassDependency {
                srcSubpass: 0,
                dstSubpass: VK_SUBPASS_EXTERNAL,
                srcStageMask: tests,
                dstStageMask: VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                srcAccessMask: VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                dstAccessMask: VK_ACCESS_SHADER_READ_BIT,
                dependencyFlags: 0,
            },
        ];
        let shadow_rp = make_render_pass_g12(ctx, &[att], &sub, &deps).map_err(cap)?;
        let shadow_fb = make_framebuffer_g12(ctx, shadow_rp, &[shadow.view], sw, sw).map_err(cap)?;
        let caster_layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let mut cdesc = PipelineDesc::solid_2d();
        cdesc.depth_test = true;
        cdesc.depth_write = true;
        cdesc.depth_op = VK_COMPARE_OP_LESS;
        cdesc.blends = Vec::new();
        let caster_pipe = create_pipeline(ctx, shadow_rp, caster_layout, &cdesc)?;
        let caster_vb = VkBuf::from_slice(ctx, &g12::shadow_caster_verts(true), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;

        let s_repeat =
            make_sampler(ctx, VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0.0)?;
        let s_clamp = make_sampler(
            ctx,
            VK_FILTER_LINEAR,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let s_cmp = make_compare_sampler(ctx, if s_linear { VK_FILTER_LINEAR } else { VK_FILTER_NEAREST })?;
        let dsl = VkEngine::make_dsl(ctx, 4, 3)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe =
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G12_TEX3D_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(
            ctx,
            ds,
            eng.ubo_ring.buf,
            256,
            &[(1, tex3d.view), (2, arr.view), (3, cube.view), (4, shadow.view2)],
            &[(9, s_repeat), (10, s_clamp), (11, s_cmp)],
        );
        eprintln!(
            "[g12] tex_3d_array_cube: Vulkan R8G8B8A8 3D/array/cube + shadow depth {} (sampled view DEPTH), compare LESS_OR_EQUAL, filter {}",
            vk_format_name(sfmt),
            if s_linear { "LINEAR" } else { "NEAREST" }
        );
        Ok(Self {
            tex3d,
            arr,
            cube,
            shadow,
            shadow_format: sfmt,
            shadow_linear: s_linear,
            shadow_rp,
            shadow_fb,
            caster_layout,
            caster_pipe,
            caster_vb,
            samplers: [s_repeat, s_clamp, s_cmp],
            dsl,
            layout,
            pipe,
            ds,
        })
    }
}

fn upload_3d(
    ctx: &VkContext,
    eng: &mut VkEngine,
    img: &G12Img,
    ext: (u32, u32, u32),
    data: &[u8],
) -> Result<(), String> {
    let st = VkBuf::from_slice(ctx, data, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    eng.begin_cmd(ctx)?;
    cmd_barrier_image(
        ctx,
        eng.cmd,
        img.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1,
        1,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        0,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
    );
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
        imageExtent: VkExtent3D { width: ext.0, height: ext.1, depth: ext.2 },
    };
    unsafe {
        (ctx.vk.cmd_copy_buffer_to_image)(eng.cmd, st.buf, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    cmd_barrier_image(
        ctx,
        eng.cmd,
        img.image,
        VK_IMAGE_ASPECT_COLOR_BIT,
        1,
        1,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT,
    );
    let r = eng.submit_and_wait(ctx);
    st.destroy(ctx);
    r
}

impl VkWorkload for VkG12Tex3d {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute {
            depth_format: depth_format_of(self.shadow_format),
            filter: Some(filter_of(self.shadow_linear)),
            ..Default::default()
        })
    }
    fn per_pass(&self) -> f64 {
        g12::t3d_taps_per_pass() / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0.0 } else { (seq % 5) as f32 };
        let sw = g12::SHADOW_W;
        // Shadow map re-rendered every pass (UNDEFINED -> clear -> SHADER_READ_ONLY)
        let clear = [VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } }];
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.shadow_rp,
            framebuffer: self.shadow_fb,
            renderArea: VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: sw, height: sw } },
            clearValueCount: 1,
            pClearValues: clear.as_ptr(),
        };
        let off0 = 0u64;
        unsafe {
            (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            eng.set_full_viewport_scissor(ctx, sw as i32, sw as i32);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.caster_pipe);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.caster_vb.buf, &off0);
            (ctx.vk.cmd_draw)(eng.cmd, (g12::SHADOW_CASTERS.len() * 6) as u32, 1, 0, 0);
            (ctx.vk.cmd_end_render_pass)(eng.cmd);
        }
        let offs: Vec<u32> = g12::T3D_ORIGINS
            .iter()
            .enumerate()
            .map(|(mode, &(ox, oy))| {
                eng.alloc_ubo_f32(&quad_ubo(
                    [mode as f32, shift, 0.0, 0.0],
                    [ox as f32, oy as f32, 0.0, 0.0],
                    g12::SHADOW_REFS,
                ))
            })
            .collect();
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe { (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe) };
        for (&(ox, oy), off) in g12::T3D_ORIGINS.iter().zip(offs.iter()) {
            set_viewport_scissor(ctx, eng.cmd, (ox, oy, 320, 240), (ox, oy, 320, 240));
            unsafe {
                (ctx.vk.cmd_bind_descriptor_sets)(
                    eng.cmd,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    self.layout,
                    0,
                    1,
                    &self.ds,
                    1,
                    off,
                );
            }
            eng.cmd_draw_unit_quad(ctx);
        }
        eng.set_full_viewport_scissor(ctx, W, H);
    }
    fn probes(&self) -> Vec<Probe> {
        g12::g12_t3d_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, self.dsl);
        destroy_pipe_objs(ctx, &[self.caster_pipe], self.caster_layout, VK_NULL_HANDLE);
        unsafe {
            for &s in &self.samplers {
                (ctx.vk.destroy_sampler)(ctx.device, s, std::ptr::null());
            }
            (ctx.vk.destroy_framebuffer)(ctx.device, self.shadow_fb, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.shadow_rp, std::ptr::null());
        }
        self.caster_vb.destroy(ctx);
        self.tex3d.destroy(ctx);
        self.arr.destroy(ctx);
        self.cube.destroy(ctx);
        self.shadow.destroy(ctx);
    }
}

// ============================================================================
// G12.5 compute_ssbo — SSBO write, barrier, cross-workgroup gather + image store
// ============================================================================

struct VkG12Compute {
    ssbo: VkBuf,
    img: G12Img,
    pool: VkDescriptorPool,
    cs_dsl: VkDescriptorSetLayout,
    cs_layout: VkPipelineLayout,
    cs_pipes: [VkPipeline; 2],
    cs_ds: VkDescriptorSet,
    sampler: VkSampler,
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
}

pub(super) fn create_compute_pipeline(
    ctx: &VkContext,
    layout: VkPipelineLayout,
    words: &[u32],
) -> Result<VkPipeline, String> {
    let create = ctx.vk.create_compute_pipelines.ok_or_else(|| cap("vkCreateComputePipelines missing"))?;
    let module = make_shader_module(ctx, words)?;
    let ci = VkComputePipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            pName: c"main".as_ptr(),
            pSpecializationInfo: std::ptr::null(),
        },
        layout,
        basePipelineHandle: VK_NULL_HANDLE,
        basePipelineIndex: -1,
    };
    let mut pipe = VK_NULL_HANDLE;
    let r = unsafe { create(ctx.device, VK_NULL_HANDLE, 1, &ci, std::ptr::null(), &mut pipe) };
    unsafe { (ctx.vk.destroy_shader_module)(ctx.device, module, std::ptr::null()) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateComputePipelines failed: {}", vk_result_name(r)));
    }
    Ok(pipe)
}

impl VkG12Compute {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let c = &ctx.g12;
        let g = g12::CS_GROUP;
        let groups = [W as u32 / g, H as u32 / g, 1];
        let mut missing = Vec::new();
        if ctx.vk.create_compute_pipelines.is_none() || ctx.vk.cmd_dispatch.is_none() {
            missing.push("vkCreateComputePipelines/vkCmdDispatch entry points".to_string());
        }
        if !c.queue_compute {
            missing.push("COMPUTE bit on the graphics queue family".to_string());
        }
        if c.rgba8_features & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT == 0 {
            missing.push("R8G8B8A8_UNORM storage image".to_string());
        }
        if c.max_compute_invocations < g * g || c.max_compute_wg_size[0] < g || c.max_compute_wg_size[1] < g {
            missing.push(format!(
                "8x8 workgroups (maxComputeWorkGroupInvocations {}, size {:?})",
                c.max_compute_invocations, c.max_compute_wg_size
            ));
        }
        if c.max_compute_wg_count[0] < groups[0] || c.max_compute_wg_count[1] < groups[1] {
            missing.push(format!(
                "{}x{} workgroups (maxComputeWorkGroupCount {:?})",
                groups[0], groups[1], c.max_compute_wg_count
            ));
        }
        if c.max_compute_shared < 64 * 16 {
            missing.push(format!("1 KiB shared memory (maxComputeSharedMemorySize {})", c.max_compute_shared));
        }
        if c.max_stage_storage_buffers < 1 || c.max_stage_storage_images < 1 {
            missing.push("per-stage storage buffer + storage image".to_string());
        }
        if !missing.is_empty() {
            return Err(cap(format!("{} compute lacks {}", vk_label(ctx), missing.join(", "))));
        }
        let ssbo = VkBuf::new(ctx, (W * H * 16) as u64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false)?;
        let mut img = G12Img::new(
            ctx,
            VK_IMAGE_TYPE_2D,
            VK_FORMAT_R8G8B8A8_UNORM,
            (W as u32, H as u32, 1),
            1,
            VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
        )
        .map_err(cap)?;
        img.view = img.make_view(ctx, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1)?;

        // Compute descriptor pool / layout: b0 dynamic UBO, b1 SSBO, b2 storage image
        let pool_sizes = [
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, descriptorCount: 1 },
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: 1 },
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, descriptorCount: 1 },
        ];
        let dpci = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            maxSets: 1,
            poolSizeCount: pool_sizes.len() as u32,
            pPoolSizes: pool_sizes.as_ptr(),
        };
        let mut pool = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_pool)(ctx.device, &dpci, std::ptr::null(), &mut pool) };
        if r != VK_SUCCESS {
            return Err(cap(format!("storage descriptor pool rejected: {}", vk_result_name(r))));
        }
        let binding = |b: u32, t: u32| VkDescriptorSetLayoutBinding {
            binding: b,
            descriptorType: t,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: std::ptr::null(),
        };
        let bindings = [
            binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC),
            binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            binding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        ];
        let lci = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut cs_dsl = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_set_layout)(ctx.device, &lci, std::ptr::null(), &mut cs_dsl) };
        if r != VK_SUCCESS {
            return Err(cap(format!("compute descriptor set layout rejected: {}", vk_result_name(r))));
        }
        let cs_layout = VkEngine::make_pipe_layout(ctx, cs_dsl)?;
        let cs_ds = VkEngine::alloc_ds(ctx, pool, cs_dsl)?;
        let ubo_info = VkDescriptorBufferInfo { buffer: eng.ubo_ring.buf, offset: 0, range: 256 };
        let ssbo_info = VkDescriptorBufferInfo { buffer: ssbo.buf, offset: 0, range: VK_WHOLE_SIZE };
        let img_info = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            imageView: img.view,
            imageLayout: VK_IMAGE_LAYOUT_GENERAL,
        };
        let write = |b: u32, t: u32, bi: *const VkDescriptorBufferInfo, ii: *const VkDescriptorImageInfo| {
            VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: std::ptr::null(),
                dstSet: cs_ds,
                dstBinding: b,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: t,
                pImageInfo: ii,
                pBufferInfo: bi,
                pTexelBufferView: std::ptr::null(),
            }
        };
        let writes = [
            write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, &ubo_info, std::ptr::null()),
            write(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ssbo_info, std::ptr::null()),
            write(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::ptr::null(), &img_info),
        ];
        unsafe {
            (ctx.vk.update_descriptor_sets)(ctx.device, writes.len() as u32, writes.as_ptr(), 0, std::ptr::null())
        };
        let cs1 = create_compute_pipeline(ctx, cs_layout, spv::G12_CS_WRITE_COMP)?;
        let cs2 = create_compute_pipeline(ctx, cs_layout, spv::G12_CS_GATHER_COMP)?;

        let sampler = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let dsl = VkEngine::make_dsl(ctx, 1, 1)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe =
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G12_CS_BLIT_FRAG))?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[(1, img.view)], &[(9, sampler)]);

        // Storage image starts in SHADER_READ_ONLY_OPTIMAL (the per-pass steady state)
        eng.begin_cmd(ctx)?;
        cmd_barrier_image(
            ctx,
            eng.cmd,
            img.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
            1,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        );
        eng.submit_and_wait(ctx)?;
        eprintln!(
            "[g12] compute_ssbo: {} compute, std430 SSBO {} B, R8G8B8A8_UNORM storage image, {}x{} groups of 8x8",
            vk_label(ctx),
            W * H * 16,
            groups[0],
            groups[1]
        );
        Ok(Self { ssbo, img, pool, cs_dsl, cs_layout, cs_pipes: [cs1, cs2], cs_ds, sampler, dsl, layout, pipe, ds })
    }
}

impl VkWorkload for VkG12Compute {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let phase = if probe { 0.0 } else { g12::cs_phase(seq) };
        let dispatch = ctx.vk.cmd_dispatch.expect("checked at creation");
        let cs_off = eng.alloc_ubo_f32(&[phase, 0.0, 0.0, 0.0]);
        let blit_off = eng.alloc_ubo_f32(&quad_ubo([0.0; 4], [0.0; 4], [0.0; 4]));
        let g = g12::CS_GROUP;
        let cmd = eng.cmd;
        // Previous pass: fragment reads of the image + compute reads of the SSBO -> this pass' writes
        let to_general = color_image_barrier(
            self.img.image,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
        );
        cmd_memory_barrier(
            ctx,
            cmd,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            Some(&to_general),
        );
        unsafe {
            (ctx.vk.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.cs_layout,
                0,
                1,
                &self.cs_ds,
                1,
                &cs_off,
            );
            (ctx.vk.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.cs_pipes[0]);
            dispatch(cmd, W as u32 / g, H as u32 / g, 1);
        }
        // SSBO write -> SSBO read (cross-workgroup gather)
        cmd_memory_barrier(
            ctx,
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
            None,
        );
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.cs_pipes[1]);
            dispatch(cmd, W as u32 / g, H as u32 / g, 1);
        }
        // Image store -> fragment texelFetch
        let to_read = color_image_barrier(
            self.img.image,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        );
        cmd_memory_barrier(
            ctx,
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
            Some(&to_read),
        );
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds,
                1,
                &blit_off,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        g12::g12_cs_probes()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, self.dsl);
        destroy_pipe_objs(ctx, &self.cs_pipes, self.cs_layout, self.cs_dsl);
        unsafe {
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler, std::ptr::null());
            (ctx.vk.destroy_descriptor_pool)(ctx.device, self.pool, std::ptr::null());
        }
        let _ = self.ds;
        self.ssbo.destroy(ctx);
        self.img.destroy(ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_exchange_synchronizes_all_workgroup_lanes_in_the_shipped_shader() {
        // Check the emitted words. A correct initialization barrier in the
        // entry wrapper cannot repair a subgroup-only exchange in its callee.
        let mut words = &spv::G12_CS_GATHER_COMP[5..];
        let mut constants = std::collections::HashMap::new();
        let mut barriers = 0;
        while let Some(&word) = words.first() {
            let len = (word >> 16) as usize;
            assert!(len != 0 && len <= words.len());
            let (inst, tail) = words.split_at(len);
            match word & 0xffff {
                43 if len == 4 => {
                    constants.insert(inst[2], inst[3]);
                }
                224 => {
                    assert_eq!(len, 4);
                    assert_eq!(constants[&inst[1]], 2, "execution scope must be Workgroup");
                    assert_eq!(constants[&inst[2]], 2, "memory scope must be Workgroup");
                    assert_eq!(constants[&inst[3]] & 0x108, 0x108, "AcquireRelease and WorkgroupMemory");
                    barriers += 1;
                }
                _ => {}
            }
            words = tail;
        }
        assert!(barriers >= 2, "missing initialization or peer-exchange barrier");
    }

    #[test]
    fn transient_attachment_usage_is_distinct_from_input_attachment_usage() {
        assert_eq!(VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, 0x40);
        assert_eq!(VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, 0x80);
    }
}
