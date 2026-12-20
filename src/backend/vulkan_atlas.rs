//! G11.4 `fbo_feedback_atlas` on Vulkan 1.0 (child module of `vulkan_work`).
//! Same op list as GLES (`cpu_ref_atlas`): every sub-rect copy is a native
//! `vkCmdCopyImage` from the atlas colour attachment into a separate image,
//! with explicit layout barriers, sampled straight back into the atlas in a
//! new LOAD/STORE render pass with RGB-only writes, scissor and blending.

use super::*;
use crate::cpu_ref_atlas::{self as fa, Blend, Op, Source, Target};

const RGB_MASK: VkFlags = 0x7;

fn layout_sync(layout: u32) -> (VkFlags, VkFlags) {
    match layout {
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => (
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        ),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT),
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT),
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT),
        _ => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
    }
}

fn barrier(ctx: &VkContext, cmd: VkCommandBuffer, image: VkImage, old: u32, new: u32) {
    let (ss, sa) = layout_sync(old);
    let (ds, da) = layout_sync(new);
    cmd_barrier_image(ctx, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, old, new, ss, sa, ds, da);
}

fn color_render_pass(ctx: &VkContext, clear: bool) -> Result<VkRenderPass, String> {
    let att = VkAttachmentDescription {
        flags: 0,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        samples: VK_SAMPLE_COUNT_1_BIT,
        loadOp: if clear { VK_ATTACHMENT_LOAD_OP_CLEAR } else { VK_ATTACHMENT_LOAD_OP_LOAD },
        storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
        initialLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    let col_ref = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    let sub = VkSubpassDescription {
        flags: 0,
        pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
        inputAttachmentCount: 0,
        pInputAttachments: std::ptr::null(),
        colorAttachmentCount: 1,
        pColorAttachments: &col_ref,
        pResolveAttachments: std::ptr::null(),
        pDepthStencilAttachment: std::ptr::null(),
        preserveAttachmentCount: 0,
        pPreserveAttachments: std::ptr::null(),
    };
    let rpci = VkRenderPassCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        attachmentCount: 1,
        pAttachments: &att,
        subpassCount: 1,
        pSubpasses: &sub,
        dependencyCount: 0,
        pDependencies: std::ptr::null(),
    };
    let mut rp = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_render_pass)(ctx.device, &rpci, std::ptr::null(), &mut rp) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateRenderPass (atlas) failed: {}", vk_result_name(r)));
    }
    Ok(rp)
}

fn framebuffer(ctx: &VkContext, rp: VkRenderPass, view: VkImageView, w: i32, h: i32) -> Result<VkFramebuffer, String> {
    let fbci = VkFramebufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        renderPass: rp,
        attachmentCount: 1,
        pAttachments: &view,
        width: w as u32,
        height: h as u32,
        layers: 1,
    };
    let mut fb = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), &mut fb) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateFramebuffer (atlas) failed: {}", vk_result_name(r)));
    }
    Ok(fb)
}

fn blend_state(blend: Blend, write_alpha: bool) -> VkPipelineColorBlendAttachmentState {
    let (enable, dst) = match blend {
        Blend::Replace => (VK_FALSE, VK_BLEND_FACTOR_ZERO),
        Blend::Add => (VK_TRUE, VK_BLEND_FACTOR_ONE),
        Blend::AddConst => (VK_TRUE, VK_BLEND_FACTOR_CONSTANT_COLOR),
    };
    VkPipelineColorBlendAttachmentState {
        blendEnable: enable,
        srcColorBlendFactor: VK_BLEND_FACTOR_ONE,
        dstColorBlendFactor: dst,
        colorBlendOp: VK_BLEND_OP_ADD,
        srcAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
        dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
        alphaBlendOp: VK_BLEND_OP_ADD,
        colorWriteMask: if write_alpha { VK_COLOR_COMPONENT_ALL } else { RGB_MASK },
    }
}

/// Pipeline variants: (renders into the ring?, blend, writes alpha).
const VARIANTS: [(bool, Blend, bool); 6] = [
    (false, Blend::Replace, true),
    (false, Blend::Replace, false),
    (false, Blend::Add, false),
    (false, Blend::AddConst, false),
    (true, Blend::Replace, true),
    (true, Blend::Add, false),
];

pub(super) struct VkFeedbackAtlas {
    src: VkTex,
    prod: VkTex,
    atlas: VkTex,
    copy: VkTex,
    sampler: VkSampler,
    rp_clear: VkRenderPass,
    rp_load: VkRenderPass,
    fb_prod: VkFramebuffer,
    fb_atlas: VkFramebuffer,
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipes: Vec<VkPipeline>,
    /// Descriptor sets for Src, Prod, CopyTex, Atlas.
    sets: [VkDescriptorSet; 4],
    vb: VkBuf,
    ib: VkBuf,
    /// `GPU_BENCH_TEST_FAULT=skip_copy`: drop the third copy (verifier self-test).
    skip_copy: bool,
}

impl VkFeedbackAtlas {
    pub(super) fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let mk = |w: i32, h: i32, usage: VkFlags| {
            VkTex::new(
                ctx,
                w as u32,
                h as u32,
                VK_FORMAT_R8G8B8A8_UNORM,
                1,
                1,
                usage,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )
        };
        let src = mk(fa::SRC_W, fa::SRC_H, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)?;
        let prod = mk(fa::PROD_W, fa::PROD_H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)?;
        let atlas = mk(
            fa::ATLAS_W,
            fa::ATLAS_H,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        )?;
        let copy = mk(fa::ATLAS_W, fa::ATLAS_H, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)?;
        eng.upload_image_2d(ctx, &src, 0, 0, fa::SRC_W as u32, fa::SRC_H as u32, &fa::src_texture_bytes())?;
        // Steady state between passes: every image in SHADER_READ_ONLY_OPTIMAL.
        eng.begin_cmd(ctx)?;
        for img in [&prod, &atlas, &copy] {
            barrier(ctx, eng.cmd, img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        eng.submit_and_wait(ctx)?;

        let sampler = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let rp_clear = color_render_pass(ctx, true)?;
        let rp_load = color_render_pass(ctx, false)?;
        let fb_prod = framebuffer(ctx, rp_clear, prod.view, fa::PROD_W, fa::PROD_H)?;
        let fb_atlas = framebuffer(ctx, rp_clear, atlas.view, fa::ATLAS_W, fa::ATLAS_H)?;
        let dsl = VkEngine::make_dsl(ctx, 1, 1)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let mut pipes = Vec::new();
        for &(ring, blend, write_alpha) in &VARIANTS {
            let mut desc = PipelineDesc::quad(spv::G11_ATLAS_VERT, spv::G11_ATLAS_FRAG);
            desc.blends = vec![blend_state(blend, write_alpha)];
            desc.blend_constants = fa::BLEND_CONST.map(|c| c as f32 / 255.0);
            pipes.push(create_pipeline(ctx, if ring { eng.rp_clear } else { rp_load }, layout, &desc)?);
        }
        let mut sets = [VK_NULL_HANDLE; 4];
        for (set, view) in sets.iter_mut().zip([src.view, prod.view, copy.view, atlas.view]) {
            *set = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
            VkEngine::write_ds(ctx, *set, eng.ubo_ring.buf, 256, &[(1, view)], &[(9, sampler)]);
        }
        let g = fa::geometry();
        let vb = VkBuf::from_slice(ctx, &g.verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let ib = VkBuf::from_slice(ctx, &g.indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        eprintln!(
            "[g11] fbo_feedback_atlas: Vulkan vkCmdCopyImage x6 into a separate image, {} indexed tris/pass, {:.3} MPix/pass",
            fa::triangles_per_pass(),
            fa::mpix_per_pass()
        );
        Ok(Self {
            src,
            prod,
            atlas,
            copy,
            sampler,
            rp_clear,
            rp_load,
            fb_prod,
            fb_atlas,
            dsl,
            layout,
            pipes,
            sets,
            vb,
            ib,
            skip_copy: injected_fault().as_deref() == Some("skip_copy"),
        })
    }

    fn begin(&self, ctx: &VkContext, eng: &VkEngine, clear: bool, fb: VkFramebuffer, w: i32, h: i32, col: [u8; 4]) {
        let cv = [VkClearValue { color: clear_col_f32(col) }];
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: if clear { self.rp_clear } else { self.rp_load },
            framebuffer: fb,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: w as u32, height: h as u32 },
            },
            clearValueCount: if clear { 1 } else { 0 },
            pClearValues: if clear { cv.as_ptr() } else { std::ptr::null() },
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE) };
    }

    /// Ends the open producer / atlas render pass, keeping layout bookkeeping.
    fn end_open(&self, ctx: &VkContext, cmd: VkCommandBuffer, open: &mut Option<Target>) {
        match open.take() {
            Some(Target::Producer) => unsafe {
                (ctx.vk.cmd_end_render_pass)(cmd);
                barrier(
                    ctx,
                    cmd,
                    self.prod.image,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                );
            },
            Some(Target::Atlas) => unsafe { (ctx.vk.cmd_end_render_pass)(cmd) },
            Some(Target::Ring) => unreachable!("the ring pass is always last"),
            None => {}
        }
    }
}

impl VkWorkload for VkFeedbackAtlas {
    fn render_path(&self) -> Option<RenderPath> {
        Some(RenderPath::CopyImage)
    }
    fn per_pass(&self) -> f64 {
        fa::mpix_per_pass()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = fa::atlas_shift(seq, probe);
        let cmd = eng.cmd;
        let mut open: Option<Target> = None;
        let mut atlas_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        let mut copy_no = 0;
        for op in &fa::geometry().ops {
            match op {
                Op::ClearAtlas => {
                    self.end_open(ctx, cmd, &mut open);
                    barrier(ctx, cmd, self.atlas.image, atlas_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                    atlas_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    self.begin(ctx, eng, true, self.fb_atlas, fa::ATLAS_W, fa::ATLAS_H, fa::ATLAS_CLEAR);
                    open = Some(Target::Atlas);
                }
                Op::Copy(c) => {
                    self.end_open(ctx, cmd, &mut open);
                    copy_no += 1;
                    if self.skip_copy && copy_no == 3 {
                        continue;
                    }
                    barrier(ctx, cmd, self.atlas.image, atlas_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                    atlas_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    barrier(
                        ctx,
                        cmd,
                        self.copy.image,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    );
                    let layers = VkImageSubresourceLayers {
                        aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mipLevel: 0,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    };
                    let region = VkImageCopy {
                        srcSubresource: layers,
                        srcOffset: VkOffset3D { x: c.src.0, y: c.src.1, z: 0 },
                        dstSubresource: layers,
                        dstOffset: VkOffset3D { x: c.dst.0, y: c.dst.1, z: 0 },
                        extent: VkExtent3D { width: c.size.0 as u32, height: c.size.1 as u32, depth: 1 },
                    };
                    unsafe {
                        (ctx.vk.cmd_copy_image)(
                            cmd,
                            self.atlas.image,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            self.copy.image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            1,
                            &region,
                        );
                    }
                    barrier(
                        ctx,
                        cmd,
                        self.copy.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    );
                }
                Op::Draw(d) => {
                    if open != Some(d.target) {
                        self.end_open(ctx, cmd, &mut open);
                        match d.target {
                            Target::Producer => {
                                barrier(
                                    ctx,
                                    cmd,
                                    self.prod.image,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                );
                                self.begin(ctx, eng, true, self.fb_prod, fa::PROD_W, fa::PROD_H, [0; 4]);
                            }
                            Target::Atlas => {
                                barrier(
                                    ctx,
                                    cmd,
                                    self.atlas.image,
                                    atlas_layout,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                );
                                atlas_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                self.begin(ctx, eng, false, self.fb_atlas, fa::ATLAS_W, fa::ATLAS_H, [0; 4]);
                            }
                            Target::Ring => {
                                barrier(
                                    ctx,
                                    cmd,
                                    self.atlas.image,
                                    atlas_layout,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                );
                                atlas_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
                            }
                        }
                        open = Some(d.target);
                    }
                    let (tw, th) = match d.target {
                        Target::Producer => (fa::PROD_W, fa::PROD_H),
                        Target::Atlas => (fa::ATLAS_W, fa::ATLAS_H),
                        Target::Ring => (W, H),
                    };
                    let (sx, sy, sw, sh) = d.scissor.unwrap_or((0, 0, tw, th));
                    let vp = VkViewport {
                        x: 0.0,
                        y: 0.0,
                        width: tw as f32,
                        height: th as f32,
                        minDepth: 0.0,
                        maxDepth: 1.0,
                    };
                    let sc = VkRect2D {
                        offset: VkOffset2D { x: sx, y: sy },
                        extent: VkExtent2D { width: sw as u32, height: sh as u32 },
                    };
                    let su = if d.shifted { shift as f32 / fa::SRC_W as f32 } else { 0.0 };
                    let off = eng.alloc_ubo_f32(&[d.k[0], d.k[1], 0.0, 0.0, su, 0.0, 0.0, 0.0]);
                    let ring = d.target == Target::Ring;
                    let pi = VARIANTS
                        .iter()
                        .position(|&v| v == (ring, d.blend, d.write_alpha))
                        .expect("atlas pipeline variant");
                    let set = match d.source {
                        Source::Src => self.sets[0],
                        Source::Prod => self.sets[1],
                        Source::CopyTex => self.sets[2],
                        Source::Atlas => self.sets[3],
                    };
                    let zero = 0u64;
                    unsafe {
                        (ctx.vk.cmd_set_viewport)(cmd, 0, 1, &vp);
                        (ctx.vk.cmd_set_scissor)(cmd, 0, 1, &sc);
                        (ctx.vk.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipes[pi]);
                        (ctx.vk.cmd_bind_descriptor_sets)(
                            cmd,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            self.layout,
                            0,
                            1,
                            &set,
                            1,
                            &off,
                        );
                        (ctx.vk.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.vb.buf, &zero);
                        (ctx.vk.cmd_bind_index_buffer)(cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT16);
                        (ctx.vk.cmd_draw_indexed)(cmd, d.index_count, 1, d.first_index, 0, 0);
                    }
                }
            }
        }
        // The ring render pass stays open for the chain stamp; restore full viewport/scissor.
        eng.set_full_viewport_scissor(ctx, W, H);
    }
    fn probes(&self) -> Vec<Probe> {
        // The whole frame is verified by `cpu_ref_atlas::verify_atlas_frame`.
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            for &p in &self.pipes {
                (ctx.vk.destroy_pipeline)(ctx.device, p, std::ptr::null());
            }
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.fb_prod, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.fb_atlas, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp_clear, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp_load, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler, std::ptr::null());
        }
        self.vb.destroy(ctx);
        self.ib.destroy(ctx);
        for t in [&self.src, &self.prod, &self.atlas, &self.copy] {
            t.destroy(ctx);
        }
    }
}
