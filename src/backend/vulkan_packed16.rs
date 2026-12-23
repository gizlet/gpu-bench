//! G11.6 `packed16_fbo_es2` on Vulkan 1.0 (child module of `vulkan_work`).
//!
//! Binds six separate unpacked vertex streams (bindings 0..6), samples the three
//! 16-bit packed textures (using native `R5G6B5`/`R4G4B4A4`/`R5G5B5A1` when
//! advertised by `vkGetPhysicalDeviceFormatProperties`, falling back cleanly to
//! exact decoded `R8G8B8A8_UNORM`), renders Pass 1 into an offscreen FBO (native
//! `VK_FORMAT_R5G6B5_UNORM_PACK16` when supported, else `R8G8B8A8_UNORM`) with
//! `mat3` column assignment and `distance()`, then composites into the 4-FBO ring.

use super::*;
use crate::packed16_fbo as p16;

fn make_offscreen_rp(ctx: &VkContext, fmt: u32) -> Result<VkRenderPass, String> {
    let att = VkAttachmentDescription {
        flags: 0,
        format: fmt,
        samples: VK_SAMPLE_COUNT_1_BIT,
        loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
        storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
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
        return Err(format!("vkCreateRenderPass (packed16) failed: {}", vk_result_name(r)));
    }
    Ok(rp)
}

fn upload_packed_or_rgba8(
    ctx: &VkContext,
    eng: &mut VkEngine,
    native_fmt: u32,
    features: VkFlags,
    packed_words: &[u16],
    rgba8_fallback: Vec<u8>,
) -> Result<(VkTex, u32), String> {
    let usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT != 0 {
        if let Ok(tex) = VkTex::new(
            ctx,
            p16::TEX_SIZE,
            p16::TEX_SIZE,
            native_fmt,
            1,
            1,
            usage,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        ) {
            let bytes = p16::words_as_bytes(packed_words);
            if eng.upload_image_2d(ctx, &tex, 0, 0, p16::TEX_SIZE, p16::TEX_SIZE, &bytes).is_ok() {
                return Ok((tex, native_fmt));
            }
            tex.destroy(ctx);
        }
    }
    let tex = VkTex::new(
        ctx,
        p16::TEX_SIZE,
        p16::TEX_SIZE,
        VK_FORMAT_R8G8B8A8_UNORM,
        1,
        1,
        usage,
        0,
        VK_IMAGE_VIEW_TYPE_2D,
        VK_IMAGE_ASPECT_COLOR_BIT,
        identity_swizzle(),
    )?;
    eng.upload_image_2d(ctx, &tex, 0, 0, p16::TEX_SIZE, p16::TEX_SIZE, &rgba8_fallback)?;
    Ok((tex, VK_FORMAT_R8G8B8A8_UNORM))
}

pub(super) struct VkPacked16Fbo {
    vbs: [VkBuf; 6],
    ib: VkBuf,
    index_count: u32,
    texs: [VkTex; 3],
    fbo_tex: VkTex,
    fbo_in_shader_read: bool,
    rp_off: VkRenderPass,
    fb_off: VkFramebuffer,
    sampler_repeat: VkSampler,
    sampler_clamp: VkSampler,
    dsl1: VkDescriptorSetLayout,
    layout1: VkPipelineLayout,
    pipe1: VkPipeline,
    ds1: VkDescriptorSet,
    dsl2: VkDescriptorSetLayout,
    layout2: VkPipelineLayout,
    pipe2: VkPipeline,
    ds2: VkDescriptorSet,
}

impl VkPacked16Fbo {
    pub(super) fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let m = p16::mesh();
        let vbs = [
            VkBuf::from_slice(ctx, &m.pos, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.uv, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.color, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.normal, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.tangent, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.weights, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
        ];
        let ib = VkBuf::from_slice(ctx, &m.indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;

        let (t565, f565) = upload_packed_or_rgba8(
            ctx,
            eng,
            VK_FORMAT_R5G6B5_UNORM_PACK16,
            ctx.fmt_r5g6b5,
            p16::tex565_words(),
            p16::tex565_rgba8_bytes(),
        )?;
        let (t4444, f4444) = upload_packed_or_rgba8(
            ctx,
            eng,
            VK_FORMAT_R4G4B4A4_UNORM_PACK16,
            ctx.fmt_r4g4b4a4,
            p16::tex4444_words(),
            p16::tex4444_rgba8_bytes(),
        )?;
        let (t5551, f5551) = upload_packed_or_rgba8(
            ctx,
            eng,
            VK_FORMAT_R5G5B5A1_UNORM_PACK16,
            ctx.fmt_r5g5b5a1,
            p16::tex5551_words(),
            p16::tex5551_rgba8_bytes(),
        )?;

        let fbo_need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        let fbo_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        let (fbo_tex, fbo_fmt) = if ctx.fmt_r5g6b5 & fbo_need == fbo_need {
            match VkTex::new(
                ctx,
                W as u32,
                H as u32,
                VK_FORMAT_R5G6B5_UNORM_PACK16,
                1,
                1,
                fbo_usage,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            ) {
                Ok(t) => (t, VK_FORMAT_R5G6B5_UNORM_PACK16),
                Err(_) => (
                    VkTex::new(
                        ctx,
                        W as u32,
                        H as u32,
                        VK_FORMAT_R8G8B8A8_UNORM,
                        1,
                        1,
                        fbo_usage,
                        0,
                        VK_IMAGE_VIEW_TYPE_2D,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        identity_swizzle(),
                    )?,
                    VK_FORMAT_R8G8B8A8_UNORM,
                ),
            }
        } else {
            (
                VkTex::new(
                    ctx,
                    W as u32,
                    H as u32,
                    VK_FORMAT_R8G8B8A8_UNORM,
                    1,
                    1,
                    fbo_usage,
                    0,
                    VK_IMAGE_VIEW_TYPE_2D,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    identity_swizzle(),
                )?,
                VK_FORMAT_R8G8B8A8_UNORM,
            )
        };

        let rp_off = make_offscreen_rp(ctx, fbo_fmt)?;
        let fbci = VkFramebufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderPass: rp_off,
            attachmentCount: 1,
            pAttachments: &fbo_tex.view,
            width: W as u32,
            height: H as u32,
            layers: 1,
        };
        let mut fb_off = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), &mut fb_off) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateFramebuffer (packed16) failed: {}", vk_result_name(r)));
        }

        let sampler_repeat =
            make_sampler(ctx, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0.0)?;
        let sampler_clamp = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;

        let dsl1 = VkEngine::make_dsl(ctx, 3, 1)?;
        let layout1 = VkEngine::make_pipe_layout(ctx, dsl1)?;
        let mut p1 = PipelineDesc::quad(spv::G11_PACKED16_PASS1_VERT, spv::G11_PACKED16_PASS1_FRAG);
        p1.bindings = [12u32, 8, 4, 12, 12, 16]
            .into_iter()
            .enumerate()
            .map(|(binding, stride)| VkVertexInputBindingDescription {
                binding: binding as u32,
                stride,
                inputRate: VK_VERTEX_INPUT_RATE_VERTEX,
            })
            .collect();
        p1.attribs = [
            VK_FORMAT_R32G32B32_SFLOAT,
            VK_FORMAT_R32G32_SFLOAT,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_FORMAT_R32G32B32_SFLOAT,
            VK_FORMAT_R32G32B32_SFLOAT,
            VK_FORMAT_R32G32B32A32_SFLOAT,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, format)| VkVertexInputAttributeDescription {
            location: i as u32,
            binding: i as u32,
            format,
            offset: 0,
        })
        .collect();
        let pipe1 = create_pipeline(ctx, rp_off, layout1, &p1)?;
        let ds1 = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl1)?;
        VkEngine::write_ds(
            ctx,
            ds1,
            eng.ubo_ring.buf,
            256,
            &[(1, t565.view), (2, t4444.view), (3, t5551.view)],
            &[(9, sampler_repeat)],
        );

        let dsl2 = VkEngine::make_dsl(ctx, 1, 1)?;
        let layout2 = VkEngine::make_pipe_layout(ctx, dsl2)?;
        let pipe2 = create_pipeline(
            ctx,
            eng.rp_clear,
            layout2,
            &PipelineDesc::quad(spv::QUAD_VERT, spv::G11_PACKED16_PASS2_FRAG),
        )?;
        let ds2 = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl2)?;
        VkEngine::write_ds(ctx, ds2, eng.ubo_ring.buf, 256, &[(1, fbo_tex.view)], &[(9, sampler_clamp)]);

        eprintln!(
            "[g11] packed16_fbo_es2: Vulkan 6 unpacked bindings, texs=({},{},{}), fbo={}",
            vk_format_name(f565),
            vk_format_name(f4444),
            vk_format_name(f5551),
            vk_format_name(fbo_fmt),
        );

        Ok(Self {
            vbs,
            ib,
            index_count: m.indices.len() as u32,
            texs: [t565, t4444, t5551],
            fbo_tex,
            fbo_in_shader_read: false,
            rp_off,
            fb_off,
            sampler_repeat,
            sampler_clamp,
            dsl1,
            layout1,
            pipe1,
            ds1,
            dsl2,
            layout2,
            pipe2,
            ds2,
        })
    }
}

impl VkWorkload for VkPacked16Fbo {
    fn per_pass(&self) -> f64 {
        p16::mpix_per_pass()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0.0 } else { (seq % 13) as f32 };
        let mut ubo1 = [0.0f32; 24];
        ubo1[..8].copy_from_slice(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        ubo1[8] = shift;
        let off1 = eng.alloc_ubo_f32(&ubo1);
        let off2 = eng.alloc_ubo_f32(&ubo1);

        // Pass 1: 6 unpacked vertex bindings -> offscreen FBO
        if self.fbo_in_shader_read {
            cmd_barrier_image(
                ctx,
                eng.cmd,
                self.fbo_tex.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            );
        }
        let clear_cv = VkClearValue { color: clear_col_f32(cpu_ref::CLEAR_BG) };
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.rp_off,
            framebuffer: self.fb_off,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 1,
            pClearValues: &clear_cv,
        };
        let bufs =
            [self.vbs[0].buf, self.vbs[1].buf, self.vbs[2].buf, self.vbs[3].buf, self.vbs[4].buf, self.vbs[5].buf];
        let offs = [0u64; 6];
        unsafe {
            (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            eng.set_full_viewport_scissor(ctx, W, H);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe1);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout1,
                0,
                1,
                &self.ds1,
                1,
                &off1,
            );
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 6, bufs.as_ptr(), offs.as_ptr());
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, self.index_count, 1, 0, 0, 0);
            (ctx.vk.cmd_end_render_pass)(eng.cmd);
        }

        // Transition offscreen FBO color -> SHADER_READ_ONLY_OPTIMAL
        cmd_barrier_image(
            ctx,
            eng.cmd,
            self.fbo_tex.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
            1,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        );
        self.fbo_in_shader_read = true;

        // Pass 2: composite into ring target (render pass left open for chain stamp)
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe2);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout2,
                0,
                1,
                &self.ds2,
                1,
                &off2,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe1, std::ptr::null());
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe2, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout1, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout2, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl1, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl2, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler_repeat, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler_clamp, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.fb_off, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp_off, std::ptr::null());
        }
        self.fbo_tex.destroy(ctx);
        for t in &self.texs {
            t.destroy(ctx);
        }
        for vb in &self.vbs {
            vb.destroy(ctx);
        }
        self.ib.destroy(ctx);
    }
}
