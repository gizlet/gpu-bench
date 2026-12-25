//! G11.8 `voxel_compact_instanced` on Vulkan 1.0 (child module of `vulkan_work`).

use super::*;
use crate::voxel_compact as vc;

fn make_offscreen_col_depth_rp(ctx: &VkContext) -> Result<VkRenderPass, String> {
    let atts = [
        VkAttachmentDescription {
            flags: 0,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        },
        VkAttachmentDescription {
            flags: 0,
            format: ctx.depth_format,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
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
        return Err(format!("vkCreateRenderPass (voxel) failed: {}", vk_result_name(r)));
    }
    Ok(rp)
}

pub(super) struct VkVoxelCompact {
    static_vbs: Vec<VkBuf>,
    prev_dyn_vbs: Vec<VkBuf>,
    box_vb: VkBuf,
    hud_vb: VkBuf,
    hud_ib: VkBuf,
    atlas_tex: VkTex,
    off_col: VkTex,
    off_dep: VkTex,
    off_in_shader_read: bool,
    rp_off: VkRenderPass,
    fb_off: VkFramebuffer,
    sampler: VkSampler,
    dsl_t: VkDescriptorSetLayout,
    layout_t: VkPipelineLayout,
    pipe_t: VkPipeline,
    ds_t: VkDescriptorSet,
    dsl_i: VkDescriptorSetLayout,
    layout_i: VkPipelineLayout,
    pipe_i: VkPipeline,
    ds_i: VkDescriptorSet,
    dsl_c: VkDescriptorSetLayout,
    layout_c: VkPipelineLayout,
    pipe_c: VkPipeline,
    ds_c: VkDescriptorSet,
    layout_h: VkPipelineLayout,
    pipe_h: VkPipeline,
    inst_ubo_base: Vec<f32>,
}

impl VkVoxelCompact {
    pub(super) fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let mut static_vbs = Vec::with_capacity(vc::STATIC_CHUNKS);
        for i in 0..vc::STATIC_CHUNKS {
            static_vbs.push(VkBuf::from_slice(ctx, &vc::chunk_verts_16(i, 0), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?);
        }
        let box_vb = VkBuf::from_slice(ctx, vc::cube_verts(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;

        let mut hv = Vec::with_capacity(8 * 7);
        let mut hi = Vec::<u16>::with_capacity(12);
        for (bi, (rect, col)) in
            [(vc::HUD_TOP_RECT, vc::HUD_TOP_COLOR), (vc::HUD_BOT_RECT, vc::HUD_BOT_COLOR)].into_iter().enumerate()
        {
            let x0 = rect[0] as f32 / (W as f32 * 0.5) - 1.0;
            let y0 = rect[1] as f32 / (H as f32 * 0.5) - 1.0;
            let x1 = rect[2] as f32 / (W as f32 * 0.5) - 1.0;
            let y1 = rect[3] as f32 / (H as f32 * 0.5) - 1.0;
            let cf = col.map(|c| c as f32 / 255.0);
            for (px, py) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                hv.extend_from_slice(&[px, py, 0.0, cf[0], cf[1], cf[2], cf[3]]);
            }
            let b = (bi * 4) as u16;
            hi.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let hud_vb = VkBuf::from_slice(ctx, &hv, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let hud_ib = VkBuf::from_slice(ctx, &hi, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;

        let atlas_tex = VkTex::new(
            ctx,
            vc::ATLAS_SIZE,
            vc::ATLAS_SIZE,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        eng.upload_image_2d(ctx, &atlas_tex, 0, 0, vc::ATLAS_SIZE, vc::ATLAS_SIZE, vc::atlas_rgba())?;

        let off_col = VkTex::new(
            ctx,
            W as u32,
            H as u32,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        let off_dep = VkTex::new(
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
        let rp_off = make_offscreen_col_depth_rp(ctx)?;
        let views = [off_col.view, off_dep.view];
        let fbci = VkFramebufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderPass: rp_off,
            attachmentCount: 2,
            pAttachments: views.as_ptr(),
            width: W as u32,
            height: H as u32,
            layers: 1,
        };
        let mut fb_off = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), &mut fb_off) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateFramebuffer (voxel) failed: {}", vk_result_name(r)));
        }

        let sampler = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;

        // Terrain pipeline (mandatory Vulkan 1.0 16B integer vertex formats)
        let dsl_t = VkEngine::make_dsl(ctx, 1, 1)?;
        let layout_t = VkEngine::make_pipe_layout(ctx, dsl_t)?;
        let desc_t = PipelineDesc {
            vs: spv::G11_VOXEL_TERRAIN_VERT,
            fs: spv::G11_VOXEL_TERRAIN_FRAG,
            bindings: vec![VkVertexInputBindingDescription {
                binding: 0,
                stride: 16,
                inputRate: VK_VERTEX_INPUT_RATE_VERTEX,
            }],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R16G16B16A16_SINT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription { location: 1, binding: 0, format: VK_FORMAT_R8G8_UINT, offset: 8 },
                VkVertexInputAttributeDescription {
                    location: 2,
                    binding: 0,
                    format: VK_FORMAT_R8G8B8A8_UINT,
                    offset: 12,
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
            blend_constants: [0.0; 4],
        };
        let pipe_t = create_pipeline(ctx, rp_off, layout_t, &desc_t)?;
        let ds_t = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_t)?;
        VkEngine::write_ds(ctx, ds_t, eng.ubo_ring.buf, 256, &[(1, atlas_tex.view)], &[(9, sampler)]);

        // Instanced box pipeline (reads gl_InstanceIndex into UBO arrays)
        let dsl_i = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout_i = VkEngine::make_pipe_layout(ctx, dsl_i)?;
        let desc_i = PipelineDesc {
            vs: spv::G11_VOXEL_INST_VERT,
            fs: spv::G11_VOXEL_INST_FRAG,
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
            ..desc_t.clone()
        };
        let pipe_i = create_pipeline(ctx, rp_off, layout_i, &desc_i)?;
        let ds_i = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_i)?;
        VkEngine::write_ds(ctx, ds_i, eng.ubo_ring.buf, 2048, &[], &[]);

        // Composite pipeline into ring target
        let dsl_c = VkEngine::make_dsl(ctx, 1, 1)?;
        let layout_c = VkEngine::make_pipe_layout(ctx, dsl_c)?;
        let pipe_c = create_pipeline(
            ctx,
            eng.rp_clear,
            layout_c,
            &PipelineDesc::quad(spv::QUAD_VERT, spv::G11_VOXEL_COMP_FRAG),
        )?;
        let ds_c = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_c)?;
        VkEngine::write_ds(ctx, ds_c, eng.ubo_ring.buf, 256, &[(1, off_col.view)], &[(9, sampler)]);

        // Alpha-blended HUD overlay pipeline
        let layout_h = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let desc_h = PipelineDesc {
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
            blends: vec![VkPipelineColorBlendAttachmentState {
                blendEnable: VK_TRUE,
                srcColorBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
                dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                colorBlendOp: VK_BLEND_OP_ADD,
                srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
                dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                alphaBlendOp: VK_BLEND_OP_ADD,
                colorWriteMask: 0xF,
            }],
            ..PipelineDesc::quad(spv::SOLID_2D_VERT, spv::SOLID_FRAG)
        };
        let pipe_h = create_pipeline(ctx, eng.rp_clear, layout_h, &desc_h)?;

        let mut inst_ubo_base = Vec::with_capacity(vc::INST_COUNT * 20);
        for m in vc::inst_models() {
            inst_ubo_base.extend_from_slice(&m);
        }
        inst_ubo_base.resize(vc::INST_COUNT * 20, 0.0);

        eprintln!(
            "[g11] voxel_compact_instanced: Vulkan R16G16B16A16_SINT+R8G8_UINT+R8G8B8A8_UINT (16B), {} static + 2 dynamic/frame, {} instanced boxes",
            vc::STATIC_CHUNKS,
            vc::INST_COUNT
        );

        Ok(Self {
            static_vbs,
            prev_dyn_vbs: Vec::new(),
            box_vb,
            hud_vb,
            hud_ib,
            atlas_tex,
            off_col,
            off_dep,
            off_in_shader_read: false,
            rp_off,
            fb_off,
            sampler,
            dsl_t,
            layout_t,
            pipe_t,
            ds_t,
            dsl_i,
            layout_i,
            pipe_i,
            ds_i,
            dsl_c,
            layout_c,
            pipe_c,
            ds_c,
            layout_h,
            pipe_h,
            inst_ubo_base,
        })
    }
}

impl VkWorkload for VkVoxelCompact {
    fn per_pass(&self) -> f64 {
        vc::mtris_per_pass()
    }
    fn max_chunk(&self) -> u32 {
        // Safe per-frame dynamic VkBuf creation/destruction after submit_and_wait fence.
        1
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        // Retire dynamic chunk buffers from the previous fenced pass.
        for vb in self.prev_dyn_vbs.drain(..) {
            vb.destroy(ctx);
        }
        let dyn_shift = if probe { 0 } else { (seq % 16) as u8 };
        let phase = if probe { 0.0 } else { (seq % 16) as f32 * 0.01 };

        // Create 2 fresh dynamic chunk VkBufs every pass!
        let mut dyn_vbs = Vec::with_capacity(2);
        for di in 0..2 {
            if let Ok(vb) = VkBuf::from_slice(
                ctx,
                &vc::chunk_verts_16(vc::STATIC_CHUNKS + di, dyn_shift),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            ) {
                dyn_vbs.push(vb);
            }
        }

        let off_t = eng.alloc_ubo_f32(&[0.0; 4]);
        let mut inst_ubo = self.inst_ubo_base.clone();
        let colors = vc::inst_colors(phase);
        for (i, c) in colors.iter().enumerate() {
            let b = vc::INST_COUNT * 16 + i * 4;
            inst_ubo[b..b + 4].copy_from_slice(c);
        }
        let off_i = eng.alloc_ubo_f32(&inst_ubo);
        let off_c = eng.alloc_ubo_f32(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);

        if self.off_in_shader_read {
            cmd_barrier_image(
                ctx,
                eng.cmd,
                self.off_col.image,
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

        let clears = [
            VkClearValue { color: clear_col_f32(cpu_ref::CLEAR_BG) },
            VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.rp_off,
            framebuffer: self.fb_off,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 2,
            pClearValues: clears.as_ptr(),
        };
        let zero = 0u64;
        unsafe {
            (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            eng.set_full_viewport_scissor(ctx, W, H);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_t);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout_t,
                0,
                1,
                &self.ds_t,
                1,
                &off_t,
            );
            for vb in &self.static_vbs {
                (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &vb.buf, &zero);
                (ctx.vk.cmd_draw)(eng.cmd, vc::VERTS_PER_CHUNK as u32, 1, 0, 0);
            }
            for vb in &dyn_vbs {
                (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &vb.buf, &zero);
                (ctx.vk.cmd_draw)(eng.cmd, vc::VERTS_PER_CHUNK as u32, 1, 0, 0);
            }

            // Instanced boxes in the SAME render pass immediately after terrain
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_i);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout_i,
                0,
                1,
                &self.ds_i,
                1,
                &off_i,
            );
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.box_vb.buf, &zero);
            (ctx.vk.cmd_draw)(eng.cmd, vc::CUBE_VERTS as u32, vc::INST_COUNT as u32, 0, 0);
            (ctx.vk.cmd_end_render_pass)(eng.cmd);
        }
        self.prev_dyn_vbs = dyn_vbs;

        cmd_barrier_image(
            ctx,
            eng.cmd,
            self.off_col.image,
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
        self.off_in_shader_read = true;

        // Pass 2: composite + blended HUD bars into ring target
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_c);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout_c,
                0,
                1,
                &self.ds_c,
                1,
                &off_c,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe {
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_h);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.hud_vb.buf, &zero);
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.hud_ib.buf, 0, VK_INDEX_TYPE_UINT16);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, 12, 1, 0, 0, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        for vb in self.prev_dyn_vbs.drain(..) {
            vb.destroy(ctx);
        }
        for vb in &self.static_vbs {
            vb.destroy(ctx);
        }
        self.box_vb.destroy(ctx);
        self.hud_vb.destroy(ctx);
        self.hud_ib.destroy(ctx);
        self.atlas_tex.destroy(ctx);
        self.off_col.destroy(ctx);
        self.off_dep.destroy(ctx);
        unsafe {
            for p in [self.pipe_t, self.pipe_i, self.pipe_c, self.pipe_h] {
                (ctx.vk.destroy_pipeline)(ctx.device, p, std::ptr::null());
            }
            for l in [self.layout_t, self.layout_i, self.layout_c, self.layout_h] {
                (ctx.vk.destroy_pipeline_layout)(ctx.device, l, std::ptr::null());
            }
            for d in [self.dsl_t, self.dsl_i, self.dsl_c] {
                (ctx.vk.destroy_descriptor_set_layout)(ctx.device, d, std::ptr::null());
            }
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.fb_off, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp_off, std::ptr::null());
        }
    }
}
