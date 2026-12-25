//! G6.4 `compact_tex_fbo_mip` on Vulkan 1.0 (child module of `vulkan_work`).

use super::*;
use crate::compact_tex_mip as cm;

fn barrier_mip(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    image: VkImage,
    base_mip: u32,
    mip_count: u32,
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
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: base_mip,
            levelCount: mip_count,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    unsafe {
        (ctx.vk.cmd_pipeline_barrier)(cmd, src_stage, dst_stage, 0, 0, std::ptr::null(), 0, std::ptr::null(), 1, &b);
    }
}

fn make_col_rp(ctx: &VkContext, fmt: u32) -> Result<VkRenderPass, String> {
    let att = VkAttachmentDescription {
        flags: 0,
        format: fmt,
        samples: VK_SAMPLE_COUNT_1_BIT,
        loadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        finalLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    let cref = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    let sub = VkSubpassDescription {
        flags: 0,
        pipelineBindPoint: VK_PIPELINE_BIND_POINT_GRAPHICS,
        inputAttachmentCount: 0,
        pInputAttachments: std::ptr::null(),
        colorAttachmentCount: 1,
        pColorAttachments: &cref,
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
        return Err(format!("vkCreateRenderPass (cmip fmt={fmt}) failed: {}", vk_result_name(r)));
    }
    Ok(rp)
}

fn make_mip0_view(ctx: &VkContext, image: VkImage, format: u32) -> Result<VkImageView, String> {
    let vci = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        image,
        viewType: VK_IMAGE_VIEW_TYPE_2D,
        format,
        components: identity_swizzle(),
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    let mut view = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_image_view)(ctx.device, &vci, std::ptr::null(), &mut view) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateImageView (cmip mip0) failed: {}", vk_result_name(r)));
    }
    Ok(view)
}

fn pick_fbo_fmt(preferred: u32, feats: VkFlags) -> u32 {
    let need = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_BLIT_SRC_BIT
        | VK_FORMAT_FEATURE_BLIT_DST_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if feats & need == need {
        preferred
    } else {
        VK_FORMAT_R8G8B8A8_UNORM
    }
}

fn generate_mip_chain_blit(ctx: &VkContext, cmd: VkCommandBuffer, image: VkImage) {
    // Transition mip 0: COLOR_ATTACHMENT -> TRANSFER_SRC; mips 1..MIPS: UNDEFINED -> TRANSFER_DST.
    barrier_mip(
        ctx,
        cmd,
        image,
        0,
        1,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_READ_BIT,
    );
    barrier_mip(
        ctx,
        cmd,
        image,
        1,
        cm::MIPS - 1,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        0,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
    );
    let mut mw = cm::FBO_SZ as i32;
    let mut mh = cm::FBO_SZ as i32;
    for lvl in 0..(cm::MIPS - 1) {
        let nw = (mw / 2).max(1);
        let nh = (mh / 2).max(1);
        let blit = VkImageBlit {
            srcSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: lvl,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            srcOffsets: [VkOffset3D { x: 0, y: 0, z: 0 }, VkOffset3D { x: mw, y: mh, z: 1 }],
            dstSubresource: VkImageSubresourceLayers {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel: lvl + 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
            dstOffsets: [VkOffset3D { x: 0, y: 0, z: 0 }, VkOffset3D { x: nw, y: nh, z: 1 }],
        };
        unsafe {
            (ctx.vk.cmd_blit_image)(
                cmd,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &blit,
                VK_FILTER_LINEAR,
            );
        }
        barrier_mip(
            ctx,
            cmd,
            image,
            lvl,
            1,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        );
        if lvl + 1 < cm::MIPS - 1 {
            barrier_mip(
                ctx,
                cmd,
                image,
                lvl + 1,
                1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT,
            );
        } else {
            barrier_mip(
                ctx,
                cmd,
                image,
                lvl + 1,
                1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
            );
        }
        mw = nw;
        mh = nh;
    }
}

pub(super) struct VkCompactTexMip {
    fbo_texs: [VkTex; 4],
    mip0_views: [VkImageView; 4],
    rps: [VkRenderPass; 4],
    fbs: [VkFramebuffer; 4],
    dyn_r8: [VkTex; 2],
    dyn_rg8: [VkTex; 2],
    dyn_565: [VkTex; 2],
    dyn_4444: [VkTex; 2],
    use_native_565: bool,
    use_native_4444: bool,
    stg_r8: [VkBuf; 2],
    stg_rg8: [VkBuf; 2],
    stg_565: [VkBuf; 2],
    stg_4444: [VkBuf; 2],
    hdr_tex: VkTex,
    sampler_nearest: VkSampler,
    sampler_mip: VkSampler,
    dsl_p: VkDescriptorSetLayout,
    layout_p: VkPipelineLayout,
    pipes_p: [VkPipeline; 3],
    ds_r8: [VkDescriptorSet; 2],
    ds_rg8: [VkDescriptorSet; 2],
    ds_565: [VkDescriptorSet; 2],
    dsl_s: VkDescriptorSetLayout,
    layout_s: VkPipelineLayout,
    pipe_s: VkPipeline,
    ds_s: VkDescriptorSet,
    dsl_c: VkDescriptorSetLayout,
    layout_c: VkPipelineLayout,
    pipe_c: VkPipeline,
    ds_c: VkDescriptorSet,
    fbo_in_shader_read: bool,
}

impl VkCompactTexMip {
    pub(super) fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let fmts = [
            pick_fbo_fmt(VK_FORMAT_R8_UNORM, ctx.fmt_r8_unorm),
            pick_fbo_fmt(VK_FORMAT_R8G8_UNORM, ctx.fmt_r8g8_unorm),
            pick_fbo_fmt(VK_FORMAT_R5G6B5_UNORM_PACK16, ctx.fmt_r5g6b5),
            pick_fbo_fmt(VK_FORMAT_R8G8B8A8_SRGB, ctx.fmt_r8g8b8a8_srgb),
        ];
        let fbo_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        let mut fbo_texs_v = Vec::with_capacity(4);
        let mut mip0_views = [VK_NULL_HANDLE; 4];
        let mut rps = [VK_NULL_HANDLE; 4];
        let mut fbs = [VK_NULL_HANDLE; 4];
        for (i, &fmt) in fmts.iter().enumerate() {
            let t = VkTex::new(
                ctx,
                cm::FBO_SZ,
                cm::FBO_SZ,
                fmt,
                cm::MIPS,
                1,
                fbo_usage,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )?;
            mip0_views[i] = make_mip0_view(ctx, t.image, fmt)?;
            rps[i] = make_col_rp(ctx, fmt)?;
            let fbci = VkFramebufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                renderPass: rps[i],
                attachmentCount: 1,
                pAttachments: &mip0_views[i],
                width: cm::FBO_SZ,
                height: cm::FBO_SZ,
                layers: 1,
            };
            let r = unsafe { (ctx.vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), &mut fbs[i]) };
            if r != VK_SUCCESS {
                return Err(format!("vkCreateFramebuffer (cmip[{i}]) failed: {}", vk_result_name(r)));
            }
            fbo_texs_v.push(t);
        }
        let fbo_texs: [VkTex; 4] = fbo_texs_v.try_into().map_err(|_| "fbo_texs init")?;

        let use_native_565 = ctx.fmt_r5g6b5 & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT != 0;
        let use_native_4444 = ctx.fmt_r4g4b4a4 & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT != 0;
        let fmt_565 = if use_native_565 { VK_FORMAT_R5G6B5_UNORM_PACK16 } else { VK_FORMAT_R8G8B8A8_UNORM };
        let fmt_4444 = if use_native_4444 { VK_FORMAT_R4G4B4A4_UNORM_PACK16 } else { VK_FORMAT_R8G8B8A8_UNORM };

        let tex_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let mk_dyn = |fmt: u32, eng: &mut VkEngine, bytes: &[u8]| -> Result<VkTex, String> {
            let t = VkTex::new(
                ctx,
                cm::DYN_SZ,
                cm::DYN_SZ,
                fmt,
                1,
                1,
                tex_usage,
                0,
                VK_IMAGE_VIEW_TYPE_2D,
                VK_IMAGE_ASPECT_COLOR_BIT,
                identity_swizzle(),
            )?;
            eng.upload_image_2d(ctx, &t, 0, 0, cm::DYN_SZ, cm::DYN_SZ, bytes)?;
            Ok(t)
        };
        let r8_0 = cm::dyn_r8_bytes(0);
        let rg8_0 = cm::dyn_rg8_bytes(0);
        let c565_0 =
            if use_native_565 { cm::words_as_bytes(&cm::dyn_565_words(0)) } else { cm::dyn_565_rgba8_bytes(0) };
        let c4444_0 =
            if use_native_4444 { cm::words_as_bytes(&cm::dyn_4444_words(0)) } else { cm::dyn_4444_rgba8_bytes(0) };

        let dyn_r8 = [mk_dyn(VK_FORMAT_R8_UNORM, eng, &r8_0)?, mk_dyn(VK_FORMAT_R8_UNORM, eng, &r8_0)?];
        let dyn_rg8 = [mk_dyn(VK_FORMAT_R8G8_UNORM, eng, &rg8_0)?, mk_dyn(VK_FORMAT_R8G8_UNORM, eng, &rg8_0)?];
        let dyn_565 = [mk_dyn(fmt_565, eng, &c565_0)?, mk_dyn(fmt_565, eng, &c565_0)?];
        let dyn_4444 = [mk_dyn(fmt_4444, eng, &c4444_0)?, mk_dyn(fmt_4444, eng, &c4444_0)?];

        let stg_r8 = [
            VkBuf::from_slice(ctx, &r8_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
            VkBuf::from_slice(ctx, &r8_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
        ];
        let stg_rg8 = [
            VkBuf::from_slice(ctx, &rg8_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
            VkBuf::from_slice(ctx, &rg8_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
        ];
        let stg_565 = [
            VkBuf::from_slice(ctx, &c565_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
            VkBuf::from_slice(ctx, &c565_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
        ];
        let stg_4444 = [
            VkBuf::from_slice(ctx, &c4444_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
            VkBuf::from_slice(ctx, &c4444_0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?,
        ];

        let hdr_tex = VkTex::new(
            ctx,
            cm::HDR_SZ,
            cm::HDR_SZ,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            1,
            1,
            tex_usage,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        eng.upload_image_2d(ctx, &hdr_tex, 0, 0, cm::HDR_SZ, cm::HDR_SZ, cm::hdr16f_bytes())?;

        let sampler_nearest = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            0.0,
        )?;
        let sampler_mip = make_sampler(
            ctx,
            VK_FILTER_NEAREST,
            VK_SAMPLER_MIPMAP_MODE_NEAREST,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            (cm::MIPS - 1) as f32,
        )?;

        let dsl_p = VkEngine::make_dsl(ctx, 2, 1)?;
        let layout_p = VkEngine::make_pipe_layout(ctx, dsl_p)?;
        let pdesc = PipelineDesc::quad(spv::QUAD_VERT, spv::G6_CMIP_PROD_FRAG);
        let pipes_p = [
            create_pipeline(ctx, rps[0], layout_p, &pdesc)?,
            create_pipeline(ctx, rps[1], layout_p, &pdesc)?,
            create_pipeline(ctx, rps[2], layout_p, &pdesc)?,
        ];
        let mut ds_r8 = [VK_NULL_HANDLE; 2];
        let mut ds_rg8 = [VK_NULL_HANDLE; 2];
        let mut ds_565 = [VK_NULL_HANDLE; 2];
        for b in 0..2 {
            ds_r8[b] = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_p)?;
            VkEngine::write_ds(
                ctx,
                ds_r8[b],
                eng.ubo_ring.buf,
                256,
                &[(1, dyn_r8[b].view), (2, dyn_4444[b].view)],
                &[(9, sampler_nearest)],
            );
            ds_rg8[b] = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_p)?;
            VkEngine::write_ds(
                ctx,
                ds_rg8[b],
                eng.ubo_ring.buf,
                256,
                &[(1, dyn_rg8[b].view), (2, dyn_4444[b].view)],
                &[(9, sampler_nearest)],
            );
            ds_565[b] = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_p)?;
            VkEngine::write_ds(
                ctx,
                ds_565[b],
                eng.ubo_ring.buf,
                256,
                &[(1, dyn_565[b].view), (2, dyn_4444[b].view)],
                &[(9, sampler_nearest)],
            );
        }

        let dsl_s = VkEngine::make_dsl(ctx, 1, 1)?;
        let layout_s = VkEngine::make_pipe_layout(ctx, dsl_s)?;
        let pipe_s =
            create_pipeline(ctx, rps[3], layout_s, &PipelineDesc::quad(spv::QUAD_VERT, spv::G6_CMIP_SRGB_FRAG))?;
        let ds_s = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_s)?;
        VkEngine::write_ds(ctx, ds_s, eng.ubo_ring.buf, 256, &[(1, hdr_tex.view)], &[(9, sampler_nearest)]);

        let dsl_c = VkEngine::make_dsl(ctx, 4, 1)?;
        let layout_c = VkEngine::make_pipe_layout(ctx, dsl_c)?;
        let pipe_c =
            create_pipeline(ctx, eng.rp_clear, layout_c, &PipelineDesc::quad(spv::QUAD_VERT, spv::G6_CMIP_COMP_FRAG))?;
        let ds_c = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl_c)?;
        VkEngine::write_ds(
            ctx,
            ds_c,
            eng.ubo_ring.buf,
            256,
            &[(1, fbo_texs[0].view), (2, fbo_texs[1].view), (3, fbo_texs[2].view), (4, fbo_texs[3].view)],
            &[(9, sampler_mip)],
        );

        eprintln!(
            "[g6] compact_tex_fbo_mip: Vulkan fbos=({},{},{},{}), dyn565={}, dyn4444={}",
            vk_format_name(fmts[0]),
            vk_format_name(fmts[1]),
            vk_format_name(fmts[2]),
            vk_format_name(fmts[3]),
            vk_format_name(fmt_565),
            vk_format_name(fmt_4444)
        );

        Ok(Self {
            fbo_texs,
            mip0_views,
            rps,
            fbs,
            dyn_r8,
            dyn_rg8,
            dyn_565,
            dyn_4444,
            use_native_565,
            use_native_4444,
            stg_r8,
            stg_rg8,
            stg_565,
            stg_4444,
            hdr_tex,
            sampler_nearest,
            sampler_mip,
            dsl_p,
            layout_p,
            pipes_p,
            ds_r8,
            ds_rg8,
            ds_565,
            dsl_s,
            layout_s,
            pipe_s,
            ds_s,
            dsl_c,
            layout_c,
            pipe_c,
            ds_c,
            fbo_in_shader_read: false,
        })
    }

    fn cmd_upload_bank(&self, ctx: &VkContext, cmd: VkCommandBuffer, bank: usize, shift: u32) {
        let r8 = cm::dyn_r8_bytes(shift);
        let rg8 = cm::dyn_rg8_bytes(shift);
        let c565 = if self.use_native_565 {
            cm::words_as_bytes(&cm::dyn_565_words(shift))
        } else {
            cm::dyn_565_rgba8_bytes(shift)
        };
        let c4444 = if self.use_native_4444 {
            cm::words_as_bytes(&cm::dyn_4444_words(shift))
        } else {
            cm::dyn_4444_rgba8_bytes(shift)
        };
        unsafe {
            std::ptr::copy_nonoverlapping(r8.as_ptr(), self.stg_r8[bank].mapped, r8.len());
            std::ptr::copy_nonoverlapping(rg8.as_ptr(), self.stg_rg8[bank].mapped, rg8.len());
            std::ptr::copy_nonoverlapping(c565.as_ptr(), self.stg_565[bank].mapped, c565.len());
            std::ptr::copy_nonoverlapping(c4444.as_ptr(), self.stg_4444[bank].mapped, c4444.len());
        }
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
            imageExtent: VkExtent3D { width: cm::DYN_SZ, height: cm::DYN_SZ, depth: 1 },
        };
        for (tex, stg) in [
            (&self.dyn_r8[bank], &self.stg_r8[bank]),
            (&self.dyn_rg8[bank], &self.stg_rg8[bank]),
            (&self.dyn_565[bank], &self.stg_565[bank]),
            (&self.dyn_4444[bank], &self.stg_4444[bank]),
        ] {
            barrier_mip(
                ctx,
                cmd,
                tex.image,
                0,
                1,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
            );
            unsafe {
                (ctx.vk.cmd_copy_buffer_to_image)(
                    cmd,
                    stg.buf,
                    tex.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &region,
                );
            }
            barrier_mip(
                ctx,
                cmd,
                tex.image,
                0,
                1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
            );
        }
    }

    fn run_fbo_pass(
        ctx: &VkContext,
        eng: &mut VkEngine,
        rp: VkRenderPass,
        fb: VkFramebuffer,
        layout: VkPipelineLayout,
        pipe: VkPipeline,
        ds: VkDescriptorSet,
        off: u32,
    ) {
        let rpbi = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: rp,
            framebuffer: fb,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: cm::FBO_SZ, height: cm::FBO_SZ },
            },
            clearValueCount: 0,
            pClearValues: std::ptr::null(),
        };
        unsafe {
            (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            eng.set_full_viewport_scissor(ctx, cm::FBO_SZ as i32, cm::FBO_SZ as i32);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            (ctx.vk.cmd_bind_descriptor_sets)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &ds, 1, &off);
        }
        eng.cmd_draw_unit_quad(ctx);
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };
    }
}

impl VkWorkload for VkCompactTexMip {
    fn per_pass(&self) -> f64 {
        cm::mtexels_per_pass()
    }
    fn max_chunk(&self) -> u32 {
        // Staging buffers are reused directly each pass after the batch fence.
        1
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let cur = (seq as usize) % 2;
        let nxt = 1 - cur;
        let nxt_shift = if probe { 0 } else { (seq % 16) as u32 };
        if probe {
            self.cmd_upload_bank(ctx, eng.cmd, cur, 0);
        }

        if self.fbo_in_shader_read {
            for t in &self.fbo_texs {
                barrier_mip(
                    ctx,
                    eng.cmd,
                    t.image,
                    0,
                    1,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                );
            }
        }

        let off0 = eng.alloc_ubo_f32(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let off1 = eng.alloc_ubo_f32(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        let off2 = eng.alloc_ubo_f32(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0]);

        Self::run_fbo_pass(ctx, eng, self.rps[0], self.fbs[0], self.layout_p, self.pipes_p[0], self.ds_r8[cur], off0);
        // Mid-frame unattached upload between FBO passes (matches GLES M2 pattern)
        self.cmd_upload_bank(ctx, eng.cmd, nxt, nxt_shift);
        Self::run_fbo_pass(ctx, eng, self.rps[1], self.fbs[1], self.layout_p, self.pipes_p[1], self.ds_rg8[cur], off1);
        Self::run_fbo_pass(ctx, eng, self.rps[2], self.fbs[2], self.layout_p, self.pipes_p[2], self.ds_565[cur], off2);
        Self::run_fbo_pass(ctx, eng, self.rps[3], self.fbs[3], self.layout_s, self.pipe_s, self.ds_s, off0);

        for t in &self.fbo_texs {
            generate_mip_chain_blit(ctx, eng.cmd, t.image);
        }
        self.fbo_in_shader_read = true;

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
                &off0,
            );
        }
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        let vk = &ctx.vk;
        unsafe {
            for p in self.pipes_p {
                (vk.destroy_pipeline)(ctx.device, p, std::ptr::null());
            }
            (vk.destroy_pipeline)(ctx.device, self.pipe_s, std::ptr::null());
            (vk.destroy_pipeline)(ctx.device, self.pipe_c, std::ptr::null());
            for l in [self.layout_p, self.layout_s, self.layout_c] {
                (vk.destroy_pipeline_layout)(ctx.device, l, std::ptr::null());
            }
            for d in [self.dsl_p, self.dsl_s, self.dsl_c] {
                (vk.destroy_descriptor_set_layout)(ctx.device, d, std::ptr::null());
            }
            (vk.destroy_sampler)(ctx.device, self.sampler_nearest, std::ptr::null());
            (vk.destroy_sampler)(ctx.device, self.sampler_mip, std::ptr::null());
            for i in 0..4 {
                (vk.destroy_framebuffer)(ctx.device, self.fbs[i], std::ptr::null());
                (vk.destroy_render_pass)(ctx.device, self.rps[i], std::ptr::null());
                (vk.destroy_image_view)(ctx.device, self.mip0_views[i], std::ptr::null());
            }
        }
        for t in &self.fbo_texs {
            t.destroy(ctx);
        }
        for arr in [&self.dyn_r8, &self.dyn_rg8, &self.dyn_565, &self.dyn_4444] {
            for t in arr {
                t.destroy(ctx);
            }
        }
        self.hdr_tex.destroy(ctx);
        for arr in [&self.stg_r8, &self.stg_rg8, &self.stg_565, &self.stg_4444] {
            for b in arr {
                b.destroy(ctx);
            }
        }
    }
}
