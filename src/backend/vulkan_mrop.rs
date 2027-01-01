//! G11.7 `multisampler_dynamic_rop` on Vulkan 1.0 (child module of `vulkan_work`).
//!
//! Directly exercises the Vulkan 1.0 core patterns PPSSPP relies on:
//! - 3 `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` bindings in set 0 (bindings 1, 2, 3)
//!   alongside `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC` at binding 0, backed by
//!   SPIR-V 1.0 `OpTypeSampledImage` `UniformConstant` globals.
//! - Render-pass subpass dependencies using `VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT` with
//!   `VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT`.
//! - Dynamic `VK_DYNAMIC_STATE_BLEND_CONSTANTS` + `VK_DYNAMIC_STATE_STENCIL_REFERENCE`
//!   (`vkCmdSetBlendConstants`, `vkCmdSetStencilReference`) with `VK_BLEND_FACTOR_CONSTANT_COLOR`
//!   and stencil testing enabled.
//! - `VK_FORMAT_A8B8G8R8_UNORM_PACK32` sampled texture and a 1-layer
//!   `VK_IMAGE_VIEW_TYPE_2D_ARRAY` view of the offscreen FBO sampled in Pass 2.
//! - `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN` draws (6-vertex hub fans).

use super::*;
use crate::cpu_ref_g12::CAP_PREFIX;
use crate::multisampler_rop as mrop;

fn cap(msg: impl Into<String>) -> String {
    format!("{CAP_PREFIX}{}", msg.into())
}

fn make_ppsspp_render_pass(ctx: &VkContext, depth_fmt: u32) -> Result<VkRenderPass, String> {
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
            format: depth_fmt,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_STORE,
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
    // Mirrors PPSSPP's backbuffer/offscreen render-pass subpass dependencies using
    // VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT + MEMORY_READ | MEMORY_WRITE. They leave out the depth buffer.
    let deps = [
        after(VK_SUBPASS_EXTERNAL, 0, DEPTH_TESTS, DEPTH_TESTS),
        VkSubpassDependency {
            srcSubpass: VK_SUBPASS_EXTERNAL,
            dstSubpass: 0,
            srcStageMask: VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            dstStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            srcAccessMask: VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            dstAccessMask: VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dependencyFlags: VK_DEPENDENCY_BY_REGION_BIT,
        },
        VkSubpassDependency {
            srcSubpass: 0,
            dstSubpass: VK_SUBPASS_EXTERNAL,
            srcStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            dstStageMask: VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            srcAccessMask: VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dstAccessMask: VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            dependencyFlags: VK_DEPENDENCY_BY_REGION_BIT,
        },
    ];
    let rpci = VkRenderPassCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        attachmentCount: atts.len() as u32,
        pAttachments: atts.as_ptr(),
        subpassCount: 1,
        pSubpasses: &sub,
        dependencyCount: deps.len() as u32,
        pDependencies: deps.as_ptr(),
    };
    let mut rp = VK_NULL_HANDLE;
    let r = unsafe { (ctx.vk.create_render_pass)(ctx.device, &rpci, std::ptr::null(), &mut rp) };
    if r != VK_SUCCESS {
        return Err(format!("vkCreateRenderPass (mrop BOTTOM_OF_PIPE dep) failed: {}", vk_result_name(r)));
    }
    Ok(rp)
}

fn write_combined_ds(
    ctx: &VkContext,
    ds: VkDescriptorSet,
    ubo: VkBuffer,
    combined: [(u32, VkSampler, VkImageView); 3],
) {
    let bi = VkDescriptorBufferInfo { buffer: ubo, offset: 0, range: 256 };
    let img_infos: [VkDescriptorImageInfo; 3] = combined.map(|(_, sampler, view)| VkDescriptorImageInfo {
        sampler,
        imageView: view,
        imageLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    });
    let writes = [
        VkWriteDescriptorSet {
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
        },
        VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: ds,
            dstBinding: combined[0].0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            pImageInfo: &img_infos[0],
            pBufferInfo: std::ptr::null(),
            pTexelBufferView: std::ptr::null(),
        },
        VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: ds,
            dstBinding: combined[1].0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            pImageInfo: &img_infos[1],
            pBufferInfo: std::ptr::null(),
            pTexelBufferView: std::ptr::null(),
        },
        VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: ds,
            dstBinding: combined[2].0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            pImageInfo: &img_infos[2],
            pBufferInfo: std::ptr::null(),
            pTexelBufferView: std::ptr::null(),
        },
    ];
    unsafe { (ctx.vk.update_descriptor_sets)(ctx.device, writes.len() as u32, writes.as_ptr(), 0, std::ptr::null()) };
}

pub(super) struct VkMultisamplerRop {
    vb: VkBuf,
    tex_a: VkTex,
    tex_b: VkTex,
    tex_c_arr: VkTex,
    off_color: VkTex,
    off_in_shader_read: bool,
    off_view_arr: VkImageView,
    off_depth: VkTex,
    rp_off: VkRenderPass,
    fb_off: VkFramebuffer,
    sampler_repeat: VkSampler,
    sampler_clamp: VkSampler,
    desc_pool: VkDescriptorPool,
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    ds_pass1: VkDescriptorSet,
    ds_pass2: VkDescriptorSet,
    pipe_stencil_write: VkPipeline,
    pipe_const_blend: VkPipeline,
    pipe_comp: VkPipeline,
    cmd_set_blend_constants: unsafe extern "system" fn(VkCommandBuffer, *const [f32; 4]),
    cmd_set_stencil_reference: unsafe extern "system" fn(VkCommandBuffer, VkFlags, u32),
}

impl VkMultisamplerRop {
    pub(super) fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let (Some(cmd_set_blend_constants), Some(cmd_set_stencil_reference)) =
            (ctx.vk.cmd_set_blend_constants, ctx.vk.cmd_set_stencil_reference)
        else {
            return Err(cap("Vulkan device missing vkCmdSetBlendConstants / vkCmdSetStencilReference"));
        };
        if ctx.fmt_a8b8g8r8_pack32 & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT == 0 {
            return Err(cap(format!(
                "Vulkan lacks VK_FORMAT_A8B8G8R8_UNORM_PACK32 sampling (features=0x{:x})",
                ctx.fmt_a8b8g8r8_pack32
            )));
        }

        let vb = VkBuf::from_slice(ctx, &mrop::geometry().verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?;
        let sampled_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

        let tex_a = VkTex::new(
            ctx,
            mrop::TEX_SIZE,
            mrop::TEX_SIZE,
            VK_FORMAT_A8B8G8R8_UNORM_PACK32,
            1,
            1,
            sampled_usage,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )
        .map_err(cap)?;
        eng.upload_image_2d(ctx, &tex_a, 0, 0, mrop::TEX_SIZE, mrop::TEX_SIZE, mrop::tex_a_pack32_bytes())?;

        let tex_b = VkTex::new(
            ctx,
            mrop::TEX_SIZE,
            mrop::TEX_SIZE,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            sampled_usage,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        eng.upload_image_2d(ctx, &tex_b, 0, 0, mrop::TEX_SIZE, mrop::TEX_SIZE, mrop::tex_b_rgba8())?;

        let tex_c_arr = VkTex::new(
            ctx,
            mrop::TEX_SIZE,
            mrop::TEX_SIZE,
            VK_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            sampled_usage,
            0,
            VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            VK_IMAGE_ASPECT_COLOR_BIT,
            identity_swizzle(),
        )?;
        eng.upload_image_2d(ctx, &tex_c_arr, 0, 0, mrop::TEX_SIZE, mrop::TEX_SIZE, mrop::tex_c_rgba8())?;

        // Offscreen FBO image with BOTH a 2D attachment view and a 1-layer 2D_ARRAY sampled view.
        let off_color = VkTex::new(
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
        let arr_vci = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            image: off_color.image,
            viewType: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            components: identity_swizzle(),
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            },
        };
        let mut off_view_arr = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_image_view)(ctx.device, &arr_vci, std::ptr::null(), &mut off_view_arr) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateImageView (1-layer 2D_ARRAY) failed: {}", vk_result_name(r)));
        }

        let off_depth = VkTex::new(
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

        let rp_off = make_ppsspp_render_pass(ctx, ctx.depth_format)?;
        let fb_atts = [off_color.view, off_depth.view];
        let fbci = VkFramebufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderPass: rp_off,
            attachmentCount: 2,
            pAttachments: fb_atts.as_ptr(),
            width: W as u32,
            height: H as u32,
            layers: 1,
        };
        let mut fb_off = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_framebuffer)(ctx.device, &fbci, std::ptr::null(), &mut fb_off) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateFramebuffer (mrop offscreen) failed: {}", vk_result_name(r)));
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

        // Dedicated descriptor pool + set 0 layout with 1 dynamic UBO + 3 COMBINED_IMAGE_SAMPLERs
        let pool_sizes = [
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, descriptorCount: 4 },
            VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptorCount: 12 },
        ];
        let dpci = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            maxSets: 4,
            poolSizeCount: pool_sizes.len() as u32,
            pPoolSizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_pool)(ctx.device, &dpci, std::ptr::null(), &mut desc_pool) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorPool (mrop combined) failed: {}", vk_result_name(r)));
        }

        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_ALL_GRAPHICS,
                pImmutableSamplers: std::ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: std::ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: std::ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: std::ptr::null(),
            },
        ];
        let dslci = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut dsl = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_set_layout)(ctx.device, &dslci, std::ptr::null(), &mut dsl) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorSetLayout (mrop combined) failed: {}", vk_result_name(r)));
        }
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let ds_pass1 = VkEngine::alloc_ds(ctx, desc_pool, dsl)?;
        let ds_pass2 = VkEngine::alloc_ds(ctx, desc_pool, dsl)?;
        write_combined_ds(
            ctx,
            ds_pass1,
            eng.ubo_ring.buf,
            [(1, sampler_repeat, tex_a.view), (2, sampler_repeat, tex_b.view), (3, sampler_repeat, tex_c_arr.view)],
        );
        write_combined_ds(
            ctx,
            ds_pass2,
            eng.ubo_ring.buf,
            [(1, sampler_repeat, tex_a.view), (2, sampler_repeat, tex_b.view), (3, sampler_clamp, off_view_arr)],
        );

        // Pipeline 1a: TRIANGLE_FAN stencil write with dynamic STENCIL_REFERENCE
        let mut sw = PipelineDesc::quad(spv::G11_MROP_VERT, spv::G11_MROP_PASS1_FRAG);
        sw.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
        sw.stencil_test = true;
        let sw_op = VkStencilOpState {
            failOp: VK_STENCIL_OP_KEEP,
            passOp: VK_STENCIL_OP_REPLACE,
            depthFailOp: VK_STENCIL_OP_KEEP,
            compareOp: VK_COMPARE_OP_ALWAYS,
            compareMask: 0xFF,
            writeMask: 0xFF,
            reference: 0,
        };
        sw.stencil_front = sw_op;
        sw.stencil_back = sw_op;
        let pipe_stencil_write = create_pipeline_with_dyn_states(
            ctx,
            rp_off,
            0,
            layout,
            &sw,
            VK_SAMPLE_COUNT_1_BIT,
            &[VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE],
        )?;

        // Pipeline 1b: TRIANGLE_FAN stencil EQUAL + CONSTANT_COLOR blend with dynamic BLEND_CONSTANTS & STENCIL_REFERENCE
        let mut cb = PipelineDesc::quad(spv::G11_MROP_VERT, spv::G11_MROP_PASS1_FRAG);
        cb.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
        cb.stencil_test = true;
        let cb_op = VkStencilOpState {
            failOp: VK_STENCIL_OP_KEEP,
            passOp: VK_STENCIL_OP_KEEP,
            depthFailOp: VK_STENCIL_OP_KEEP,
            compareOp: VK_COMPARE_OP_EQUAL,
            compareMask: 0xFF,
            writeMask: 0x00,
            reference: 0,
        };
        cb.stencil_front = cb_op;
        cb.stencil_back = cb_op;
        cb.blends = vec![VkPipelineColorBlendAttachmentState {
            blendEnable: VK_TRUE,
            srcColorBlendFactor: VK_BLEND_FACTOR_CONSTANT_COLOR,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
            alphaBlendOp: VK_BLEND_OP_ADD,
            colorWriteMask: VK_COLOR_COMPONENT_ALL,
        }];
        cb.blend_constants = [0.0; 4]; // Must be overridden by vkCmdSetBlendConstants
        let pipe_const_blend = create_pipeline_with_dyn_states(
            ctx,
            rp_off,
            0,
            layout,
            &cb,
            VK_SAMPLE_COUNT_1_BIT,
            &[
                VK_DYNAMIC_STATE_VIEWPORT,
                VK_DYNAMIC_STATE_SCISSOR,
                VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                VK_DYNAMIC_STATE_STENCIL_REFERENCE,
            ],
        )?;

        // Pipeline 2: TRIANGLE_FAN composite into ring (using 1-layer 2D_ARRAY view + A8B8G8R8_PACK32 + RGBA8)
        let mut comp = PipelineDesc::quad(spv::G11_MROP_VERT, spv::G11_MROP_COMP_FRAG);
        comp.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
        let pipe_comp = create_pipeline(ctx, eng.rp_clear, layout, &comp)?;

        eprintln!(
            "[g11] multisampler_dynamic_rop: Vulkan 3x COMBINED_IMAGE_SAMPLER (A8B8G8R8_PACK32 + 1-layer 2D_ARRAY), BOTTOM_OF_PIPE dep, dynamic BLEND_CONSTANTS+STENCIL_REFERENCE, TRIANGLE_FAN"
        );

        Ok(Self {
            vb,
            tex_a,
            tex_b,
            tex_c_arr,
            off_color,
            off_in_shader_read: false,
            off_view_arr,
            off_depth,
            rp_off,
            fb_off,
            sampler_repeat,
            sampler_clamp,
            desc_pool,
            dsl,
            layout,
            ds_pass1,
            ds_pass2,
            pipe_stencil_write,
            pipe_const_blend,
            pipe_comp,
            cmd_set_blend_constants,
            cmd_set_stencil_reference,
        })
    }
}

impl VkWorkload for VkMultisamplerRop {
    fn per_pass(&self) -> f64 {
        mrop::mpix_per_pass()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let slot = slot % RING_LEN;
        let shift = if probe { 0.0 } else { (seq % 11) as f32 };
        let ubo_base = eng.alloc_ubo_f32(&[shift, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let ubo_over = eng.alloc_ubo_f32(&[shift, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let ubo_comp = eng.alloc_ubo_f32(&[shift, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        let g = mrop::geometry();
        let vb_off = 0u64;

        // Pass 1: offscreen FBO (BOTTOM_OF_PIPE + MEMORY_READ|WRITE subpass dependencies)
        if self.off_in_shader_read {
            cmd_barrier_image(
                ctx,
                eng.cmd,
                self.off_color.image,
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
        let clears_off = [
            VkClearValue { color: clear_col_f32(mrop::MROP_BG) },
            VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        let rpbi_off = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: self.rp_off,
            framebuffer: self.fb_off,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 2,
            pClearValues: clears_off.as_ptr(),
        };
        unsafe {
            (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi_off, VK_SUBPASS_CONTENTS_INLINE);
            eng.set_full_viewport_scissor(ctx, W, H);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.vb.buf, &vb_off);

            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_stencil_write);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds_pass1,
                1,
                &ubo_base,
            );
            for (sref, first_fan, count) in g.groups {
                (self.cmd_set_stencil_reference)(eng.cmd, VK_STENCIL_FACE_FRONT_AND_BACK, sref);
                for k in 0..count {
                    (ctx.vk.cmd_draw)(eng.cmd, 6, 1, (first_fan + k) * 6, 0);
                }
            }

            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_const_blend);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds_pass1,
                1,
                &ubo_over,
            );
            for (idx, sref) in [1u32, 2, 3].into_iter().enumerate() {
                (self.cmd_set_blend_constants)(eng.cmd, &mrop::BLEND_CONSTS[idx]);
                (self.cmd_set_stencil_reference)(eng.cmd, VK_STENCIL_FACE_FRONT_AND_BACK, sref);
                (ctx.vk.cmd_draw)(eng.cmd, 6, 1, g.fullscreen_first, 0);
            }
            (ctx.vk.cmd_end_render_pass)(eng.cmd);
        }

        // Transition offscreen color image -> SHADER_READ_ONLY_OPTIMAL before sampling its 1-layer 2D_ARRAY view
        cmd_barrier_image(
            ctx,
            eng.cmd,
            self.off_color.image,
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

        // Pass 2: composite into ring target (compatible with eng.fbos[slot], left open for chain stamp)
        let clears_ring = [
            VkClearValue { color: clear_col_f32(cpu_ref::CLEAR_BG) },
            VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        let rpbi_ring = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: std::ptr::null(),
            renderPass: eng.rp_clear,
            framebuffer: eng.fbos[slot],
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 2,
            pClearValues: clears_ring.as_ptr(),
        };
        unsafe {
            (ctx.vk.cmd_begin_render_pass)(eng.cmd, &rpbi_ring, VK_SUBPASS_CONTENTS_INLINE);
            eng.color_layouts[slot] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            eng.set_full_viewport_scissor(ctx, W, H);
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.vb.buf, &vb_off);
            (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipe_comp);
            (ctx.vk.cmd_bind_descriptor_sets)(
                eng.cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.layout,
                0,
                1,
                &self.ds_pass2,
                1,
                &ubo_comp,
            );
            (ctx.vk.cmd_draw)(eng.cmd, 6, 1, g.fullscreen_first, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            for p in [self.pipe_stencil_write, self.pipe_const_blend, self.pipe_comp] {
                (ctx.vk.destroy_pipeline)(ctx.device, p, std::ptr::null());
            }
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
            (ctx.vk.destroy_descriptor_pool)(ctx.device, self.desc_pool, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler_repeat, std::ptr::null());
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler_clamp, std::ptr::null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.fb_off, std::ptr::null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp_off, std::ptr::null());
            (ctx.vk.destroy_image_view)(ctx.device, self.off_view_arr, std::ptr::null());
        }
        self.off_depth.destroy(ctx);
        self.off_color.destroy(ctx);
        self.tex_c_arr.destroy(ctx);
        self.tex_b.destroy(ctx);
        self.tex_a.destroy(ctx);
        self.vb.destroy(ctx);
    }
}
