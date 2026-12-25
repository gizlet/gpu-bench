//! G9.3 `u32_index_multivbo_fmt` on Vulkan 1.0 (child module of `vulkan_work`).

use super::*;
use crate::u32_multivbo as um;

pub(super) struct VkU32MultiVbo {
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    ds: VkDescriptorSet,
    vbs: [VkBuf; 4],
    ib: VkBuf,
}

impl VkU32MultiVbo {
    pub(super) fn new(ctx: &VkContext, eng: &VkEngine) -> Result<Self, String> {
        let m = um::mesh();
        let vbs = [
            VkBuf::from_slice(ctx, &m.pos_scale_f16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.nrm_tan_i16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.uv_u16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            VkBuf::from_slice(ctx, &m.inst_col_u8, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
        ];
        let ib = VkBuf::from_slice(ctx, &m.indices_u32, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
        let dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let desc = PipelineDesc {
            vs: spv::G9_U32_MULTI_VERT,
            fs: spv::G9_U32_MULTI_FRAG,
            bindings: vec![
                VkVertexInputBindingDescription { binding: 0, stride: 8, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 1, stride: 8, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 2, stride: 4, inputRate: VK_VERTEX_INPUT_RATE_VERTEX },
                VkVertexInputBindingDescription { binding: 3, stride: 4, inputRate: VK_VERTEX_INPUT_RATE_INSTANCE },
            ],
            attribs: vec![
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R16G16B16A16_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 1,
                    format: VK_FORMAT_R16G16B16A16_SNORM,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 2,
                    binding: 2,
                    format: VK_FORMAT_R16G16_UNORM,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 3,
                    binding: 3,
                    format: VK_FORMAT_R8G8B8A8_UNORM,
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
            blend_constants: [0.0; 4],
        };
        let pipe = create_pipeline(ctx, eng.rp_clear, layout, &desc)?;
        let ds = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        VkEngine::write_ds(ctx, ds, eng.ubo_ring.buf, 256, &[], &[]);
        Ok(Self { dsl, layout, pipe, ds, vbs, ib })
    }
}

impl VkWorkload for VkU32MultiVbo {
    fn per_pass(&self) -> f64 {
        um::mtris_per_pass()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let ph = if probe { 0.0 } else { (seq % 16) as f32 * 0.015 };
        let off = eng.alloc_ubo_f32(&[ph, 0.0, 0.0, 0.0]);
        let bufs = [self.vbs[0].buf, self.vbs[1].buf, self.vbs[2].buf, self.vbs[3].buf];
        let offs = [0u64; 4];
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
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 4, bufs.as_ptr(), offs.as_ptr());
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ib.buf, 0, VK_INDEX_TYPE_UINT32);
            (ctx.vk.cmd_draw_indexed)(eng.cmd, um::INDEX_COUNT as u32, um::INST_COUNT as u32, 0, 0, 0);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_pipeline)(ctx.device, self.pipe, std::ptr::null());
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, std::ptr::null());
        }
        for vb in &self.vbs {
            vb.destroy(ctx);
        }
        self.ib.destroy(ctx);
    }
}
