//! Independent slices within a coherent host-visible buffer. A pass owns
//! every byte it records until the chunk completes, even on skipped passes.
use super::*;
use crate::split_indexed::Meshes;

const SLOTS: usize = 4;
pub(super) struct VkSplit {
    meshes: Meshes,
    layout: VkPipelineLayout,
    pipes: [VkPipeline; 2],
    ring: VkBuf,
    bytes: usize,
    cursor: usize,
}
fn pipeline(ctx: &VkContext, eng: &VkEngine, layout: VkPipelineLayout, wide: bool) -> Result<VkPipeline, String> {
    let vs = if wide { spv::G11_SPLIT_WIDE_VERT } else { spv::G11_SPLIT_VERT };
    let stride = if wide { 36 } else { 28 };
    let mut desc = PipelineDesc::quad(vs, spv::G11_SPLIT_FRAG);
    desc.bindings = [stride, 8]
        .into_iter()
        .enumerate()
        .map(|(binding, stride)| VkVertexInputBindingDescription {
            binding: binding as u32,
            stride,
            inputRate: VK_VERTEX_INPUT_RATE_VERTEX,
        })
        .collect();
    let attrs = &mut desc.attribs;
    attrs.clear();
    let mut add = |binding, format, offset| {
        attrs.push(VkVertexInputAttributeDescription { location: attrs.len() as u32, binding, format, offset })
    };
    add(0, VK_FORMAT_R32G32B32_SFLOAT, stride - 12);
    if wide {
        add(0, VK_FORMAT_R32G32B32_SFLOAT, 12);
    }
    add(0, VK_FORMAT_R32G32_SFLOAT, 0);
    add(0, VK_FORMAT_R8G8B8A8_UNORM, 8);
    add(1, VK_FORMAT_R8G8B8A8_UNORM, 0);
    add(1, VK_FORMAT_R8G8B8A8_UNORM, 4);
    create_pipeline(ctx, eng.rp_clear, layout, &desc)
}
impl VkSplit {
    pub(super) fn new(ctx: &VkContext, eng: &VkEngine) -> Result<Self, String> {
        let meshes = Meshes::new(injected_fault().as_deref() == Some("stale_index"));
        let bytes = meshes.pass(0).vertices.len() + meshes.pass(0).index_bytes();
        let layout = VkEngine::make_pipe_layout(ctx, VK_NULL_HANDLE)?;
        let mut pipes = [VK_NULL_HANDLE; 2];
        let mut setup = || -> Result<VkBuf, String> {
            pipes[0] = pipeline(ctx, eng, layout, false)?;
            pipes[1] = pipeline(ctx, eng, layout, true)?;
            VkBuf::new(
                ctx,
                (bytes * SLOTS) as u64,
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                true,
            )
        };
        let ring = setup().inspect_err(|_| unsafe {
            for pipe in pipes {
                (ctx.vk.destroy_pipeline)(ctx.device, pipe, std::ptr::null());
            }
            (ctx.vk.destroy_pipeline_layout)(ctx.device, layout, std::ptr::null());
        })?;
        Ok(Self { meshes, layout, pipes, ring, bytes, cursor: 0 })
    }
}
impl VkWorkload for VkSplit {
    fn per_pass(&self) -> f64 {
        self.meshes.triangles as f64 / 1e6
    }
    fn max_chunk(&self) -> u32 {
        SLOTS as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let start = self.cursor * self.bytes;
        self.cursor = (self.cursor + 1) % SLOTS;
        let pass = self.meshes.pass(if probe { 0 } else { seq });
        let index = start + pass.vertices.len();
        assert_eq!(pass.vertices.len() + pass.index_bytes(), self.bytes);
        // Each vertex stride is a multiple of four, and each patch uses
        // six u16 indices. Both streams and the index base are aligned.
        unsafe {
            let dst = self.ring.mapped;
            std::ptr::copy_nonoverlapping(pass.indices.as_ptr().cast::<u8>(), dst.add(index), pass.index_bytes());
            std::ptr::copy_nonoverlapping(pass.vertices.as_ptr(), dst.add(start), pass.vertices.len());
        }
        eng.begin_ring_pass(ctx, slot, true, clear_col_f32(cpu_ref::CLEAR_BG));
        unsafe {
            (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.ring.buf, index as u64, VK_INDEX_TYPE_UINT16);
        }
        for d in &pass.draws {
            let buffers = [self.ring.buf; 2];
            let offsets = [(start + d.main) as u64, (start + d.aux) as u64];
            unsafe {
                (ctx.vk.cmd_bind_pipeline)(eng.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipes[usize::from(d.wide)]);
                (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 2, buffers.as_ptr(), offsets.as_ptr());
                (ctx.vk.cmd_draw_indexed)(eng.cmd, d.count as u32, 1, d.first_index as u32, 0, 0);
            }
        }
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            for pipe in self.pipes {
                (ctx.vk.destroy_pipeline)(ctx.device, pipe, std::ptr::null());
            }
            (ctx.vk.destroy_pipeline_layout)(ctx.device, self.layout, std::ptr::null());
        }
        self.ring.destroy(ctx);
    }
}
