//! G13 "API commands" in Vulkan (child module of `vulkan_work`): workloads
//! around commands that no other test uses. `cpu_ref_g13` knows what they draw.

use super::g12::{
    cap, cmd_memory_barrier, destroy_pipe_objs, make_framebuffer_g12, make_render_pass_g12, quad_ubo, G12Img,
};
use super::*;
use crate::backend::vulkan_table::{vk, Commands};
use crate::cpu_ref_g13 as g13;
use crate::result::LayerFormat;
use std::ptr::null;

pub(super) const GRAPHICS: u32 = VK_PIPELINE_BIND_POINT_GRAPHICS;
pub(super) const VERTEX: VkFlags = VK_SHADER_STAGE_VERTEX_BIT;
pub(super) const FRAGMENT: VkFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
pub(super) const PER_VERTEX: u32 = VK_VERTEX_INPUT_RATE_VERTEX;
pub(super) const PER_INSTANCE: u32 = VK_VERTEX_INPUT_RATE_INSTANCE;
/// Two 16-bit numbers.
pub(super) const SHORTS: u32 = VK_FORMAT_R16G16_SINT;
pub(super) const BYTES: u32 = VK_FORMAT_R8G8B8A8_UNORM;

/// A stage and what it does with memory, for barriers.
pub(super) type Access = (VkFlags, VkFlags);
pub(super) const SHADER_READS: Access = (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
const VERTEX_READS: Access = (VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
pub(super) const COPY_READS: Access = (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
pub(super) const COPY_WRITES: Access = (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
pub(super) const DEPTH_TESTS: Access = (
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
);
pub(super) const DRAWS: Access = (
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
);

/// Of two subpasses, or a subpass and what is outside of the render pass, the second one waits for the first.
pub(super) const fn after(first: u32, second: u32, from: Access, to: Access) -> VkSubpassDependency {
    VkSubpassDependency {
        srcSubpass: first,
        dstSubpass: second,
        srcStageMask: from.0,
        dstStageMask: to.0,
        srcAccessMask: from.1,
        dstAccessMask: to.1,
        dependencyFlags: 0,
    }
}

/// The order of a render pass with one subpass: it waits for `before`, and `next` waits for what it drew. The barrier
/// that changes the layout at its end belongs to this; one that only comes after the render pass would not wait for it.
pub(super) const fn between(before: Access, next: Access) -> [VkSubpassDependency; 2] {
    [after(VK_SUBPASS_EXTERNAL, 0, before, DRAWS), after(0, VK_SUBPASS_EXTERNAL, DRAWS, next)]
}

pub(super) fn create(ctx: &VkContext, eng: &mut VkEngine, id: FullTestId) -> Result<Box<dyn VkWorkload>, String> {
    let c = ctx.commands();
    Ok(match id {
        FullTestId::ApiCommands => Box::new(ApiCommands::new(ctx, eng, c)?),
        FullTestId::TexLayerUpdate => Box::new(LayerUpdate::new(ctx, eng, c)?),
        FullTestId::FboMsTexture => Box::new(SampleTexture::new(ctx, eng)?),
        FullTestId::DrawIndirect => Box::new(DrawIndirect::new(ctx, eng, c)?),
        FullTestId::QueryFence => Box::new(QueryCopy::new(ctx, eng, c)?),
        FullTestId::TexelBuffer => Box::new(TexelBuffer::new(ctx, eng, c)?),
        _ => return Err(format!("{} does not run on Vulkan", id.key())),
    })
}

/// Without these there is nothing to measure.
pub(super) fn need(c: &Commands, names: &[&str]) -> Result<(), String> {
    match names.iter().find(|n| !c.exists(n)) {
        Some(name) => Err(cap(format!("{name} is missing"))),
        None => Ok(()),
    }
}

/// A pipeline that takes its vertices from `(stride, rate)` for each buffer and
/// `(buffer, format, offset)` for each attribute.
pub(super) fn desc(
    vs: &'static [u32],
    fs: &'static [u32],
    buffers: &[(u32, u32)],
    attribs: &[(u32, u32, u32)],
) -> PipelineDesc {
    let buffer = |(&(stride, rate), binding)| VkVertexInputBindingDescription { binding, stride, inputRate: rate };
    let attrib = |(&(binding, format, offset), location)| VkVertexInputAttributeDescription {
        location,
        binding,
        format,
        offset,
    };
    PipelineDesc {
        bindings: buffers.iter().zip(0..).map(buffer).collect(),
        attribs: attribs.iter().zip(0..).map(attrib).collect(),
        ..PipelineDesc::quad(vs, fs)
    }
}

pub(super) fn push_range(stages: VkFlags, size: u32) -> VkPushConstantRange {
    VkPushConstantRange { stageFlags: stages, offset: 0, size }
}

fn colors() -> Vec<[f32; 4]> {
    g13::cell_colors().iter().map(|&c| g13::unit(c)).collect()
}

pub(super) fn background() -> [f32; 4] {
    clear_col_f32(cpu_ref::CLEAR_BG)
}

fn bind(ctx: &VkContext, eng: &VkEngine, pipe: VkPipeline, buffers: &[(&VkBuf, u64)]) {
    unsafe {
        (ctx.vk.cmd_bind_pipeline)(eng.cmd, GRAPHICS, pipe);
        for (&(b, offset), binding) in buffers.iter().zip(0..) {
            (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, binding, 1, &b.buf, &offset);
        }
    }
}

fn bind_set(ctx: &VkContext, eng: &VkEngine, layout: VkPipelineLayout, set: VkDescriptorSet, offset: Option<&u32>) {
    let (count, offset) = (offset.is_some() as u32, offset.map_or(null(), |o| o));
    unsafe { (ctx.vk.cmd_bind_descriptor_sets)(eng.cmd, GRAPHICS, layout, 0, 1, &set, count, offset) };
}

/// Moves all layers of a color image from one use and layout to the next.
fn hand_over(ctx: &VkContext, eng: &VkEngine, tex: &VkTex, from: (Access, u32), to: (Access, u32)) {
    let (color, ((from, from_does), old), ((to, to_does), new)) = (VK_IMAGE_ASPECT_COLOR_BIT, from, to);
    cmd_barrier_image(ctx, eng.cmd, tex.image, color, 1, tex.layers, old, new, from, from_does, to, to_does);
}

fn wait_for(ctx: &VkContext, eng: &VkEngine, from: Access, to: Access) {
    cmd_memory_barrier(ctx, eng.cmd, from.0, from.1, to.0, to.1, None);
}

pub(super) fn both(a: Access, b: Access) -> Access {
    (a.0 | b.0, a.1 | b.1)
}

pub(super) fn layer_of(layer: usize) -> VkImageSubresourceLayers {
    let color = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageSubresourceLayers { aspectMask: color, mipLevel: 0, baseArrayLayer: layer as u32, layerCount: 1 }
}

// ---- api_commands: 768 draws, each with its own push constants ----

#[repr(C)]
struct Turned {
    color: [f32; 4],
    turn: [f32; 4],
    cell: [i32; 2],
}

struct ApiCommands {
    c: Commands,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    vertices: VkBuf,
    colors: Vec<[f32; 4]>,
}

impl ApiCommands {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need(&c, &["vkCmdPushConstants"])?;
        let layout = pipeline_layout(ctx, &[], &[push_range(VERTEX | FRAGMENT, 40)])?;
        let desc = desc(spv::G13_TURNED_VERT, spv::G13_PUSH_FRAG, &[(4, PER_VERTEX)], &[(0, SHORTS, 0)]);
        Ok(Self {
            c,
            layout,
            pipe: create_pipeline(ctx, eng.rp_clear, layout, &desc)?,
            vertices: VkBuf::from_slice(ctx, &g13::shape_vertices(0), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            colors: colors(),
        })
    }
}

impl VkWorkload for ApiCommands {
    fn per_pass(&self) -> f64 {
        g13::CELLS as f64 / 1e3
    }
    /// The command buffer has to hold all of the draws.
    fn max_chunk(&self) -> u32 {
        8
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0 } else { seq as usize % g13::SHIFTS };
        eng.begin_ring_pass(ctx, slot, true, background());
        bind(ctx, eng, self.pipe, &[(&self.vertices, 0)]);
        for cell in 0..g13::CELLS {
            let push = Turned {
                color: self.colors[cell + shift],
                turn: g13::turn(cell),
                cell: [cell as i32 % g13::COLS, cell as i32 / g13::COLS],
            };
            let data = (&push as *const Turned).cast();
            vk!(self.c, vkCmdPushConstants(eng.cmd, self.layout, VERTEX | FRAGMENT, 0, 40, data));
            unsafe { (ctx.vk.cmd_draw)(eng.cmd, 18, 1, 0, 0) };
        }
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, VK_NULL_HANDLE);
        self.vertices.destroy(ctx);
    }
}

// ---- tex_layer_update: layers that are uploaded, cleared and copied ----

struct LayerUpdate {
    c: Commands,
    etc2: bool,
    /// Uploaded, cleared and copied layers.
    tex: [VkTex; 3],
    /// What the passes of one command buffer upload.
    staging: VkBuf,
    sampler: VkSampler,
    dsl: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    set: VkDescriptorSet,
}

/// A square of an uploaded layer: which layer, which version, where and how large.
type Piece = (usize, usize, [usize; 2], usize);

pub(super) const SHOWN: (Access, u32) = (SHADER_READS, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
pub(super) const COPIED_TO: (Access, u32) = (COPY_WRITES, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
pub(super) const COPIED_FROM: (Access, u32) = (COPY_READS, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
/// Earlier passes may still read what is about to be replaced as a whole.
pub(super) const REPLACED: (Access, u32) = (SHADER_READS, VK_IMAGE_LAYOUT_UNDEFINED);

impl LayerUpdate {
    const CHUNK: usize = 64;

    fn new(ctx: &VkContext, eng: &mut VkEngine, c: Commands) -> Result<Self, String> {
        need(&c, &["vkCmdClearColorImage", "vkCmdCopyImage"])?;
        let etc2 = ctx.g12.feat_etc2 && ctx.g12.etc2_rgb8_features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT != 0;
        let (size, copied) = (g13::LAYER as u32, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        let make = |format, layers, usage| {
            let (kind, color, plain) = (VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, identity_swizzle());
            VkTex::new(ctx, size, size, format, 1, layers, usage, 0, kind, color, plain)
        };
        let uploaded = if etc2 { VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK } else { BYTES };
        let tex = [
            make(uploaded, g13::UPLOADED_LAYERS as u32, copied)?,
            make(BYTES, 2, copied | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)?,
            make(BYTES, 2, copied)?,
        ];
        let texels = Self::CHUNK * g13::UPLOADED_LAYERS * g13::TILE * g13::TILE;
        let staging = if etc2 { texels / 2 } else { texels * 4 };
        let staging = VkBuf::new(ctx, staging as u64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)?;
        let (mip, wrap) = (VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        let sampler = make_sampler(ctx, VK_FILTER_NEAREST, mip, wrap, 0.0)?;
        let dsl = VkEngine::make_dsl(ctx, 3, 1)?;
        let layout = VkEngine::make_pipe_layout(ctx, dsl)?;
        let pipe =
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc::quad(spv::QUAD_VERT, spv::G13_LAYERS_FRAG))?;
        let set = VkEngine::alloc_ds(ctx, eng.desc_pool, dsl)?;
        let views = [(1, tex[0].view), (2, tex[1].view), (3, tex[2].view)];
        VkEngine::write_ds(ctx, set, eng.ubo_ring.buf, 256, &views, &[(9, sampler)]);
        let out = Self { c, etc2, tex, staging, sampler, dsl, layout, pipe, set };
        eng.begin_cmd(ctx)?;
        hand_over(ctx, eng, &out.tex[0], REPLACED, COPIED_TO);
        out.upload(ctx, eng, &mut 0, &Self::whole_layers());
        hand_over(ctx, eng, &out.tex[0], COPIED_TO, SHOWN);
        eng.submit_and_wait(ctx)?;
        Ok(out)
    }

    /// Version 0 of everything.
    fn whole_layers() -> Vec<Piece> {
        (0..g13::UPLOADED_LAYERS).map(|layer| (layer, 0, [0, 0], g13::LAYER)).collect()
    }

    /// Puts the pieces into the staging buffer, starting at `at`, and copies them.
    fn upload(&self, ctx: &VkContext, eng: &VkEngine, at: &mut usize, pieces: &[Piece]) {
        let mut regions = Vec::with_capacity(pieces.len());
        for &(layer, version, [x, y], size) in pieces {
            let data = g13::layer_data(self.etc2, layer, version, [x, y], size);
            assert!(*at + data.len() <= self.staging.size as usize);
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.staging.mapped.add(*at), data.len()) };
            regions.push(VkBufferImageCopy {
                bufferOffset: *at as u64,
                bufferRowLength: 0,
                bufferImageHeight: 0,
                imageSubresource: layer_of(layer),
                imageOffset: VkOffset3D { x: x as i32, y: y as i32, z: 0 },
                imageExtent: VkExtent3D { width: size as u32, height: size as u32, depth: 1 },
            });
            *at += data.len();
        }
        let (from, to, count) = (self.staging.buf, self.tex[0].image, regions.len() as u32);
        unsafe { (ctx.vk.cmd_copy_buffer_to_image)(eng.cmd, from, to, COPIED_TO.1, count, regions.as_ptr()) };
    }
}

impl VkWorkload for LayerUpdate {
    fn hw_route(&self) -> Option<HwRoute> {
        let layers = if self.etc2 { LayerFormat::Etc2Rgb8 } else { LayerFormat::Rgba8 };
        Some(HwRoute { layers: Some(layers), ..HwRoute::default() })
    }
    fn per_pass(&self) -> f64 {
        g13::layers_mtexels()
    }
    fn max_chunk(&self) -> u32 {
        Self::CHUNK as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let pass = if probe { 0 } else { seq as usize % Self::CHUNK };
        let [uploaded, cleared, copied] = &self.tex;
        let tiles: Vec<Piece> =
            (0..g13::UPLOADED_LAYERS).map(|layer| (layer, pass + 1, g13::layer_tile(layer, pass), g13::TILE)).collect();
        hand_over(ctx, eng, uploaded, SHOWN, COPIED_TO);
        let mut at = pass * self.staging.size as usize / Self::CHUNK;
        if probe {
            self.upload(ctx, eng, &mut at, &Self::whole_layers());
            wait_for(ctx, eng, COPY_WRITES, COPY_WRITES);
        }
        self.upload(ctx, eng, &mut at, &tiles);
        hand_over(ctx, eng, uploaded, COPIED_TO, SHOWN);

        // Clear two layers, then copy one half of each to each of two others.
        hand_over(ctx, eng, cleared, REPLACED, COPIED_TO);
        hand_over(ctx, eng, copied, REPLACED, COPIED_TO);
        let (half, size) = (g13::LAYER as u32 / 2, g13::LAYER as u32);
        let mut halves = Vec::with_capacity(4);
        for (layer, color) in g13::layer_clears(pass).into_iter().enumerate() {
            let range = VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: 1,
                baseArrayLayer: layer as u32,
                layerCount: 1,
            };
            vk!(self.c, vkCmdClearColorImage(eng.cmd, cleared.image, COPIED_TO.1, &g13::unit(color), 1, &range));
            let near = half as i32;
            let (right, lower) = (layer as i32 * near, (1 - layer as i32) * near);
            for (to, x, y, width, height) in [(0, right, 0, half, size), (1, 0, lower, size, half)] {
                let place = VkOffset3D { x, y, z: 0 };
                halves.push(VkImageCopy {
                    srcSubresource: layer_of(layer),
                    srcOffset: place,
                    dstSubresource: layer_of(to),
                    dstOffset: place,
                    extent: VkExtent3D { width, height, depth: 1 },
                });
            }
        }
        hand_over(ctx, eng, cleared, COPIED_TO, COPIED_FROM);
        let (from, to) = (cleared.image, copied.image);
        vk!(self.c, vkCmdCopyImage(eng.cmd, from, COPIED_FROM.1, to, COPIED_TO.1, 4, halves.as_ptr()));
        hand_over(ctx, eng, cleared, COPIED_FROM, SHOWN);
        hand_over(ctx, eng, copied, COPIED_TO, SHOWN);

        let ubo = eng.alloc_ubo_f32(&quad_ubo([0.0; 4], [0.0; 4], [0.0; 4]));
        eng.begin_ring_pass(ctx, slot, true, background());
        bind(ctx, eng, self.pipe, &[]);
        bind_set(ctx, eng, self.layout, self.set, Some(&ubo));
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, self.dsl);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
        self.tex.iter().for_each(|t| t.destroy(ctx));
        self.staging.destroy(ctx);
    }
}

// ---- fbo_ms_texture: every sample gets its own picture ----

struct SampleTexture {
    image: G12Img,
    rp: VkRenderPass,
    fbo: VkFramebuffer,
    sampler: VkSampler,
    /// Layout, set and pipelines that write the samples, one pipeline for each.
    write_dsl: VkDescriptorSetLayout,
    write_layout: VkPipelineLayout,
    write_set: VkDescriptorSet,
    write: [VkPipeline; 4],
    /// The same for reading them.
    mix_dsl: VkDescriptorSetLayout,
    mix_layout: VkPipelineLayout,
    mix_set: VkDescriptorSet,
    mix: VkPipeline,
}

impl SampleTexture {
    fn new(ctx: &VkContext, eng: &mut VkEngine) -> Result<Self, String> {
        let (kind, extent, samples) = (VK_IMAGE_TYPE_2D, (W as u32, H as u32, 1), VK_SAMPLE_COUNT_4_BIT);
        let usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        let mut image = G12Img::new(ctx, kind, BYTES, extent, 1, samples, usage, 0).map_err(cap)?;
        image.view = image.make_view(ctx, VK_IMAGE_VIEW_TYPE_2D, BYTES, VK_IMAGE_ASPECT_COLOR_BIT, 1)?;
        let attachment = VkAttachmentDescription {
            flags: 0,
            format: BYTES,
            samples,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let color = VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let subpass = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: null(),
            colorAttachmentCount: 1,
            pColorAttachments: &color,
            pResolveAttachments: null(),
            pDepthStencilAttachment: null(),
            preserveAttachmentCount: 0,
            pPreserveAttachments: null(),
        };
        let order = between(SHADER_READS, SHADER_READS);
        let rp = make_render_pass_g12(ctx, &[attachment], &subpass, &order).map_err(cap)?;
        let fbo = make_framebuffer_g12(ctx, rp, &[image.view], W as u32, H as u32)?;

        let write_dsl = VkEngine::make_dsl(ctx, 0, 0)?;
        let write_layout = VkEngine::make_pipe_layout(ctx, write_dsl)?;
        let dynamic = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let mut write = [VK_NULL_HANDLE; 4];
        for (sample, pipe) in write.iter_mut().enumerate() {
            let desc = PipelineDesc::quad(spv::QUAD_VERT, spv::G13_SAMPLE_FRAG);
            let mask = Some(&(1 << sample));
            *pipe = create_pipeline_masked(ctx, rp, 0, write_layout, &desc, samples, &dynamic, mask)?;
        }
        let write_set = VkEngine::alloc_ds(ctx, eng.desc_pool, write_dsl)?;
        VkEngine::write_ds(ctx, write_set, eng.ubo_ring.buf, 256, &[], &[]);

        let (mip, wrap) = (VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        let sampler = make_sampler(ctx, VK_FILTER_NEAREST, mip, wrap, 0.0)?;
        let mix_dsl = VkEngine::make_dsl(ctx, 1, 1)?;
        let mix_layout = VkEngine::make_pipe_layout(ctx, mix_dsl)?;
        let desc = PipelineDesc::quad(spv::QUAD_VERT, spv::G13_MIX_FRAG);
        let mix = create_pipeline(ctx, eng.rp_clear, mix_layout, &desc)?;
        let mix_set = VkEngine::alloc_ds(ctx, eng.desc_pool, mix_dsl)?;
        VkEngine::write_ds(ctx, mix_set, eng.ubo_ring.buf, 256, &[(1, image.view)], &[(9, sampler)]);
        Ok(Self {
            image,
            rp,
            fbo,
            sampler,
            write_dsl,
            write_layout,
            write_set,
            write,
            mix_dsl,
            mix_layout,
            mix_set,
            mix,
        })
    }
}

impl VkWorkload for SampleTexture {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute { samples: Some(4), ..HwRoute::default() })
    }
    fn per_pass(&self) -> f64 {
        f64::from(W * H) / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let phase = if probe { 0.0 } else { (seq % 64) as f32 };
        let clear = VkClearValue { color: [0.0; 4] };
        let begin = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: null(),
            renderPass: self.rp,
            framebuffer: self.fbo,
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 1,
            pClearValues: &clear,
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(eng.cmd, &begin, VK_SUBPASS_CONTENTS_INLINE) };
        eng.set_full_viewport_scissor(ctx, W, H);
        for (sample, &pipe) in self.write.iter().enumerate() {
            let ubo = eng.alloc_ubo_f32(&quad_ubo([sample as f32, phase, 0.0, 0.0], [0.0; 4], [0.0; 4]));
            bind(ctx, eng, pipe, &[]);
            bind_set(ctx, eng, self.write_layout, self.write_set, Some(&ubo));
            eng.cmd_draw_unit_quad(ctx);
        }
        unsafe { (ctx.vk.cmd_end_render_pass)(eng.cmd) };

        let ubo = eng.alloc_ubo_f32(&quad_ubo([0.0; 4], [0.0; 4], [0.0; 4]));
        eng.begin_ring_pass(ctx, slot, true, background());
        bind(ctx, eng, self.mix, &[]);
        bind_set(ctx, eng, self.mix_layout, self.mix_set, Some(&ubo));
        eng.cmd_draw_unit_quad(ctx);
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &self.write, self.write_layout, self.write_dsl);
        destroy_pipe_objs(ctx, &[self.mix], self.mix_layout, self.mix_dsl);
        unsafe {
            (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null());
            (ctx.vk.destroy_framebuffer)(ctx.device, self.fbo, null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp, null());
        }
        self.image.destroy(ctx);
    }
}

// ---- draw_indirect: arguments, vertices and instances from buffers ----

struct DrawIndirect {
    c: Commands,
    layout: VkPipelineLayout,
    pipe: VkPipeline,
    vertices: VkBuf,
    instances: VkBuf,
    indices: VkBuf,
    arguments: VkBuf,
}

impl DrawIndirect {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need(&c, &["vkCmdDrawIndirect", "vkCmdDrawIndexedIndirect", "vkCmdPushConstants"])?;
        let layout = pipeline_layout(ctx, &[], &[push_range(VERTEX, 16)])?;
        let desc = desc(
            spv::G13_INSTANCE_VERT,
            spv::G13_FLAT_FRAG,
            &[(4, PER_VERTEX), (8, PER_INSTANCE)],
            &[(0, SHORTS, 0), (1, SHORTS, 0), (1, BYTES, 4)],
        );
        let vertices: Vec<[i16; 2]> = (0..4).flat_map(g13::shape_vertices).collect();
        let vertex = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        Ok(Self {
            c,
            layout,
            pipe: create_pipeline(ctx, eng.rp_clear, layout, &desc)?,
            vertices: VkBuf::from_slice(ctx, &vertices, vertex)?,
            instances: VkBuf::from_slice(ctx, &g13::indirect_instances(), vertex)?,
            indices: VkBuf::from_slice(ctx, &g13::indirect_indices(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?,
            arguments: VkBuf::from_slice(ctx, &g13::indirect_arguments(), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)?,
        })
    }
}

impl VkWorkload for DrawIndirect {
    fn per_pass(&self) -> f64 {
        g13::INDIRECT_DRAWS as f64 / 1e3
    }
    /// The command buffer has to hold all of the draws.
    fn max_chunk(&self) -> u32 {
        16
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let tint = if probe { 1.0 } else { 1.0 - (seq % 16) as f32 / 32.0 };
        let tint = [tint, tint, tint, 1.0];
        eng.begin_ring_pass(ctx, slot, true, background());
        bind(ctx, eng, self.pipe, &[(&self.vertices, 0)]);
        vk!(self.c, vkCmdPushConstants(eng.cmd, self.layout, VERTEX, 0, 16, tint.as_ptr().cast()));
        unsafe { (ctx.vk.cmd_bind_index_buffer)(eng.cmd, self.indices.buf, 0, VK_INDEX_TYPE_UINT16) };
        for draw in 0..g13::INDIRECT_DRAWS {
            // Two instances of eight bytes for each draw.
            let from = draw as u64 * 16;
            unsafe { (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 1, 1, &self.instances.buf, &from) };
            let indexed = draw % 2 == 1;
            let at = g13::indirect_offset(g13::indirect_shape(draw), indexed) as u64;
            if indexed {
                vk!(self.c, vkCmdDrawIndexedIndirect(eng.cmd, self.arguments.buf, at, 1, 20));
            } else {
                vk!(self.c, vkCmdDrawIndirect(eng.cmd, self.arguments.buf, at, 1, 16));
            }
        }
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, VK_NULL_HANDLE);
        for b in [&self.vertices, &self.instances, &self.indices, &self.arguments] {
            b.destroy(ctx);
        }
    }
}

// ---- query_fence: 256 queries, and rectangles that show what they counted ----

/// The GPU itself waits for the results, copies them and draws with them.
struct QueryCopy {
    c: Commands,
    pool: VkQueryPool,
    /// The results, one number for each query of a slot.
    results: VkBuf,
    scene_layout: VkPipelineLayout,
    scene_pipe: VkPipeline,
    /// What may hide the queries, and then a rectangle for each of them.
    scene: VkBuf,
    covers: u32,
    shown_layout: VkPipelineLayout,
    shown_pipe: VkPipeline,
    corners: VkBuf,
}

/// The corners of a rectangle in the order of two triangles.
fn corners([x0, y0, x1, y1]: [i32; 4], [x, y]: [i32; 2]) -> [[i16; 2]; 6] {
    [(x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)].map(|(px, py)| [(x + px) as i16, (y + py) as i16])
}

impl QueryCopy {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need(
            &c,
            &[
                "vkCreateQueryPool",
                "vkCmdResetQueryPool",
                "vkCmdBeginQuery",
                "vkCmdEndQuery",
                "vkCmdCopyQueryPoolResults",
                "vkCmdPushConstants",
            ],
        )?;
        let info = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: null(),
            flags: 0,
            queryType: VK_QUERY_TYPE_OCCLUSION,
            queryCount: (g13::QUERIES * RING_LEN) as u32,
            pipelineStatistics: 0,
        };
        let mut pool = VK_NULL_HANDLE;
        let r = vk!(c, vkCreateQueryPool(ctx.device, &info, null(), &mut pool));
        if r != VK_SUCCESS {
            return Err(format!("vkCreateQueryPool failed: {}", vk_result_name(r)));
        }
        let vertex = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        let results = (g13::QUERIES * RING_LEN * 4) as u64;
        let results = VkBuf::new(ctx, results, vertex | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false)?;

        // Position and color, eight bytes together.
        let mut scene: Vec<([i16; 2], [u8; 4])> = Vec::new();
        let mut add = |cell: usize, rect, [r, g, b]: [u8; 3]| {
            let (x, y) = (cell as i32 % g13::QUERY_COLS, cell as i32 / g13::QUERY_COLS);
            let place = [x * g13::QUERY_CELL[0], y * g13::QUERY_CELL[1]];
            scene.extend(corners(rect, place).map(|p| (p, [r, g, b, 255])));
        };
        for cell in (0..g13::QUERIES).filter(|&cell| g13::query_covered(cell)) {
            add(cell, g13::QUERY_COVER, g13::QUERY_COVER_COLOR);
        }
        for cell in 0..g13::QUERIES {
            add(cell, g13::QUERY_RECT, g13::cell_colors()[cell]);
        }
        let covers = scene.len() - g13::QUERIES * 6;

        let scene_layout = pipeline_layout(ctx, &[], &[push_range(VERTEX, 4)])?;
        let mut hidden =
            desc(spv::G13_RECT_VERT, spv::G13_FLAT_FRAG, &[(8, PER_VERTEX)], &[(0, SHORTS, 0), (0, BYTES, 4)]);
        (hidden.depth_test, hidden.depth_write) = (true, true);
        let shown_layout = pipeline_layout(ctx, &[], &[])?;
        let shown = desc(
            spv::G13_RESULT_VERT,
            spv::G13_FLAT_FRAG,
            &[(4, PER_VERTEX), (4, PER_INSTANCE)],
            &[(0, SHORTS, 0), (1, VK_FORMAT_R32_UINT, 0)],
        );
        Ok(Self {
            c,
            pool,
            results,
            scene_layout,
            scene_pipe: create_pipeline(ctx, eng.rp_clear, scene_layout, &hidden)?,
            scene: VkBuf::from_slice(ctx, &scene, vertex)?,
            covers: covers as u32,
            shown_layout,
            shown_pipe: create_pipeline(ctx, eng.rp_load, shown_layout, &shown)?,
            corners: VkBuf::from_slice(ctx, &corners(g13::QUERY_RESULT, [0, 0]), vertex)?,
        })
    }

    fn depth(&self, eng: &VkEngine, z: f32) {
        let z = [z];
        vk!(self.c, vkCmdPushConstants(eng.cmd, self.scene_layout, VERTEX, 0, 4, z.as_ptr().cast()));
    }
}

impl VkWorkload for QueryCopy {
    fn per_pass(&self) -> f64 {
        g13::QUERIES as f64 / 1e3
    }
    fn max_chunk(&self) -> u32 {
        16
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, _seq: u64, _probe: bool) {
        let (c, cmd, count) = (&self.c, eng.cmd, g13::QUERIES as u32);
        let first = (slot % RING_LEN) as u32 * count;
        let at = u64::from(first) * 4;
        vk!(c, vkCmdResetQueryPool(cmd, self.pool, first, count));
        eng.begin_ring_pass(ctx, slot, true, background());
        bind(ctx, eng, self.scene_pipe, &[(&self.scene, 0)]);
        self.depth(eng, 0.25);
        unsafe { (ctx.vk.cmd_draw)(cmd, self.covers, 1, 0, 0) };
        self.depth(eng, 0.5);
        for i in 0..count {
            vk!(c, vkCmdBeginQuery(cmd, self.pool, first + i, 0));
            unsafe { (ctx.vk.cmd_draw)(cmd, 6, 1, self.covers + i * 6, 0) };
            vk!(c, vkCmdEndQuery(cmd, self.pool, first + i));
        }
        unsafe { (ctx.vk.cmd_end_render_pass)(cmd) };

        // An earlier pass in this slot may still draw with its results.
        wait_for(ctx, eng, VERTEX_READS, COPY_WRITES);
        let wait = VK_QUERY_RESULT_WAIT_BIT;
        vk!(c, vkCmdCopyQueryPoolResults(cmd, self.pool, first, count, self.results.buf, at, 4, wait));
        let drawn = both(DRAWS, DEPTH_TESTS);
        wait_for(ctx, eng, both(COPY_WRITES, drawn), both(VERTEX_READS, drawn));
        eng.begin_ring_pass(ctx, slot, false, background());
        bind(ctx, eng, self.shown_pipe, &[(&self.corners, 0), (&self.results, at)]);
        unsafe { (ctx.vk.cmd_draw)(cmd, 6, count, 0, 0) };
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        vk!(self.c, vkDestroyQueryPool(ctx.device, self.pool, null()));
        destroy_pipe_objs(ctx, &[self.scene_pipe], self.scene_layout, VK_NULL_HANDLE);
        destroy_pipe_objs(ctx, &[self.shown_pipe], self.shown_layout, VK_NULL_HANDLE);
        for b in [&self.results, &self.scene, &self.corners] {
            b.destroy(ctx);
        }
    }
}

// ---- texel_buffer: a picture in a buffer, changed in three ways ----

/// A descriptor set with nothing but a texel buffer for the fragment shader.
pub(super) struct TexelSet {
    pool: VkDescriptorPool,
    pub(super) dsl: VkDescriptorSetLayout,
    pub(super) set: VkDescriptorSet,
}

impl TexelSet {
    pub(super) fn new(ctx: &VkContext, view: VkBufferView) -> Result<Self, String> {
        let kind = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        let binding = VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: kind,
            descriptorCount: 1,
            stageFlags: FRAGMENT,
            pImmutableSamplers: null(),
        };
        let info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: 0,
            bindingCount: 1,
            pBindings: &binding,
        };
        let mut dsl = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_set_layout)(ctx.device, &info, null(), &mut dsl) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorSetLayout failed: {}", vk_result_name(r)));
        }
        let size = VkDescriptorPoolSize { r#type: kind, descriptorCount: 1 };
        let info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: null(),
            flags: 0,
            maxSets: 1,
            poolSizeCount: 1,
            pPoolSizes: &size,
        };
        let mut pool = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_pool)(ctx.device, &info, null(), &mut pool) };
        if r != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorPool failed: {}", vk_result_name(r)));
        }
        let set = VkEngine::alloc_ds(ctx, pool, dsl)?;
        let write = VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: null(),
            dstSet: set,
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: kind,
            pImageInfo: null(),
            pBufferInfo: null(),
            pTexelBufferView: (&view as *const VkBufferView).cast(),
        };
        unsafe { (ctx.vk.update_descriptor_sets)(ctx.device, 1, &write, 0, null()) };
        Ok(Self { pool, dsl, set })
    }

    pub(super) fn destroy(&self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_descriptor_pool)(ctx.device, self.pool, null());
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, null());
        }
    }
}

struct TexelBuffer {
    c: Commands,
    /// The picture, and the versions that are copied to it.
    texels: VkBuf,
    versions: VkBuf,
    view: VkBufferView,
    depth: VkTex,
    /// Like the render pass of the ring, but it keeps the depth.
    rp: VkRenderPass,
    fbos: [VkFramebuffer; RING_LEN],
    set: TexelSet,
    layout: VkPipelineLayout,
    /// For what lies before the depth of the image, and behind it.
    pipes: [VkPipeline; 2],
}

impl TexelBuffer {
    const ROW: u64 = g13::TEXELS_W as u64 * 4;
    const BYTES: u64 = Self::ROW * g13::TEXELS_H as u64;

    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need(
            &c,
            &[
                "vkCreateBufferView",
                "vkCmdCopyBuffer",
                "vkCmdUpdateBuffer",
                "vkCmdFillBuffer",
                "vkCmdClearDepthStencilImage",
                "vkCmdPushConstants",
            ],
        )?;
        let usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let texels = VkBuf::new(ctx, Self::BYTES, usage, false)?;
        let versions = [g13::texel_rows(0), g13::texel_rows(1)].concat();
        let versions = VkBuf::from_slice(ctx, &versions, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
        let info = VkBufferViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            pNext: null(),
            flags: 0,
            buffer: texels.buf,
            format: BYTES,
            offset: 0,
            range: Self::BYTES,
        };
        let mut view = VK_NULL_HANDLE;
        let r = vk!(c, vkCreateBufferView(ctx.device, &info, null(), &mut view));
        if r != VK_SUCCESS {
            return Err(format!("vkCreateBufferView failed: {}", vk_result_name(r)));
        }

        let depth = VkTex::new(
            ctx,
            W as u32,
            H as u32,
            ctx.depth_format,
            1,
            1,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            0,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
            identity_swizzle(),
        )?;
        let kept = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        let attachment = |format, load, from, to| VkAttachmentDescription {
            flags: 0,
            format,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: load,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: from,
            finalLayout: to,
        };
        let drawn = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        let attachments = [
            attachment(BYTES, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_UNDEFINED, drawn),
            attachment(ctx.depth_format, VK_ATTACHMENT_LOAD_OP_LOAD, kept, kept),
        ];
        let refs = [
            VkAttachmentReference { attachment: 0, layout: drawn },
            VkAttachmentReference { attachment: 1, layout: kept },
        ];
        let subpass = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: null(),
            colorAttachmentCount: 1,
            pColorAttachments: &refs[0],
            pResolveAttachments: null(),
            pDepthStencilAttachment: &refs[1],
            preserveAttachmentCount: 0,
            pPreserveAttachments: null(),
        };
        // The dependencies of the ring, so that the pipeline of the chain stamp fits.
        let rp = make_render_pass_g12(ctx, &attachments, &subpass, &RING_ORDER)?;
        let mut fbos = [VK_NULL_HANDLE; RING_LEN];
        for (fbo, color) in fbos.iter_mut().zip(&eng.colors) {
            *fbo = make_framebuffer_g12(ctx, rp, &[color.view, depth.view], W as u32, H as u32)?;
        }

        let set = TexelSet::new(ctx, view)?;
        let layout = pipeline_layout(ctx, &[set.dsl], &[push_range(FRAGMENT, 4)])?;
        let mut pipes = [VK_NULL_HANDLE; 2];
        for (pipe, op) in pipes.iter_mut().zip([VK_COMPARE_OP_LESS, VK_COMPARE_OP_GREATER]) {
            let mut desc = PipelineDesc::quad(spv::G13_SLOPE_VERT, spv::G13_TEXELS_FRAG);
            (desc.depth_test, desc.depth_op) = (true, op);
            *pipe = create_pipeline(ctx, rp, layout, &desc)?;
        }
        Ok(Self { c, texels, versions, view, depth, rp, fbos, set, layout, pipes })
    }

    /// Changes the picture: rows from a version, one row that comes with the
    /// commands and one that is filled.
    fn change(&self, ctx: &VkContext, eng: &VkEngine, pass: usize, probe: bool) {
        let (c, to) = (&self.c, self.texels.buf);
        let row = |n: usize| n as u64 * Self::ROW;
        let (version, first, rows, updated, filled, fill) = if probe {
            (0, 0, g13::TEXELS_H, g13::UPDATED_ROW, g13::FILLED_ROW, g13::FILL)
        } else {
            let first = pass * 8 % (g13::TEXELS_H - g13::COPIED_ROWS);
            (pass % 2, first, g13::COPIED_ROWS, pass % g13::TEXELS_H, (pass + 60) % g13::TEXELS_H, [pass as u8; 4])
        };
        wait_for(ctx, eng, SHADER_READS, COPY_WRITES);
        let from = version as u64 * Self::BYTES + row(first);
        let copy = VkBufferCopy { srcOffset: from, dstOffset: row(first), size: row(rows) };
        vk!(c, vkCmdCopyBuffer(eng.cmd, self.versions.buf, to, 1, &copy));
        wait_for(ctx, eng, COPY_WRITES, COPY_WRITES);
        let data = &g13::texel_rows(1)[updated * g13::TEXELS_W..][..g13::TEXELS_W];
        vk!(c, vkCmdUpdateBuffer(eng.cmd, to, row(updated), Self::ROW, data.as_ptr().cast()));
        vk!(c, vkCmdFillBuffer(eng.cmd, to, row(filled), Self::ROW, u32::from_ne_bytes(fill)));
        wait_for(ctx, eng, COPY_WRITES, SHADER_READS);
    }
}

impl VkWorkload for TexelBuffer {
    fn per_pass(&self) -> f64 {
        g13::texel_mtexels()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let slot = slot % RING_LEN;
        self.change(ctx, eng, seq as usize % 64, probe);

        // The depth of the whole image is 0.5.
        let aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        let depth_goes = |(from, from_does): Access, old, (to, to_does): Access, new| {
            let image = self.depth.image;
            cmd_barrier_image(ctx, eng.cmd, image, aspects, 1, 1, old, new, from, from_does, to, to_does);
        };
        let (cleared, kept) = (VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        depth_goes(DEPTH_TESTS, VK_IMAGE_LAYOUT_UNDEFINED, COPY_WRITES, cleared);
        let half = VkClearDepthStencilValue { depth: 0.5, stencil: 0 };
        let range = VkImageSubresourceRange {
            aspectMask: aspects,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        };
        vk!(self.c, vkCmdClearDepthStencilImage(eng.cmd, self.depth.image, cleared, &half, 1, &range));
        depth_goes(COPY_WRITES, cleared, DEPTH_TESTS, kept);

        let clears = [VkClearValue { color: background() }; 2];
        let begin = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: null(),
            renderPass: self.rp,
            framebuffer: self.fbos[slot],
            renderArea: VkRect2D {
                offset: VkOffset2D { x: 0, y: 0 },
                extent: VkExtent2D { width: W as u32, height: H as u32 },
            },
            clearValueCount: 2,
            pClearValues: clears.as_ptr(),
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(eng.cmd, &begin, VK_SUBPASS_CONTENTS_INLINE) };
        eng.color_layouts[slot] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        eng.set_full_viewport_scissor(ctx, W, H);
        for (moved, &pipe) in self.pipes.iter().enumerate() {
            let moved = [moved as i32];
            bind(ctx, eng, pipe, &[]);
            bind_set(ctx, eng, self.layout, self.set.set, None);
            vk!(self.c, vkCmdPushConstants(eng.cmd, self.layout, FRAGMENT, 0, 4, moved.as_ptr().cast()));
            eng.cmd_draw_unit_quad(ctx);
        }
    }
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &self.pipes, self.layout, VK_NULL_HANDLE);
        self.set.destroy(ctx);
        vk!(self.c, vkDestroyBufferView(ctx.device, self.view, null()));
        unsafe {
            for &fbo in &self.fbos {
                (ctx.vk.destroy_framebuffer)(ctx.device, fbo, null());
            }
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp, null());
        }
        self.depth.destroy(ctx);
        self.texels.destroy(ctx);
        self.versions.destroy(ctx);
    }
}
