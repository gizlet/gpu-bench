//! G14 "Loading & sync", G15 "Everyday draw paths" and G16 "Compute & feedback"
//! in Vulkan (child module of `vulkan_work`). `cpu_ref_g14` knows what they draw.

use super::g12::{
    cap, cmd_memory_barrier, create_compute_pipeline, destroy_pipe_objs, make_compare_sampler, make_framebuffer_g12,
    make_render_pass_g12, set_viewport_scissor,
};
use super::g13::{
    background, both, desc, layer_of, need, push_range, Access, BYTES, COPIED_FROM, COPIED_TO, COPY_WRITES,
    DEPTH_TESTS, DRAWS, FRAGMENT, GRAPHICS, PER_INSTANCE, PER_VERTEX, REPLACED, SHADER_READS, SHORTS, SHOWN, VERTEX,
};
use super::*;
use crate::backend::vulkan_table::{vk, Commands};
use crate::cpu_ref_g13 as cells;
use crate::cpu_ref_g14::{self as g14, StateKind, Texels, Vertex};
use std::ptr::null;

const BOTH: VkFlags = VERTEX | FRAGMENT;
const COMPUTE: VkFlags = VK_SHADER_STAGE_COMPUTE_BIT;
const COMPUTE_POINT: u32 = VK_PIPELINE_BIND_POINT_COMPUTE;
const WHOLE: [i32; 4] = [0, 0, W, H];
/// An image that no earlier command has touched.
const NEW: (Access, u32) = ((VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0), VK_IMAGE_LAYOUT_UNDEFINED);
const COMPUTE_WRITES: Access = (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
const COMPUTE_ACCESS: Access =
    (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
const CPU_READS: Access = (VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);

pub(super) fn create(ctx: &VkContext, eng: &mut VkEngine, id: FullTestId) -> Result<Box<dyn VkWorkload>, String> {
    let c = ctx.commands();
    need(&c, &["vkCmdPushConstants"])?;
    Ok(match id {
        FullTestId::TexLoadFormats | FullTestId::TexLoadMipmaps => Box::new(Load::new(ctx, eng, c, id)?),
        FullTestId::TexStreamFrame => Box::new(StreamFrame::new(ctx, eng, c)?),
        FullTestId::FboReadback => Box::new(Readback::new(ctx, eng, c)?),
        FullTestId::GpuRoundtrip => Box::new(Roundtrip::new(ctx, eng, c)?),
        FullTestId::ShaderCompile => Box::new(Compile::new(ctx, eng, c)?),
        FullTestId::TexMinify => Box::new(Minify::new(ctx, eng, c)?),
        FullTestId::StateChurn => Box::new(StateChurn::new(ctx, eng, c)?),
        FullTestId::GeomPointsLines => Box::new(PointsLines::new(ctx, eng)?),
        FullTestId::FboCopyGrab => Box::new(CopyGrab::new(ctx, eng, c)?),
        FullTestId::FboShadowMap => Box::new(ShadowMap::new(ctx, eng, c)?),
        FullTestId::FboHdrBlend => Box::new(HdrBlend::new(ctx, eng, c)?),
        FullTestId::UboStream => Box::new(UboStream::new(ctx, eng, c)?),
        FullTestId::ComputeImage => Box::new(ComputeImage::new(ctx, eng, c)?),
        FullTestId::ComputeDispatches => Box::new(Dispatches::new(ctx, eng, c)?),
        _ => return Err(format!("{} does not run on Vulkan", id.key())),
    })
}

// ---- What many of them need ----

fn check(r: VkResult, command: &str) -> Result<(), String> {
    match r {
        VK_SUCCESS => Ok(()),
        r => Err(format!("{command} failed: {}", vk_result_name(r))),
    }
}

/// Without these features of a format there is nothing to measure.
fn need_format(ctx: &VkContext, c: &Commands, format: u32, features: VkFlags) -> Result<(), String> {
    let mut has = VkFormatProperties { linearTilingFeatures: 0, optimalTilingFeatures: 0, bufferFeatures: 0 };
    vk!(c, vkGetPhysicalDeviceFormatProperties(ctx.physical, format, &mut has));
    match features & !has.optimalTilingFeatures {
        0 => Ok(()),
        missing => Err(cap(format!("{} lacks the format features 0x{missing:x}", vk_format_name(format)))),
    }
}

fn need_compute(ctx: &VkContext) -> Result<(), String> {
    if ctx.vk.create_compute_pipelines.is_none() || ctx.vk.cmd_dispatch.is_none() || !ctx.g12.queue_compute {
        return Err(cap("compute shaders are missing"));
    }
    Ok(())
}

fn wait_for(ctx: &VkContext, cmd: VkCommandBuffer, from: Access, to: Access) {
    cmd_memory_barrier(ctx, cmd, from.0, from.1, to.0, to.1, None);
}

/// Moves `count` levels of many images from one use and layout to the next.
fn hand_over(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    images: &[VkImage],
    (first, count): (u32, u32),
    from: (Access, u32),
    to: (Access, u32),
) {
    let barrier = |&image: &VkImage| VkImageMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: null(),
        srcAccessMask: from.0 .1,
        dstAccessMask: to.0 .1,
        oldLayout: from.1,
        newLayout: to.1,
        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: first,
            levelCount: count,
            baseArrayLayer: 0,
            layerCount: 1,
        },
    };
    let all: Vec<VkImageMemoryBarrier> = images.iter().map(barrier).collect();
    let (from, to, count) = (from.0 .0, to.0 .0, all.len() as u32);
    unsafe { (ctx.vk.cmd_pipeline_barrier)(cmd, from, to, 0, 0, null(), 0, null(), count, all.as_ptr()) };
}

/// A whole image, and where it starts in a buffer.
fn image_at(offset: usize, [width, height]: [u32; 2]) -> VkBufferImageCopy {
    VkBufferImageCopy {
        bufferOffset: offset as u64,
        bufferRowLength: 0,
        bufferImageHeight: 0,
        imageSubresource: layer_of(0),
        imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
        imageExtent: VkExtent3D { width, height, depth: 1 },
    }
}

/// Puts data into a mapped buffer.
fn put(to: &VkBuf, at: usize, data: &[u8]) {
    assert!(at + data.len() <= to.size as usize);
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), to.mapped.add(at), data.len()) };
}

/// An image that shaders read, 2D and without mipmaps.
fn texture(ctx: &VkContext, format: u32, [w, h]: [usize; 2], usage: VkFlags) -> Result<VkTex, String> {
    let (kind, color) = (VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT);
    let usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkTex::new(ctx, w as u32, h as u32, format, 1, 1, usage, 0, kind, color, identity_swizzle())
}

/// The same with its texels, which never change.
fn picture(ctx: &VkContext, eng: &mut VkEngine, format: u32, size: [usize; 2], data: &[u8]) -> Result<VkTex, String> {
    let tex = texture(ctx, format, size, VK_IMAGE_USAGE_TRANSFER_DST_BIT)?;
    eng.upload_image_2d(ctx, &tex, 0, 0, size[0] as u32, size[1] as u32, data)?;
    Ok(tex)
}

fn nearest(ctx: &VkContext, wrap: u32, max_lod: f32) -> Result<VkSampler, String> {
    make_sampler(ctx, VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, wrap, max_lod)
}

/// What a shader finds at a binding.
#[derive(Clone, Copy)]
enum Bound {
    Texture(VkImageView),
    Sampler(VkSampler),
    /// An image for loads and stores.
    Image(VkImageView),
    /// A block of 256 bytes, and where it starts in the buffer.
    Block(VkBuffer, u64),
    /// The same, but each draw says where it starts.
    AnyBlock(VkBuffer),
    Words(VkBuffer),
}

impl Bound {
    fn kind(self) -> u32 {
        match self {
            Bound::Texture(_) => VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            Bound::Sampler(_) => VK_DESCRIPTOR_TYPE_SAMPLER,
            Bound::Image(_) => VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            Bound::Block(..) => VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            Bound::AnyBlock(_) => VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            Bound::Words(_) => VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        }
    }
}

fn write_set(ctx: &VkContext, set: VkDescriptorSet, what: &[(u32, Bound)]) {
    let image = |(_, bound): &(u32, Bound)| {
        let (sampler, view, layout) = match *bound {
            Bound::Texture(view) => (VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            Bound::Image(view) => (VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL),
            Bound::Sampler(sampler) => (sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED),
            _ => (VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED),
        };
        VkDescriptorImageInfo { sampler, imageView: view, imageLayout: layout }
    };
    let buffer = |(_, bound): &(u32, Bound)| {
        let (buffer, offset, range) = match *bound {
            Bound::Block(b, offset) => (b, offset, 256),
            Bound::AnyBlock(b) => (b, 0, 256),
            Bound::Words(b) => (b, 0, VK_WHOLE_SIZE),
            _ => (VK_NULL_HANDLE, 0, 0),
        };
        VkDescriptorBufferInfo { buffer, offset, range }
    };
    let images: Vec<VkDescriptorImageInfo> = what.iter().map(image).collect();
    let buffers: Vec<VkDescriptorBufferInfo> = what.iter().map(buffer).collect();
    let write = |(i, (binding, bound)): (usize, &(u32, Bound))| VkWriteDescriptorSet {
        sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        pNext: null(),
        dstSet: set,
        dstBinding: *binding,
        dstArrayElement: 0,
        descriptorCount: 1,
        descriptorType: bound.kind(),
        pImageInfo: &images[i],
        pBufferInfo: &buffers[i],
        pTexelBufferView: null(),
    };
    let writes: Vec<VkWriteDescriptorSet> = what.iter().enumerate().map(write).collect();
    unsafe { (ctx.vk.update_descriptor_sets)(ctx.device, writes.len() as u32, writes.as_ptr(), 0, null()) };
}

/// Descriptor sets of one layout, from pools of their own.
struct Sets {
    dsl: VkDescriptorSetLayout,
    pools: Vec<VkDescriptorPool>,
}

impl Sets {
    /// `example` has the number of each binding and something of its kind. Each pool has room for `room` sets.
    fn new(
        ctx: &VkContext,
        stages: VkFlags,
        example: &[(u32, Bound)],
        pools: usize,
        room: usize,
    ) -> Result<Self, String> {
        let binding = |&(binding, bound): &(u32, Bound)| VkDescriptorSetLayoutBinding {
            binding,
            descriptorType: bound.kind(),
            descriptorCount: 1,
            stageFlags: stages,
            pImmutableSamplers: null(),
        };
        let bindings: Vec<VkDescriptorSetLayoutBinding> = example.iter().map(binding).collect();
        let info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: null(),
            flags: 0,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut dsl = VK_NULL_HANDLE;
        let r = unsafe { (ctx.vk.create_descriptor_set_layout)(ctx.device, &info, null(), &mut dsl) };
        check(r, "vkCreateDescriptorSetLayout")?;
        let size =
            |&(_, bound): &(u32, Bound)| VkDescriptorPoolSize { r#type: bound.kind(), descriptorCount: room as u32 };
        let sizes: Vec<VkDescriptorPoolSize> = example.iter().map(size).collect();
        let info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: null(),
            flags: 0,
            maxSets: room as u32,
            poolSizeCount: sizes.len() as u32,
            pPoolSizes: sizes.as_ptr(),
        };
        let mut out = Self { dsl, pools: Vec::new() };
        for _ in 0..pools {
            let mut pool = VK_NULL_HANDLE;
            let r = unsafe { (ctx.vk.create_descriptor_pool)(ctx.device, &info, null(), &mut pool) };
            check(r, "vkCreateDescriptorPool")?;
            out.pools.push(pool);
        }
        Ok(out)
    }

    /// One pool with one set.
    fn only(ctx: &VkContext, stages: VkFlags, what: &[(u32, Bound)]) -> Result<(Self, VkDescriptorSet), String> {
        let sets = Self::new(ctx, stages, what, 1, 1)?;
        let set = sets.take(ctx, 0, what)?;
        Ok((sets, set))
    }

    fn take(&self, ctx: &VkContext, pool: usize, what: &[(u32, Bound)]) -> Result<VkDescriptorSet, String> {
        let set = VkEngine::alloc_ds(ctx, self.pools[pool], self.dsl)?;
        write_set(ctx, set, what);
        Ok(set)
    }

    /// Takes back all sets of a pool.
    fn reset(&self, ctx: &VkContext, c: &Commands, pool: usize) {
        vk!(c, vkResetDescriptorPool(ctx.device, self.pools[pool], 0));
    }

    fn destroy(&self, ctx: &VkContext) {
        unsafe {
            for &pool in &self.pools {
                (ctx.vk.destroy_descriptor_pool)(ctx.device, pool, null());
            }
            (ctx.vk.destroy_descriptor_set_layout)(ctx.device, self.dsl, null());
        }
    }
}

fn bind_pipe(ctx: &VkContext, cmd: VkCommandBuffer, point: u32, pipe: VkPipeline) {
    unsafe { (ctx.vk.cmd_bind_pipeline)(cmd, point, pipe) };
}

fn bind_set(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    point: u32,
    layout: VkPipelineLayout,
    set: VkDescriptorSet,
    offset: Option<u32>,
) {
    let (count, offset) = (offset.is_some() as u32, offset.unwrap_or(0));
    unsafe { (ctx.vk.cmd_bind_descriptor_sets)(cmd, point, layout, 0, 1, &set, count, &offset) };
}

/// A strip of triangles whose corners the vertex shader makes by itself.
fn strip(vs: &'static [u32], fs: &'static [u32]) -> PipelineDesc {
    PipelineDesc { topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, ..desc(vs, fs, &[], &[]) }
}

/// Draws rectangles with a shader that takes the place, and some more, from push constants.
struct Rects {
    layout: VkPipelineLayout,
    pipe: VkPipeline,
}

impl Rects {
    /// `more` is how many groups of four numbers follow the place.
    fn new(
        ctx: &VkContext,
        rp: VkRenderPass,
        fs: &'static [u32],
        sets: Option<&Sets>,
        more: u32,
    ) -> Result<Self, String> {
        let sets: Vec<VkDescriptorSetLayout> = sets.iter().map(|s| s.dsl).collect();
        let layout = pipeline_layout(ctx, &sets, &[push_range(BOTH, 16 + more * 16)])?;
        Ok(Self { layout, pipe: create_pipeline(ctx, rp, layout, &strip(spv::G14_RECT_VERT, fs))? })
    }

    fn begin(&self, ctx: &VkContext, cmd: VkCommandBuffer) {
        bind_pipe(ctx, cmd, GRAPHICS, self.pipe);
    }

    fn set(&self, ctx: &VkContext, cmd: VkCommandBuffer, set: VkDescriptorSet) {
        bind_set(ctx, cmd, GRAPHICS, self.layout, set, None);
    }

    fn draw(&self, ctx: &VkContext, c: &Commands, cmd: VkCommandBuffer, at: [i32; 4], more: &[[f32; 4]]) {
        push_rect(c, cmd, self.layout, at, more);
        unsafe { (ctx.vk.cmd_draw)(cmd, 4, 1, 0, 0) };
    }

    fn destroy(&self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.pipe], self.layout, VK_NULL_HANDLE);
    }
}

fn push_rect(c: &Commands, cmd: VkCommandBuffer, layout: VkPipelineLayout, at: [i32; 4], more: &[[f32; 4]]) {
    let mut push = [[0.0f32; 4]; 3];
    push[0] = at.map(|v| v as f32);
    push[1..1 + more.len()].copy_from_slice(more);
    let size = 16 + 16 * more.len() as u32;
    vk!(c, vkCmdPushConstants(cmd, layout, BOTH, 0, size, push.as_ptr().cast()));
}

/// An image that one render pass clears and draws, and that something else reads next.
struct Target {
    tex: VkTex,
    rp: VkRenderPass,
    fbo: VkFramebuffer,
}

impl Target {
    fn new(ctx: &VkContext, [w, h]: [u32; 2], format: u32, next: (Access, u32)) -> Result<Self, String> {
        let depth = format == VK_FORMAT_D32_SFLOAT;
        let (aspect, usage, writes, layout) = if depth {
            (
                VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                DEPTH_TESTS,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )
        } else {
            (
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                DRAWS,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            )
        };
        let copied = next.1 == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        let usage = usage | if copied { VK_IMAGE_USAGE_TRANSFER_SRC_BIT } else { VK_IMAGE_USAGE_SAMPLED_BIT };
        let tex = VkTex::new(ctx, w, h, format, 1, 1, usage, 0, VK_IMAGE_VIEW_TYPE_2D, aspect, identity_swizzle())?;
        let attachment = VkAttachmentDescription {
            flags: 0,
            format,
            samples: VK_SAMPLE_COUNT_1_BIT,
            loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            stencilLoadOp: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencilStoreOp: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            finalLayout: next.1,
        };
        let used = VkAttachmentReference { attachment: 0, layout };
        let subpass = VkSubpassDescription {
            flags: 0,
            pipelineBindPoint: GRAPHICS,
            inputAttachmentCount: 0,
            pInputAttachments: null(),
            colorAttachmentCount: !depth as u32,
            pColorAttachments: if depth { null() } else { &used },
            pResolveAttachments: null(),
            pDepthStencilAttachment: if depth { &used } else { null() },
            preserveAttachmentCount: 0,
            pPreserveAttachments: null(),
        };
        let after = |first, second, from: Access, to: Access| VkSubpassDependency {
            srcSubpass: first,
            dstSubpass: second,
            srcStageMask: from.0,
            dstStageMask: to.0,
            srcAccessMask: from.1,
            dstAccessMask: to.1,
            dependencyFlags: 0,
        };
        let outside = VK_SUBPASS_EXTERNAL;
        let order = [after(outside, 0, next.0, writes), after(0, outside, writes, next.0)];
        let rp = make_render_pass_g12(ctx, &[attachment], &subpass, &order)?;
        Ok(Self { fbo: make_framebuffer_g12(ctx, rp, &[tex.view], w, h)?, tex, rp })
    }

    fn begin(&self, ctx: &VkContext, cmd: VkCommandBuffer, clear: VkClearValue) {
        let (width, height) = (self.tex.width, self.tex.height);
        let begin = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: null(),
            renderPass: self.rp,
            framebuffer: self.fbo,
            renderArea: VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width, height } },
            clearValueCount: 1,
            pClearValues: &clear,
        };
        unsafe { (ctx.vk.cmd_begin_render_pass)(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE) };
        let all = (0, 0, width as i32, height as i32);
        set_viewport_scissor(ctx, cmd, all, all);
    }

    fn destroy(&self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_framebuffer)(ctx.device, self.fbo, null());
            (ctx.vk.destroy_render_pass)(ctx.device, self.rp, null());
        }
        self.tex.destroy(ctx);
    }
}

/// Commands beside the ones that the engine records. The CPU waits for them in the middle of a pass.
struct Own {
    pool: VkCommandPool,
    cmd: VkCommandBuffer,
    fence: VkFence,
}

impl Own {
    fn new(ctx: &VkContext) -> Result<Self, String> {
        let (pool, cmd, fence) = make_commands(ctx)?;
        Ok(Self { pool, cmd, fence })
    }

    fn destroy(&self, ctx: &VkContext) {
        unsafe {
            (ctx.vk.destroy_fence)(ctx.device, self.fence, null());
            (ctx.vk.destroy_command_pool)(ctx.device, self.pool, null());
        }
    }
}

/// Memory that the CPU reads fast, for what the GPU copies there.
fn read_buffer(ctx: &VkContext, size: usize) -> Result<VkBuf, String> {
    let (seen, coherent, cached) =
        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    let kinds = [seen | coherent | cached, seen | cached, seen | coherent];
    VkBuf::with_memory(ctx, size as u64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &kinds, true)
}

/// What the GPU has written there. Memory may be cached without being coherent.
fn written<'a>(ctx: &VkContext, c: &Commands, from: &'a VkBuf) -> &'a [u8] {
    let range = VkMappedMemoryRange {
        sType: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        pNext: null(),
        memory: from.mem,
        offset: 0,
        size: VK_WHOLE_SIZE,
    };
    vk!(c, vkInvalidateMappedMemoryRanges(ctx.device, 1, &range));
    unsafe { std::slice::from_raw_parts(from.mapped, from.size as usize) }
}

// ---- tex_load_formats and tex_load_mipmaps: images that every pass makes anew ----

/// The format for texels, and what a view does with the channels.
fn format_of(t: Texels) -> (u32, VkComponentMapping) {
    let (r, g) = (VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G);
    let swizzled = |g, b| VkComponentMapping { r, g, b, a: VK_COMPONENT_SWIZZLE_ONE };
    let format = match t {
        Texels::Rgba8 => VK_FORMAT_R8G8B8A8_UNORM,
        Texels::Bgra8 => VK_FORMAT_B8G8R8A8_UNORM,
        Texels::Srgb8 => VK_FORMAT_R8G8B8A8_SRGB,
        Texels::Rgb565 => VK_FORMAT_R5G6B5_UNORM_PACK16,
        Texels::Rgba4 => VK_FORMAT_B4G4R4A4_UNORM_PACK16,
        Texels::Rgb5a1 => VK_FORMAT_A1R5G5B5_UNORM_PACK16,
        Texels::TwoBytes => return (VK_FORMAT_R8G8_UNORM, swizzled(g, r)),
        Texels::OneByte => return (VK_FORMAT_R8_UNORM, swizzled(r, r)),
        Texels::Rgb10a2 => VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        Texels::Rgba16f => VK_FORMAT_R16G16B16A16_SFLOAT,
        Texels::Rg11b10f => VK_FORMAT_B10G11R11_UFLOAT_PACK32,
        Texels::Rgb9e5 => VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
        Texels::Rgb8 | Texels::Alpha => unreachable!("Vulkan does not load {t:?}"),
    };
    (format, identity_swizzle())
}

/// How many passes one command buffer holds. Each has images of its own.
const LOADS: usize = 4;

struct LoadSlot {
    memory: VkDeviceMemory,
    staging: VkBuf,
    /// What the last pass in this slot has made.
    images: Vec<(VkImage, VkImageView)>,
}

struct Load {
    c: Commands,
    mipmaps: bool,
    texels: Vec<Texels>,
    size: u32,
    levels: u32,
    /// All versions of each texture.
    data: Vec<Vec<Vec<u8>>>,
    /// Where each image starts in the memory of a slot, and its data in the staging buffer.
    places: Vec<(u64, usize)>,
    slots: Vec<LoadSlot>,
    next: usize,
    sets: Sets,
    sampler: VkSampler,
    tiles: Rects,
}

impl Load {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands, id: FullTestId) -> Result<Self, String> {
        let api = GraphicsApi::Vulkan;
        let mipmaps = id == FullTestId::TexLoadMipmaps;
        let mut features = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        let (texels, size, levels) = if mipmaps {
            features |= VK_FORMAT_FEATURE_BLIT_SRC_BIT
                | VK_FORMAT_FEATURE_BLIT_DST_BIT
                | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            need(&c, &["vkCmdBlitImage"])?;
            (g14::mip_formats(api).to_vec(), g14::MIP_SIZE, g14::MIP_SIZE.ilog2() + 1)
        } else {
            (g14::load_formats(api).to_vec(), g14::LOAD_SIZE, 1)
        };
        for &t in &texels {
            need_format(ctx, &c, format_of(t).0, features)?;
        }
        let texel_data = |i, version| match mipmaps {
            true => g14::mip_data(api, i, version),
            false => g14::load_data(api, i, version),
        };
        let versions = |i| (0..g14::LOAD_VERSIONS).map(|v| texel_data(i, v)).collect();
        let data: Vec<Vec<Vec<u8>>> = (0..texels.len()).map(versions).collect();

        let wrap = if mipmaps { VK_SAMPLER_ADDRESS_MODE_REPEAT } else { VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE };
        let sampler = nearest(ctx, wrap, levels as f32)?;
        let example = [(1, Bound::Texture(VK_NULL_HANDLE)), (9, Bound::Sampler(sampler))];
        let sets = Sets::new(ctx, FRAGMENT, &example, LOADS, texels.len())?;
        let tiles = Rects::new(ctx, eng.rp_clear, spv::G14_TILES_FRAG, Some(&sets), 1)?;
        let size = size as u32;
        let mut out = Self {
            c,
            mipmaps,
            texels,
            size,
            levels,
            data,
            places: vec![],
            slots: vec![],
            next: 0,
            sets,
            sampler,
            tiles,
        };

        // Images like these always need the same memory, so the places can be found out once.
        let (mut memory, mut staging, mut types) = (0, 0, !0);
        for i in 0..out.texels.len() {
            let image = out.image(ctx, i)?;
            let mut needs = VkMemoryRequirements::default();
            unsafe {
                (ctx.vk.get_image_memory_requirements)(ctx.device, image, &mut needs);
                (ctx.vk.destroy_image)(ctx.device, image, null());
            }
            memory = u64::next_multiple_of(memory, needs.alignment.max(1));
            out.places.push((memory, staging));
            memory += needs.size;
            staging += out.data[i][0].len().next_multiple_of(256);
            types &= needs.memoryTypeBits;
        }
        for _ in 0..LOADS {
            let info = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: null(),
                allocationSize: memory,
                memoryTypeIndex: ctx
                    .find_memory_type(types, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                    .or_else(|_| ctx.find_memory_type(types, 0))?,
            };
            let mut memory = VK_NULL_HANDLE;
            let r = unsafe { (ctx.vk.allocate_memory)(ctx.device, &info, null(), &mut memory) };
            check(r, "vkAllocateMemory")?;
            let staging = VkBuf::new(ctx, staging as u64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)?;
            out.slots.push(LoadSlot { memory, staging, images: Vec::new() });
        }
        Ok(out)
    }

    fn image(&self, ctx: &VkContext, i: usize) -> Result<VkImage, String> {
        let copied = VK_IMAGE_USAGE_TRANSFER_DST_BIT | if self.mipmaps { VK_IMAGE_USAGE_TRANSFER_SRC_BIT } else { 0 };
        let info = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: null(),
            flags: 0,
            imageType: VK_IMAGE_TYPE_2D,
            format: format_of(self.texels[i]).0,
            extent: VkExtent3D { width: self.size, height: self.size, depth: 1 },
            mipLevels: self.levels,
            arrayLayers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT | copied,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: null(),
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image = VK_NULL_HANDLE;
        check(unsafe { (ctx.vk.create_image)(ctx.device, &info, null(), &mut image) }, "vkCreateImage")?;
        Ok(image)
    }

    fn view(&self, ctx: &VkContext, i: usize, image: VkImage) -> Result<VkImageView, String> {
        let (format, components) = format_of(self.texels[i]);
        let info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: null(),
            flags: 0,
            image,
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format,
            components,
            subresourceRange: VkImageSubresourceRange {
                aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel: 0,
                levelCount: self.levels,
                baseArrayLayer: 0,
                layerCount: 1,
            },
        };
        let mut view = VK_NULL_HANDLE;
        check(unsafe { (ctx.vk.create_image_view)(ctx.device, &info, null(), &mut view) }, "vkCreateImageView")?;
        Ok(view)
    }

    fn forget(&mut self, ctx: &VkContext, slot: usize) {
        for (image, view) in self.slots[slot].images.drain(..) {
            unsafe {
                (ctx.vk.destroy_image_view)(ctx.device, view, null());
                (ctx.vk.destroy_image)(ctx.device, image, null());
            }
        }
    }

    /// Makes all textures of a pass and records how their texels get there.
    fn load(&mut self, ctx: &VkContext, cmd: VkCommandBuffer, version: usize) -> Result<Vec<VkDescriptorSet>, String> {
        // An earlier command buffer had the last pass of this slot, and the GPU is done with it.
        let slot = self.next;
        self.next = (slot + 1) % LOADS;
        self.forget(ctx, slot);
        self.sets.reset(ctx, &self.c, slot);

        let mut sets = Vec::with_capacity(self.texels.len());
        for i in 0..self.texels.len() {
            let image = self.image(ctx, i)?;
            let mut needs = VkMemoryRequirements::default();
            let (memory, at) = (self.slots[slot].memory, self.places[i].0);
            let r = unsafe {
                (ctx.vk.get_image_memory_requirements)(ctx.device, image, &mut needs);
                (ctx.vk.bind_image_memory)(ctx.device, image, memory, at)
            };
            check(r, "vkBindImageMemory")?;
            let view = self.view(ctx, i, image)?;
            self.slots[slot].images.push((image, view));
            sets.push(self.sets.take(ctx, slot, &[(1, Bound::Texture(view)), (9, Bound::Sampler(self.sampler))])?);
        }

        let LoadSlot { staging, images, .. } = &self.slots[slot];
        let images: Vec<VkImage> = images.iter().map(|&(image, _)| image).collect();
        hand_over(ctx, cmd, &images, (0, self.levels), NEW, COPIED_TO);
        for (i, &image) in images.iter().enumerate() {
            let at = self.places[i].1;
            put(staging, at, &self.data[i][version]);
            let region = image_at(at, [self.size; 2]);
            unsafe { (ctx.vk.cmd_copy_buffer_to_image)(cmd, staging.buf, image, COPIED_TO.1, 1, &region) };
        }
        for level in 1..self.levels {
            hand_over(ctx, cmd, &images, (level - 1, 1), COPIED_TO, COPIED_FROM);
            images.iter().for_each(|&image| self.smaller(cmd, image, level));
        }
        let last = self.levels - 1;
        if last > 0 {
            hand_over(ctx, cmd, &images, (0, last), COPIED_FROM, SHOWN);
        }
        hand_over(ctx, cmd, &images, (last, 1), COPIED_TO, SHOWN);
        Ok(sets)
    }

    /// Makes a level from the one before.
    fn smaller(&self, cmd: VkCommandBuffer, image: VkImage, level: u32) {
        let of = |level: u32| {
            let side = (self.size >> level) as i32;
            let all = [VkOffset3D { x: 0, y: 0, z: 0 }, VkOffset3D { x: side, y: side, z: 1 }];
            (VkImageSubresourceLayers { mipLevel: level, ..layer_of(0) }, all)
        };
        let ((large, all), (small, part)) = (of(level - 1), of(level));
        let blit = VkImageBlit { srcSubresource: large, srcOffsets: all, dstSubresource: small, dstOffsets: part };
        let (from, to) = (COPIED_FROM.1, COPIED_TO.1);
        vk!(self.c, vkCmdBlitImage(cmd, image, from, image, to, 1, &blit, VK_FILTER_LINEAR));
    }
}

impl VkWorkload for Load {
    fn per_pass(&self) -> f64 {
        if self.mipmaps {
            g14::mip_mtexels()
        } else {
            g14::load_mtexels(GraphicsApi::Vulkan)
        }
    }
    fn max_chunk(&self) -> u32 {
        LOADS as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        // Without its textures the frame does not pass.
        let sets = self.load(ctx, eng.cmd, g14::load_version(seq, probe)).unwrap_or_else(|e| {
            eprintln!("[g14] {e}");
            Vec::new()
        });
        eng.begin_ring_pass(ctx, slot, true, background());
        self.tiles.begin(ctx, eng.cmd);
        for tile in 0..g14::TILES {
            let (texture, step, first) = if self.mipmaps {
                (tile / g14::MIP_LEVELS, 1 << (tile % g14::MIP_LEVELS), 0)
            } else {
                let (texture, first) = g14::load_tile(tile, self.texels.len());
                (texture, 2, first)
            };
            if let Some(&set) = sets.get(texture) {
                let map = [step as f32, first as f32, self.size as f32, self.size as f32];
                self.tiles.set(ctx, eng.cmd, set);
                self.tiles.draw(ctx, &self.c, eng.cmd, g14::tile_rect(tile), &[map]);
            }
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        for slot in 0..self.slots.len() {
            self.forget(ctx, slot);
            self.slots[slot].staging.destroy(ctx);
            unsafe { (ctx.vk.free_memory)(ctx.device, self.slots[slot].memory, null()) };
        }
        self.tiles.destroy(ctx);
        self.sets.destroy(ctx);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- tex_stream_frame: pictures that every pass replaces ----

/// How many passes of one command buffer have room for their data.
const STREAMED: usize = 8;

struct StreamFrame {
    c: Commands,
    textures: Vec<VkTex>,
    /// All frames of each stream.
    frames: Vec<Vec<Vec<u8>>>,
    staging: VkBuf,
    next: usize,
    sampler: VkSampler,
    sets: Sets,
    shown: Vec<VkDescriptorSet>,
    tiles: Rects,
}

impl StreamFrame {
    fn new(ctx: &VkContext, eng: &mut VkEngine, c: Commands) -> Result<Self, String> {
        let api = GraphicsApi::Vulkan;
        let frames = |stream| (0..g14::STREAM_FRAMES).map(|f| g14::stream_data(api, stream, f)).collect();
        let frames: Vec<Vec<Vec<u8>>> = (0..g14::STREAMS.len()).map(frames).collect();
        let bytes: usize = frames.iter().map(|f| f[0].len()).sum();
        let sampler = nearest(ctx, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0)?;
        let example = [(1, Bound::Texture(VK_NULL_HANDLE)), (9, Bound::Sampler(sampler))];
        let sets = Sets::new(ctx, FRAGMENT, &example, 1, g14::STREAMS.len())?;
        let (mut textures, mut shown) = (Vec::new(), Vec::new());
        for (t, size) in g14::STREAMS {
            let format = format_of(t).0;
            need_format(ctx, &c, format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)?;
            let tex = texture(ctx, format, size, VK_IMAGE_USAGE_TRANSFER_DST_BIT)?;
            shown.push(sets.take(ctx, 0, &[(1, Bound::Texture(tex.view)), (9, Bound::Sampler(sampler))])?);
            textures.push(tex);
        }
        Ok(Self {
            c,
            textures,
            frames,
            staging: VkBuf::new(ctx, (bytes * STREAMED) as u64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)?,
            next: 0,
            sampler,
            tiles: Rects::new(ctx, eng.rp_clear, spv::G14_TILES_FRAG, Some(&sets), 1)?,
            sets,
            shown,
        })
    }
}

impl VkWorkload for StreamFrame {
    fn per_pass(&self) -> f64 {
        g14::stream_mtexels()
    }
    fn max_chunk(&self) -> u32 {
        STREAMED as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let last = g14::STREAM_FRAMES - 1;
        let frame = if probe { last } else { seq as usize % last };
        let mut at = self.next * self.staging.size as usize / STREAMED;
        self.next = (self.next + 1) % STREAMED;
        let images: Vec<VkImage> = self.textures.iter().map(|t| t.image).collect();
        hand_over(ctx, eng.cmd, &images, (0, 1), REPLACED, COPIED_TO);
        for ((tex, frames), (_, [w, h])) in self.textures.iter().zip(&self.frames).zip(g14::STREAMS) {
            put(&self.staging, at, &frames[frame]);
            let region = image_at(at, [w as u32, h as u32]);
            let (from, to) = (self.staging.buf, tex.image);
            unsafe { (ctx.vk.cmd_copy_buffer_to_image)(eng.cmd, from, to, COPIED_TO.1, 1, &region) };
            at += frames[frame].len();
        }
        hand_over(ctx, eng.cmd, &images, (0, 1), COPIED_TO, SHOWN);

        eng.begin_ring_pass(ctx, slot, true, background());
        self.tiles.begin(ctx, eng.cmd);
        for (stream, (_, [w, h])) in g14::STREAMS.into_iter().enumerate() {
            let place = [stream as i32 % 2 * (W / 2), stream as i32 / 2 * (H / 2), W / 2, H / 2];
            let map = [w as f32 / (W / 2) as f32, 0.0, w as f32, h as f32];
            self.tiles.set(ctx, eng.cmd, self.shown[stream]);
            self.tiles.draw(ctx, &self.c, eng.cmd, place, &[map]);
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        self.tiles.destroy(ctx);
        self.sets.destroy(ctx);
        self.textures.iter().for_each(|t| t.destroy(ctx));
        self.staging.destroy(ctx);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- fbo_readback: pixels that the CPU reads, changes and gives back ----

/// How many passes of one command buffer have room for what the CPU gives back.
const GIVEN_BACK: usize = 8;

struct Readback {
    c: Commands,
    own: Own,
    target: Target,
    pattern: Rects,
    /// What the GPU has drawn, and what the CPU makes of it.
    read: VkBuf,
    pixels: Vec<u8>,
    staging: VkBuf,
    next: usize,
    tex: VkTex,
    sampler: VkSampler,
    sets: Sets,
    set: VkDescriptorSet,
    tiles: Rects,
}

impl Readback {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        let size = g14::READ_SIZE.map(|v| v as usize);
        let bytes = size[0] * size[1] * 4;
        let target = Target::new(ctx, size.map(|v| v as u32), BYTES, COPIED_FROM)?;
        let sampler = nearest(ctx, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0)?;
        let tex = texture(ctx, BYTES, size, VK_IMAGE_USAGE_TRANSFER_DST_BIT)?;
        let (sets, set) = Sets::only(ctx, FRAGMENT, &[(1, Bound::Texture(tex.view)), (9, Bound::Sampler(sampler))])?;
        Ok(Self {
            c,
            own: Own::new(ctx)?,
            pattern: Rects::new(ctx, target.rp, spv::G14_PATTERN_FRAG, None, 1)?,
            target,
            read: read_buffer(ctx, bytes)?,
            pixels: vec![0; bytes],
            staging: VkBuf::new(ctx, (bytes * GIVEN_BACK) as u64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)?,
            next: 0,
            tex,
            sampler,
            tiles: Rects::new(ctx, eng.rp_clear, spv::G14_TILES_FRAG, Some(&sets), 1)?,
            sets,
            set,
        })
    }

    /// Draws a picture, waits for it and reads all of it.
    fn fetch(&mut self, ctx: &VkContext, seed: i32) -> Result<(), String> {
        let cmd = self.own.cmd;
        begin_commands(ctx, cmd)?;
        self.target.begin(ctx, cmd, VkClearValue { color: background() });
        self.pattern.begin(ctx, cmd);
        self.pattern.draw(ctx, &self.c, cmd, WHOLE, &[[seed as f32, 0.0, 0.0, 0.0]]);
        let region = image_at(0, g14::READ_SIZE.map(|v| v as u32));
        unsafe {
            (ctx.vk.cmd_end_render_pass)(cmd);
            (ctx.vk.cmd_copy_image_to_buffer)(cmd, self.target.tex.image, COPIED_FROM.1, self.read.buf, 1, &region);
        }
        wait_for(ctx, cmd, COPY_WRITES, CPU_READS);
        run_commands(ctx, cmd, self.own.fence)?;
        self.pixels.copy_from_slice(written(ctx, &self.c, &self.read));
        Ok(())
    }
}

impl VkWorkload for Readback {
    fn per_pass(&self) -> f64 {
        g14::read_mpixels()
    }
    fn max_chunk(&self) -> u32 {
        GIVEN_BACK as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let seed = if probe { g14::READ_SEED } else { (seq % 64) as i32 };
        if let Err(e) = self.fetch(ctx, seed) {
            eprintln!("[g14] fbo_readback: {e}");
        }
        g14::read_change(&mut self.pixels);
        let at = self.next * self.pixels.len();
        self.next = (self.next + 1) % GIVEN_BACK;
        put(&self.staging, at, &self.pixels);

        let [w, h] = g14::READ_SIZE;
        let region = image_at(at, [w as u32, h as u32]);
        let (from, to) = (self.staging.buf, self.tex.image);
        hand_over(ctx, eng.cmd, &[to], (0, 1), REPLACED, COPIED_TO);
        unsafe { (ctx.vk.cmd_copy_buffer_to_image)(eng.cmd, from, to, COPIED_TO.1, 1, &region) };
        hand_over(ctx, eng.cmd, &[to], (0, 1), COPIED_TO, SHOWN);
        eng.begin_ring_pass(ctx, slot, true, background());
        self.tiles.begin(ctx, eng.cmd);
        self.tiles.set(ctx, eng.cmd, self.set);
        self.tiles.draw(ctx, &self.c, eng.cmd, WHOLE, &[[0.5, 0.0, w as f32, h as f32]]);
    }
    fn destroy(&mut self, ctx: &VkContext) {
        self.own.destroy(ctx);
        self.pattern.destroy(ctx);
        self.target.destroy(ctx);
        self.tiles.destroy(ctx);
        self.sets.destroy(ctx);
        self.tex.destroy(ctx);
        self.read.destroy(ctx);
        self.staging.destroy(ctx);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- gpu_roundtrip: tiny jobs, each of which needs the result of the last one ----

struct Roundtrip {
    c: Commands,
    own: Own,
    target: Target,
    ask: Rects,
    read: VkBuf,
    show: Rects,
}

impl Roundtrip {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        let target = Target::new(ctx, [16, 16], BYTES, COPIED_FROM)?;
        Ok(Self {
            c,
            own: Own::new(ctx)?,
            ask: Rects::new(ctx, target.rp, spv::G14_TRIP_FRAG, None, 1)?,
            target,
            read: read_buffer(ctx, 64)?,
            show: Rects::new(ctx, eng.rp_clear, spv::G14_PLAIN_FRAG, None, 1)?,
        })
    }

    fn trip(&self, ctx: &VkContext, color: [u8; 3]) -> Result<[u8; 3], String> {
        let cmd = self.own.cmd;
        begin_commands(ctx, cmd)?;
        self.target.begin(ctx, cmd, VkClearValue { color: background() });
        self.ask.begin(ctx, cmd);
        self.ask.draw(ctx, &self.c, cmd, WHOLE, &[cells::unit(color)]);
        let mut pixel = image_at(0, [1, 1]);
        pixel.imageOffset = VkOffset3D { x: 3, y: 5, z: 0 };
        unsafe {
            (ctx.vk.cmd_end_render_pass)(cmd);
            (ctx.vk.cmd_copy_image_to_buffer)(cmd, self.target.tex.image, COPIED_FROM.1, self.read.buf, 1, &pixel);
        }
        wait_for(ctx, cmd, COPY_WRITES, CPU_READS);
        run_commands(ctx, cmd, self.own.fence)?;
        let seen = written(ctx, &self.c, &self.read);
        Ok([seen[0], seen[1], seen[2]])
    }
}

impl VkWorkload for Roundtrip {
    fn per_pass(&self) -> f64 {
        g14::TRIPS as f64 / 1e3
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let mut next = if probe { g14::TRIP_PROBE } else { g14::trip_start(seq) };
        let mut seen = [[0u8; 3]; g14::TRIPS];
        for (trip, seen) in seen.iter_mut().enumerate() {
            match self.trip(ctx, next) {
                Ok(color) => *seen = color,
                Err(e) => eprintln!("[g14] gpu_roundtrip: {e}"),
            }
            next = g14::trip_cpu(*seen, trip);
        }
        eng.begin_ring_pass(ctx, slot, true, background());
        self.show.begin(ctx, eng.cmd);
        for (trip, seen) in seen.into_iter().enumerate() {
            let (trip, w, h) = (trip as i32, W / 4, H / 4);
            let place = [trip % 4 * w, trip / 4 * h, w, h];
            self.show.draw(ctx, &self.c, eng.cmd, place, &[cells::unit(seen)]);
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        self.own.destroy(ctx);
        self.ask.destroy(ctx);
        self.target.destroy(ctx);
        self.show.destroy(ctx);
        self.read.destroy(ctx);
    }
}

// ---- shader_compile: pipelines that no cache has seen ----

/// The number that the shaders are built with. Every pipeline gets another one.
const BUILT_SEED: f32 = 1234.5;
/// How many passes one command buffer holds. Each has pipelines of its own.
const COMPILES: usize = 8;

/// Puts a number into a shader in the place of the one that it was built with.
fn seeded(words: &[u32], seed: f32) -> Vec<u32> {
    let mut out = words.to_vec();
    let mut at = 5;
    while at < out.len() {
        let (op, len) = (out[at] & 0xFFFF, (out[at] >> 16) as usize);
        // OpConstant: its type, its name and its value.
        if op == 43 && len == 4 && out[at + 3] == BUILT_SEED.to_bits() {
            out[at + 3] = seed.to_bits();
        }
        at += len.max(1);
    }
    out
}

struct Compile {
    c: Commands,
    tex: VkTex,
    sampler: VkSampler,
    sets: Sets,
    set: VkDescriptorSet,
    layout: VkPipelineLayout,
    seeds: u64,
    /// What the last passes have made.
    pipes: [[VkPipeline; g14::COMPILED]; COMPILES],
    next: usize,
}

impl Compile {
    const FRAGMENTS: [&'static [u32]; g14::COMPILED] = [spv::G14_LIT_FRAG, spv::G14_GRADE_FRAG];

    fn new(ctx: &VkContext, eng: &mut VkEngine, c: Commands) -> Result<Self, String> {
        let tex = picture(ctx, eng, BYTES, [g14::STATE_TEXELS; 2], &g14::state_data(0))?;
        let (linear, mip) = (VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST);
        let sampler = make_sampler(ctx, linear, mip, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0.0)?;
        let (sets, set) = Sets::only(
            ctx,
            BOTH,
            &[(0, Bound::AnyBlock(eng.ubo_ring.buf)), (1, Bound::Texture(tex.view)), (9, Bound::Sampler(sampler))],
        )?;
        let layout = pipeline_layout(ctx, &[sets.dsl], &[push_range(BOTH, 16)])?;
        let pipes = [[VK_NULL_HANDLE; g14::COMPILED]; COMPILES];
        let mut out = Self { c, tex, sampler, sets, set, layout, seeds: g14::first_seed(), pipes, next: 0 };
        // A driver that cannot compile them should say so at once.
        for i in 0..g14::COMPILED {
            out.pipes[0][i] = out.compile(ctx, eng, i)?;
        }
        Ok(out)
    }

    fn compile(&mut self, ctx: &VkContext, eng: &VkEngine, i: usize) -> Result<VkPipeline, String> {
        let seed = g14::fresh_seed(&mut self.seeds);
        let [vs, fs] = [spv::G14_SURFACE_VERT, Self::FRAGMENTS[i]].map(|words| seeded(words, seed));
        let desc = strip(spv::G14_SURFACE_VERT, Self::FRAGMENTS[i]);
        let dynamic = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        create_pipeline_of(ctx, eng.rp_clear, 0, self.layout, &desc, [&vs, &fs], VK_SAMPLE_COUNT_1_BIT, &dynamic, None)
    }

    fn forget(&mut self, ctx: &VkContext, slot: usize) {
        for pipe in &mut self.pipes[slot] {
            if *pipe != VK_NULL_HANDLE {
                unsafe { (ctx.vk.destroy_pipeline)(ctx.device, *pipe, null()) };
                *pipe = VK_NULL_HANDLE;
            }
        }
    }
}

impl VkWorkload for Compile {
    fn per_pass(&self) -> f64 {
        g14::COMPILED as f64
    }
    fn max_chunk(&self) -> u32 {
        COMPILES as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        // Passes show the colors a little darker.
        let dark = if probe { 1.0 } else { 1.0 - (seq % 16) as f32 / 64.0 };
        let held = self.next;
        self.next = (held + 1) % COMPILES;
        self.forget(ctx, held);
        eng.begin_ring_pass(ctx, slot, true, background());
        for (i, colors) in g14::COMPILE_COLORS.iter().enumerate() {
            let pipe = match self.compile(ctx, eng, i) {
                Ok(pipe) => pipe,
                // The picture lacks its half then.
                Err(e) => return eprintln!("[g14] shader_compile: {e}"),
            };
            self.pipes[held][i] = pipe;
            let [a, b] = colors.map(|c| cells::unit(c).map(|v| v * dark));
            let mut block = [[0.0f32; 4]; 10];
            block[..4].copy_from_slice(&g14::COMPILE_TURN);
            block[4..8].copy_from_slice(&g14::COMPILE_LIGHTS);
            (block[8], block[9]) = (a, b);
            let block = eng.alloc_ubo_f32(block.as_flattened());
            bind_pipe(ctx, eng.cmd, GRAPHICS, pipe);
            bind_set(ctx, eng.cmd, GRAPHICS, self.layout, self.set, Some(block));
            push_rect(&self.c, eng.cmd, self.layout, [i as i32 * (W / 2), 0, W / 2, H], &[]);
            unsafe { (ctx.vk.cmd_draw)(eng.cmd, 4, 1, 0, 0) };
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        (0..COMPILES).for_each(|slot| self.forget(ctx, slot));
        destroy_pipe_objs(ctx, &[], self.layout, VK_NULL_HANDLE);
        self.sets.destroy(ctx);
        self.tex.destroy(ctx);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- tex_minify: large pictures that are shown smaller and have no mipmaps ----

struct Minify {
    c: Commands,
    textures: [VkTex; 2],
    sampler: VkSampler,
    sets: Sets,
    set: VkDescriptorSet,
    rects: Rects,
}

impl Minify {
    fn new(ctx: &VkContext, eng: &mut VkEngine, c: Commands) -> Result<Self, String> {
        let textures = [
            picture(ctx, eng, BYTES, g14::BIG, &g14::big_data(0))?,
            picture(ctx, eng, BYTES, g14::BIG, &g14::big_data(1))?,
        ];
        let (linear, mip) = (VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST);
        let sampler = make_sampler(ctx, linear, mip, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0)?;
        let [far, near] = &textures;
        let (sets, set) = Sets::only(
            ctx,
            FRAGMENT,
            &[(1, Bound::Texture(far.view)), (2, Bound::Texture(near.view)), (9, Bound::Sampler(sampler))],
        )?;
        let rects = Rects::new(ctx, eng.rp_clear, spv::G14_MINIFY_FRAG, Some(&sets), 1)?;
        Ok(Self { c, textures, sampler, sets, set, rects })
    }
}

impl VkWorkload for Minify {
    fn per_pass(&self) -> f64 {
        f64::from(W * H) / 1e6
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let [x, y] = if probe { g14::MINIFY_PROBE } else { g14::minify_shift(seq) }.map(|v| v as f32);
        eng.begin_ring_pass(ctx, slot, true, background());
        self.rects.begin(ctx, eng.cmd);
        self.rects.set(ctx, eng.cmd, self.set);
        self.rects.draw(ctx, &self.c, eng.cmd, WHOLE, &[[x, y, 0.0, 0.0]]);
    }
    fn destroy(&mut self, ctx: &VkContext) {
        self.rects.destroy(ctx);
        self.sets.destroy(ctx);
        self.textures.iter().for_each(|t| t.destroy(ctx));
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- state_churn: every draw has its own texture and state ----

struct StateChurn {
    c: Commands,
    textures: Vec<VkTex>,
    /// Ways to go on behind the edge of a texture: again, its edge, and mirrored.
    samplers: Vec<VkSampler>,
    sets: Sets,
    /// For each texture one set with each of the samplers.
    bound: Vec<VkDescriptorSet>,
    layout: VkPipelineLayout,
    /// Draws that show, that hide behind what is there, and that add to it.
    pipes: [VkPipeline; 3],
}

impl StateChurn {
    fn new(ctx: &VkContext, eng: &mut VkEngine, c: Commands) -> Result<Self, String> {
        need(&c, &["vkCmdSetStencilReference"])?;
        let wraps = [
            VK_SAMPLER_ADDRESS_MODE_REPEAT,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
        ];
        let mut samplers = Vec::new();
        for wrap in wraps {
            samplers.push(nearest(ctx, wrap, 0.0)?);
        }
        let example = [(1, Bound::Texture(VK_NULL_HANDLE)), (9, Bound::Sampler(samplers[0]))];
        let sets = Sets::new(ctx, FRAGMENT, &example, 1, g14::STATE_TEXTURES * wraps.len())?;
        let (mut textures, mut bound) = (Vec::new(), Vec::new());
        for i in 0..g14::STATE_TEXTURES {
            let tex = picture(ctx, eng, BYTES, [g14::STATE_TEXELS; 2], &g14::state_data(i))?;
            for &sampler in &samplers {
                bound.push(sets.take(ctx, 0, &[(1, Bound::Texture(tex.view)), (9, Bound::Sampler(sampler))])?);
            }
            textures.push(tex);
        }
        let layout = pipeline_layout(ctx, &[sets.dsl], &[push_range(BOTH, 32)])?;
        let dynamic = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE];
        let mut plain = strip(spv::G14_RECT_VERT, spv::G14_STATE_FRAG);
        (plain.depth_test, plain.depth_write, plain.stencil_test) = (true, true, true);
        plain.stencil_front = VkStencilOpState {
            failOp: VK_STENCIL_OP_KEEP,
            passOp: VK_STENCIL_OP_INCREMENT_AND_CLAMP,
            depthFailOp: VK_STENCIL_OP_KEEP,
            compareOp: VK_COMPARE_OP_EQUAL,
            compareMask: 0xFF,
            writeMask: 0xFF,
            reference: 0,
        };
        plain.stencil_back = plain.stencil_front;
        let behind = PipelineDesc { depth_op: VK_COMPARE_OP_GREATER, ..plain.clone() };
        let added = PipelineDesc { blends: vec![ADD], ..plain.clone() };
        let mut pipes = [VK_NULL_HANDLE; 3];
        for (pipe, desc) in pipes.iter_mut().zip([plain, behind, added]) {
            let one = VK_SAMPLE_COUNT_1_BIT;
            *pipe = create_pipeline_with_dyn_states(ctx, eng.rp_clear, 0, layout, &desc, one, &dynamic)?;
        }
        Ok(Self { c, textures, samplers, sets, bound, layout, pipes })
    }
}

/// Adds colors to what is there.
const ADD: VkPipelineColorBlendAttachmentState = VkPipelineColorBlendAttachmentState {
    blendEnable: VK_TRUE,
    srcColorBlendFactor: VK_BLEND_FACTOR_ONE,
    dstColorBlendFactor: VK_BLEND_FACTOR_ONE,
    colorBlendOp: VK_BLEND_OP_ADD,
    srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
    dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
    alphaBlendOp: VK_BLEND_OP_ADD,
    colorWriteMask: VK_COLOR_COMPONENT_ALL,
};

impl VkWorkload for StateChurn {
    fn per_pass(&self) -> f64 {
        cells::CELLS as f64 / 1e3
    }
    /// The command buffer has to hold all of the draws.
    fn max_chunk(&self) -> u32 {
        8
    }
    /// Every draw names all of its state, like an engine that does not keep track.
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0 } else { seq as usize % 16 + 1 };
        let cmd = eng.cmd;
        eng.begin_ring_pass(ctx, slot, true, background());
        for cell in 0..cells::CELLS {
            let kind = g14::state_kind(cell);
            let (x, y) = (cell as i32 % cells::COLS * cells::CELL, cell as i32 / cells::COLS * cells::CELL);
            let (left, low) = (x + g14::STATE_RECT[0], y + g14::STATE_RECT[1]);
            let (width, height) = match kind {
                StateKind::LeftHalf => (8, 16),
                StateKind::LowerHalf => (16, 8),
                _ => (16, 16),
            };
            let pipe = match kind {
                StateKind::Behind => self.pipes[1],
                StateKind::Added => self.pipes[2],
                _ => self.pipes[0],
            };
            let (wrap, times) = match kind {
                StateKind::Wrapped(way) => (way, 2.0),
                _ => (0, 1.0),
            };
            let set = self.bound[g14::state_texture(cell, shift) * self.samplers.len() + wrap];
            let part = VkRect2D { offset: VkOffset2D { x: left, y: low }, extent: VkExtent2D { width, height } };
            bind_pipe(ctx, cmd, GRAPHICS, pipe);
            unsafe { (ctx.vk.cmd_set_scissor)(cmd, 0, 1, &part) };
            let masked = (kind == StateKind::Masked) as u32;
            vk!(self.c, vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, masked));
            bind_set(ctx, cmd, GRAPHICS, self.layout, set, None);
            push_rect(&self.c, cmd, self.layout, [left, low, 16, 16], &[[times, 0.0, 0.0, 0.0]]);
            unsafe { (ctx.vk.cmd_draw)(cmd, 4, 1, 0, 0) };
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &self.pipes, self.layout, VK_NULL_HANDLE);
        self.sets.destroy(ctx);
        self.textures.iter().for_each(|t| t.destroy(ctx));
        for &sampler in &self.samplers {
            unsafe { (ctx.vk.destroy_sampler)(ctx.device, sampler, null()) };
        }
    }
}

// ---- geom_points_lines: particles and wire frames ----

/// How many passes of one command buffer have room for their vertices.
const DRAWN: usize = 8;

struct PointsLines {
    layout: VkPipelineLayout,
    points: VkPipeline,
    lines: VkPipeline,
    vertices: Vec<Vertex>,
    buffer: VkBuf,
    next: usize,
}

impl PointsLines {
    fn new(ctx: &VkContext, eng: &VkEngine) -> Result<Self, String> {
        if ctx.features.raw[VK_FEATURE_LARGE_POINTS] == 0 {
            return Err(cap("the feature largePoints is missing"));
        }
        let layout = pipeline_layout(ctx, &[], &[])?;
        let pipe = |vs, fs, topology| {
            let plain = desc(vs, fs, &[(8, PER_VERTEX)], &[(0, SHORTS, 0), (0, BYTES, 4)]);
            create_pipeline(ctx, eng.rp_clear, layout, &PipelineDesc { topology, ..plain })
        };
        let mut vertices = Vec::new();
        g14::prim_vertices(0, &mut vertices);
        let size = (std::mem::size_of_val(&vertices[..]) * DRAWN) as u64;
        Ok(Self {
            layout,
            points: pipe(spv::G14_POINTS_VERT, spv::G14_POINTS_FRAG, VK_PRIMITIVE_TOPOLOGY_POINT_LIST)?,
            lines: pipe(spv::G14_LINES_VERT, spv::G13_FLAT_FRAG, VK_PRIMITIVE_TOPOLOGY_LINE_LIST)?,
            vertices,
            buffer: VkBuf::new(ctx, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true)?,
            next: 0,
        })
    }
}

impl VkWorkload for PointsLines {
    fn per_pass(&self) -> f64 {
        g14::prims() as f64 / 1e6
    }
    fn max_chunk(&self) -> u32 {
        DRAWN as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0 } else { seq as usize % (cells::SHIFTS - 1) + 1 };
        let starts = g14::prim_vertices(shift, &mut self.vertices);
        let (data, bytes) = (self.vertices.as_ptr().cast::<u8>(), std::mem::size_of_val(&self.vertices[..]));
        let at = self.next * bytes;
        self.next = (self.next + 1) % DRAWN;
        put(&self.buffer, at, unsafe { std::slice::from_raw_parts(data, bytes) });
        eng.begin_ring_pass(ctx, slot, true, background());
        unsafe { (ctx.vk.cmd_bind_vertex_buffers)(eng.cmd, 0, 1, &self.buffer.buf, &(at as u64)) };
        for (pipe, starts) in [(self.points, &starts[0]), (self.lines, &starts[1])] {
            bind_pipe(ctx, eng.cmd, GRAPHICS, pipe);
            for row in starts.windows(2) {
                unsafe { (ctx.vk.cmd_draw)(eng.cmd, (row[1] - row[0]) as u32, 1, row[0] as u32, 0) };
            }
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.points, self.lines], self.layout, VK_NULL_HANDLE);
        self.buffer.destroy(ctx);
    }
}

// ---- fbo_copy_grab: every draw needs what the last one has left on the screen ----

struct CopyGrab {
    c: Commands,
    start: Rects,
    tex: VkTex,
    sampler: VkSampler,
    sets: Sets,
    set: VkDescriptorSet,
    grab: Rects,
}

impl CopyGrab {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need(&c, &["vkCmdCopyImage"])?;
        let tex = texture(ctx, BYTES, g14::GRAB.map(|v| v as usize), VK_IMAGE_USAGE_TRANSFER_DST_BIT)?;
        let sampler = nearest(ctx, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0)?;
        let (sets, set) = Sets::only(ctx, FRAGMENT, &[(1, Bound::Texture(tex.view)), (9, Bound::Sampler(sampler))])?;
        Ok(Self {
            c,
            start: Rects::new(ctx, eng.rp_clear, spv::G14_GRAB_START_FRAG, None, 1)?,
            tex,
            sampler,
            grab: Rects::new(ctx, eng.rp_clear, spv::G14_GRAB_FRAG, Some(&sets), 0)?,
            sets,
            set,
        })
    }
}

impl VkWorkload for CopyGrab {
    fn per_pass(&self) -> f64 {
        g14::GRABS as f64 / 1e3
    }
    fn max_chunk(&self) -> u32 {
        8
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0.0 } else { (seq % 64 + 1) as f32 };
        let cmd = eng.cmd;
        eng.begin_ring_pass(ctx, slot, true, background());
        self.start.begin(ctx, cmd);
        self.start.draw(ctx, &self.c, cmd, g14::grab_rect(0), &[[shift, 0.0, 0.0, 0.0]]);
        for tile in 1..=g14::GRABS {
            unsafe { (ctx.vk.cmd_end_render_pass)(cmd) };
            // The next render pass goes on with the depth as well.
            wait_for(ctx, cmd, DEPTH_TESTS, DEPTH_TESTS);
            eng.transition_ring(ctx, slot, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            hand_over(ctx, cmd, &[self.tex.image], (0, 1), REPLACED, COPIED_TO);
            let [x, y, w, h] = g14::grab_rect(tile - 1);
            let copy = VkImageCopy {
                srcSubresource: layer_of(0),
                srcOffset: VkOffset3D { x, y, z: 0 },
                dstSubresource: layer_of(0),
                dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                extent: VkExtent3D { width: w as u32, height: h as u32, depth: 1 },
            };
            let (from, to) = (eng.colors[slot % RING_LEN].image, self.tex.image);
            vk!(self.c, vkCmdCopyImage(cmd, from, COPIED_FROM.1, to, COPIED_TO.1, 1, &copy));
            hand_over(ctx, cmd, &[self.tex.image], (0, 1), COPIED_TO, SHOWN);
            eng.begin_ring_pass(ctx, slot, false, background());
            self.grab.begin(ctx, cmd);
            self.grab.set(ctx, cmd, self.set);
            self.grab.draw(ctx, &self.c, cmd, g14::grab_rect(tile), &[]);
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        self.start.destroy(ctx);
        self.grab.destroy(ctx);
        self.sets.destroy(ctx);
        self.tex.destroy(ctx);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- fbo_shadow_map: a pass without colors, and lookups that compare with it ----

struct ShadowMap {
    c: Commands,
    map: Target,
    caster_layout: VkPipelineLayout,
    caster: VkPipeline,
    casters: VkBuf,
    count: u32,
    sampler: VkSampler,
    sets: Sets,
    set: VkDescriptorSet,
    receiver: Rects,
}

impl ShadowMap {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need(&c, &["vkCmdSetDepthBias"])?;
        let format = VK_FORMAT_D32_SFLOAT;
        need_format(
            ctx,
            &c,
            format,
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT,
        )?;
        let map = Target::new(ctx, [g14::SHADOW_SIZE as u32; 2], format, SHOWN)?;
        let caster_layout = pipeline_layout(ctx, &[], &[])?;
        let corners = [(0, VK_FORMAT_R32G32B32_SFLOAT, 0)];
        let mut caster = desc(spv::G14_CASTER_VERT, &[], &[(12, PER_VERTEX)], &corners);
        (caster.depth_test, caster.depth_write, caster.blends) = (true, true, Vec::new());
        let dynamic = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS];
        let one = VK_SAMPLE_COUNT_1_BIT;
        let caster = create_pipeline_with_dyn_states(ctx, map.rp, 0, caster_layout, &caster, one, &dynamic)?;
        let vertices = g14::caster_vertices();
        let sampler = make_compare_sampler(ctx, VK_FILTER_NEAREST)?;
        let (sets, set) =
            Sets::only(ctx, FRAGMENT, &[(1, Bound::Texture(map.tex.view)), (9, Bound::Sampler(sampler))])?;
        Ok(Self {
            c,
            map,
            caster_layout,
            caster,
            casters: VkBuf::from_slice(ctx, &vertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)?,
            count: vertices.len() as u32,
            sampler,
            receiver: Rects::new(ctx, eng.rp_clear, spv::G14_SHADOW_FRAG, Some(&sets), 1)?,
            sets,
            set,
        })
    }
}

impl VkWorkload for ShadowMap {
    fn per_pass(&self) -> f64 {
        g14::shadow_mpixels()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let cmd = eng.cmd;
        let far = VkClearDepthStencilValue { depth: 1.0, stencil: 0 };
        self.map.begin(ctx, cmd, VkClearValue { depthStencil: far });
        bind_pipe(ctx, cmd, GRAPHICS, self.caster);
        vk!(self.c, vkCmdSetDepthBias(cmd, 1.0, 0.0, 1.0));
        unsafe {
            (ctx.vk.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.casters.buf, &0);
            (ctx.vk.cmd_draw)(cmd, self.count, 1, 0, 0);
            (ctx.vk.cmd_end_render_pass)(cmd);
        }
        eng.begin_ring_pass(ctx, slot, true, background());
        self.receiver.begin(ctx, cmd);
        self.receiver.set(ctx, cmd, self.set);
        let dark = if probe { 1.0 } else { 1.0 - (seq % 16) as f32 / 64.0 };
        for tile in 0..48 {
            let color = cells::unit(g14::shadow_color(tile as usize)).map(|v| v * dark);
            self.receiver.draw(ctx, &self.c, cmd, [tile % 8 * 80, tile / 8 * 80, 80, 80], &[color]);
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.caster], self.caster_layout, VK_NULL_HANDLE);
        self.receiver.destroy(ctx);
        self.sets.destroy(ctx);
        self.map.destroy(ctx);
        self.casters.destroy(ctx);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- fbo_hdr_blend: light that adds up beyond one ----

struct HdrBlend {
    c: Commands,
    layers: Vec<VkTex>,
    /// The full picture and the small one.
    full: Target,
    half: Target,
    sampler: VkSampler,
    /// Sets for the layers, for what becomes smaller, and for the last step.
    layer_sets: Sets,
    layer_set: Vec<VkDescriptorSet>,
    half_sets: Sets,
    half_set: VkDescriptorSet,
    tone_sets: Sets,
    tone_set: VkDescriptorSet,
    light: Rects,
    smaller: Rects,
    tone: Rects,
}

impl HdrBlend {
    fn new(ctx: &VkContext, eng: &mut VkEngine, c: Commands) -> Result<Self, String> {
        let format = VK_FORMAT_R16G16B16A16_SFLOAT;
        need_format(
            ctx,
            &c,
            format,
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
                | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
                | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT,
        )?;
        let sampler = nearest(ctx, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0)?;
        let example = [(1, Bound::Texture(VK_NULL_HANDLE)), (9, Bound::Sampler(sampler))];
        let layer_sets = Sets::new(ctx, FRAGMENT, &example, 1, g14::HDR_LAYERS)?;
        let (mut layers, mut layer_set) = (Vec::new(), Vec::new());
        for i in 0..g14::HDR_LAYERS {
            let data: Vec<u8> = g14::hdr_data(i).into_iter().flat_map(u16::to_ne_bytes).collect();
            let tex = picture(ctx, eng, format, g14::HDR_TILES, &data)?;
            layer_set.push(layer_sets.take(ctx, 0, &[(1, Bound::Texture(tex.view)), (9, Bound::Sampler(sampler))])?);
            layers.push(tex);
        }
        let (w, h) = (W as u32, H as u32);
        let full = Target::new(ctx, [w, h], format, SHOWN)?;
        let half = Target::new(ctx, [w / 2, h / 2], format, SHOWN)?;
        let (one, two) = (Bound::Texture(full.tex.view), Bound::Texture(half.tex.view));
        let (half_sets, half_set) = Sets::only(ctx, FRAGMENT, &[(1, one), (9, Bound::Sampler(sampler))])?;
        let (tone_sets, tone_set) = Sets::only(ctx, FRAGMENT, &[(1, one), (2, two), (9, Bound::Sampler(sampler))])?;
        let layout = pipeline_layout(ctx, &[layer_sets.dsl], &[push_range(BOTH, 32)])?;
        let add = PipelineDesc { blends: vec![ADD], ..strip(spv::G14_RECT_VERT, spv::G14_LIGHT_FRAG) };
        Ok(Self {
            c,
            light: Rects { layout, pipe: create_pipeline(ctx, full.rp, layout, &add)? },
            smaller: Rects::new(ctx, half.rp, spv::G14_HALF_FRAG, Some(&half_sets), 0)?,
            tone: Rects::new(ctx, eng.rp_clear, spv::G14_TONE_FRAG, Some(&tone_sets), 0)?,
            layers,
            full,
            half,
            sampler,
            layer_sets,
            layer_set,
            half_sets,
            half_set,
            tone_sets,
            tone_set,
        })
    }
}

impl VkWorkload for HdrBlend {
    fn per_pass(&self) -> f64 {
        g14::hdr_mpixels()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let (c, cmd) = (&self.c, eng.cmd);
        let strength = if probe { 1.0 } else { 1.0 + (seq % 16 + 1) as f32 / 16.0 };
        let black = || VkClearValue { color: [0.0, 0.0, 0.0, 1.0] };
        self.full.begin(ctx, cmd, black());
        self.light.begin(ctx, cmd);
        for &set in &self.layer_set {
            self.light.set(ctx, cmd, set);
            self.light.draw(ctx, c, cmd, WHOLE, &[[strength, 0.0, 0.0, 0.0]]);
        }
        unsafe { (ctx.vk.cmd_end_render_pass)(cmd) };
        self.half.begin(ctx, cmd, black());
        self.smaller.begin(ctx, cmd);
        self.smaller.set(ctx, cmd, self.half_set);
        self.smaller.draw(ctx, c, cmd, WHOLE, &[]);
        unsafe { (ctx.vk.cmd_end_render_pass)(cmd) };
        eng.begin_ring_pass(ctx, slot, true, background());
        self.tone.begin(ctx, cmd);
        self.tone.set(ctx, cmd, self.tone_set);
        self.tone.draw(ctx, c, cmd, WHOLE, &[]);
    }
    fn destroy(&mut self, ctx: &VkContext) {
        [&self.light, &self.smaller, &self.tone].into_iter().for_each(|r| r.destroy(ctx));
        [&self.layer_sets, &self.half_sets, &self.tone_sets].into_iter().for_each(|s| s.destroy(ctx));
        self.layers.iter().for_each(|t| t.destroy(ctx));
        self.full.destroy(ctx);
        self.half.destroy(ctx);
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- ubo_stream: every draw has a new block of uniforms ----

/// How many passes of one command buffer have room for their descriptor sets.
const BLOCK_PASSES: usize = 8;
const BLOCK_FLOATS: usize = 32;

/// Blocks get to the shaders through one set with new offsets, through push
/// constants, or through a new descriptor set for every draw.
struct UboStream {
    c: Commands,
    any: Sets,
    any_set: VkDescriptorSet,
    each: Sets,
    next: usize,
    layouts: [VkPipelineLayout; 3],
    pipes: [VkPipeline; 3],
}

impl UboStream {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        let ring = eng.ubo_ring.buf;
        let (any, any_set) = Sets::only(ctx, BOTH, &[(0, Bound::AnyBlock(ring))])?;
        let each = Sets::new(ctx, BOTH, &[(0, Bound::Block(ring, 0))], BLOCK_PASSES, cells::CELLS / 4)?;
        let block = strip(spv::G14_BLOCK_VERT, spv::G14_BLOCK_FRAG);
        let push = strip(spv::G14_BLOCK_PUSH_VERT, spv::G14_BLOCK_PUSH_FRAG);
        let layouts = [
            pipeline_layout(ctx, &[any.dsl], &[])?,
            pipeline_layout(ctx, &[], &[push_range(BOTH, BLOCK_FLOATS as u32 * 4)])?,
            pipeline_layout(ctx, &[each.dsl], &[])?,
        ];
        let mut pipes = [VK_NULL_HANDLE; 3];
        for ((pipe, layout), desc) in pipes.iter_mut().zip(layouts).zip([&block, &push, &block]) {
            *pipe = create_pipeline(ctx, eng.rp_clear, layout, desc)?;
        }
        Ok(Self { c, any, any_set, each, next: 0, layouts, pipes })
    }
}

impl VkWorkload for UboStream {
    fn per_pass(&self) -> f64 {
        cells::CELLS as f64 / 1e3
    }
    fn max_chunk(&self) -> u32 {
        BLOCK_PASSES as u32
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let shift = if probe { 0 } else { seq as usize % (cells::SHIFTS - 1) + 1 };
        let (cmd, held) = (eng.cmd, self.next);
        self.next = (held + 1) % BLOCK_PASSES;
        self.each.reset(ctx, &self.c, held);
        eng.begin_ring_pass(ctx, slot, true, background());
        let mut bound = self.pipes.len();
        for cell in 0..cells::CELLS {
            let (x, y) = (cell as i32 % cells::COLS * cells::CELL, cell as i32 / cells::COLS * cells::CELL);
            let [x0, y0, x1, y1] = g14::block_rect(cell);
            let mut block = [0.0f32; BLOCK_FLOATS];
            block[..4].copy_from_slice(&cells::unit(cells::cell_colors()[cell + shift]));
            block[4..8].copy_from_slice(&[x + x0, y + y0, x1 - x0, y1 - y0].map(|v| v as f32));
            let way = g14::block_way(cell) % self.pipes.len();
            let layout = self.layouts[way];
            if way != bound {
                bind_pipe(ctx, cmd, GRAPHICS, self.pipes[way]);
                bound = way;
            }
            match way {
                0 => bind_set(ctx, cmd, GRAPHICS, layout, self.any_set, Some(eng.alloc_ubo_f32(&block))),
                1 => vk!(self.c, vkCmdPushConstants(cmd, layout, BOTH, 0, 128, block.as_ptr().cast())),
                _ => {
                    let at = u64::from(eng.alloc_ubo_f32(&block));
                    match self.each.take(ctx, held, &[(0, Bound::Block(eng.ubo_ring.buf, at))]) {
                        Ok(set) => bind_set(ctx, cmd, GRAPHICS, layout, set, None),
                        Err(e) => return eprintln!("[g14] ubo_stream: {e}"),
                    }
                }
            }
            unsafe { (ctx.vk.cmd_draw)(cmd, 4, 1, 0, 0) };
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        for (pipe, layout) in self.pipes.into_iter().zip(self.layouts) {
            destroy_pipe_objs(ctx, &[pipe], layout, VK_NULL_HANDLE);
        }
        self.any.destroy(ctx);
        self.each.destroy(ctx);
    }
}

// ---- compute_image: shaders that read and write images ----

const STORED: (Access, u32) = (COMPUTE_ACCESS, VK_IMAGE_LAYOUT_GENERAL);

struct ComputeImage {
    c: Commands,
    images: [VkTex; 3],
    sets: Sets,
    set: VkDescriptorSet,
    layout: VkPipelineLayout,
    steps: [VkPipeline; 4],
    sampler: VkSampler,
    shown_sets: Sets,
    shown_set: VkDescriptorSet,
    show: Rects,
}

impl ComputeImage {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need_compute(ctx)?;
        let image = |format| {
            need_format(ctx, &c, format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)?;
            texture(ctx, format, [W as usize, H as usize], VK_IMAGE_USAGE_STORAGE_BIT)
        };
        let images = [image(BYTES)?, image(BYTES)?, image(VK_FORMAT_R32_SFLOAT)?];
        let [first, mixed, floats] = &images;
        let (sets, set) = Sets::only(
            ctx,
            COMPUTE,
            &[(1, Bound::Image(first.view)), (2, Bound::Image(mixed.view)), (3, Bound::Image(floats.view))],
        )?;
        let layout = pipeline_layout(ctx, &[sets.dsl], &[push_range(COMPUTE, 4)])?;
        let mut steps = [VK_NULL_HANDLE; 4];
        let shaders = [spv::G14_FILL_COMP, spv::G14_BLUR_COMP, spv::G14_TAKE_COMP, spv::G14_CHANGE_COMP];
        for (step, words) in steps.iter_mut().zip(shaders) {
            *step = create_compute_pipeline(ctx, layout, words)?;
        }
        let sampler = nearest(ctx, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 0.0)?;
        let (shown_sets, shown_set) = Sets::only(
            ctx,
            FRAGMENT,
            &[(1, Bound::Texture(mixed.view)), (2, Bound::Texture(floats.view)), (9, Bound::Sampler(sampler))],
        )?;
        let show = Rects::new(ctx, eng.rp_clear, spv::G14_IMAGES_FRAG, Some(&shown_sets), 0)?;
        Ok(Self { c, images, sets, set, layout, steps, sampler, shown_sets, shown_set, show })
    }
}

impl VkWorkload for ComputeImage {
    fn per_pass(&self) -> f64 {
        g14::image_mpixels()
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let phase = if probe { g14::IMAGE_PHASE } else { (seq % 8) as i32 };
        let (cmd, group) = (eng.cmd, g14::IMAGE_GROUP);
        let images = self.images.each_ref().map(|t| t.image);
        // Nothing of the last pass is needed, but it has to be done with the images.
        let last = (both(SHADER_READS, COMPUTE_ACCESS), VK_IMAGE_LAYOUT_UNDEFINED);
        hand_over(ctx, cmd, &images, (0, 1), last, STORED);
        bind_set(ctx, cmd, COMPUTE_POINT, self.layout, self.set, None);
        vk!(self.c, vkCmdPushConstants(cmd, self.layout, COMPUTE, 0, 4, [phase].as_ptr().cast()));
        for (i, &step) in self.steps.iter().enumerate() {
            if i > 0 {
                wait_for(ctx, cmd, COMPUTE_WRITES, COMPUTE_ACCESS);
            }
            bind_pipe(ctx, cmd, COMPUTE_POINT, step);
            vk!(self.c, vkCmdDispatch(cmd, W as u32 / group, H as u32 / group, 1));
        }
        hand_over(ctx, cmd, &images[1..], (0, 1), STORED, SHOWN);
        eng.begin_ring_pass(ctx, slot, true, background());
        self.show.begin(ctx, cmd);
        self.show.set(ctx, cmd, self.shown_set);
        self.show.draw(ctx, &self.c, cmd, WHOLE, &[]);
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &self.steps, self.layout, VK_NULL_HANDLE);
        self.show.destroy(ctx);
        self.sets.destroy(ctx);
        self.shown_sets.destroy(ctx);
        self.images.iter().for_each(|t| t.destroy(ctx));
        unsafe { (ctx.vk.destroy_sampler)(ctx.device, self.sampler, null()) };
    }
}

// ---- compute_dispatches: many small jobs, each of which reads what the last one wrote ----

struct Dispatches {
    c: Commands,
    words: VkBuf,
    sets: Sets,
    set: VkDescriptorSet,
    layout: VkPipelineLayout,
    step: VkPipeline,
    show_layout: VkPipelineLayout,
    show: VkPipeline,
}

impl Dispatches {
    fn new(ctx: &VkContext, eng: &VkEngine, c: Commands) -> Result<Self, String> {
        need_compute(ctx)?;
        let size = (g14::DISPATCHES * g14::DISPATCH_WORDS * 4) as u64;
        let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        let words = VkBuf::new(ctx, size, usage, false)?;
        let (sets, set) = Sets::only(ctx, COMPUTE, &[(1, Bound::Words(words.buf))])?;
        let layout = pipeline_layout(ctx, &[sets.dsl], &[push_range(COMPUTE, 8)])?;
        let show_layout = pipeline_layout(ctx, &[], &[])?;
        let squares = PipelineDesc {
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
            ..desc(spv::G14_WORDS_VERT, spv::G13_FLAT_FRAG, &[(4, PER_INSTANCE)], &[(0, BYTES, 0)])
        };
        Ok(Self {
            c,
            words,
            sets,
            set,
            layout,
            step: create_compute_pipeline(ctx, layout, spv::G14_WORDS_COMP)?,
            show_layout,
            show: create_pipeline(ctx, eng.rp_clear, show_layout, &squares)?,
        })
    }
}

impl VkWorkload for Dispatches {
    fn per_pass(&self) -> f64 {
        g14::DISPATCHES as f64 / 1e3
    }
    fn max_chunk(&self) -> u32 {
        16
    }
    fn record_pass(&mut self, ctx: &VkContext, eng: &mut VkEngine, slot: usize, seq: u64, probe: bool) {
        let seed = if probe { g14::DISPATCH_SEED } else { (seq % 4096) as u32 };
        let cmd = eng.cmd;
        let vertices: Access = (VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
        wait_for(ctx, cmd, vertices, COMPUTE_WRITES);
        bind_pipe(ctx, cmd, COMPUTE_POINT, self.step);
        bind_set(ctx, cmd, COMPUTE_POINT, self.layout, self.set, None);
        for step in 0..g14::DISPATCHES as u32 {
            vk!(self.c, vkCmdPushConstants(cmd, self.layout, COMPUTE, 0, 8, [step, seed].as_ptr().cast()));
            vk!(self.c, vkCmdDispatch(cmd, 1, 1, 1));
            wait_for(ctx, cmd, COMPUTE_WRITES, COMPUTE_ACCESS);
        }
        wait_for(ctx, cmd, COMPUTE_WRITES, vertices);
        eng.begin_ring_pass(ctx, slot, true, background());
        bind_pipe(ctx, cmd, GRAPHICS, self.show);
        unsafe {
            (ctx.vk.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.words.buf, &0);
            (ctx.vk.cmd_draw)(cmd, 4, cells::CELLS as u32, 0, 0);
        }
    }
    fn destroy(&mut self, ctx: &VkContext) {
        destroy_pipe_objs(ctx, &[self.step], self.layout, VK_NULL_HANDLE);
        destroy_pipe_objs(ctx, &[self.show], self.show_layout, VK_NULL_HANDLE);
        self.sets.destroy(ctx);
        self.words.destroy(ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_compiled_shader_has_its_number() {
        for words in [spv::G14_SURFACE_VERT, spv::G14_LIT_FRAG, spv::G14_GRADE_FRAG] {
            let changed = seeded(words, 1.25);
            let differ: Vec<(u32, u32)> = words.iter().copied().zip(changed).filter(|(a, b)| a != b).collect();
            assert_eq!(differ, [(BUILT_SEED.to_bits(), 1.25f32.to_bits())]);
        }
    }
}
