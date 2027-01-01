//! Calls every command of Vulkan 1.0 once and looks at what it did (child
//! module of `vulkan_work`).
//!
//! Vulkan reports no wrong calls, so there is only the outcome to look at: a
//! pixel, a number in a buffer, the state of a fence. Commands of `ctx.vk` are
//! the ones that every workload needs, and the checks lean on them. All others
//! are called through the table, which has no address for what a driver lacks.

use super::*;
use crate::backend::driver_features;
use crate::backend::sweep::Verdicts;
use crate::backend::vulkan_table::{Commands, Nothing, COMMANDS};
use crate::features::DriverFeatures;
use crate::result::CommandCoverage;
use std::cell::RefCell;
use std::ptr::{null, null_mut};

/// Calls a command. One that does not exist answers with nothing.
macro_rules! vk {
    ($s:expr, $name:ident($($arg:expr),* $(,)?)) => {
        match $s.c.$name {
            #[allow(clippy::macro_metavars_in_unsafe)]
            Some(f) => unsafe { f($($arg),*) },
            None => Nothing::NOTHING,
        }
    };
}

/// Side length of the picture that the checks draw into.
const SIZE: u32 = 16;
const PIXELS: usize = (SIZE * SIZE) as usize;
/// Stands in an output until a command has written there.
const UNSET: u32 = 77_777;

const BLACK: [u8; 4] = [0, 0, 0, 0];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const WHITE: [u8; 4] = [255; 4];

const COLOR: VkFlags = VK_IMAGE_ASPECT_COLOR_BIT;
const DEPTH: VkFlags = VK_IMAGE_ASPECT_DEPTH_BIT;
const STENCIL: VkFlags = VK_IMAGE_ASPECT_STENCIL_BIT;
const GENERAL: u32 = VK_IMAGE_LAYOUT_GENERAL;
const GRAPHICS: u32 = VK_PIPELINE_BIND_POINT_GRAPHICS;
const DYNAMIC: [u32; 2] = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];

/// Some checks, and what to call them.
type Part = (&'static str, fn(&mut Sweep) -> Result<(), String>);

const PARTS: &[Part] = &[
    ("a first picture", first_picture),
    ("instance and physical device", instance),
    ("memory", memory),
    ("an image in linear order", linear_image),
    ("fences and semaphores", waiting),
    ("events", events),
    ("writing buffers", buffers),
    ("copying images", images),
    ("clearing images", clears),
    ("samples", samples),
    ("draws", draws),
    ("dynamic state", dynamic_state),
    ("stencil state", stencil_state),
    ("descriptors", descriptors),
    ("subpasses", subpasses),
    ("secondary command buffers", secondary),
    ("occlusion queries", queries),
    ("timestamps", timestamps),
    ("compute", compute),
    ("pipeline caches", caches),
    ("sparse memory", sparse),
    ("a last picture", last_picture),
];

/// A rectangle in pixels, its depth and its color.
type Rect = ([f32; 4], f32, [u8; 4]);

const LEFT: [f32; 4] = [0.0, 0.0, 8.0, 16.0];
const RIGHT: [f32; 4] = [8.0, 0.0, 16.0, 16.0];
const ALL: [f32; 4] = [0.0, 0.0, 16.0, 16.0];

pub(super) struct Sweep<'a> {
    c: Commands,
    ctx: &'a VkContext,
    done: Verdicts,
    /// Why nothing more can be tried: the driver or the device gave up.
    lost: RefCell<Option<String>>,
    /// What the driver said about the last commands, if it did not run them.
    refused: RefCell<Option<String>>,
    pool: VkCommandPool,
    cmd: VkCommandBuffer,
    fence: VkFence,
    pass: VkRenderPass,
    color: VkTex,
    depth: VkTex,
    fbo: VkFramebuffer,
    /// A pipeline layout without anything, and a pipeline for colored rectangles.
    plain: VkPipelineLayout,
    solid: VkPipeline,
    vertices: VkBuf,
    /// What the GPU reads: a picture in which every pixel is different.
    data: VkBuf,
    /// What the GPU writes.
    out: VkBuf,
}

/// Tries all commands with a device of its own, and asks what the driver offers besides.
pub fn run(allow_software: bool) -> Result<(ApiInfo, CommandCoverage, DriverFeatures), String> {
    let ctx = vulkan_ffi::create_context(allow_software).map_err(|(en, _)| en)?;
    let features = driver_features::of_vulkan(&ctx, &ctx.commands());
    let mut s = Sweep::new(&ctx, ctx.commands())?;
    s.run();
    let report = (ctx.info.clone(), s.report(), features);
    if s.lost.borrow().is_none() {
        s.destroy();
        return Ok(report);
    }
    // Taking things down waits for a GPU that never finishes.
    drop(s);
    std::mem::forget(ctx);
    Ok(report)
}

fn ok(name: &str, r: VkResult) -> Result<(), String> {
    match r {
        VK_SUCCESS => Ok(()),
        r => Err(format!("{name}: {} ({r})", vk_result_name(r))),
    }
}

/// The pixel (x, y) of the picture that the GPU reads.
fn data_pixel(x: u32, y: u32) -> [u8; 4] {
    [x as u8 * 16, y as u8 * 16, 128, 255]
}

fn whole(aspect: VkFlags) -> VkImageSubresourceRange {
    VkImageSubresourceRange { aspectMask: aspect, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 }
}

fn layer(aspect: VkFlags) -> VkImageSubresourceLayers {
    VkImageSubresourceLayers { aspectMask: aspect, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 }
}

/// All of an image of `SIZE`, from the start of a buffer or to it.
fn all_of_it(aspect: VkFlags) -> VkBufferImageCopy {
    VkBufferImageCopy {
        bufferOffset: 0,
        bufferRowLength: 0,
        bufferImageHeight: 0,
        imageSubresource: layer(aspect),
        imageOffset: VkOffset3D::default(),
        imageExtent: VkExtent3D { width: SIZE, height: SIZE, depth: 1 },
    }
}

fn area([x0, y0, x1, y1]: [f32; 4]) -> VkRect2D {
    VkRect2D {
        offset: VkOffset2D { x: x0 as i32, y: y0 as i32 },
        extent: VkExtent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 },
    }
}

fn attachment(format: u32, samples: VkFlags) -> VkAttachmentDescription {
    VkAttachmentDescription {
        flags: 0,
        format,
        samples,
        loadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
        storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        stencilLoadOp: VK_ATTACHMENT_LOAD_OP_CLEAR,
        stencilStoreOp: VK_ATTACHMENT_STORE_OP_STORE,
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        finalLayout: GENERAL,
    }
}

fn subpass(color: &VkAttachmentReference, depth: Option<&VkAttachmentReference>) -> VkSubpassDescription {
    VkSubpassDescription {
        flags: 0,
        pipelineBindPoint: GRAPHICS,
        inputAttachmentCount: 0,
        pInputAttachments: null(),
        colorAttachmentCount: 1,
        pColorAttachments: color,
        pResolveAttachments: null(),
        pDepthStencilAttachment: depth.map_or(null(), |d| d),
        preserveAttachmentCount: 0,
        pPreserveAttachments: null(),
    }
}

const COLOR_REF: VkAttachmentReference =
    VkAttachmentReference { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };

fn render_pass(
    ctx: &VkContext,
    attachments: &[VkAttachmentDescription],
    subpasses: &[VkSubpassDescription],
    dependencies: &[VkSubpassDependency],
) -> Result<VkRenderPass, String> {
    let info = VkRenderPassCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        pNext: null(),
        flags: 0,
        attachmentCount: attachments.len() as u32,
        pAttachments: attachments.as_ptr(),
        subpassCount: subpasses.len() as u32,
        pSubpasses: subpasses.as_ptr(),
        dependencyCount: dependencies.len() as u32,
        pDependencies: dependencies.as_ptr(),
    };
    let mut pass = VK_NULL_HANDLE;
    ok("vkCreateRenderPass", unsafe { (ctx.vk.create_render_pass)(ctx.device, &info, null(), &mut pass) })?;
    Ok(pass)
}

fn framebuffer(ctx: &VkContext, pass: VkRenderPass, views: &[VkImageView]) -> Result<VkFramebuffer, String> {
    let info = VkFramebufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        pNext: null(),
        flags: 0,
        renderPass: pass,
        attachmentCount: views.len() as u32,
        pAttachments: views.as_ptr(),
        width: SIZE,
        height: SIZE,
        layers: 1,
    };
    let mut fbo = VK_NULL_HANDLE;
    ok("vkCreateFramebuffer", unsafe { (ctx.vk.create_framebuffer)(ctx.device, &info, null(), &mut fbo) })?;
    Ok(fbo)
}

fn color_image(ctx: &VkContext) -> Result<VkTex, String> {
    let usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        | VK_IMAGE_USAGE_SAMPLED_BIT
        | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    let (format, kind) = (VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D);
    VkTex::new(ctx, SIZE, SIZE, format, 1, 1, usage, 0, kind, COLOR, identity_swizzle())
}

fn depth_image(ctx: &VkContext) -> Result<VkTex, String> {
    let usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    let (format, kind) = (ctx.depth_format, VK_IMAGE_VIEW_TYPE_2D);
    VkTex::new(ctx, SIZE, SIZE, format, 1, 1, usage, 0, kind, DEPTH | STENCIL, identity_swizzle())
}

fn command_buffer(ctx: &VkContext, pool: VkCommandPool, level: u32) -> Result<VkCommandBuffer, String> {
    let info = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: null(),
        commandPool: pool,
        level,
        commandBufferCount: 1,
    };
    let mut cmd = null_mut();
    ok("vkAllocateCommandBuffers", unsafe { (ctx.vk.allocate_command_buffers)(ctx.device, &info, &mut cmd) })?;
    Ok(cmd)
}

fn command_pool(ctx: &VkContext) -> Result<VkCommandPool, String> {
    let info = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: ctx.queue_family,
    };
    let mut pool = VK_NULL_HANDLE;
    ok("vkCreateCommandPool", unsafe { (ctx.vk.create_command_pool)(ctx.device, &info, null(), &mut pool) })?;
    Ok(pool)
}

fn fence(ctx: &VkContext, flags: VkFlags) -> Result<VkFence, String> {
    let info = VkFenceCreateInfo { sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: null(), flags };
    let mut fence = VK_NULL_HANDLE;
    ok("vkCreateFence", unsafe { (ctx.vk.create_fence)(ctx.device, &info, null(), &mut fence) })?;
    Ok(fence)
}

impl<'a> Sweep<'a> {
    fn new(ctx: &'a VkContext, c: Commands) -> Result<Self, String> {
        let pool = command_pool(ctx)?;
        let (color, depth) = (color_image(ctx)?, depth_image(ctx)?);
        let depth_ref =
            VkAttachmentReference { attachment: 1, layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let attachments = [
            attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT),
            attachment(ctx.depth_format, VK_SAMPLE_COUNT_1_BIT),
        ];
        let pass = render_pass(ctx, &attachments, &[subpass(&COLOR_REF, Some(&depth_ref))], &[])?;
        let plain = pipeline_layout(ctx, &[], &[])?;
        let (src, dst) = (VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        let picture: Vec<[u8; 4]> = (0..PIXELS as u32).map(|i| data_pixel(i % SIZE, i / SIZE)).collect();
        Ok(Self {
            c,
            ctx,
            done: Verdicts::default(),
            lost: RefCell::new(None),
            refused: RefCell::new(None),
            pool,
            cmd: command_buffer(ctx, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY)?,
            fence: fence(ctx, 0)?,
            pass,
            fbo: framebuffer(ctx, pass, &[color.view, depth.view])?,
            color,
            depth,
            plain,
            solid: create_pipeline(ctx, pass, plain, &PipelineDesc::solid_2d())?,
            vertices: VkBuf::new(ctx, 4096, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true)?,
            data: VkBuf::from_slice(ctx, &picture, src)?,
            out: VkBuf::new(ctx, 4096, src | dst, true)?,
        })
    }

    fn run(&mut self) {
        let mut failures = Vec::new();
        for (name, part) in PARTS {
            // If the driver takes the process down, the last line names the culprit.
            eprintln!("[commands] {name}");
            self.refused.take();
            if let Err(e) = part(self) {
                eprintln!("[commands] {name}: {e}");
                failures.push(e);
            }
            if self.lost.borrow().is_some() {
                break;
            }
        }
        let lost = self.lost.borrow().clone();
        self.give_up(COMMANDS, &lost.unwrap_or_else(|| format!("not tried ({})", failures.join("; "))));
    }

    fn report(&self) -> CommandCoverage {
        self.done.report("Vulkan 1.0".into(), COMMANDS.iter().copied())
    }

    fn destroy(&self) {
        let (vk, dev) = (&self.ctx.vk, self.ctx.device);
        unsafe {
            (vk.device_wait_idle)(dev);
            (vk.destroy_pipeline)(dev, self.solid, null());
            (vk.destroy_pipeline_layout)(dev, self.plain, null());
            (vk.destroy_framebuffer)(dev, self.fbo, null());
            (vk.destroy_render_pass)(dev, self.pass, null());
            (vk.destroy_fence)(dev, self.fence, null());
            (vk.destroy_command_pool)(dev, self.pool, null());
        }
        [&self.color, &self.depth].iter().for_each(|t| t.destroy(self.ctx));
        [&self.vertices, &self.data, &self.out].iter().for_each(|b| b.destroy(self.ctx));
    }

    fn fine(&self, name: &str) -> bool {
        self.done.fine(name)
    }

    /// Notes what became of a command. It may be judged several times and has
    /// to work each time.
    fn judge(&mut self, name: &'static str, works: bool, why: impl FnOnce() -> String) {
        let problem = if !self.c.exists(name) {
            Some("missing".into())
        } else if let Some(e) = self.lost.borrow().clone() {
            Some(e)
        } else {
            (!works).then(|| self.refused.borrow().clone().unwrap_or_else(why))
        };
        self.done.note(name, problem);
    }

    /// The command is there. Whatever it does cannot be seen, or this device
    /// has no use for it.
    fn present(&mut self, names: &[&'static str]) {
        for name in names {
            self.judge(name, true, String::new);
        }
    }

    /// Whether one of the commands `by` does not work. Then nothing can be
    /// said about `names`.
    fn blocked(&mut self, names: &[&'static str], by: &[&'static str]) -> bool {
        let Some(by) = by.iter().find(|n| !self.fine(n)) else { return false };
        self.give_up(names, &format!("needs {by}"));
        true
    }

    /// Something went wrong that `names` have nothing to do with.
    fn give_up(&mut self, names: &[&'static str], why: &str) {
        for name in names {
            self.done.unclear(name, self.c.exists(name), why);
        }
    }

    // ---- Recording and waiting ----

    fn begin(&self, cmd: VkCommandBuffer, flags: VkFlags, inherited: *const VkCommandBufferInheritanceInfo) {
        let info = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | flags,
            pInheritanceInfo: inherited.cast(),
        };
        unsafe { (self.ctx.vk.begin_command_buffer)(cmd, &info) };
    }

    /// Ends a command buffer and hands it over.
    fn submit(
        &self,
        cmd: VkCommandBuffer,
        wait: Option<VkSemaphore>,
        signal: Option<VkSemaphore>,
        fence: VkFence,
    ) -> Result<(), String> {
        ok("vkEndCommandBuffer", unsafe { (self.ctx.vk.end_command_buffer)(cmd) })?;
        let stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        let info = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: null(),
            waitSemaphoreCount: wait.is_some() as u32,
            pWaitSemaphores: wait.as_ref().map_or(null(), |s| s),
            pWaitDstStageMask: &stage,
            commandBufferCount: 1,
            pCommandBuffers: &cmd,
            signalSemaphoreCount: signal.is_some() as u32,
            pSignalSemaphores: signal.as_ref().map_or(null(), |s| s),
        };
        let r = unsafe { (self.ctx.vk.queue_submit)(self.ctx.queue, 1, &info, fence) };
        if r == VK_ERROR_DEVICE_LOST {
            self.expect("vkQueueSubmit", r);
        }
        ok("vkQueueSubmit", r)
    }

    /// Anything but success means the end of the sweep.
    fn expect(&self, what: &str, r: VkResult) {
        if let Err(e) = ok(what, r) {
            self.lost.borrow_mut().get_or_insert(e);
        }
    }

    /// Waits for the fence of the sweep and gets it ready for the next time.
    fn wait(&self) {
        let (vk, dev) = (&self.ctx.vk, self.ctx.device);
        unsafe {
            self.expect("the GPU does not finish", (vk.wait_for_fences)(dev, 1, &self.fence, VK_TRUE, 5_000_000_000));
            (vk.reset_fences)(dev, 1, &self.fence);
        }
    }

    /// Records commands, runs them and waits for them. A driver may refuse
    /// what it cannot do. Then nothing runs, and the checks say so.
    fn execute(&self, record: impl FnOnce(VkCommandBuffer)) {
        if self.lost.borrow().is_some() {
            return;
        }
        self.begin(self.cmd, 0, null());
        record(self.cmd);
        self.barrier(self.cmd);
        let sent = self.submit(self.cmd, None, None, self.fence);
        if sent.is_ok() {
            self.wait();
        }
        *self.refused.borrow_mut() = sent.err();
    }

    fn refused(&self) -> bool {
        self.refused.borrow().is_some()
    }

    /// Everything after it sees everything before it.
    fn barrier(&self, cmd: VkCommandBuffer) {
        let all = VkMemoryBarrier {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            pNext: null(),
            srcAccessMask: VK_ACCESS_MEMORY_WRITE_BIT,
            dstAccessMask: VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        let (from, to) = (VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        let barrier: *const VkMemoryBarrier = &all;
        unsafe { (self.ctx.vk.cmd_pipeline_barrier)(cmd, from, from | to, 0, 1, barrier.cast(), 0, null(), 0, null()) };
    }

    /// Gives an image its first layout. All images stay in the general one.
    fn prepare(&self, cmd: VkCommandBuffer, image: VkImage, aspect: VkFlags) {
        let stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        let access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        let old = VK_IMAGE_LAYOUT_UNDEFINED;
        cmd_barrier_image(self.ctx, cmd, image, aspect, 1, 1, old, GENERAL, stage, 0, stage, access);
    }

    // ---- What the GPU has written ----

    fn written(&self, len: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.out.mapped, len) }
    }

    fn numbers(&self, count: usize) -> Vec<u32> {
        self.written(count * 4).as_chunks().0.iter().map(|c| u32::from_ne_bytes(*c)).collect()
    }

    /// Runs commands that write to the output buffer, which starts with zeros.
    fn output(&self, count: usize, record: impl FnOnce(VkCommandBuffer)) -> Vec<u32> {
        unsafe { std::ptr::write_bytes(self.out.mapped, 0, self.out.size as usize) };
        self.execute(record);
        self.numbers(count)
    }

    /// Runs commands and then reads one aspect of an image.
    fn read(&self, image: VkImage, aspect: VkFlags, record: impl FnOnce(VkCommandBuffer)) -> Picture {
        let texels = self.output(PIXELS, |cmd| {
            record(cmd);
            self.barrier(cmd);
            let (vk, region) = (&self.ctx.vk, all_of_it(aspect));
            unsafe { (vk.cmd_copy_image_to_buffer)(cmd, image, GENERAL, self.out.buf, 1, &region) };
        });
        Picture(texels)
    }

    /// Copies the data picture into an image.
    fn fill(&self, cmd: VkCommandBuffer, image: VkImage) {
        self.prepare(cmd, image, COLOR);
        let (vk, region) = (&self.ctx.vk, all_of_it(COLOR));
        unsafe { (vk.cmd_copy_buffer_to_image)(cmd, self.data.buf, image, GENERAL, 1, &region) };
        self.barrier(cmd);
    }

    // ---- Pictures ----

    fn set_vertices(&self, rects: &[Rect]) {
        let mut out: Vec<f32> = Vec::new();
        for &([x0, y0, x1, y1], z, color) in rects {
            for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)] {
                out.extend([x / 8.0 - 1.0, y / 8.0 - 1.0, z]);
                out.extend(color.map(|c| f32::from(c) / 255.0));
            }
        }
        assert!(out.len() * 4 <= self.vertices.size as usize);
        unsafe { std::ptr::copy_nonoverlapping(out.as_ptr().cast(), self.vertices.mapped, out.len() * 4) };
    }

    /// Everything starts black, and the depth of the usual render pass as far away as it can be.
    fn begin_pass(&self, cmd: VkCommandBuffer, pass: VkRenderPass, fbo: VkFramebuffer, contents: u32) {
        let depth = VkClearValue { depthStencil: VkClearDepthStencilValue { depth: 1.0, stencil: 0 } };
        let second = if pass == self.pass { depth } else { VkClearValue { color: [0.0; 4] } };
        let clear = [VkClearValue { color: [0.0; 4] }, second];
        let info = VkRenderPassBeginInfo {
            sType: VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            pNext: null(),
            renderPass: pass,
            framebuffer: fbo,
            renderArea: area(ALL),
            clearValueCount: 2,
            pClearValues: clear.as_ptr(),
        };
        unsafe { (self.ctx.vk.cmd_begin_render_pass)(cmd, &info, contents) };
    }

    /// Binds a pipeline, the viewport, the scissor and the vertices.
    fn bind(&self, cmd: VkCommandBuffer, pipe: VkPipeline) {
        let vk = &self.ctx.vk;
        let size = SIZE as f32;
        let view = VkViewport { x: 0.0, y: 0.0, width: size, height: size, minDepth: 0.0, maxDepth: 1.0 };
        unsafe {
            (vk.cmd_bind_pipeline)(cmd, GRAPHICS, pipe);
            (vk.cmd_set_viewport)(cmd, 0, 1, &view);
            (vk.cmd_set_scissor)(cmd, 0, 1, &area(ALL));
            (vk.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.vertices.buf, &0);
        }
    }

    /// Draws one of the rectangles.
    fn rect(&self, cmd: VkCommandBuffer, index: u32) {
        unsafe { (self.ctx.vk.cmd_draw)(cmd, 6, 1, index * 6, 0) };
    }

    /// The picture after a render pass with these rectangles at hand.
    fn picture(&self, pipe: VkPipeline, rects: &[Rect], draw: impl FnOnce(VkCommandBuffer)) -> Picture {
        self.set_vertices(rects);
        self.read(self.color.image, COLOR, |cmd| {
            self.begin_pass(cmd, self.pass, self.fbo, VK_SUBPASS_CONTENTS_INLINE);
            self.bind(cmd, pipe);
            draw(cmd);
            unsafe { (self.ctx.vk.cmd_end_render_pass)(cmd) };
        })
    }

    /// A pipeline for the render pass of the sweep, with more dynamic state.
    fn pipeline(&self, layout: VkPipelineLayout, desc: &PipelineDesc, dynamic: &[u32]) -> Result<VkPipeline, String> {
        let states = [&DYNAMIC[..], dynamic].concat();
        create_pipeline_with_dyn_states(self.ctx, self.pass, 0, layout, desc, VK_SAMPLE_COUNT_1_BIT, &states)
    }

    fn forget(&self, pipes: &[VkPipeline]) {
        for &pipe in pipes {
            unsafe { (self.ctx.vk.destroy_pipeline)(self.ctx.device, pipe, null()) };
        }
    }
}

/// The texels of an image, row by row from the top.
struct Picture(Vec<u32>);

impl Picture {
    fn at(&self, x: u32, y: u32) -> [u8; 4] {
        self.0[(y * SIZE + x) as usize].to_ne_bytes()
    }

    /// A pixel on the left and one on the right.
    fn halves(&self) -> [[u8; 4]; 2] {
        [self.at(3, 8), self.at(12, 8)]
    }
}

fn shows(got: [[u8; 4]; 2], want: [[u8; 4]; 2]) -> String {
    format!("the picture shows {got:?}, not {want:?}")
}

// ---- The checks ----

/// Everything that a workload needs before it shows anything at all.
fn first_picture(s: &mut Sweep) -> Result<(), String> {
    let got = s.picture(s.solid, &[(LEFT, 0.5, GREEN)], |cmd| s.rect(cmd, 0)).halves();
    let want = [GREEN, BLACK];
    for name in [
        "vkCreateInstance",
        "vkCreateDevice",
        "vkGetDeviceQueue",
        "vkCreateBuffer",
        "vkGetBufferMemoryRequirements",
        "vkBindBufferMemory",
        "vkCreateImage",
        "vkGetImageMemoryRequirements",
        "vkBindImageMemory",
        "vkCreateImageView",
        "vkAllocateMemory",
        "vkMapMemory",
        "vkCreateShaderModule",
        "vkCreatePipelineLayout",
        "vkCreateGraphicsPipelines",
        "vkCreateRenderPass",
        "vkCreateFramebuffer",
        "vkCreateCommandPool",
        "vkAllocateCommandBuffers",
        "vkBeginCommandBuffer",
        "vkEndCommandBuffer",
        "vkCreateFence",
        "vkQueueSubmit",
        "vkWaitForFences",
        "vkResetFences",
        "vkCmdBeginRenderPass",
        "vkCmdEndRenderPass",
        "vkCmdBindPipeline",
        "vkCmdBindVertexBuffers",
        "vkCmdDraw",
        "vkCmdPipelineBarrier",
        "vkCmdCopyImageToBuffer",
    ] {
        s.judge(name, got == want, || shows(got, want));
    }
    if got != want {
        let why = s.refused.borrow().clone();
        s.lost.borrow_mut().get_or_insert(why.unwrap_or("not even a simple picture is right".into()));
    }
    Ok(())
}

/// After everything else was destroyed, the first picture still has to work.
fn last_picture(s: &mut Sweep) -> Result<(), String> {
    let got = s.picture(s.solid, &[(LEFT, 0.5, GREEN)], |cmd| s.rect(cmd, 0)).halves();
    let want = [GREEN, BLACK];
    for name in COMMANDS.iter().filter(|n| n.starts_with("vkDestroy") || n.starts_with("vkFree")) {
        s.judge(name, got == want, || format!("after it {}", shows(got, want)));
    }
    Ok(())
}

fn instance(s: &mut Sweep) -> Result<(), String> {
    let (inst, dev, physical) = (s.ctx.instance, s.ctx.device, s.ctx.physical);
    let format = VK_FORMAT_R8G8B8A8_UNORM;
    let count = |s: &mut Sweep, name: &'static str, r: VkResult, n: u32, least: u32| {
        s.judge(name, r == VK_SUCCESS && n != UNSET && n >= least, || format!("{} with {n}", vk_result_name(r)));
    };
    let mut n = UNSET;
    let r = vk!(s, vkEnumerateInstanceExtensionProperties(null(), &mut n, null_mut()));
    count(s, "vkEnumerateInstanceExtensionProperties", r, n, 0);
    let mut n = UNSET;
    let r = vk!(s, vkEnumerateInstanceLayerProperties(&mut n, null_mut()));
    count(s, "vkEnumerateInstanceLayerProperties", r, n, 0);
    let mut n = UNSET;
    let r = vk!(s, vkEnumeratePhysicalDevices(inst, &mut n, null_mut()));
    count(s, "vkEnumeratePhysicalDevices", r, n, 1);
    let mut n = UNSET;
    let r = vk!(s, vkEnumerateDeviceExtensionProperties(physical, null(), &mut n, null_mut()));
    count(s, "vkEnumerateDeviceExtensionProperties", r, n, 0);
    let mut n = UNSET;
    let r = vk!(s, vkEnumerateDeviceLayerProperties(physical, &mut n, null_mut()));
    count(s, "vkEnumerateDeviceLayerProperties", r, n, 0);

    let known =
        [c"vkCreateDevice", c"vkNoSuchCommand"].map(|n| !vk!(s, vkGetInstanceProcAddr(inst, n.as_ptr())).is_null());
    s.judge("vkGetInstanceProcAddr", known == [true, false], || format!("{known:?} for a command and for none"));
    let known = [c"vkCmdDraw", c"vkNoSuchCommand"].map(|n| !vk!(s, vkGetDeviceProcAddr(dev, n.as_ptr())).is_null());
    s.judge("vkGetDeviceProcAddr", known == [true, false], || format!("{known:?} for a command and for none"));

    let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
    vk!(s, vkGetPhysicalDeviceProperties(physical, &mut props));
    let right = props.apiVersion >= VK_API_VERSION_1_0 && props.deviceName[0] != 0;
    s.judge("vkGetPhysicalDeviceProperties", right, || format!("version 0x{:x}", props.apiVersion));
    let mut features = VkPhysicalDeviceFeatures::default();
    vk!(s, vkGetPhysicalDeviceFeatures(physical, &mut features));
    // Every device has to have robustBufferAccess.
    s.judge("vkGetPhysicalDeviceFeatures", features.raw[0] == VK_TRUE, || "no robustBufferAccess".into());
    let (mut n, mut families) = (8, [VkQueueFamilyProperties::default(); 8]);
    vk!(s, vkGetPhysicalDeviceQueueFamilyProperties(physical, &mut n, families.as_mut_ptr()));
    let ours = families[s.ctx.queue_family as usize % 8].queueFlags;
    s.judge("vkGetPhysicalDeviceQueueFamilyProperties", ours & VK_QUEUE_GRAPHICS_BIT != 0, || {
        format!("flags 0x{ours:x} for the family that draws")
    });
    let mut memory = VkPhysicalDeviceMemoryProperties::default();
    vk!(s, vkGetPhysicalDeviceMemoryProperties(physical, &mut memory));
    let types = memory.memoryTypeCount;
    s.judge("vkGetPhysicalDeviceMemoryProperties", types > 0 && memory.memoryHeaps[0].size > 0, || {
        format!("{types} types of memory")
    });
    let mut has = VkFormatProperties::default();
    vk!(s, vkGetPhysicalDeviceFormatProperties(physical, format, &mut has));
    let need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    s.judge("vkGetPhysicalDeviceFormatProperties", has.optimalTilingFeatures & need == need, || {
        format!("features 0x{:x} for RGBA8", has.optimalTilingFeatures)
    });
    let (mut image, optimal) = (VkImageFormatProperties::default(), VK_IMAGE_TILING_OPTIMAL);
    let usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    let r = vk!(
        s,
        vkGetPhysicalDeviceImageFormatProperties(physical, format, VK_IMAGE_TYPE_2D, optimal, usage, 0, &mut image)
    );
    s.judge("vkGetPhysicalDeviceImageFormatProperties", r == VK_SUCCESS && image.maxExtent.width >= 4096, || {
        format!("{}, at most {} texels wide", vk_result_name(r), image.maxExtent.width)
    });
    let mut n = UNSET;
    let one = VK_SAMPLE_COUNT_1_BIT;
    vk!(
        s,
        vkGetPhysicalDeviceSparseImageFormatProperties(
            physical,
            format,
            VK_IMAGE_TYPE_2D,
            one,
            usage,
            optimal,
            &mut n,
            null_mut()
        )
    );
    s.judge("vkGetPhysicalDeviceSparseImageFormatProperties", n != UNSET, || "no number".into());

    // A second instance with a second device comes and goes.
    let second = vulkan_ffi::create_context(true).map(drop);
    for name in ["vkCreateInstance", "vkCreateDevice"] {
        s.judge(name, second.is_ok(), || format!("a second one: {}", second.as_ref().unwrap_err().0));
    }
    Ok(())
}

fn memory(s: &mut Sweep) -> Result<(), String> {
    let (vk, dev) = (&s.ctx.vk, s.ctx.device);
    let b = VkBuf::from_slice(s.ctx, &[7u32, 77, 777, 7777], VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let range = VkMappedMemoryRange {
        sType: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        pNext: null(),
        memory: b.mem,
        offset: 0,
        size: VK_WHOLE_SIZE,
    };
    // The memory is coherent, so there is nothing to see of these two.
    let r = vk!(s, vkFlushMappedMemoryRanges(dev, 1, &range));
    s.judge("vkFlushMappedMemoryRanges", r == VK_SUCCESS, || vk_result_name(r).into());
    let r = vk!(s, vkInvalidateMappedMemoryRanges(dev, 1, &range));
    s.judge("vkInvalidateMappedMemoryRanges", r == VK_SUCCESS, || vk_result_name(r).into());
    let mut p: *mut c_void = null_mut();
    let r = unsafe {
        (vk.unmap_memory)(dev, b.mem);
        (vk.map_memory)(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &mut p)
    };
    let got = if r == VK_SUCCESS && !p.is_null() { unsafe { *p.cast::<[u32; 4]>() } } else { [0; 4] };
    s.judge("vkUnmapMemory", got == [7, 77, 777, 7777], || format!("the memory has {got:?} after it"));
    b.destroy(s.ctx);

    // Memory that a GPU only allocates when it needs it.
    let lazy = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
    if let Ok(kind) = s.ctx.find_memory_type(!0, lazy) {
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: null(),
            allocationSize: 65_536,
            memoryTypeIndex: kind,
        };
        let (mut mem, mut size) = (VK_NULL_HANDLE, u64::from(UNSET));
        ok("vkAllocateMemory", unsafe { (vk.allocate_memory)(dev, &info, null(), &mut mem) })?;
        vk!(s, vkGetDeviceMemoryCommitment(dev, mem, &mut size));
        s.judge("vkGetDeviceMemoryCommitment", size <= 65_536, || format!("{size} of 65536 bytes"));
        unsafe { (vk.free_memory)(dev, mem, null()) };
    } else {
        s.present(&["vkGetDeviceMemoryCommitment"]);
    }
    Ok(())
}

/// An image outside of `VkTex`, which knows neither linear order nor samples.
fn special_image(ctx: &VkContext, tiling: u32, samples: VkFlags, usage: VkFlags) -> Result<VkTex, String> {
    let (vk, dev) = (&ctx.vk, ctx.device);
    let info = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D { width: SIZE, height: SIZE, depth: 1 },
        mipLevels: 1,
        arrayLayers: 1,
        samples,
        tiling,
        usage,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut tex = VkTex { image: 0, mem: 0, view: 0, width: SIZE, height: SIZE, levels: 1, layers: 1, aspect: COLOR };
    let mut need = VkMemoryRequirements::default();
    ok("vkCreateImage", unsafe { (vk.create_image)(dev, &info, null(), &mut tex.image) })?;
    unsafe { (vk.get_image_memory_requirements)(dev, tex.image, &mut need) };
    let visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let info = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: null(),
        allocationSize: need.size,
        memoryTypeIndex: ctx
            .find_memory_type(need.memoryTypeBits, if tiling == VK_IMAGE_TILING_LINEAR { visible } else { 0 })?,
    };
    ok("vkAllocateMemory", unsafe { (vk.allocate_memory)(dev, &info, null(), &mut tex.mem) })?;
    ok("vkBindImageMemory", unsafe { (vk.bind_image_memory)(dev, tex.image, tex.mem, 0) })?;
    if usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT != 0 {
        let info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: null(),
            flags: 0,
            image: tex.image,
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            components: identity_swizzle(),
            subresourceRange: whole(COLOR),
        };
        ok("vkCreateImageView", unsafe { (vk.create_image_view)(dev, &info, null(), &mut tex.view) })?;
    }
    Ok(tex)
}

fn linear_image(s: &mut Sweep) -> Result<(), String> {
    let (ctx, name) = (s.ctx, "vkGetImageSubresourceLayout");
    let usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    let mut has = VkFormatProperties::default();
    vk!(s, vkGetPhysicalDeviceFormatProperties(ctx.physical, VK_FORMAT_R8G8B8A8_UNORM, &mut has));
    let image = match special_image(ctx, VK_IMAGE_TILING_LINEAR, VK_SAMPLE_COUNT_1_BIT, usage) {
        Ok(image) if has.linearTilingFeatures != 0 => image,
        _ => {
            s.present(&[name]);
            return Ok(());
        }
    };
    s.execute(|cmd| s.fill(cmd, image.image));
    let mut layout = VkSubresourceLayout::default();
    let which = VkImageSubresource { aspectMask: COLOR, mipLevel: 0, arrayLayer: 0 };
    vk!(s, vkGetImageSubresourceLayout(ctx.device, image.image, &which, &mut layout));
    let (offset, pitch) = (layout.offset as usize, layout.rowPitch as usize);
    let mut p: *mut c_void = null_mut();
    let end = offset + pitch * SIZE as usize;
    let right = pitch >= SIZE as usize * 4
        && layout.size as usize <= end + pitch
        && unsafe { (ctx.vk.map_memory)(ctx.device, image.mem, 0, VK_WHOLE_SIZE, 0, &mut p) } == VK_SUCCESS
        && (0..PIXELS as u32).all(|i| {
            let (x, y) = (i % SIZE, i / SIZE);
            let at = offset + y as usize * pitch + x as usize * 4;
            unsafe { *p.cast::<u8>().add(at).cast::<[u8; 4]>() == data_pixel(x, y) }
        });
    s.judge(name, right, || format!("the pixels are not at {offset} with {pitch} bytes for each row"));
    image.destroy(ctx);
    Ok(())
}

fn waiting(s: &mut Sweep) -> Result<(), String> {
    let (ctx, vk, dev) = (s.ctx, &s.ctx.vk, s.ctx.device);
    let (set, unset) = (fence(ctx, VK_FENCE_CREATE_SIGNALED_BIT)?, fence(ctx, 0)?);
    let poll = |f: &VkFence| unsafe { (vk.wait_for_fences)(dev, 1, f, VK_TRUE, 0) };
    let got = [poll(&set), poll(&unset)];
    s.judge("vkWaitForFences", got == [VK_SUCCESS, VK_TIMEOUT], || format!("{got:?} for a set fence and for another"));
    s.judge("vkCreateFence", got[0] == VK_SUCCESS, || "a fence that should be set is not".into());
    let got = [set, unset].map(|f| vk!(s, vkGetFenceStatus(dev, f)));
    s.judge("vkGetFenceStatus", got == [VK_SUCCESS, VK_NOT_READY], || {
        format!("{got:?} for a set fence and for another")
    });
    unsafe { (vk.reset_fences)(dev, 1, &set) };
    let after = poll(&set);
    s.judge("vkResetFences", after == VK_TIMEOUT, || "the fence stays set".into());

    // After a wait for the queue or the device, slow work has to be done.
    s.set_vertices(&[(ALL, 0.5, GREEN)]);
    for name in ["vkQueueWaitIdle", "vkDeviceWaitIdle"] {
        s.begin(s.cmd, 0, null());
        s.begin_pass(s.cmd, s.pass, s.fbo, VK_SUBPASS_CONTENTS_INLINE);
        s.bind(s.cmd, s.solid);
        (0..2000).for_each(|_| s.rect(s.cmd, 0));
        unsafe { (vk.cmd_end_render_pass)(s.cmd) };
        s.submit(s.cmd, None, None, unset)?;
        let r = match name {
            "vkQueueWaitIdle" => vk!(s, vkQueueWaitIdle(ctx.queue)),
            _ => vk!(s, vkDeviceWaitIdle(dev)),
        };
        let after = poll(&unset);
        s.judge(name, r == VK_SUCCESS && after == VK_SUCCESS, || format!("{}, but work goes on", vk_result_name(r)));
        unsafe {
            (vk.wait_for_fences)(dev, 1, &unset, VK_TRUE, 5_000_000_000);
            (vk.reset_fences)(dev, 1, &unset);
        }
    }

    // The second batch waits for the first one.
    let info = VkSemaphoreCreateInfo { sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, pNext: null(), flags: 0 };
    let mut semaphore = VK_NULL_HANDLE;
    let r = vk!(s, vkCreateSemaphore(dev, &info, null(), &mut semaphore));
    s.judge("vkCreateSemaphore", r == VK_SUCCESS && semaphore != 0, || vk_result_name(r).into());
    if s.fine("vkCreateSemaphore") {
        let second = command_buffer(ctx, s.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY)?;
        for cmd in [s.cmd, second] {
            s.begin(cmd, 0, null());
            s.barrier(cmd);
        }
        let sent = s
            .submit(s.cmd, None, Some(semaphore), VK_NULL_HANDLE)
            .and_then(|()| s.submit(second, Some(semaphore), None, unset));
        if sent.is_ok() {
            let r = unsafe { (vk.wait_for_fences)(dev, 1, &unset, VK_TRUE, 5_000_000_000) };
            s.judge("vkCreateSemaphore", r == VK_SUCCESS, || "the batch that waits for it never runs".into());
            s.expect("two batches with a semaphore", r);
        }
        s.judge("vkCreateSemaphore", sent.is_ok(), || sent.unwrap_err());
        vk!(s, vkFreeCommandBuffers(dev, s.pool, 1, &second));
        vk!(s, vkDestroySemaphore(dev, semaphore, null()));
    }
    for f in [set, unset] {
        unsafe { (vk.destroy_fence)(dev, f, null()) };
    }
    Ok(())
}

fn events(s: &mut Sweep) -> Result<(), String> {
    let dev = s.ctx.device;
    let (create, status, wait) = ("vkCreateEvent", "vkGetEventStatus", "vkCmdWaitEvents");
    let (set, reset) = ("vkSetEvent", "vkResetEvent");
    let (gpu_set, gpu_reset) = ("vkCmdSetEvent", "vkCmdResetEvent");
    let info = VkEventCreateInfo { sType: VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, pNext: null(), flags: 0 };
    // One for the CPU and one for the GPU.
    let mut e = [VK_NULL_HANDLE; 2];
    let r = e.each_mut().map(|e| vk!(s, vkCreateEvent(dev, &info, null(), e)));
    s.judge(create, r == [VK_SUCCESS; 2] && !e.contains(&0), || vk_result_name(r[0]).into());
    if s.blocked(&[status, set, reset, gpu_set, gpu_reset, wait], &[create]) {
        return Ok(());
    }
    let state = vk!(s, vkGetEventStatus(dev, e[0]));
    s.judge(status, state == VK_EVENT_RESET, || format!("status {state} for a new event"));
    if s.blocked(&[set, reset, gpu_set, gpu_reset, wait], &[status]) {
        return Ok(());
    }
    let judge = |s: &mut Sweep, name: &'static str, r: VkResult, event: VkEvent, want: VkResult| {
        let state = vk!(s, vkGetEventStatus(dev, event));
        s.judge(name, r == VK_SUCCESS && state == want, || format!("{} and status {state}", vk_result_name(r)));
    };
    let stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    let r = vk!(s, vkSetEvent(dev, e[0]));
    judge(s, set, r, e[0], VK_EVENT_SET);
    if !s.blocked(&[reset], &[set]) {
        let r = vk!(s, vkResetEvent(dev, e[0]));
        judge(s, reset, r, e[0], VK_EVENT_RESET);
    }
    s.execute(|cmd| vk!(s, vkCmdSetEvent(cmd, e[1], stage)));
    judge(s, gpu_set, VK_SUCCESS, e[1], VK_EVENT_SET);
    if !s.blocked(&[gpu_reset, wait], &[gpu_set]) {
        s.execute(|cmd| vk!(s, vkCmdResetEvent(cmd, e[1], stage)));
        judge(s, gpu_reset, VK_SUCCESS, e[1], VK_EVENT_RESET);
        // It has to come back from an event that is set.
        let transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        let picture = s.read(s.color.image, COLOR, |cmd| {
            s.fill(cmd, s.color.image);
            vk!(s, vkCmdSetEvent(cmd, e[1], transfer));
            vk!(s, vkCmdWaitEvents(cmd, 1, &e[1], transfer, transfer, 0, null(), 0, null(), 0, null()));
        });
        let (got, want) = (picture.halves(), [data_pixel(3, 8), data_pixel(12, 8)]);
        s.judge(wait, got == want, || shows(got, want));
    }
    if s.lost.borrow().is_none() {
        for e in e {
            vk!(s, vkDestroyEvent(dev, e, null()));
        }
    }
    Ok(())
}

fn buffers(s: &mut Sweep) -> Result<(), String> {
    let out = s.out.buf;
    let got = s.output(8, |cmd| vk!(s, vkCmdFillBuffer(cmd, out, 8, 12, 0xA1B2_C3D4)));
    let (a, want) = (0xA1B2_C3D4, "a number in words 2 to 4");
    s.judge("vkCmdFillBuffer", got == [0, 0, a, a, a, 0, 0, 0], || format!("{got:x?}, not {want}"));
    let numbers = [11u32, 22, 33, 44];
    let got = s.output(8, |cmd| vk!(s, vkCmdUpdateBuffer(cmd, out, 12, 16, numbers.as_ptr().cast())));
    s.judge("vkCmdUpdateBuffer", got == [0, 0, 0, 11, 22, 33, 44, 0], || format!("the buffer has {got:?}"));
    let region = VkBufferCopy { srcOffset: 8, dstOffset: 16, size: 8 };
    let got = s.output(8, |cmd| vk!(s, vkCmdCopyBuffer(cmd, s.data.buf, out, 1, &region)));
    let two = [2, 3].map(|x| u32::from_ne_bytes(data_pixel(x, 0)));
    s.judge("vkCmdCopyBuffer", got == [0, 0, 0, 0, two[0], two[1], 0, 0], || format!("the buffer has {got:x?}"));
    Ok(())
}

fn images(s: &mut Sweep) -> Result<(), String> {
    let vk = &s.ctx.vk;
    let (a, b) = (color_image(s.ctx)?, color_image(s.ctx)?);
    let got = s.read(a.image, COLOR, |cmd| s.fill(cmd, a.image));
    let right = (0..PIXELS as u32).all(|i| got.at(i % SIZE, i / SIZE) == data_pixel(i % SIZE, i / SIZE));
    s.judge("vkCmdCopyBufferToImage", right, || {
        format!("the first pixels are {:?} and {:?}", got.at(0, 0), got.at(1, 0))
    });

    // The upper left quarter goes to the middle, and then once more at twice the size.
    let copy = VkImageCopy {
        srcSubresource: layer(COLOR),
        srcOffset: VkOffset3D::default(),
        dstSubresource: layer(COLOR),
        dstOffset: VkOffset3D { x: 4, y: 4, z: 0 },
        extent: VkExtent3D { width: 8, height: 8, depth: 1 },
    };
    let start = |s: &Sweep, cmd| {
        s.fill(cmd, a.image);
        s.prepare(cmd, b.image, COLOR);
        s.barrier(cmd);
    };
    let got = s.read(b.image, COLOR, |cmd| {
        start(s, cmd);
        unsafe { (vk.cmd_copy_image)(cmd, a.image, GENERAL, b.image, GENERAL, 1, &copy) };
    });
    let (got, want) = ([got.at(4, 4), got.at(11, 9)], [data_pixel(0, 0), data_pixel(7, 5)]);
    s.judge("vkCmdCopyImage", got == want, || shows(got, want));
    let corner = |x, y| VkOffset3D { x, y, z: 1 };
    let blit = VkImageBlit {
        srcSubresource: layer(COLOR),
        srcOffsets: [VkOffset3D::default(), corner(8, 8)],
        dstSubresource: layer(COLOR),
        dstOffsets: [VkOffset3D::default(), corner(16, 16)],
    };
    let got = s.read(b.image, COLOR, |cmd| {
        start(s, cmd);
        unsafe { (vk.cmd_blit_image)(cmd, a.image, GENERAL, b.image, GENERAL, 1, &blit, VK_FILTER_NEAREST) };
    });
    let (got, want) = ([got.at(6, 2), got.at(15, 11)], [data_pixel(3, 1), data_pixel(7, 5)]);
    s.judge("vkCmdBlitImage", got == want, || shows(got, want));
    a.destroy(s.ctx);
    b.destroy(s.ctx);
    Ok(())
}

fn clears(s: &mut Sweep) -> Result<(), String> {
    let image = color_image(s.ctx)?;
    let got = s.read(image.image, COLOR, |cmd| {
        s.prepare(cmd, image.image, COLOR);
        vk!(s, vkCmdClearColorImage(cmd, image.image, GENERAL, &[0.0, 1.0, 0.0, 1.0], 1, &whole(COLOR)));
    });
    let got = got.halves();
    s.judge("vkCmdClearColorImage", got == [GREEN; 2], || shows(got, [GREEN; 2]));
    image.destroy(s.ctx);

    let image = depth_image(s.ctx)?;
    let value = VkClearDepthStencilValue { depth: 0.25, stencil: 3 };
    let clear = |cmd| {
        s.prepare(cmd, image.image, DEPTH | STENCIL);
        vk!(s, vkCmdClearDepthStencilImage(cmd, image.image, GENERAL, &value, 1, &whole(DEPTH | STENCIL)));
    };
    let depth = s.read(image.image, DEPTH, clear).0[PIXELS / 2];
    let depth = match s.ctx.depth_format {
        VK_FORMAT_D24_UNORM_S8_UINT => (depth & 0xFF_FFFF) as f32 / 0xFF_FFFF as f32,
        _ => f32::from_bits(depth),
    };
    s.read(image.image, STENCIL, clear);
    let stencil = s.written(PIXELS)[PIXELS / 2];
    let right = (depth - 0.25).abs() < 1e-5 && stencil == 3;
    s.judge("vkCmdClearDepthStencilImage", right, || format!("depth {depth} and stencil {stencil}, not 0.25 and 3"));
    image.destroy(s.ctx);
    Ok(())
}

fn samples(s: &mut Sweep) -> Result<(), String> {
    let (ctx, vk, dev) = (s.ctx, &s.ctx.vk, s.ctx.device);
    let (four, format) = (VK_SAMPLE_COUNT_4_BIT, VK_FORMAT_R8G8B8A8_UNORM);
    let usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    let image = special_image(ctx, VK_IMAGE_TILING_OPTIMAL, four, usage)?;
    let flat = color_image(ctx)?;
    let pass = render_pass(ctx, &[attachment(format, four)], &[subpass(&COLOR_REF, None)], &[])?;
    let fbo = framebuffer(ctx, pass, &[image.view])?;
    let pipe = create_pipeline_samples(ctx, pass, 0, s.plain, &PipelineDesc::solid_2d(), four)?;
    let region = VkImageResolve {
        srcSubresource: layer(COLOR),
        dstSubresource: layer(COLOR),
        extent: VkExtent3D { width: SIZE, height: SIZE, depth: 1 },
        ..VkImageResolve::default()
    };
    // The edge runs through the middle of a column of pixels, whose samples mix.
    s.set_vertices(&[([0.0, 0.0, 8.5, 16.0], 0.5, GREEN)]);
    let got = s.read(flat.image, COLOR, |cmd| {
        s.prepare(cmd, flat.image, COLOR);
        s.begin_pass(cmd, pass, fbo, VK_SUBPASS_CONTENTS_INLINE);
        s.bind(cmd, pipe);
        s.rect(cmd, 0);
        unsafe { (vk.cmd_end_render_pass)(cmd) };
        s.barrier(cmd);
        vk!(s, vkCmdResolveImage(cmd, image.image, GENERAL, flat.image, GENERAL, 1, &region));
    });
    let (sides, edge) = (got.halves(), got.at(8, 8));
    s.judge("vkCmdResolveImage", sides == [GREEN, BLACK] && (60..=195).contains(&edge[1]), || {
        format!("{} and {edge:?} between", shows(sides, [GREEN, BLACK]))
    });
    s.forget(&[pipe]);
    unsafe {
        (vk.destroy_framebuffer)(dev, fbo, null());
        (vk.destroy_render_pass)(dev, pass, null());
    }
    image.destroy(ctx);
    flat.destroy(ctx);
    Ok(())
}

fn draws(s: &mut Sweep) -> Result<(), String> {
    let vk = &s.ctx.vk;
    let halves: [Rect; 2] = [(LEFT, 0.5, GREEN), (RIGHT, 0.5, BLUE)];
    // Each way to draw shows the second rectangle.
    let want = [BLACK, BLUE];
    let index = VkBuf::from_slice(s.ctx, &[9u16, 9, 0, 1, 2, 3, 4, 5], VK_BUFFER_USAGE_INDEX_BUFFER_BIT)?;
    let arguments = [9u32, 9, 9, 9, 6, 1, 6, 0, 6, 1, 0, 6, 0];
    let arguments = VkBuf::from_slice(s.ctx, &arguments, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)?;
    let bind_index = |cmd| unsafe { (vk.cmd_bind_index_buffer)(cmd, index.buf, 4, VK_INDEX_TYPE_UINT16) };
    let got = s.picture(s.solid, &halves, |cmd| {
        bind_index(cmd);
        unsafe { (vk.cmd_draw_indexed)(cmd, 6, 1, 0, 6, 0) };
    });
    let got = got.halves();
    s.judge("vkCmdBindIndexBuffer", got == want, || shows(got, want));
    s.judge("vkCmdDrawIndexed", got == want, || shows(got, want));
    let got = s.picture(s.solid, &halves, |cmd| vk!(s, vkCmdDrawIndirect(cmd, arguments.buf, 16, 1, 16))).halves();
    s.judge("vkCmdDrawIndirect", got == want, || shows(got, want));
    let got = s.picture(s.solid, &halves, |cmd| {
        bind_index(cmd);
        vk!(s, vkCmdDrawIndexedIndirect(cmd, arguments.buf, 32, 1, 20));
    });
    let got = got.halves();
    s.judge("vkCmdDrawIndexedIndirect", got == want, || shows(got, want));

    let view = VkViewport { x: 8.0, y: 0.0, width: 8.0, height: 16.0, minDepth: 0.0, maxDepth: 1.0 };
    let full: [Rect; 1] = [(ALL, 0.5, BLUE)];
    let got = s.picture(s.solid, &full, |cmd| {
        unsafe { (vk.cmd_set_viewport)(cmd, 0, 1, &view) };
        s.rect(cmd, 0);
    });
    let got = got.halves();
    s.judge("vkCmdSetViewport", got == want, || shows(got, want));
    let got = s.picture(s.solid, &full, |cmd| {
        unsafe { (vk.cmd_set_scissor)(cmd, 0, 1, &area(RIGHT)) };
        s.rect(cmd, 0);
    });
    let got = got.halves();
    s.judge("vkCmdSetScissor", got == want, || shows(got, want));
    let value = VkClearValue { color: [0.0, 0.0, 1.0, 1.0] };
    let clear = VkClearAttachment { aspectMask: COLOR, colorAttachment: 0, clearValue: value };
    let place = VkClearRect { rect: area(RIGHT), baseArrayLayer: 0, layerCount: 1 };
    let got = s.picture(s.solid, &full, |cmd| vk!(s, vkCmdClearAttachments(cmd, 1, &clear, 1, &place))).halves();
    s.judge("vkCmdClearAttachments", got == want, || shows(got, want));

    let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT, offset: 0, size: 16 };
    let layout = pipeline_layout(s.ctx, &[], &[range])?;
    let mut desc = PipelineDesc::solid_2d();
    desc.fs = spv::CMD_PUSH_FRAG;
    let pipe = s.pipeline(layout, &desc, &[])?;
    let white: [Rect; 2] = [(LEFT, 0.5, WHITE), (RIGHT, 0.5, WHITE)];
    let got = s.picture(pipe, &white, |cmd| {
        for (i, color) in [[0.0f32, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]].iter().enumerate() {
            vk!(s, vkCmdPushConstants(cmd, layout, range.stageFlags, 0, 16, color.as_ptr().cast()));
            s.rect(cmd, i as u32);
        }
    });
    let got = got.halves();
    s.judge("vkCmdPushConstants", got == [GREEN, BLUE], || shows(got, [GREEN, BLUE]));
    s.forget(&[pipe]);
    unsafe { (vk.destroy_pipeline_layout)(s.ctx.device, layout, null()) };
    index.destroy(s.ctx);
    arguments.destroy(s.ctx);
    Ok(())
}

fn dynamic_state(s: &mut Sweep) -> Result<(), String> {
    let ctx = s.ctx;
    let has = |i: usize| ctx.features.raw[i] == VK_TRUE;
    // A line across the picture, three pixels wide where the device can do that.
    let mut desc = PipelineDesc::solid_2d();
    desc.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    let pipe = s.pipeline(s.plain, &desc, &[VK_DYNAMIC_STATE_LINE_WIDTH])?;
    let width = if has(VK_FEATURE_WIDE_LINES) { 3.0 } else { 1.0 };
    // The first two vertices of this rectangle are the ends of the line.
    let got = s.picture(pipe, &[([0.0, 8.5, 16.0, 16.0], 0.5, GREEN)], |cmd| {
        vk!(s, vkCmdSetLineWidth(cmd, width));
        unsafe { (s.ctx.vk.cmd_draw)(cmd, 2, 1, 0, 0) };
    });
    let rows = (0..SIZE).filter(|&y| got.at(8, y) == GREEN).count();
    s.judge("vkCmdSetLineWidth", rows == width as usize, || format!("a line of {rows} pixels, not {width}"));
    s.forget(&[pipe]);

    // The second rectangle is as deep as the first one, so only a bias shows it.
    let mut desc = PipelineDesc::solid_2d();
    (desc.depth_test, desc.depth_write) = (true, true);
    let pipe = s.pipeline(s.plain, &desc, &[VK_DYNAMIC_STATE_DEPTH_BIAS])?;
    let got = s.picture(pipe, &[(ALL, 0.5, RED), (ALL, 0.5, GREEN)], |cmd| {
        vk!(s, vkCmdSetDepthBias(cmd, 0.0, 0.0, 0.0));
        s.rect(cmd, 0);
        vk!(s, vkCmdSetDepthBias(cmd, -100_000.0, 0.0, 0.0));
        s.rect(cmd, 1);
    });
    let got = got.halves();
    s.judge("vkCmdSetDepthBias", got == [GREEN; 2], || shows(got, [GREEN; 2]));
    s.forget(&[pipe]);

    let name = "vkCmdSetBlendConstants";
    let mut desc = PipelineDesc::solid_2d();
    desc.blends[0].blendEnable = VK_TRUE;
    desc.blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
    let pipe = s.pipeline(s.plain, &desc, &[VK_DYNAMIC_STATE_BLEND_CONSTANTS])?;
    let got = s.picture(pipe, &[(ALL, 0.5, WHITE)], |cmd| {
        vk!(s, vkCmdSetBlendConstants(cmd, &[0.0, 1.0, 0.0, 1.0]));
        s.rect(cmd, 0);
    });
    let got = got.halves();
    s.judge(name, got == [GREEN; 2], || shows(got, [GREEN; 2]));
    s.forget(&[pipe]);

    // The depth of the picture is 1. Only the bounds of the first half have it.
    let pipe = s.pipeline(s.plain, &PipelineDesc::solid_2d(), &[VK_DYNAMIC_STATE_DEPTH_BOUNDS])?;
    let got = s.picture(pipe, &[(LEFT, 0.5, GREEN), (RIGHT, 0.5, BLUE)], |cmd| {
        vk!(s, vkCmdSetDepthBounds(cmd, 0.5, 1.0));
        s.rect(cmd, 0);
        vk!(s, vkCmdSetDepthBounds(cmd, 0.0, 0.5));
        s.rect(cmd, 1);
    });
    let (got, want) = (got.halves(), if has(VK_FEATURE_DEPTH_BOUNDS) { [GREEN, BLACK] } else { [GREEN, BLUE] });
    s.judge("vkCmdSetDepthBounds", got == want, || shows(got, want));
    s.forget(&[pipe]);
    Ok(())
}

/// Writes a stencil value with one pipeline and compares it with another. One
/// of the two takes one of its three numbers from a command.
fn stencil_state(s: &mut Sweep) -> Result<(), String> {
    let op = |compare, reference, compare_mask, write_mask| VkStencilOpState {
        failOp: VK_STENCIL_OP_KEEP,
        passOp: if compare == VK_COMPARE_OP_ALWAYS { VK_STENCIL_OP_REPLACE } else { VK_STENCIL_OP_KEEP },
        depthFailOp: VK_STENCIL_OP_KEEP,
        compareOp: compare,
        compareMask: compare_mask,
        writeMask: write_mask,
        reference,
    };
    let (always, equal, both) = (VK_COMPARE_OP_ALWAYS, VK_COMPARE_OP_EQUAL, VK_STENCIL_FACE_FRONT_AND_BACK);
    let cases = [
        // 0x3F through a mask of 0x0F has to be 0x0F.
        (
            "vkCmdSetStencilWriteMask",
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            [op(always, 0x3F, 0xFF, 0xFF), op(equal, 0x0F, 0xFF, 0)],
        ),
        // 0xCF only equals 0x0F when a mask of 0x0F hides the rest.
        (
            "vkCmdSetStencilCompareMask",
            VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
            [op(always, 0x0F, 0xFF, 0xFF), op(equal, 0xCF, 0xFF, 0)],
        ),
        (
            "vkCmdSetStencilReference",
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
            [op(always, 0x55, 0xFF, 0xFF), op(equal, 0x2A, 0xFF, 0)],
        ),
    ];
    for (name, state, [write, compare]) in cases {
        let mut pipes = Vec::new();
        for op in [write, compare] {
            let mut desc = PipelineDesc::solid_2d();
            (desc.stencil_test, desc.stencil_front, desc.stencil_back) = (true, op, op);
            // The comparison is what the mask for comparing is for.
            let dynamic = (state == VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK) == (op.compareOp == equal);
            pipes.push(s.pipeline(s.plain, &desc, &[state][..dynamic as usize])?);
        }
        let got = s.picture(pipes[0], &[(ALL, 0.5, RED), (ALL, 0.5, GREEN)], |cmd| {
            match name {
                "vkCmdSetStencilWriteMask" => vk!(s, vkCmdSetStencilWriteMask(cmd, both, 0x0F)),
                "vkCmdSetStencilReference" => vk!(s, vkCmdSetStencilReference(cmd, both, 0x2A)),
                _ => (),
            }
            s.rect(cmd, 0);
            s.bind(cmd, pipes[1]);
            if name == "vkCmdSetStencilCompareMask" {
                vk!(s, vkCmdSetStencilCompareMask(cmd, both, 0x0F));
            }
            s.rect(cmd, 1);
        });
        let got = got.halves();
        s.judge(name, got == [GREEN; 2], || shows(got, [GREEN; 2]));
        s.forget(&pipes);
    }
    Ok(())
}

fn descriptors(s: &mut Sweep) -> Result<(), String> {
    let (ctx, vk, dev) = (s.ctx, &s.ctx.vk, s.ctx.device);
    let set_layout = VkEngine::make_dsl(ctx, 1, 1)?;
    let layout = pipeline_layout(ctx, &[set_layout], &[])?;
    let mut desc = PipelineDesc::solid_2d();
    desc.fs = spv::CMD_SET_FRAG;
    let pipe = s.pipeline(layout, &desc, &[])?;
    let texture = color_image(ctx)?;
    s.execute(|cmd| s.fill(cmd, texture.image));
    let (mip, wrap) = (VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    let sampler = make_sampler(ctx, VK_FILTER_NEAREST, mip, wrap, 0.0)?;
    // White lies 256 bytes behind black.
    let mut colors = [0.0f32; 68];
    colors[64..].fill(1.0);
    let colors = VkBuf::from_slice(ctx, &colors, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)?;

    // A pool for two sets.
    let sizes = [
        (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2),
        (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2),
        (VK_DESCRIPTOR_TYPE_SAMPLER, 2),
    ]
    .map(|(kind, count)| VkDescriptorPoolSize { r#type: kind, descriptorCount: count });
    let info = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: null(),
        flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        maxSets: 2,
        poolSizeCount: 3,
        pPoolSizes: sizes.as_ptr(),
    };
    let mut pool = VK_NULL_HANDLE;
    ok("vkCreateDescriptorPool", unsafe { (vk.create_descriptor_pool)(dev, &info, null(), &mut pool) })?;
    let show = |s: &Sweep, set: VkDescriptorSet| {
        s.picture(pipe, &[(ALL, 0.5, WHITE)], |cmd| {
            unsafe { (vk.cmd_bind_descriptor_sets)(cmd, GRAPHICS, layout, 0, 1, &set, 1, &256) };
            s.rect(cmd, 0);
        })
        .halves()
    };
    let write = |set: VkDescriptorSet| {
        let info = VkDescriptorImageInfo { sampler, imageView: texture.view, imageLayout: GENERAL };
        let colors = VkDescriptorBufferInfo { buffer: colors.buf, offset: 0, range: 16 };
        let writes = [
            (0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC),
            (1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
            (9, VK_DESCRIPTOR_TYPE_SAMPLER),
        ]
        .map(|(binding, kind)| VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: null(),
            dstSet: set,
            dstBinding: binding,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: kind,
            pImageInfo: &info,
            pBufferInfo: &colors,
            pTexelBufferView: null(),
        });
        unsafe { (vk.update_descriptor_sets)(dev, 3, writes.as_ptr(), 0, null()) };
    };
    let want = [data_pixel(3, 8), data_pixel(12, 8)];
    let first = VkEngine::alloc_ds(ctx, pool, set_layout)?;
    write(first);
    let got = show(s, first);
    for name in [
        "vkCreateDescriptorSetLayout",
        "vkCreateDescriptorPool",
        "vkAllocateDescriptorSets",
        "vkUpdateDescriptorSets",
        "vkCmdBindDescriptorSets",
        "vkCreateSampler",
    ] {
        s.judge(name, got == want, || shows(got, want));
    }
    // The second set is a copy of the first one.
    let second = VkEngine::alloc_ds(ctx, pool, set_layout)?;
    let copies = [0, 1, 9].map(|binding| VkCopyDescriptorSet {
        sType: VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
        pNext: null(),
        srcSet: first,
        srcBinding: binding,
        srcArrayElement: 0,
        dstSet: second,
        dstBinding: binding,
        dstArrayElement: 0,
        descriptorCount: 1,
    });
    vk!(s, vkUpdateDescriptorSets(dev, 0, null(), 3, copies.as_ptr()));
    if s.c.exists("vkUpdateDescriptorSets") {
        let got = show(s, second);
        s.judge("vkUpdateDescriptorSets", got == want, || format!("with a copy {}", shows(got, want)));
    }
    // Now the pool is empty. What is given back can be used once more.
    for name in ["vkFreeDescriptorSets", "vkResetDescriptorPool"] {
        let r = match name {
            "vkFreeDescriptorSets" => vk!(s, vkFreeDescriptorSets(dev, pool, 2, [first, second].as_ptr())),
            _ => vk!(s, vkResetDescriptorPool(dev, pool, 0)),
        };
        s.judge(name, r == VK_SUCCESS, || vk_result_name(r).into());
        if s.fine(name) {
            let set = VkEngine::alloc_ds(ctx, pool, set_layout);
            let got = set.map(|set| {
                write(set);
                show(s, set)
            });
            s.judge(name, got.as_ref() == Ok(&want), || format!("a set from the pool after it: {got:?}"));
        }
    }
    s.forget(&[pipe]);
    unsafe {
        (vk.destroy_descriptor_pool)(dev, pool, null());
        (vk.destroy_pipeline_layout)(dev, layout, null());
        (vk.destroy_descriptor_set_layout)(dev, set_layout, null());
        (vk.destroy_sampler)(dev, sampler, null());
    }
    texture.destroy(ctx);
    colors.destroy(ctx);

    // A view of a buffer, whose texels are the picture. Black lies before them.
    let mut texels = vec![BLACK; 64];
    texels.extend((0..PIXELS as u32).map(|i| data_pixel(i % SIZE, i / SIZE)));
    let texels = VkBuf::from_slice(ctx, &texels, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT)?;
    let info = VkBufferViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
        pNext: null(),
        flags: 0,
        buffer: texels.buf,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        offset: 256,
        range: 1024,
    };
    let mut view = VK_NULL_HANDLE;
    let r = vk!(s, vkCreateBufferView(dev, &info, null(), &mut view));
    s.judge("vkCreateBufferView", r == VK_SUCCESS && view != 0, || vk_result_name(r).into());
    if s.fine("vkCreateBufferView") {
        let set = super::g13::TexelSet::new(ctx, view)?;
        let layout = pipeline_layout(ctx, &[set.dsl], &[])?;
        let mut desc = PipelineDesc::solid_2d();
        desc.fs = spv::CMD_TEXELS_FRAG;
        let pipe = s.pipeline(layout, &desc, &[])?;
        let got = s.picture(pipe, &[(ALL, 0.5, WHITE)], |cmd| {
            unsafe { (vk.cmd_bind_descriptor_sets)(cmd, GRAPHICS, layout, 0, 1, &set.set, 0, null()) };
            s.rect(cmd, 0);
        });
        let got = got.halves();
        s.judge("vkCreateBufferView", got == want, || shows(got, want));
        s.forget(&[pipe]);
        unsafe { (vk.destroy_pipeline_layout)(dev, layout, null()) };
        set.destroy(ctx);
        vk!(s, vkDestroyBufferView(dev, view, null()));
    }
    texels.destroy(ctx);
    Ok(())
}

fn subpasses(s: &mut Sweep) -> Result<(), String> {
    let (ctx, vk, dev) = (s.ctx, &s.ctx.vk, s.ctx.device);
    let (next, granularity) = ("vkCmdNextSubpass", "vkGetRenderAreaGranularity");
    let mut size = VkExtent2D::default();
    vk!(s, vkGetRenderAreaGranularity(dev, s.pass, &mut size));
    s.judge(granularity, size.width > 0 && size.height > 0, || format!("{} by {} pixels", size.width, size.height));
    if !s.c.exists(next) {
        s.present(&[next]);
        return Ok(());
    }
    // The first subpass draws into one image and the second into another.
    let images = [color_image(ctx)?, color_image(ctx)?];
    let one = attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT);
    let two = attachment(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT);
    let second = VkAttachmentReference { attachment: 1, ..COLOR_REF };
    let order = VkSubpassDependency {
        srcSubpass: 0,
        dstSubpass: 1,
        srcStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        dstStageMask: VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        srcAccessMask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        dstAccessMask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        dependencyFlags: VK_DEPENDENCY_BY_REGION_BIT,
    };
    let pass = render_pass(ctx, &[one, two], &[subpass(&COLOR_REF, None), subpass(&second, None)], &[order])?;
    let fbo = framebuffer(ctx, pass, &[images[0].view, images[1].view])?;
    let mut pipes = Vec::new();
    for i in 0..2 {
        pipes.push(create_pipeline_subpass(ctx, pass, i, s.plain, &PipelineDesc::solid_2d())?);
    }
    s.set_vertices(&[(LEFT, 0.5, GREEN), (RIGHT, 0.5, BLUE)]);
    let got = [0, 1].map(|i| {
        let picture = s.read(images[i].image, COLOR, |cmd| {
            s.begin_pass(cmd, pass, fbo, VK_SUBPASS_CONTENTS_INLINE);
            s.bind(cmd, pipes[0]);
            s.rect(cmd, 0);
            vk!(s, vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE));
            s.bind(cmd, pipes[1]);
            s.rect(cmd, 1);
            unsafe { (vk.cmd_end_render_pass)(cmd) };
        });
        picture.halves()
    });
    let want = [[GREEN, BLACK], [BLACK, BLUE]];
    s.judge(next, got == want, || format!("the two images show {got:?}, not {want:?}"));
    s.forget(&pipes);
    unsafe {
        (vk.destroy_framebuffer)(dev, fbo, null());
        (vk.destroy_render_pass)(dev, pass, null());
    }
    images.iter().for_each(|image| image.destroy(ctx));
    Ok(())
}

fn secondary(s: &mut Sweep) -> Result<(), String> {
    let (ctx, vk, dev) = (s.ctx, &s.ctx.vk, s.ctx.device);
    let pool = command_pool(ctx)?;
    let cmd = command_buffer(ctx, pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY)?;
    let inherited = VkCommandBufferInheritanceInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
        pNext: null(),
        renderPass: s.pass,
        subpass: 0,
        framebuffer: s.fbo,
        occlusionQueryEnable: VK_FALSE,
        queryFlags: 0,
        pipelineStatistics: 0,
    };
    // Recorded three times: as it is, after a reset and after a reset of the pool.
    let draw = |s: &Sweep, rect: u32| {
        s.begin(cmd, VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT, &inherited);
        s.bind(cmd, s.solid);
        s.rect(cmd, rect);
        if let Err(e) = ok("vkEndCommandBuffer", unsafe { (vk.end_command_buffer)(cmd) }) {
            *s.refused.borrow_mut() = Some(e);
            return [BLACK; 2];
        }
        s.set_vertices(&[(LEFT, 0.5, GREEN), (RIGHT, 0.5, BLUE)]);
        s.read(s.color.image, COLOR, |main| {
            s.begin_pass(main, s.pass, s.fbo, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
            vk!(s, vkCmdExecuteCommands(main, 1, &cmd));
            unsafe { (vk.cmd_end_render_pass)(main) };
        })
        .halves()
    };
    let got = draw(s, 0);
    s.judge("vkCmdExecuteCommands", got == [GREEN, BLACK], || shows(got, [GREEN, BLACK]));
    for name in ["vkResetCommandBuffer", "vkResetCommandPool"] {
        let r = match name {
            "vkResetCommandBuffer" => vk!(s, vkResetCommandBuffer(cmd, 0)),
            _ => vk!(s, vkResetCommandPool(dev, pool, 0)),
        };
        s.judge(name, r == VK_SUCCESS, || vk_result_name(r).into());
        if s.fine(name) && s.fine("vkCmdExecuteCommands") {
            let got = draw(s, 1);
            s.judge(name, got == [BLACK, BLUE], || shows(got, [BLACK, BLUE]));
        }
    }
    vk!(s, vkFreeCommandBuffers(dev, pool, 1, &cmd));
    unsafe { (vk.destroy_command_pool)(dev, pool, null()) };
    Ok(())
}

fn query_pool(s: &Sweep, kind: u32) -> (VkResult, VkQueryPool) {
    let info = VkQueryPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        pNext: null(),
        flags: 0,
        queryType: kind,
        queryCount: 2,
        pipelineStatistics: 0,
    };
    let mut pool = VK_NULL_HANDLE;
    (vk!(s, vkCreateQueryPool(s.ctx.device, &info, null(), &mut pool)), pool)
}

fn queries(s: &mut Sweep) -> Result<(), String> {
    let (vk, dev, wait) = (&s.ctx.vk, s.ctx.device, VK_QUERY_RESULT_WAIT_BIT);
    let (create, results) = ("vkCreateQueryPool", "vkGetQueryPoolResults");
    let count = ["vkCmdResetQueryPool", "vkCmdBeginQuery", "vkCmdEndQuery"];
    let copy = "vkCmdCopyQueryPoolResults";
    let (r, pool) = query_pool(s, VK_QUERY_TYPE_OCCLUSION);
    s.judge(create, r == VK_SUCCESS && pool != 0, || vk_result_name(r).into());
    let all = [count[0], count[1], count[2], results, copy];
    if s.blocked(&all, &[create]) {
        return Ok(());
    }
    if let Some(name) = count.iter().find(|n| !s.c.exists(n)) {
        s.give_up(&all, &format!("needs {name}"));
        vk!(s, vkDestroyQueryPool(dev, pool, null()));
        return Ok(());
    }
    // The scissor hides the first rectangle. The next one is visible, but no
    // query runs while it is drawn. The second query counts the third one.
    // An empty scissor would not do: with that PanVK still draws a pixel.
    s.set_vertices(&[(LEFT, 0.5, GREEN)]);
    let copied = s.output(2, |cmd| {
        vk!(s, vkCmdResetQueryPool(cmd, pool, 0, 2));
        s.begin_pass(cmd, s.pass, s.fbo, VK_SUBPASS_CONTENTS_INLINE);
        s.bind(cmd, s.solid);
        unsafe { (vk.cmd_set_scissor)(cmd, 0, 1, &area(RIGHT)) };
        for i in 0..2 {
            vk!(s, vkCmdBeginQuery(cmd, pool, i, 0));
            s.rect(cmd, 0);
            vk!(s, vkCmdEndQuery(cmd, pool, i));
            unsafe { (vk.cmd_set_scissor)(cmd, 0, 1, &area(ALL)) };
            s.rect(cmd, 0);
        }
        unsafe { (vk.cmd_end_render_pass)(cmd) };
        s.barrier(cmd);
        vk!(s, vkCmdCopyQueryPoolResults(cmd, pool, 0, 2, s.out.buf, 0, 4, wait));
    });
    let read = |s: &Sweep, flags: VkFlags| {
        let mut n = [UNSET; 2];
        (vk!(s, vkGetQueryPoolResults(dev, pool, 0, 2, 8, n.as_mut_ptr().cast(), 4, flags)), n)
    };
    let (r, got) = read(s, if s.refused() { 0 } else { wait });
    let right = |n: &[u32]| n[0] == 0 && n[1] > 0 && n[1] != UNSET;
    let counted = right(&got) || right(&copied);
    // A query without an end also counts the rectangle after it.
    let endless = !counted && got[0] > 0 && got[0] != UNSET;
    s.judge(count[2], !endless, || format!("{got:?} for a hidden rectangle and a visible one, so the query goes on"));
    for name in count {
        s.judge(name, counted || endless, || format!("{got:?} for a hidden rectangle and a visible one"));
    }
    if !s.blocked(&[results, copy], &count) {
        s.judge(results, r == VK_SUCCESS && right(&got), || format!("{} with {got:?}", vk_result_name(r)));
        s.judge(copy, right(&copied), || format!("the buffer has {copied:?}"));
    }
    // After a reset there is no result any more.
    if s.fine(results) {
        s.execute(|cmd| vk!(s, vkCmdResetQueryPool(cmd, pool, 0, 2)));
        let (r, _) = read(s, 0);
        s.judge(count[0], r == VK_NOT_READY, || format!("{} for results after it", vk_result_name(r)));
    }
    // A query that never ended may still count.
    if !endless {
        vk!(s, vkDestroyQueryPool(dev, pool, null()));
    }
    Ok(())
}

fn timestamps(s: &mut Sweep) -> Result<(), String> {
    let (dev, name) = (s.ctx.device, "vkCmdWriteTimestamp");
    let (mut n, mut families) = (8, [VkQueueFamilyProperties::default(); 8]);
    vk!(s, vkGetPhysicalDeviceQueueFamilyProperties(s.ctx.physical, &mut n, families.as_mut_ptr()));
    let bits = families[s.ctx.queue_family as usize % 8].timestampValidBits;
    if bits == 0 {
        s.present(&[name]);
        return Ok(());
    }
    if s.blocked(&[name], &["vkCreateQueryPool", "vkCmdResetQueryPool", "vkGetQueryPoolResults"]) {
        return Ok(());
    }
    let (r, pool) = query_pool(s, VK_QUERY_TYPE_TIMESTAMP);
    ok("vkCreateQueryPool", r)?;
    if s.c.exists(name) {
        s.set_vertices(&[(ALL, 0.5, GREEN)]);
        s.execute(|cmd| {
            vk!(s, vkCmdResetQueryPool(cmd, pool, 0, 2));
            vk!(s, vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0));
            s.begin_pass(cmd, s.pass, s.fbo, VK_SUBPASS_CONTENTS_INLINE);
            s.bind(cmd, s.solid);
            s.rect(cmd, 0);
            unsafe { (s.ctx.vk.cmd_end_render_pass)(cmd) };
            vk!(s, vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 1));
        });
    }
    // Not waiting for them: a stub leaves them out for good.
    let mut t = [0u64; 2];
    let r = vk!(s, vkGetQueryPoolResults(dev, pool, 0, 2, 16, t.as_mut_ptr().cast(), 8, 1)); // VK_QUERY_RESULT_64_BIT
    let ticks = t[1].wrapping_sub(t[0]) << (64 - bits) >> (64 - bits);
    s.judge(name, r == VK_SUCCESS && t != [0; 2] && ticks < 1 << (bits - 1), || {
        format!("{} with {t:?} for before and after", vk_result_name(r))
    });
    vk!(s, vkDestroyQueryPool(dev, pool, null()));
    Ok(())
}

fn compute(s: &mut Sweep) -> Result<(), String> {
    let (ctx, vk, dev) = (s.ctx, &s.ctx.vk, s.ctx.device);
    let names = ["vkCreateComputePipelines", "vkCmdDispatch", "vkCmdDispatchIndirect"];
    if !ctx.g12.queue_compute {
        s.present(&names);
        return Ok(());
    }
    let binding = VkDescriptorSetLayoutBinding {
        binding: 0,
        descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount: 1,
        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
        pImmutableSamplers: null(),
    };
    let info = VkDescriptorSetLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: null(),
        flags: 0,
        bindingCount: 1,
        pBindings: &binding,
    };
    let (mut set_layout, mut pool) = (VK_NULL_HANDLE, VK_NULL_HANDLE);
    ok("vkCreateDescriptorSetLayout", unsafe {
        (vk.create_descriptor_set_layout)(dev, &info, null(), &mut set_layout)
    })?;
    let size = VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: 1 };
    let info = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: null(),
        flags: 0,
        maxSets: 1,
        poolSizeCount: 1,
        pPoolSizes: &size,
    };
    ok("vkCreateDescriptorPool", unsafe { (vk.create_descriptor_pool)(dev, &info, null(), &mut pool) })?;
    let set = VkEngine::alloc_ds(ctx, pool, set_layout)?;
    let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    let numbers = VkBuf::new(ctx, 64, usage, true)?;
    let groups = VkBuf::from_slice(ctx, &[9u32, 3, 1, 1], VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)?;
    let whole = VkDescriptorBufferInfo { buffer: numbers.buf, offset: 0, range: VK_WHOLE_SIZE };
    let write = VkWriteDescriptorSet {
        sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        pNext: null(),
        dstSet: set,
        dstBinding: 0,
        dstArrayElement: 0,
        descriptorCount: 1,
        descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pImageInfo: null(),
        pBufferInfo: &whole,
        pTexelBufferView: null(),
    };
    unsafe { (vk.update_descriptor_sets)(dev, 1, &write, 0, null()) };
    let layout = pipeline_layout(ctx, &[set_layout], &[])?;
    let module = make_shader_module(ctx, spv::CMD_NUMBERS_COMP)?;
    let (r, pipe) = compute_pipeline(s, VK_NULL_HANDLE, module, layout);
    s.judge(names[0], r == VK_SUCCESS && pipe != 0, || vk_result_name(r).into());
    if !s.blocked(&names[1..], &names[..1]) {
        for (name, count) in [(names[1], 8), (names[2], 12)] {
            unsafe { std::ptr::write_bytes(numbers.mapped, 0, 64) };
            s.execute(|cmd| {
                unsafe {
                    (vk.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    let point = VK_PIPELINE_BIND_POINT_COMPUTE;
                    (vk.cmd_bind_descriptor_sets)(cmd, point, layout, 0, 1, &set, 0, null());
                }
                match name {
                    "vkCmdDispatch" => vk!(s, vkCmdDispatch(cmd, 2, 1, 1)),
                    _ => vk!(s, vkCmdDispatchIndirect(cmd, groups.buf, 4)),
                }
            });
            let got = unsafe { *numbers.mapped.cast::<[u32; 16]>() };
            let want: [u32; 16] = std::array::from_fn(|i| if i < count { i as u32 * 3 + 1 } else { 0 });
            s.judge(name, got == want, || format!("the buffer has {got:?}, not {want:?}"));
        }
        s.forget(&[pipe]);
    }
    unsafe {
        (vk.destroy_shader_module)(dev, module, null());
        (vk.destroy_pipeline_layout)(dev, layout, null());
        (vk.destroy_descriptor_pool)(dev, pool, null());
        (vk.destroy_descriptor_set_layout)(dev, set_layout, null());
    }
    numbers.destroy(ctx);
    groups.destroy(ctx);
    Ok(())
}

fn compute_pipeline(
    s: &Sweep,
    cache: VkPipelineCache,
    module: VkShaderModule,
    layout: VkPipelineLayout,
) -> (VkResult, VkPipeline) {
    let info = VkComputePipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            pName: c"main".as_ptr(),
            pSpecializationInfo: null(),
        },
        layout,
        basePipelineHandle: VK_NULL_HANDLE,
        basePipelineIndex: -1,
    };
    let mut pipe = VK_NULL_HANDLE;
    (vk!(s, vkCreateComputePipelines(s.ctx.device, cache, 1, &info, null(), &mut pipe)), pipe)
}

fn caches(s: &mut Sweep) -> Result<(), String> {
    let dev = s.ctx.device;
    let names = ["vkCreatePipelineCache", "vkGetPipelineCacheData", "vkMergePipelineCaches"];
    let info = VkPipelineCacheCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        pNext: null(),
        flags: 0,
        initialDataSize: 0,
        pInitialData: null(),
    };
    let mut c = [VK_NULL_HANDLE; 2];
    let r = c.each_mut().map(|c| vk!(s, vkCreatePipelineCache(dev, &info, null(), c)));
    s.judge(names[0], r == [VK_SUCCESS; 2] && c[0] != 0 && c[1] != 0, || {
        format!("{} for a cache", vk_result_name(r[0]))
    });
    if s.blocked(&names[1..], &names[..1]) {
        return Ok(());
    }
    let r = vk!(s, vkMergePipelineCaches(dev, c[1], 1, &c[0]));
    s.judge(names[2], r == VK_SUCCESS, || vk_result_name(r).into());
    if s.blocked(&names[1..2], &["vkGetPhysicalDeviceProperties"]) {
        return Ok(());
    }
    // A cache starts with 32 bytes that name its version, the vendor and the device.
    let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
    vk!(s, vkGetPhysicalDeviceProperties(s.ctx.physical, &mut props));
    let (mut size, mut head) = (0usize, [0u32; 4]);
    let r = vk!(s, vkGetPipelineCacheData(dev, c[0], &mut size, null_mut()));
    let mut data = vec![0u8; size.min(1 << 24) + 32];
    let mut got = size.min(1 << 24);
    vk!(s, vkGetPipelineCacheData(dev, c[0], &mut got, data.as_mut_ptr().cast()));
    for (i, word) in head.iter_mut().enumerate() {
        *word = u32::from_ne_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let want = [32, 1, props.vendorID, props.deviceID];
    s.judge(names[1], r == VK_SUCCESS && size >= 32 && head == want, || {
        format!("{size} bytes that start with {head:x?}")
    });
    for c in c {
        vk!(s, vkDestroyPipelineCache(dev, c, null()));
    }
    Ok(())
}

fn sparse(s: &mut Sweep) -> Result<(), String> {
    let (vk, dev) = (&s.ctx.vk, s.ctx.device);
    // An ordinary image has nothing to say about sparse memory.
    let mut n = UNSET;
    vk!(s, vkGetImageSparseMemoryRequirements(dev, s.color.image, &mut n, null_mut()));
    s.judge("vkGetImageSparseMemoryRequirements", n == 0, || format!("{n} for an image without sparse memory"));

    let name = "vkQueueBindSparse";
    let (mut n, mut families) = (8, [VkQueueFamilyProperties::default(); 8]);
    vk!(s, vkGetPhysicalDeviceQueueFamilyProperties(s.ctx.physical, &mut n, families.as_mut_ptr()));
    if families[s.ctx.queue_family as usize % 8].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT == 0 {
        s.present(&[name]);
        return Ok(());
    }
    // A batch that binds nothing still sets its fence.
    let info = VkBindSparseInfo {
        sType: VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
        pNext: null(),
        waitSemaphoreCount: 0,
        pWaitSemaphores: null(),
        bufferBindCount: 0,
        pBufferBinds: null(),
        imageOpaqueBindCount: 0,
        pImageOpaqueBinds: null(),
        imageBindCount: 0,
        pImageBinds: null(),
        signalSemaphoreCount: 0,
        pSignalSemaphores: null(),
    };
    let done = fence(s.ctx, 0)?;
    let r = vk!(s, vkQueueBindSparse(s.ctx.queue, 1, &info, done));
    let after = unsafe { (vk.wait_for_fences)(dev, 1, &done, VK_TRUE, 1_000_000_000) };
    s.judge(name, r == VK_SUCCESS && after == VK_SUCCESS, || {
        format!("{}, and the fence is not set", vk_result_name(r))
    });
    unsafe { (vk.destroy_fence)(dev, done, null()) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_command_is_called() {
        assert_eq!(COMMANDS.len(), 137);
        let source = include_str!("vulkan_sweep.rs");
        let words: std::collections::HashSet<&str> =
            source.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').collect();
        let gone = |n: &str| n.starts_with("vkDestroy") || n.starts_with("vkFree");
        let forgotten: Vec<_> = COMMANDS.iter().filter(|n| !words.contains(*n) && !gone(n)).collect();
        assert!(forgotten.is_empty(), "never tried: {forgotten:?}");
    }

    /// `cargo test -- --ignored --nocapture sweep_the_vulkan_driver` tries the
    /// driver of this computer, also a software one.
    #[test]
    #[ignore = "needs a driver"]
    #[cfg(target_os = "linux")]
    fn sweep_the_vulkan_driver() {
        use crate::backend::sweep::stubs;
        let ctx = vulkan_ffi::create_context(true).unwrap();
        let table = Commands::load(&|level, name| stubs::swap(name, ctx.load(level, name)));
        let mut s = Sweep::new(&ctx, table).unwrap();
        s.run();
        stubs::show(&s.report());
        s.destroy();
    }

    #[test]
    #[ignore = "needs a driver"]
    #[cfg(target_os = "linux")]
    fn the_vulkan_sweep_notices_every_stub() {
        use crate::backend::sweep::stubs::{notices_all, Job};
        // Without the commands that `ctx.vk` loads nothing works at all, and a
        // query cannot end that did not begin. For them only a missing address
        // makes sense.
        let needed = include_str!("vulkan_ffi.rs");
        let needed = |name| name == "vkCmdBeginQuery" || needed.contains(&format!("\"{name}\""));
        // Nothing tells these from a stub that reports success.
        let silent = |name: &str| {
            let list = [
                "vkCmdWaitEvents",
                "vkFlushMappedMemoryRanges",
                "vkInvalidateMappedMemoryRanges",
                "vkMergePipelineCaches",
                "vkResetCommandPool",
                "vkResetDescriptorPool",
                "vkFreeDescriptorSets",
                "vkGetDeviceMemoryCommitment",
            ];
            list.contains(&name) || name.starts_with("vkDestroy") || name == "vkFreeCommandBuffers"
        };
        let mut jobs = Vec::new();
        for &victim in COMMANDS {
            jobs.push(Job { api: "vulkan", stub: "null", victim, silent: false });
            if !needed(victim) {
                for stub in ["garbage", "zero"] {
                    jobs.push(Job { api: "vulkan", stub, victim, silent: silent(victim) });
                }
            }
        }
        notices_all("sweep_the_vulkan_driver", &jobs);
    }
}
