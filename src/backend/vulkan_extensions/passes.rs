//! Extensions that are about render passes, attachments and copies.

use super::*;
use crate::backend::blocks;

pub(super) const CHECKS: &[Check] = &[
    ("VK_KHR_maintenance1", upside_down),
    ("VK_KHR_maintenance2", raw_blocks),
    ("VK_KHR_maintenance9", queries_without_a_reset),
    ("VK_KHR_copy_commands2", second_copies),
    ("VK_KHR_create_renderpass2", second_pass),
    ("VK_KHR_multiview", two_views),
    ("VK_KHR_imageless_framebuffer", without_images),
    ("VK_KHR_separate_depth_stencil_layouts", layouts_apart),
    ("VK_KHR_depth_stencil_resolve", resolved_depth),
    ("VK_KHR_dynamic_rendering", without_a_pass),
    ("VK_KHR_dynamic_rendering_local_read", read_in_place),
    ("VK_EXT_dynamic_rendering_unused_attachments", nothing_attached),
    ("VK_EXT_load_store_op_none", left_alone),
    ("VK_KHR_load_store_op_none", left_alone),
    ("VK_EXT_attachment_feedback_loop_layout", |r| unsafe { own_picture(r, false) }),
    ("VK_EXT_attachment_feedback_loop_dynamic_state", |r| unsafe { own_picture(r, true) }),
    ("VK_EXT_multisampled_render_to_single_sampled", smooth_without_samples),
    ("VK_KHR_unified_image_layouts", one_layout),
    ("VK_EXT_legacy_dithering", dithered),
];

/// A viewport with a negative height turns the picture around.
unsafe fn upside_down(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::maintenance1::DeviceFn);
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let got = d.picture(&canvas, pipe, &[(TOP, 0.5, GREEN)], |cmd| {
        d.cmd_set_viewport(cmd, 0, &[vk::Viewport { y: SIZE as f32, height: -(SIZE as f32), ..viewport() }]);
        d.rects(cmd, 0..1);
    })?;
    (t.trim_command_pool_khr)(d.device.handle(), d.pool, Default::default());
    same(got.at(8, 12), GREEN)?;
    same(got.at(8, 3), BLACK)
}

/// The bytes of a compressed block, seen as numbers.
unsafe fn raw_blocks(r: &Rig) -> Outcome {
    let formats = [
        ("textureCompressionASTC_LDR", vk::Format::ASTC_4X4_UNORM_BLOCK),
        ("textureCompressionBC", vk::Format::BC3_UNORM_BLOCK),
    ];
    let Some((_, format)) = formats.into_iter().find(|(name, _)| r.offers(name)) else {
        return unknown("there is no compressed format to try it with");
    };
    let d = r.device(&[])?;
    let mut info = texture_info(format, 4, 4, vk::ImageUsageFlags::empty());
    info.flags = vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE | vk::ImageCreateFlags::MUTABLE_FORMAT;
    let (image, data) = (d.bare_image(&info)?, blocks::astc_color([51, 255, 102, 204]));
    d.fill(image, &[(0, 0, extent(4, 4), data.to_vec())])?;
    let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
    let view = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R32G32B32A32_UINT)
        .subresource_range(whole(COLOR))
        .push_next(&mut usage);
    let (view, sampler, out) = (d.view(&view)?, d.sampler(&nearest())?, d.buffer(16)?);
    d.compute(spv!("raw.comp"), &[&[Res::Texture(view, sampler)], &[Res::Storage(out)]], &[])?;
    let want: Vec<u32> = data.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
    same_numbers(&out.numbers(4), &want)
}

/// A pool of queries that can be used at once.
unsafe fn queries_without_a_reset(r: &Rig) -> Outcome {
    let mut f = Feature::<1>::new(1_000_584_000);
    let d = r.device(chain!(f))?;
    must(f.bits[0], "maintenance9")?;
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    // VK_QUERY_POOL_CREATE_RESET_BIT_KHR
    let mut info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::OCCLUSION).query_count(1);
    info.flags = vk::QueryPoolCreateFlags::from_raw(1);
    let pool = d.create_query_pool(&info, None).told("vkCreateQueryPool")?;
    d.later(move |d| d.destroy_query_pool(pool, None));
    let mut count = [0u32];
    let before = d.get_query_pool_results(pool, 0, &mut count, Default::default());
    so(before == Err(vk::Result::NOT_READY), || format!("{before:?} for a query that never ran"))?;
    d.picture(&canvas, pipe, &[(ALL, 0.5, GREEN)], |cmd| {
        d.cmd_begin_query(cmd, pool, 0, Default::default());
        d.rects(cmd, 0..1);
        d.cmd_end_query(cmd, pool, 0);
    })?;
    d.get_query_pool_results(pool, 0, &mut count, vk::QueryResultFlags::WAIT).told("vkGetQueryPoolResults")?;
    so(count[0] > 0, || "nothing was counted".into())
}

/// A picture goes through all six copies: into a buffer, into an image, into
/// another one, enlarged into a third one, and back. A resolve comes on top.
unsafe fn second_copies(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::copy_commands2::DeviceFn);
    // Only the upper left quarter is green.
    let data: Vec<[u8; 4]> =
        (0..PIXELS as u32).map(|i| if i % SIZE < 8 && i / SIZE < 8 { GREEN } else { RED }).collect();
    let (from, between, to) = (d.filled(&data)?, d.buffer((PIXELS * 4) as u64)?, d.buffer((PIXELS * 4) as u64)?);
    let [a, b, c] = [d.color(FORMAT)?.image, d.color(FORMAT)?.image, d.color(FORMAT)?.image];
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
    let info = vk::ImageCreateInfo { samples: FOUR, ..texture_info(FORMAT, SIZE, SIZE, usage) };
    let (fine, flat) = (d.bare_image(&info)?, d.color(FORMAT)?.image);
    let one = layer(COLOR, 0, 0);
    let end = |x, y| vk::Offset3D { x, y, z: 1 };
    let buffer = [vk::BufferCopy2::default().size((PIXELS * 4) as u64)];
    let buffer = vk::CopyBufferInfo2::default().src_buffer(from.buffer).dst_buffer(between.buffer).regions(&buffer);
    let whole_image = [vk::BufferImageCopy2::default().image_subresource(one).image_extent(extent(SIZE, SIZE))];
    let upload = vk::CopyBufferToImageInfo2::default()
        .src_buffer(between.buffer)
        .dst_image(a)
        .dst_image_layout(GENERAL)
        .regions(&whole_image);
    let copy = [vk::ImageCopy2::default().src_subresource(one).dst_subresource(one).extent(extent(SIZE, SIZE))];
    let copy = vk::CopyImageInfo2::default()
        .src_image(a)
        .src_image_layout(GENERAL)
        .dst_image(b)
        .dst_image_layout(GENERAL)
        .regions(&copy);
    let blit = [vk::ImageBlit2::default()
        .src_subresource(one)
        .src_offsets([vk::Offset3D::default(), end(8, 8)])
        .dst_subresource(one)
        .dst_offsets([vk::Offset3D::default(), end(16, 16)])];
    let blit = vk::BlitImageInfo2::default()
        .src_image(b)
        .src_image_layout(GENERAL)
        .dst_image(c)
        .dst_image_layout(GENERAL)
        .regions(&blit)
        .filter(vk::Filter::NEAREST);
    let download = vk::CopyImageToBufferInfo2::default()
        .src_image(c)
        .src_image_layout(GENERAL)
        .dst_buffer(to.buffer)
        .regions(&whole_image);
    let resolve = [vk::ImageResolve2::default().src_subresource(one).dst_subresource(one).extent(extent(SIZE, SIZE))];
    let resolve = vk::ResolveImageInfo2::default()
        .src_image(fine)
        .src_image_layout(GENERAL)
        .dst_image(flat)
        .dst_image_layout(GENERAL)
        .regions(&resolve);
    let blue = vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] };
    d.submit(|cmd| {
        for image in [a, b, c, fine, flat] {
            d.prepare(cmd, image, COLOR);
        }
        (t.cmd_copy_buffer2_khr)(cmd, &buffer);
        d.barrier(cmd);
        (t.cmd_copy_buffer_to_image2_khr)(cmd, &upload);
        d.barrier(cmd);
        (t.cmd_copy_image2_khr)(cmd, &copy);
        d.barrier(cmd);
        (t.cmd_blit_image2_khr)(cmd, &blit);
        d.barrier(cmd);
        (t.cmd_copy_image_to_buffer2_khr)(cmd, &download);
        d.cmd_clear_color_image(cmd, fine, GENERAL, &blue, &[whole(COLOR)]);
        d.barrier(cmd);
        (t.cmd_resolve_image2_khr)(cmd, &resolve);
    })?;
    let got = to.numbers(PIXELS);
    let green = got.iter().filter(|p| p.to_ne_bytes() == GREEN).count();
    so(green == PIXELS, || format!("{green} of {PIXELS} pixels came through the copies"))?;
    same(d.read(flat)?.at(8, 8), BLUE).map_err(|e| format!("after the resolve, {e}"))
}

// ---- Render passes of the second kind ----

fn attachment2(format: vk::Format, samples: vk::SampleCountFlags) -> vk::AttachmentDescription2<'static> {
    vk::AttachmentDescription2::default()
        .format(format)
        .samples(samples)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
        .stencil_store_op(vk::AttachmentStoreOp::STORE)
        .final_layout(GENERAL)
}

fn reference2(attachment: u32, aspect: vk::ImageAspectFlags) -> vk::AttachmentReference2<'static> {
    vk::AttachmentReference2::default().attachment(attachment).layout(GENERAL).aspect_mask(aspect)
}

unsafe fn pass2(
    d: &Dev,
    attachments: &[vk::AttachmentDescription2],
    subpass: vk::SubpassDescription2,
) -> Result<vk::RenderPass, String> {
    let t = table!(d, khr::create_renderpass2::DeviceFn);
    let subpasses = [subpass];
    let info = vk::RenderPassCreateInfo2::default().attachments(attachments).subpasses(&subpasses);
    let mut pass = vk::RenderPass::null();
    (t.create_render_pass2_khr)(d.device.handle(), &info, std::ptr::null(), &mut pass)
        .result()
        .told("vkCreateRenderPass2KHR")?;
    d.later(move |d| d.destroy_render_pass(pass, None));
    Ok(pass)
}

unsafe fn second_pass(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::create_renderpass2::DeviceFn);
    let (image, color) = (d.color(FORMAT)?, [reference2(0, COLOR)]);
    let pass = pass2(
        &d,
        &[attachment2(FORMAT, ONE)],
        vk::SubpassDescription2::default().pipeline_bind_point(GRAPHICS).color_attachments(&color),
    )?;
    let fbo = d.framebuffer(pass, &[image.view])?;
    let pipe = d.pipeline(&d.recipe(pass)?)?;
    let vertices = d.vertices(&[(LEFT, 0.5, GREEN)])?;
    let clear = [clear_color(BLACK)];
    let begin = vk::RenderPassBeginInfo::default()
        .render_pass(pass)
        .framebuffer(fbo)
        .render_area(area(ALL))
        .clear_values(&clear);
    d.submit(|cmd| {
        let inline = vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE);
        (t.cmd_begin_render_pass2_khr)(cmd, &begin, &inline);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        (t.cmd_end_render_pass2_khr)(cmd, &vk::SubpassEndInfo::default());
    })?;
    d.read(image.image)?.halves(GREEN, BLACK)
}

/// One draw for two layers. The shader knows which one it is at.
unsafe fn two_views(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceMultiviewFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.multiview, "multiview")?;
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    let info = texture_info(FORMAT, SIZE, SIZE, usage).array_layers(2);
    let image = d.image(&info, vk::ImageViewType::TYPE_2D_ARRAY, COLOR)?;
    let (attachments, references) = ([attachment(FORMAT, ONE)], [reference(0)]);
    let subpass = [vk::SubpassDescription::default().color_attachments(&references)];
    let (views, together) = ([0b11], [0b11]);
    let mut multiview = vk::RenderPassMultiviewCreateInfo::default().view_masks(&views).correlation_masks(&together);
    let info =
        vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass).push_next(&mut multiview);
    let pass = d.render_pass(&info)?;
    let fbo = d.framebuffer(pass, &[image.view])?;
    let mut recipe = d.recipe(pass)?;
    recipe.stages[0].1 = spv!("view.vert");
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(LEFT, 0.5, GREEN)])?;
    d.submit(|cmd| {
        d.begin_pass(cmd, pass, fbo);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    d.read_part(image.image, COLOR, 0, 0)?.halves(GREEN, BLACK)?;
    d.read_part(image.image, COLOR, 0, 1)?.halves(BLUE, BLACK)
}

/// The framebuffer only hears about the image when the pass begins.
unsafe fn without_images(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceImagelessFramebufferFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.imageless_framebuffer, "imagelessFramebuffer")?;
    let canvas = d.canvas(None)?;
    let formats = [FORMAT];
    let usage =
        texture_info(FORMAT, 1, 1, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::INPUT_ATTACHMENT).usage;
    let images = [vk::FramebufferAttachmentImageInfo::default()
        .usage(usage)
        .width(SIZE)
        .height(SIZE)
        .layer_count(1)
        .view_formats(&formats)];
    let mut images = vk::FramebufferAttachmentsCreateInfo::default().attachment_image_infos(&images);
    let mut info = vk::FramebufferCreateInfo::default()
        .flags(vk::FramebufferCreateFlags::IMAGELESS)
        .render_pass(canvas.pass)
        .width(SIZE)
        .height(SIZE)
        .layers(1)
        .push_next(&mut images);
    info.attachment_count = 1;
    let fbo = d.create_framebuffer(&info, None).told("vkCreateFramebuffer")?;
    d.later(move |d| d.destroy_framebuffer(fbo, None));
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let vertices = d.vertices(&[(LEFT, 0.5, GREEN)])?;
    let (views, clear) = ([canvas.color.view], [clear_color(BLACK)]);
    let mut views = vk::RenderPassAttachmentBeginInfo::default().attachments(&views);
    let begin = vk::RenderPassBeginInfo::default()
        .render_pass(canvas.pass)
        .framebuffer(fbo)
        .render_area(area(ALL))
        .clear_values(&clear)
        .push_next(&mut views);
    d.submit(|cmd| {
        d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    d.read(canvas.color.image)?.halves(GREEN, BLACK)
}

/// A format with depth and stencil that this GPU can draw into.
pub(super) unsafe fn depth_stencil_format(d: &Dev) -> vk::Format {
    let can = |f: vk::Format| {
        let p = d.driver.instance.get_physical_device_format_properties(d.driver.physical, f);
        p.optimal_tiling_features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    };
    if can(vk::Format::D24_UNORM_S8_UINT) {
        vk::Format::D24_UNORM_S8_UINT
    } else {
        vk::Format::D32_SFLOAT_S8_UINT
    }
}

/// Depth and stencil have a layout each.
unsafe fn layouts_apart(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.separate_depth_stencil_layouts, "separateDepthStencilLayouts")?;
    let format = depth_stencil_format(&d);
    let (image, depth) = (d.color(FORMAT)?, d.depth(format, ONE)?);
    let (for_depth, for_stencil) =
        (vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL);
    let mut stencil = vk::AttachmentDescriptionStencilLayout::default().stencil_final_layout(for_stencil);
    let attachments =
        [attachment2(FORMAT, ONE), attachment2(format, ONE).final_layout(for_depth).push_next(&mut stencil)];
    let mut stencil = vk::AttachmentReferenceStencilLayout::default().stencil_layout(for_stencil);
    let color = [reference2(0, COLOR)];
    let depth_reference = reference2(1, aspects(format)).layout(for_depth).push_next(&mut stencil);
    let subpass = vk::SubpassDescription2::default()
        .pipeline_bind_point(GRAPHICS)
        .color_attachments(&color)
        .depth_stencil_attachment(&depth_reference);
    let pass = pass2(&d, &attachments, subpass)?;
    let fbo = d.framebuffer(pass, &[image.view, depth.view])?;
    let canvas = Canvas { color: image, depth: Some(depth), pass, fbo };
    let pipe = d.pipeline(&d.recipe(pass)?.tests_depth(vk::CompareOp::LESS))?;
    let rects = [(ALL, 0.5, RED), (LEFT, 0.3, GREEN), (RIGHT, 0.7, BLUE)];
    d.picture(&canvas, pipe, &rects, |cmd| d.rects(cmd, 0..3))?.halves(GREEN, RED)
}

/// The depth of the first of four samples ends up in another image.
unsafe fn resolved_depth(r: &Rig) -> Outcome {
    let mut p = vk::PhysicalDeviceDepthStencilResolveProperties::default();
    r.properties(chain!(p))?;
    let mode = vk::ResolveModeFlags::SAMPLE_ZERO;
    so(p.supported_depth_resolve_modes.contains(mode), || "sample zero cannot be taken".into())?;
    let d = r.device(&[])?;
    let format = vk::Format::D32_SFLOAT;
    let (fine, flat) = (d.depth(format, FOUR)?, d.depth(format, ONE)?);
    let attachments = [attachment2(format, FOUR), attachment2(format, ONE)];
    let (from, to) = (reference2(0, DEPTH), reference2(1, DEPTH));
    let mut resolve = vk::SubpassDescriptionDepthStencilResolve::default()
        .depth_resolve_mode(mode)
        .stencil_resolve_mode(if p.independent_resolve_none == vk::TRUE { vk::ResolveModeFlags::NONE } else { mode })
        .depth_stencil_resolve_attachment(&to);
    let subpass = vk::SubpassDescription2::default()
        .pipeline_bind_point(GRAPHICS)
        .depth_stencil_attachment(&from)
        .push_next(&mut resolve);
    let pass = pass2(&d, &attachments, subpass)?;
    let fbo = d.framebuffer(pass, &[fine.view, flat.view])?;
    let mut recipe = d.recipe(pass)?.tests_depth(vk::CompareOp::LESS);
    recipe.samples = recipe.samples.rasterization_samples(FOUR);
    recipe.blend.clear();
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(LEFT, 0.25, GREEN)])?;
    d.submit(|cmd| {
        d.begin_pass_on(cmd, pass, fbo, &[FAR, FAR]);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    let got = d.read_part(flat.image, DEPTH, 0, 0)?;
    let got = [got.at(3, 8), got.at(12, 8)].map(f32::from_ne_bytes);
    so(got == [0.25, 1.0], || format!("the depths are {got:?}, not 0.25 and 1"))
}

// ---- Drawing without render passes ----

fn color_attachment(view: vk::ImageView) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(GENERAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(clear_color(BLACK))
}

/// A recipe for these formats instead of a render pass. `next` has to live as long as it does.
unsafe fn recipe_for<'a>(d: &Dev, next: &'a vk::PipelineRenderingCreateInfo) -> Result<Recipe<'a>, String> {
    let mut recipe = d.recipe(vk::RenderPass::null())?;
    recipe.next = (next as *const vk::PipelineRenderingCreateInfo).cast();
    recipe.blend = vec![recipe.blend[0]; next.color_attachment_count as usize];
    Ok(recipe)
}

unsafe fn without_a_pass(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDynamicRenderingFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.dynamic_rendering, "dynamicRendering")?;
    let t = table!(d, khr::dynamic_rendering::DeviceFn);
    let (image, formats) = (d.color(FORMAT)?, [FORMAT]);
    let rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let pipe = d.pipeline(&recipe_for(&d, &rendering)?)?;
    let vertices = d.vertices(&[(LEFT, 0.5, GREEN)])?;
    let colors = [color_attachment(image.view)];
    let info = vk::RenderingInfo::default().render_area(area(ALL)).layer_count(1).color_attachments(&colors);
    d.submit(|cmd| {
        d.prepare(cmd, image.image, COLOR);
        (t.cmd_begin_rendering_khr)(cmd, &info);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        (t.cmd_end_rendering_khr)(cmd);
    })?;
    d.read(image.image)?.halves(GREEN, BLACK)
}

/// The second draw reads what the first one has left at the same pixel.
unsafe fn read_in_place(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default();
    let mut g = vk::PhysicalDeviceDynamicRenderingFeatures::default();
    let d = r.device(chain!(f, g))?;
    must(f.dynamic_rendering_local_read, "dynamicRenderingLocalRead")?;
    let t = table!(d, khr::dynamic_rendering::DeviceFn);
    let (first, second, formats) = (d.color(FORMAT)?, d.color(FORMAT)?, [FORMAT; 2]);
    let rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let mut write = recipe_for(&d, &rendering)?;
    write.blend[1].color_write_mask = vk::ColorComponentFlags::empty();
    let write = d.pipeline(&write)?;
    let set = d.set(&[&[Res::Input(first.view)]])?;
    let mut read = recipe_for(&d, &rendering)?;
    (read.stages[1].1, read.layout) = (spv!("local.frag"), set.layout);
    read.blend[0].color_write_mask = vk::ColorComponentFlags::empty();
    let read = d.pipeline(&read)?;
    let vertices = d.vertices(&[(LEFT, 0.5, GREEN), (ALL, 0.5, RED)])?;
    let colors = [color_attachment(first.view), color_attachment(second.view)];
    let info = vk::RenderingInfo::default().render_area(area(ALL)).layer_count(1).color_attachments(&colors);
    d.submit(|cmd| {
        d.prepare(cmd, first.image, COLOR);
        d.prepare(cmd, second.image, COLOR);
        (t.cmd_begin_rendering_khr)(cmd, &info);
        d.bind(cmd, write, vertices);
        d.rects(cmd, 0..1);
        let inside = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ)];
        let (from, to) = (vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::FRAGMENT_SHADER);
        d.cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::BY_REGION, &inside, &[], &[]);
        d.cmd_bind_pipeline(cmd, GRAPHICS, read);
        d.cmd_bind_descriptor_sets(cmd, GRAPHICS, set.layout, 0, &[set.set], &[]);
        d.rects(cmd, 1..2);
        (t.cmd_end_rendering_khr)(cmd);
    })?;
    // Green and blue change places on the way.
    d.read(second.image)?.halves(BLUE, BLACK)
}

/// The pipeline knows two pictures, and only the first one is there.
unsafe fn nothing_attached(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
    let mut g = vk::PhysicalDeviceDynamicRenderingFeatures::default();
    let d = r.device(chain!(f, g))?;
    must(f.dynamic_rendering_unused_attachments, "dynamicRenderingUnusedAttachments")?;
    let t = table!(d, khr::dynamic_rendering::DeviceFn);
    let (image, formats) = (d.color(FORMAT)?, [FORMAT; 2]);
    let rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let mut recipe = recipe_for(&d, &rendering)?;
    recipe.stages[1].1 = spv!("two.frag");
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(LEFT, 0.5, GREEN)])?;
    for colors in [
        vec![color_attachment(image.view), color_attachment(vk::ImageView::null())],
        vec![color_attachment(image.view)],
    ] {
        let info = vk::RenderingInfo::default().render_area(area(ALL)).layer_count(1).color_attachments(&colors);
        d.submit(|cmd| {
            d.prepare(cmd, image.image, COLOR);
            (t.cmd_begin_rendering_khr)(cmd, &info);
            d.bind(cmd, pipe, vertices);
            d.rects(cmd, 0..1);
            (t.cmd_end_rendering_khr)(cmd);
        })?;
        d.read(image.image)?.halves(GREEN, BLACK)?;
    }
    Ok(())
}

// ---- What happens to attachments ----

/// The first picture is there, but nobody loads, draws or stores it.
unsafe fn left_alone(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let images = [d.color(FORMAT)?, d.color(FORMAT)?];
    d.fill(images[0].image, &[(0, 0, extent(SIZE, SIZE), GREEN.repeat(PIXELS))])?;
    let mut attachments = [attachment(FORMAT, ONE); 2];
    (attachments[0].load_op, attachments[0].store_op) = (vk::AttachmentLoadOp::NONE_KHR, vk::AttachmentStoreOp::NONE);
    attachments[0].initial_layout = GENERAL;
    let references = [reference(0), reference(1)];
    let subpass = [vk::SubpassDescription::default().color_attachments(&references)];
    let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass);
    let pass = d.render_pass(&info)?;
    let fbo = d.framebuffer(pass, &images.map(|i| i.view))?;
    let mut recipe = d.recipe(pass)?;
    recipe.stages[1].1 = spv!("two.frag");
    recipe.blend.push(recipe.blend[0]);
    recipe.blend[0].color_write_mask = vk::ColorComponentFlags::empty();
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(LEFT, 0.5, BLUE)])?;
    d.submit(|cmd| {
        d.begin_pass_on(cmd, pass, fbo, &[clear_color(RED), clear_color(BLACK)]);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    d.read(images[1].image)?.halves(BLUE, BLACK)?;
    same(d.read(images[0].image)?.at(8, 8), GREEN)
}

/// Each pixel reads itself from the picture that it is drawn into.
unsafe fn own_picture(r: &Rig, switched: bool) -> Outcome {
    let mut f = vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default();
    let mut g = vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::default();
    let d = if switched { r.device(chain!(f, g))? } else { r.device(chain!(f))? };
    must(f.attachment_feedback_loop_layout, "attachmentFeedbackLoopLayout")?;
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
    let image = d.image(&texture_info(FORMAT, SIZE, SIZE, usage), vk::ImageViewType::TYPE_2D, COLOR)?;
    d.fill(image.image, &[(0, 0, extent(SIZE, SIZE), [200, 100, 50, 255].repeat(PIXELS))])?;
    let looped = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
    let mut attachments = [attachment(FORMAT, ONE)];
    (attachments[0].load_op, attachments[0].initial_layout) = (vk::AttachmentLoadOp::LOAD, looped);
    let references = [vk::AttachmentReference { attachment: 0, layout: looped }];
    let subpass = [vk::SubpassDescription::default().color_attachments(&references)];
    let inside = [vk::SubpassDependency {
        src_subpass: 0,
        dst_subpass: 0,
        src_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        dst_stage_mask: vk::PipelineStageFlags::FRAGMENT_SHADER,
        src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        dst_access_mask: vk::AccessFlags::SHADER_READ,
        dependency_flags: vk::DependencyFlags::BY_REGION | vk::DependencyFlags::FEEDBACK_LOOP_EXT,
    }];
    let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass).dependencies(&inside);
    let pass = d.render_pass(&info)?;
    let fbo = d.framebuffer(pass, &[image.view])?;
    let set = d.set(&[&[Res::TextureIn(image.view, d.sampler(&nearest())?, looped)]])?;
    let mut recipe = d.recipe(pass)?;
    (recipe.stages[1].1, recipe.layout) = (spv!("feedback.frag"), set.layout);
    if switched {
        must(g.attachment_feedback_loop_dynamic_state, "attachmentFeedbackLoopDynamicState")?;
        recipe.dynamic.push(vk::DynamicState::ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT);
    } else {
        recipe.flags = vk::PipelineCreateFlags::COLOR_ATTACHMENT_FEEDBACK_LOOP_EXT;
    }
    let enable = match switched {
        true => Some(table!(d, ext::attachment_feedback_loop_dynamic_state::DeviceFn)),
        false => None,
    };
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(ALL, 0.5, GREEN)])?;
    d.submit(|cmd| {
        d.relayout(cmd, image.image, COLOR, GENERAL, looped);
        d.begin_pass(cmd, pass, fbo);
        d.bind(cmd, pipe, vertices);
        if let Some(t) = &enable {
            (t.cmd_set_attachment_feedback_loop_enable_ext)(cmd, COLOR);
        }
        d.cmd_bind_descriptor_sets(cmd, GRAPHICS, set.layout, 0, &[set.set], &[]);
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    same(d.read(image.image)?.at(8, 8), [100, 50, 25, 255])
}

/// Four samples while it is drawn, and one that is kept.
unsafe fn smooth_without_samples(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceMultisampledRenderToSingleSampledFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.multisampled_render_to_single_sampled, "multisampledRenderToSingleSampled")?;
    let mut info = texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::COLOR_ATTACHMENT);
    info.flags = vk::ImageCreateFlags::MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_EXT;
    let image = d.image(&info, vk::ImageViewType::TYPE_2D, COLOR)?;
    let mut samples = vk::MultisampledRenderToSingleSampledInfoEXT::default()
        .multisampled_render_to_single_sampled_enable(true)
        .rasterization_samples(FOUR);
    let color = [reference2(0, COLOR)];
    let mut subpass = vk::SubpassDescription2::default().pipeline_bind_point(GRAPHICS).color_attachments(&color);
    subpass.p_next = (&raw mut samples).cast();
    let pass = pass2(&d, &[attachment2(FORMAT, ONE)], subpass)?;
    let fbo = d.framebuffer(pass, &[image.view])?;
    let mut recipe = d.recipe(pass)?;
    recipe.samples = recipe.samples.rasterization_samples(FOUR);
    let pipe = d.pipeline(&recipe)?;
    let canvas = Canvas { color: image, depth: None, pass, fbo };
    d.picture(&canvas, pipe, &[(TO_THE_MIDDLE, 0.5, GREEN)], |cmd| d.rects(cmd, 0..1))?.smooth()
}

/// The general layout is as good as any other. Everything here relies on it,
/// so there is nothing to see but the promise.
unsafe fn one_layout(r: &Rig) -> Outcome {
    let mut f = Feature::<2>::new(1_000_527_000);
    let d = r.device(chain!(f))?;
    must(f.bits[0], "unifiedImageLayouts")?;
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    d.picture(&canvas, pipe, &[(LEFT, 0.5, GREEN)], |cmd| d.rects(cmd, 0..1))?.halves(GREEN, BLACK)
}

/// A color between two steps may become either of them, and nothing else.
unsafe fn dithered(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceLegacyDitheringFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.legacy_dithering, "legacyDithering")?;
    let image = d.color(FORMAT)?;
    let (attachments, references) = ([attachment(FORMAT, ONE)], [reference(0)]);
    let subpass = [vk::SubpassDescription::default()
        .flags(vk::SubpassDescriptionFlags::ENABLE_LEGACY_DITHERING_EXT)
        .color_attachments(&references)];
    let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass);
    let pass = d.render_pass(&info)?;
    let canvas = Canvas { color: image, depth: None, pass, fbo: d.framebuffer(pass, &[image.view])? };
    let pipe = d.pipeline(&d.recipe(pass)?)?;
    let mut vertices = corners(&(ALL, 0.5, GREEN));
    for v in &mut vertices {
        v[4..].fill(100.5 / 255.0);
    }
    let got = d.drawn(&canvas, pipe, d.filled(&vertices)?, |cmd| d.rects(cmd, 0..1))?;
    let wrong = got.0.iter().flatten().filter(|c| !(99..=102).contains(*c)).count();
    so(wrong == 0, || format!("{wrong} values are far from 100.5"))
}
