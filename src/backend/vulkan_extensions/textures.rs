//! Extensions that are about images, their formats and how they are read.

use super::features::{levels, storage};
use super::*;
use crate::backend::blocks;

pub(super) const CHECKS: &[Check] = &[
    ("VK_EXT_4444_formats", four_bits_each),
    ("VK_EXT_custom_border_color", |r| unsafe { border(r, false) }),
    ("VK_EXT_border_color_swizzle", |r| unsafe { border(r, true) }),
    ("VK_EXT_non_seamless_cube_map", cube_with_seams),
    ("VK_EXT_image_view_min_lod", not_below_a_level),
    ("VK_EXT_image_2d_view_of_3d", slice_as_a_picture),
    ("VK_EXT_image_sliced_view_of_3d", some_slices),
    ("VK_EXT_image_robustness", outside_of_an_image),
    ("VK_EXT_separate_stencil_usage", stencil_for_shaders),
    ("VK_KHR_image_format_list", one_of_two_formats),
    ("VK_KHR_sampler_mirror_clamp_to_edge", mirrored_once),
    ("VK_KHR_sampler_ycbcr_conversion", video_picture),
    ("VK_EXT_texture_compression_astc_hdr", bright_blocks),
    ("VK_EXT_texel_buffer_alignment", texels_from_the_middle),
    ("VK_EXT_host_image_copy", copies_without_the_gpu),
    ("VK_EXT_image_drm_format_modifier", named_layouts),
];

const SOME_COLOR: [u8; 4] = [51, 255, 102, 204];

fn fractions(color: [u8; 4]) -> vk::ClearColorValue {
    vk::ClearColorValue { float32: color.map(|c| f32::from(c) / 255.0) }
}

/// A view of a whole texture, except for what the caller changes.
fn view_of(image: vk::Image, format: vk::Format) -> vk::ImageViewCreateInfo<'static> {
    vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(whole(COLOR))
}

unsafe fn four_bits_each(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevice4444FormatsFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    let sampler = d.sampler(&nearest())?;
    let mut tried = 0;
    for (there, format, texel) in [
        (f.format_a4r4g4b4, vk::Format::A4R4G4B4_UNORM_PACK16, 0xC3F6u16),
        (f.format_a4b4g4r4, vk::Format::A4B4G4R4_UNORM_PACK16, 0xC6F3),
    ] {
        if there == vk::TRUE {
            tried += 1;
            let image = d.texture(format, 4, 4, &texel.to_ne_bytes().repeat(16))?;
            let got = d.texel(image.view, sampler, [0.5, 0.5, 0.0])?;
            same(got, SOME_COLOR).map_err(|e| format!("format {}: {e}", format.as_raw()))?;
        }
    }
    so(tried > 0, || "neither of its formats is there".into())
}

/// A color of its own around a red texture. With a swizzle it is turned like the texels.
unsafe fn border(r: &Rig, swizzled: bool) -> Outcome {
    let mut f = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
    let mut g = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
    let d = if swizzled { r.device(chain!(f, g))? } else { r.device(chain!(f))? };
    must(f.custom_border_colors, "customBorderColors")?;
    let image = d.texture(FORMAT, 4, 4, &RED.repeat(16))?;
    let mut view = view_of(image.image, FORMAT);
    let mut wish =
        vk::SamplerCustomBorderColorCreateInfoEXT::default().custom_border_color(fractions(SOME_COLOR)).format(FORMAT);
    let mut turned = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default();
    let (mut inside, mut outside) = (RED, SOME_COLOR);
    if swizzled {
        must(g.border_color_swizzle, "borderColorSwizzle")?;
        view.components.r = vk::ComponentSwizzle::G;
        view.components.g = vk::ComponentSwizzle::R;
        turned.components = view.components;
        inside.swap(0, 1);
        outside.swap(0, 1);
    }
    let edge = vk::SamplerAddressMode::CLAMP_TO_BORDER;
    let mut info = nearest()
        .address_mode_u(edge)
        .address_mode_v(edge)
        .border_color(vk::BorderColor::FLOAT_CUSTOM_EXT)
        .push_next(&mut wish);
    if swizzled && g.border_color_swizzle_from_image == vk::FALSE {
        info = info.push_next(&mut turned);
    }
    let (view, sampler) = (d.view(&view)?, d.sampler(&info)?);
    same(d.texel(view, sampler, [0.5, 0.5, 0.0])?, inside)?;
    same(d.texel(view, sampler, [-1.5, 0.5, 0.0])?, outside)
}

/// Close to an edge of the green face, a filter must not mix in the red one behind it.
unsafe fn cube_with_seams(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.non_seamless_cube_map, "nonSeamlessCubeMap")?;
    let mut info = texture_info(FORMAT, 4, 4, vk::ImageUsageFlags::empty()).array_layers(6);
    info.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE;
    let image = d.image(&info, vk::ImageViewType::CUBE, COLOR)?;
    let faces: Vec<_> = (0..6).map(|i| (0, i, extent(4, 4), if i == 0 { GREEN } else { RED }.repeat(16))).collect();
    d.fill(image.image, &faces)?;
    let linear = nearest().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR);
    for (flags, pure) in [(vk::SamplerCreateFlags::NON_SEAMLESS_CUBE_MAP_EXT, true), (Default::default(), false)] {
        let sampler = d.sampler(&linear.flags(flags))?;
        let got = d.shaded(spv!("cube.frag"), &[&[Res::Texture(image.view, sampler)]], &[1.0, 0.0, 0.98, 0.0])?;
        let got = got.at(8, 8);
        so((got[0] < 10) == pure, || format!("the edge shows {got:?}, with seams: {pure}"))?;
    }
    Ok(())
}

/// The view does not let anybody see its first two levels.
unsafe fn not_below_a_level(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.min_lod, "minLod")?;
    let image = levels(&d, &[RED, RED, GREEN, BLUE])?;
    let mut limit = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(2.0);
    let view = d.view(&view_of(image.image, FORMAT).push_next(&mut limit))?;
    let sampler = d.sampler(&nearest())?;
    for (level, want) in [(0.0, GREEN), (3.0, BLUE)] {
        same(d.texel(view, sampler, [0.5, 0.5, level])?, want)?;
    }
    Ok(())
}

/// An image with four slices that shaders can write, full of red.
unsafe fn volume(d: &Dev, flags: vk::ImageCreateFlags) -> Result<vk::Image, String> {
    let mut info = texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::STORAGE);
    (info.image_type, info.extent.depth, info.flags) = (vk::ImageType::TYPE_3D, 4, flags);
    let image = d.bare_image(&info)?;
    d.fill(image, &[(0, 0, info.extent, RED.repeat(PIXELS * 4))])?;
    Ok(image)
}

/// The third of four slices is green at one place, and the others are red.
unsafe fn third_slice(d: &Dev, image: vk::Image) -> Outcome {
    let to = d.buffer((PIXELS * 16) as u64)?;
    let region = vk::BufferImageCopy {
        image_subresource: layer(COLOR, 0, 0),
        image_extent: vk::Extent3D { depth: 4, ..extent(SIZE, SIZE) },
        ..Default::default()
    };
    d.submit(|cmd| {
        d.barrier(cmd);
        d.cmd_copy_image_to_buffer(cmd, image, GENERAL, to.buffer, &[region]);
    })?;
    let all = to.numbers(PIXELS * 4);
    for slice in 0..4 {
        let got = all[slice * PIXELS + 8 * SIZE as usize + 3].to_ne_bytes();
        same(got, if slice == 2 { GREEN } else { RED }).map_err(|e| format!("slice {slice}: {e}"))?;
    }
    Ok(())
}

/// One slice is like an image of its own, for shaders that write and for those that read.
unsafe fn slice_as_a_picture(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.image2_d_view_of3_d, "image2DViewOf3D")?;
    let flags = vk::ImageCreateFlags::TYPE_2D_VIEW_COMPATIBLE_EXT | vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    let image = volume(&d, flags)?;
    let mut view = view_of(image, FORMAT);
    (view.subresource_range.base_array_layer, view.subresource_range.layer_count) = (2, 1);
    let view = d.view(&view)?;
    d.compute(spv!("image_rgba8.comp"), &[&[Res::Image(view)]], &[])?;
    third_slice(&d, image)?;
    if f.sampler2_d_view_of3_d == vk::TRUE {
        let got = d.texel(view, d.sampler(&nearest())?, [3.5 / 16.0, 8.5 / 16.0, 0.0])?;
        same(got, GREEN).map_err(|e| format!("as a texture, {e}"))?;
    }
    Ok(())
}

/// What a shader takes for the first slice is the third one.
unsafe fn some_slices(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.image_sliced_view_of3_d, "imageSlicedViewOf3D")?;
    let image = volume(&d, Default::default())?;
    let mut slices = vk::ImageViewSlicedCreateInfoEXT::default().slice_offset(2).slice_count(2);
    let mut view = view_of(image, FORMAT).view_type(vk::ImageViewType::TYPE_3D).push_next(&mut slices);
    view.subresource_range.layer_count = 1;
    let (view, out) = (d.view(&view)?, d.buffer(16)?);
    d.compute(spv!("slice.comp"), &[&[Res::Image(view)], &[Res::Storage(out)]], &[])?;
    same_numbers(&out.numbers(3), &[SIZE, SIZE, 2])?;
    third_slice(&d, image)
}

/// Texels that do not exist are empty, and nobody can write them.
unsafe fn outside_of_an_image(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceImageRobustnessFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.robust_image_access, "robustImageAccess")?;
    let (image, out) = (storage(&d, FORMAT)?, d.buffer(16)?);
    let texel = [10, 20, 30, 40];
    d.fill(image.image, &[(0, 0, extent(SIZE, SIZE), texel.repeat(PIXELS))])?;
    d.compute(spv!("outside.comp"), &[&[Res::Image(image.view)], &[Res::Storage(out)]], &[])?;
    let got = out.numbers(2);
    so(got == [0, 1], || format!("{} of 16 texels outside are not empty", got[0]))?;
    let same_still = d.read(image.image)?.0.iter().filter(|&&p| p == texel).count();
    so(same_still == PIXELS, || format!("writing outside changes {} texels", PIXELS - same_still))
}

/// Shaders may read the stencil, and only that.
unsafe fn stencil_for_shaders(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let format = passes::depth_stencil_format(&d);
    let (attachment_usage, sampled) = (vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageUsageFlags::SAMPLED);
    let mut stencil = vk::ImageStencilUsageCreateInfo::default().stencil_usage(attachment_usage | sampled);
    let info = vk::ImageCreateInfo { usage: attachment_usage, ..texture_info(format, SIZE, SIZE, attachment_usage) };
    let image = d.image(&info.push_next(&mut stencil), vk::ImageViewType::TYPE_2D, aspects(format))?;
    let (attachments, depth) = ([attachment(format, ONE)], reference(0));
    let subpass = [vk::SubpassDescription::default().depth_stencil_attachment(&depth)];
    let pass = d.render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass))?;
    let fbo = d.framebuffer(pass, &[image.view])?;
    let clear = [vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.5, stencil: 77 } }];
    d.submit(|cmd| {
        d.begin_pass_on(cmd, pass, fbo, &clear);
        d.cmd_end_render_pass(cmd);
    })?;
    let view = view_of(image.image, format).subresource_range(whole(vk::ImageAspectFlags::STENCIL));
    let (view, sampler, out) = (d.view(&view)?, d.sampler(&nearest())?, d.buffer(16)?);
    d.compute(spv!("raw.comp"), &[&[Res::Texture(view, sampler)], &[Res::Storage(out)]], &[])?;
    same_numbers(&out.numbers(1), &[77])
}

/// The same bytes with and without a curve. The image says that there will be no other formats.
unsafe fn one_of_two_formats(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let formats = [FORMAT, vk::Format::R8G8B8A8_SRGB];
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    let mut info = texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::empty()).push_next(&mut list);
    info.flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
    let (image, sampler) = (d.bare_image(&info)?, d.sampler(&nearest())?);
    d.fill(image, &[(0, 0, extent(SIZE, SIZE), [188, 0, 255, 255].repeat(PIXELS))])?;
    for (format, want) in formats.into_iter().zip([[188, 0, 255, 255], [128, 0, 255, 255]]) {
        same(d.texel(d.view(&view_of(image, format))?, sampler, [0.5, 0.5, 0.0])?, want)?;
    }
    Ok(())
}

/// Four columns, which are seen once more on the other side of zero.
unsafe fn mirrored_once(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let image = d.texture(FORMAT, 4, 4, &[RED, GREEN, BLUE, SOME_COLOR].concat().repeat(4))?;
    let sampler = d.sampler(&nearest().address_mode_u(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE))?;
    for (u, want) in [(-0.375, GREEN), (0.375, GREEN), (-0.1, RED), (-2.5, SOME_COLOR), (2.5, SOME_COLOR)] {
        same(d.texel(image.view, sampler, [u, 0.5, 0.0])?, want).map_err(|e| format!("at {u}: {e}"))?;
    }
    Ok(())
}

/// Brightness in one plane and colors in another one, as a decoder writes them.
unsafe fn video_picture(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.sampler_ycbcr_conversion, "samplerYcbcrConversion")?;
    let t = table!(d, khr::sampler_ycbcr_conversion::DeviceFn);
    let format = vk::Format::G8_B8R8_2PLANE_420_UNORM;
    let can = r.instance.get_physical_device_format_properties(r.physical, format).optimal_tiling_features;
    let center = vk::FormatFeatureFlags::MIDPOINT_CHROMA_SAMPLES;
    let needed = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST;
    so(can.contains(needed) && can.intersects(center | vk::FormatFeatureFlags::COSITED_CHROMA_SAMPLES), || {
        format!("format {} can only do 0x{:x}", format.as_raw(), can.as_raw())
    })?;
    let place = if can.contains(center) { vk::ChromaLocation::MIDPOINT } else { vk::ChromaLocation::COSITED_EVEN };
    let info = vk::SamplerYcbcrConversionCreateInfo::default()
        .format(format)
        .ycbcr_model(vk::SamplerYcbcrModelConversion::YCBCR_601)
        .ycbcr_range(vk::SamplerYcbcrRange::ITU_FULL)
        .x_chroma_offset(place)
        .y_chroma_offset(place)
        .chroma_filter(vk::Filter::NEAREST);
    let (device, mut conversion) = (d.device.handle(), vk::SamplerYcbcrConversion::null());
    (t.create_sampler_ycbcr_conversion_khr)(device, &info, std::ptr::null(), &mut conversion)
        .result()
        .told("vkCreateSamplerYcbcrConversionKHR")?;
    let destroy = t.destroy_sampler_ycbcr_conversion_khr;
    d.later(move |_| destroy(device, conversion, std::ptr::null()));
    let mut info = texture_info(format, SIZE, SIZE, vk::ImageUsageFlags::empty());
    info.usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let image = d.bare_image(&info)?;
    let (y, cb, cr) = (128u8, 90u8, 190u8);
    let data = d.filled(&[vec![y; PIXELS], [cb, cr].repeat(PIXELS / 4)].concat())?;
    let plane = |aspect, offset, side| vk::BufferImageCopy {
        buffer_offset: offset,
        image_subresource: layer(aspect, 0, 0),
        image_extent: extent(side, side),
        ..Default::default()
    };
    let planes =
        [plane(vk::ImageAspectFlags::PLANE_0, 0, SIZE), plane(vk::ImageAspectFlags::PLANE_1, PIXELS as u64, SIZE / 2)];
    d.submit(|cmd| {
        d.prepare(cmd, image, COLOR);
        d.cmd_copy_buffer_to_image(cmd, data.buffer, image, GENERAL, &planes);
    })?;
    let (mut first, mut second) = (
        vk::SamplerYcbcrConversionInfo::default().conversion(conversion),
        vk::SamplerYcbcrConversionInfo::default().conversion(conversion),
    );
    let view = d.view(&view_of(image, format).push_next(&mut first))?;
    let sampler = d.sampler(&nearest().max_lod(0.0).push_next(&mut second))?;
    let got = d.shaded(spv!("middle.frag"), &[&[Res::TextureWith(view, sampler)]], &[])?.at(8, 8);
    let [y, cb, cr] = [f32::from(y), f32::from(cb) - 127.5, f32::from(cr) - 127.5];
    let want = [y + 1.402 * cr, y - 0.344 * cb - 0.714 * cr, y + 1.772 * cb, 255.0];
    let near = got.iter().zip(want).all(|(&g, w)| (f32::from(g) - w).abs() < 6.0);
    so(near, || format!("the picture shows {got:?}, not {:?}", want.map(|w| w as u8)))
}

/// A block that is brighter than white.
unsafe fn bright_blocks(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceTextureCompressionASTCHDRFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.texture_compression_astc_hdr, "textureCompressionASTC_HDR")?;
    let want = [2.5, 0.25, 16.0, 1.0];
    let block = blocks::astc(true, want.map(blocks::half));
    let image = d.texture(vk::Format::ASTC_4X4_SFLOAT_BLOCK, 4, 4, &block)?;
    let (sampler, out) = (d.sampler(&nearest())?, d.buffer(16)?);
    d.compute(spv!("floats.comp"), &[&[Res::Texture(image.view, sampler)], &[Res::Storage(out)]], &[])?;
    let got = out.floats(4);
    so(got == want, || format!("the texel has {got:?}, not {want:?}"))
}

/// A view that begins as early as the driver allows, which is earlier than without the extension.
unsafe fn texels_from_the_middle(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.texel_buffer_alignment, "texelBufferAlignment")?;
    let mut p = vk::PhysicalDeviceTexelBufferAlignmentProperties::default();
    r.properties(chain!(p))?;
    let mut step = p.uniform_texel_buffer_offset_alignment_bytes;
    if p.uniform_texel_buffer_offset_single_texel_alignment == vk::TRUE {
        step = step.min(16);
    }
    so((1..=256).contains(&step) && step.is_power_of_two(), || format!("views start at multiples of {step}"))?;
    let step = step.next_multiple_of(4);
    let b = d.filled(&(0..256u32).collect::<Vec<_>>())?;
    for start in [step, step * 3] {
        let info = vk::BufferViewCreateInfo::default()
            .buffer(b.buffer)
            .format(vk::Format::R32G32B32A32_UINT)
            .offset(start)
            .range(64);
        let view = d.create_buffer_view(&info, None).told("vkCreateBufferView")?;
        d.later(move |d| d.destroy_buffer_view(view, None));
        let out = d.buffer(16)?;
        d.compute(spv!("texels.comp"), &[&[Res::Texels(view)], &[Res::Storage(out)]], &[])?;
        let first = start as u32 / 4 + 4;
        same_numbers(&out.numbers(4), &[first, first + 1, first + 2, first + 3])?;
    }
    Ok(())
}

/// The CPU writes an image, copies it to another one and reads that. The GPU sees the same.
unsafe fn copies_without_the_gpu(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.host_image_copy, "hostImageCopy")?;
    let t = table!(d, ext::host_image_copy::DeviceFn);
    let device = d.device.handle();
    let info = texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::HOST_TRANSFER_EXT);
    let images = [d.bare_image(&info)?, d.bare_image(&info)?];
    let changes = images.map(|image| {
        vk::HostImageLayoutTransitionInfoEXT::default().image(image).new_layout(GENERAL).subresource_range(whole(COLOR))
    });
    (t.transition_image_layout_ext)(device, 2, changes.as_ptr()).result().told("vkTransitionImageLayoutEXT")?;
    let from: Vec<[u8; 4]> = (0..PIXELS as u32).map(|i| [i as u8, 255 - i as u8, 77, 255]).collect();
    let region = [vk::MemoryToImageCopyEXT::default()
        .host_pointer(from.as_ptr().cast())
        .image_subresource(layer(COLOR, 0, 0))
        .image_extent(extent(SIZE, SIZE))];
    let info = vk::CopyMemoryToImageInfoEXT::default().dst_image(images[0]).dst_image_layout(GENERAL).regions(&region);
    (t.copy_memory_to_image_ext)(device, &info).result().told("vkCopyMemoryToImageEXT")?;
    let region = [vk::ImageCopy2::default()
        .src_subresource(layer(COLOR, 0, 0))
        .dst_subresource(layer(COLOR, 0, 0))
        .extent(extent(SIZE, SIZE))];
    let info = vk::CopyImageToImageInfoEXT::default()
        .src_image(images[0])
        .src_image_layout(GENERAL)
        .dst_image(images[1])
        .dst_image_layout(GENERAL)
        .regions(&region);
    (t.copy_image_to_image_ext)(device, &info).result().told("vkCopyImageToImageEXT")?;
    let mut to = vec![[0u8; 4]; PIXELS];
    let region = [vk::ImageToMemoryCopyEXT::default()
        .host_pointer(to.as_mut_ptr().cast())
        .image_subresource(layer(COLOR, 0, 0))
        .image_extent(extent(SIZE, SIZE))];
    let info = vk::CopyImageToMemoryInfoEXT::default().src_image(images[1]).src_image_layout(GENERAL).regions(&region);
    (t.copy_image_to_memory_ext)(device, &info).result().told("vkCopyImageToMemoryEXT")?;
    let right = (0..PIXELS).filter(|&i| std::hint::black_box(&to)[i] == from[i]).count();
    so(right == PIXELS, || format!("{right} of {PIXELS} pixels come back"))?;
    let right = d.read(images[0])?.0.iter().zip(&from).filter(|(a, b)| a == b).count();
    so(right == PIXELS, || format!("the GPU sees {right} of {PIXELS} pixels"))
}

/// An image whose layout has a name that other drivers know, and one in memory that comes from elsewhere.
unsafe fn named_layouts(r: &Rig) -> Outcome {
    let ask = table!(r, khr::get_physical_device_properties2::InstanceFn);
    let mut found = [vk::DrmFormatModifierPropertiesEXT::default(); 64];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
    (list.drm_format_modifier_count, list.p_drm_format_modifier_properties) = (64, found.as_mut_ptr());
    let mut about = vk::FormatProperties2::default();
    about.p_next = (&raw mut list).cast();
    (ask.get_physical_device_format_properties2_khr)(r.physical, FORMAT, &mut about);
    let needed = vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_SRC
        | vk::FormatFeatureFlags::TRANSFER_DST;
    let found: Vec<u64> = found[..list.drm_format_modifier_count.min(64) as usize]
        .iter()
        .filter(|m| m.drm_format_modifier_plane_count == 1 && m.drm_format_modifier_tiling_features.contains(needed))
        .map(|m| m.drm_format_modifier)
        .collect();
    so(!found.is_empty(), || "no layout has a name".into())?;
    let d = r.device(&[])?;
    let t = table!(d, ext::image_drm_format_modifier::DeviceFn);
    let sampler = d.sampler(&nearest())?;
    let tiling = vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
    for &name in &found {
        let names = [name];
        let mut wish = vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&names);
        let info = texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::empty()).tiling(tiling).push_next(&mut wish);
        let image = d.image(&info, vk::ImageViewType::TYPE_2D, COLOR).map_err(|e| format!("layout 0x{name:x}: {e}"))?;
        let mut got = vk::ImageDrmFormatModifierPropertiesEXT::default();
        (t.get_image_drm_format_modifier_properties_ext)(d.device.handle(), image.image, &mut got)
            .result()
            .told("vkGetImageDrmFormatModifierPropertiesEXT")?;
        so(got.drm_format_modifier == name, || format!("0x{:x} instead of 0x{name:x}", got.drm_format_modifier))?;
        d.fill(image.image, &[(0, 0, extent(SIZE, SIZE), GREEN.repeat(PIXELS))])?;
        same(d.texel(image.view, sampler, [0.5, 0.5, 0.0])?, GREEN).map_err(|e| format!("layout 0x{name:x}: {e}"))?;
    }
    #[cfg(target_os = "linux")]
    if found.contains(&0) && r.offers("VK_EXT_external_memory_dma_buf") {
        return picture_of_others(r);
    }
    Ok(())
}

/// A green picture, row by row, in memory that the system hands out.
#[cfg(target_os = "linux")]
unsafe fn picture_of_others(r: &Rig) -> Outcome {
    let Ok(picture) = crate::backend::outside::system_memory() else { return Ok(()) };
    let d = r.device_with(&["VK_EXT_external_memory_dma_buf"], &[], std::ptr::null_mut())?;
    let t = table!(d, khr::external_memory_fd::DeviceFn);
    let kind = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let size = libc::lseek(picture.fd, 0, libc::SEEK_END) as u64;
    let planes = [vk::SubresourceLayout {
        offset: picture.offset as u64,
        row_pitch: picture.stride as u64,
        ..Default::default()
    }];
    let mut layout = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(picture.modifier)
        .plane_layouts(&planes);
    let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(kind);
    let info = texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::empty())
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .push_next(&mut layout)
        .push_next(&mut external);
    let image = d.create_image(&info, None).told("vkCreateImage for memory of others")?;
    d.later(move |d| d.destroy_image(image, None));
    let mut can = vk::MemoryFdPropertiesKHR::default();
    (t.get_memory_fd_properties_khr)(d.device.handle(), kind, picture.fd, &mut can)
        .result()
        .told("vkGetMemoryFdPropertiesKHR")?;
    let mut need = d.get_image_memory_requirements(image);
    (need.size, need.memory_type_bits) = (size, need.memory_type_bits & can.memory_type_bits);
    let import = vk::ImportMemoryFdInfoKHR::default().handle_type(kind).fd(picture.fd);
    let memory = d.allocate(need, Default::default(), (&raw const import).cast())?;
    d.bind_image_memory(image, memory, 0).told("vkBindImageMemory")?;
    d.submit(|cmd| {
        // It comes from a device that Vulkan knows nothing about, with what it has.
        let change = vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(whole(COLOR))
            .old_layout(GENERAL)
            .new_layout(GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .dst_queue_family_index(r.family)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ);
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        d.cmd_pipeline_barrier(cmd, stage, stage, Default::default(), &[], &[], &[change]);
    })?;
    let view = d.view(&view_of(image, FORMAT))?;
    same(d.texel(view, d.sampler(&nearest())?, [0.5, 0.5, 0.0])?, GREEN).map_err(|e| format!("memory of others: {e}"))
}
