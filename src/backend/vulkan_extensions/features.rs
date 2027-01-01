//! The optional features of Vulkan 1.0.

use super::*;
use crate::backend::blocks;

pub(super) const CHECKS: &[Check] = &[
    ("robustBufferAccess", robust_buffers),
    ("fullDrawIndexUint32", large_indices),
    ("imageCubeArray", cube_array),
    ("independentBlend", blend_for_each),
    ("sampleRateShading", number_of_a_sample),
    ("dualSrcBlend", two_sources),
    ("logicOp", exclusive_or),
    ("multiDrawIndirect", several_from_a_buffer),
    ("drawIndirectFirstInstance", third_instance_from_a_buffer),
    ("depthClamp", beyond_the_far_plane),
    ("depthBiasClamp", limited_bias),
    ("fillModeNonSolid", outlines),
    ("depthBounds", depth_bounds),
    ("wideLines", wide_line),
    ("largePoints", large_point),
    ("alphaToOne", alpha_to_one),
    ("samplerAnisotropy", anisotropic),
    ("textureCompressionETC2", etc2),
    ("textureCompressionASTC_LDR", astc),
    ("textureCompressionBC", bc),
    ("occlusionQueryPrecise", counted_samples),
    ("vertexPipelineStoresAndAtomics", counted_vertices),
    ("fragmentStoresAndAtomics", counted_pixels),
    ("shaderImageGatherExtended", gathered),
    ("shaderStorageImageExtendedFormats", image_of_two_floats),
    ("shaderStorageImageReadWithoutFormat", read_any_format),
    ("shaderStorageImageWriteWithoutFormat", write_any_format),
    ("shaderUniformBufferArrayDynamicIndexing", chosen_uniform_buffer),
    ("shaderSampledImageArrayDynamicIndexing", chosen_texture),
    ("shaderStorageBufferArrayDynamicIndexing", chosen_storage_buffer),
    ("shaderStorageImageArrayDynamicIndexing", chosen_image),
    ("shaderClipDistance", clipped),
    ("shaderFloat64", doubles),
    ("shaderInt64", long_numbers),
    ("shaderInt16", short_numbers),
];

unsafe fn robust_buffers(r: &Rig) -> Outcome {
    behind_a_buffer(&r.device(&[])?, std::ptr::null())
}

/// Two buffers in the same memory. What is read and written behind the first
/// one must neither show nor change the second one.
pub(super) unsafe fn behind_a_buffer(d: &Dev, next: *const c_void) -> Outcome {
    let make = |size| {
        let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        let buffer = d.create_buffer(&info, None).told("vkCreateBuffer")?;
        d.later(move |d| d.destroy_buffer(buffer, None));
        Ok::<_, String>((buffer, d.get_buffer_memory_requirements(buffer)))
    };
    let ((first, mut need), (second, neighbor)) = (make(64)?, make(4096)?);
    let end = need.size.next_multiple_of(neighbor.alignment);
    need.size = end + neighbor.size;
    need.memory_type_bits &= neighbor.memory_type_bits;
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let memory = d.allocate(need, visible, std::ptr::null())?;
    d.bind_buffer_memory(first, memory, 0).told("vkBindBufferMemory")?;
    d.bind_buffer_memory(second, memory, end).told("vkBindBufferMemory")?;
    let address = d.map_memory(memory, 0, vk::WHOLE_SIZE, Default::default()).told("vkMapMemory")?.cast::<u8>();
    let all = Buffer { buffer: first, memory, address };
    all.write(0, &vec![7u32; end as usize / 4]);
    all.write(end as usize, &[1234u32; 1024]);
    let out = d.buffer(16)?;
    let set = d.set(&[&[Res::Storage(all)], &[Res::Storage(out)]])?;
    let pipe = d.compute_pipeline(spv!("robust.comp"), set.layout, Default::default(), next)?;
    d.dispatch(pipe, &set, &[end as u32 / 4])?;
    let got = out.numbers(2);
    so(got == [0, 7], || format!("{} of 16 reads show what lies behind the buffer", got[0]))?;
    let after = all.numbers(end as usize / 4 + 1024);
    so(after[end as usize / 4..].iter().all(|&v| v == 1234), || "writes change what lies behind the buffer".into())
}

/// Numbers that no float can hold. The offset takes them back to the first vertices.
unsafe fn large_indices(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let base = 0x0F00_0000u32;
    let indices = d.filled(&[0, 1, 2, 3, 4, 5].map(|i| base + i))?;
    d.picture(&canvas, pipe, &[(LEFT, 0.5, GREEN)], |cmd| {
        d.cmd_bind_index_buffer(cmd, indices.buffer, 0, vk::IndexType::UINT32);
        d.cmd_draw_indexed(cmd, 6, 1, 0, -(base as i32), 0);
    })?
    .halves(GREEN, BLACK)
}

/// The face at the bottom of the second cube.
unsafe fn cube_array(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let mut info = texture_info(FORMAT, 4, 4, vk::ImageUsageFlags::empty()).array_layers(12);
    info.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE;
    let image = d.image(&info, vk::ImageViewType::CUBE_ARRAY, COLOR)?;
    let layers: Vec<_> =
        (0..12).map(|i| (0, i, extent(4, 4), [if i == 9 { GREEN } else { RED }; 16].concat())).collect();
    d.fill(image.image, &layers)?;
    let sampler = d.sampler(&nearest())?;
    same(d.shaded(spv!("cube_array.frag"), &[&[Res::Texture(image.view, sampler)]], &[])?.at(8, 8), GREEN)
}

unsafe fn blend_for_each(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let (pass, fbo, images) = d.two_pictures()?;
    let mut recipe = d.recipe(pass)?.blend_sum();
    recipe.stages[1].1 = spv!("two.frag");
    recipe.blend.push(vk::PipelineColorBlendAttachmentState {
        color_write_mask: vk::ColorComponentFlags::G,
        ..Default::default()
    });
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(ALL, 0.5, [102; 4])])?;
    d.submit(|cmd| {
        d.begin_pass_on(cmd, pass, fbo, &[clear_color([51; 4]); 2]);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    same(d.read(images[0].image)?.at(8, 8), [153; 4])?;
    same(d.read(images[1].image)?.at(8, 8), [51, 102, 51, 51])
}

/// Only one of the four samples is green.
unsafe fn number_of_a_sample(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas_with_samples()?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.samples = recipe.samples.rasterization_samples(FOUR).sample_shading_enable(true).min_sample_shading(1.0);
    recipe.stages[1].1 = spv!("sample.frag");
    let pipe = d.pipeline(&recipe)?;
    same(d.picture(&canvas, pipe, &[(ALL, 0.5, RED)], |cmd| d.rects(cmd, 0..1))?.at(8, 8), [0, 64, 0, 64])
}

/// The second color says how much of the picture stays.
unsafe fn two_sources(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?.blend_sum();
    recipe.blend[0].dst_color_blend_factor = vk::BlendFactor::SRC1_COLOR;
    recipe.blend[0].dst_alpha_blend_factor = vk::BlendFactor::SRC1_ALPHA;
    recipe.stages[1].1 = spv!("dual.frag");
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(ALL, 0.5, RED)])?;
    d.submit(|cmd| {
        d.begin_pass_on(cmd, canvas.pass, canvas.fbo, &[clear_color([102, 204, 255, 255])]);
        d.bind(cmd, pipe, vertices);
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    same(d.read(canvas.color.image)?.at(8, 8), [77, 51, 51, 255])
}

/// Rectangles on top of each other, for an exclusive or. Each of them needs
/// what the one below leaves behind, although it covers it, so a GPU must not
/// throw any of them away. One that does it has to be in time for it, so there
/// are many of them, for a shader that is slow. Together they are 0x0F on the
/// left and 0xF0 on the right.
pub(super) fn layers_to_combine() -> Vec<Rect> {
    let all = (1..16).map(|i| (ALL, 0.5, [i * 0x11; 4]));
    [(ALL, 0.5, [0xF0; 4])].into_iter().chain(all).chain([(LEFT, 0.5, [0xFF; 4])]).collect()
}

/// For the same reason this asks for the picture many times, and looks at every pixel.
pub(super) fn combined(picture: impl Fn() -> Result<Picture, String>, left: [u8; 4], right: [u8; 4]) -> Outcome {
    const TIMES: usize = 16;
    let wrong: Vec<_> =
        (0..TIMES).filter_map(|_| picture().and_then(|p| p.halves_everywhere(left, right)).err()).collect();
    so(wrong.is_empty(), || format!("{} of {TIMES} pictures are wrong: {}", wrong.len(), wrong[0]))
}

unsafe fn exclusive_or(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.logic = Some(vk::LogicOp::XOR);
    recipe.stages[1].1 = spv!("slow.frag");
    let pipe = d.pipeline(&recipe)?;
    let rects = layers_to_combine();
    combined(|| d.picture(&canvas, pipe, &rects, |cmd| d.rects(cmd, 0..rects.len() as u32)), [0x0F; 4], [0xF0; 4])
}

unsafe fn several_from_a_buffer(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let draws = d.filled(&[6u32, 1, 0, 0, 77, 6, 1, 6, 0, 77])?;
    let rects = [(LEFT, 0.5, GREEN), (RIGHT, 0.5, BLUE)];
    d.picture(&canvas, pipe, &rects, |cmd| d.cmd_draw_indirect(cmd, draws.buffer, 0, 2, 20))?.halves(GREEN, BLUE)
}

/// The same place for every vertex buffer, and a color for each instance.
pub(super) fn color_for_each_instance(recipe: &mut Recipe) {
    recipe.bindings.push(vk::VertexInputBindingDescription {
        binding: 1,
        stride: 16,
        input_rate: vk::VertexInputRate::INSTANCE,
    });
    (recipe.attributes[1].binding, recipe.attributes[1].offset) = (1, 0);
}

pub(super) fn as_floats(colors: &[[u8; 4]]) -> Vec<[f32; 4]> {
    colors.iter().map(|c| c.map(|c| f32::from(c) / 255.0)).collect()
}

unsafe fn third_instance_from_a_buffer(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    color_for_each_instance(&mut recipe);
    let pipe = d.pipeline(&recipe)?;
    let colors = d.filled(&as_floats(&[RED, RED, GREEN, RED]))?;
    let draw = d.filled(&[6u32, 1, 0, 2])?;
    let got = d.picture(&canvas, pipe, &[(LEFT, 0.5, BLUE)], |cmd| {
        d.cmd_bind_vertex_buffers(cmd, 1, &[colors.buffer], &[0]);
        d.cmd_draw_indirect(cmd, draw.buffer, 0, 1, 16);
    })?;
    got.halves(GREEN, BLACK)
}

unsafe fn beyond_the_far_plane(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    for (clamp, want) in [(false, BLACK), (true, GREEN)] {
        let mut recipe = d.recipe(canvas.pass)?;
        recipe.raster = recipe.raster.depth_clamp_enable(clamp);
        let pipe = d.pipeline(&recipe)?;
        d.picture(&canvas, pipe, &[(LEFT, 1.5, GREEN)], |cmd| d.rects(cmd, 0..1))?.halves(want, BLACK)?;
    }
    Ok(())
}

/// A bias that is large enough to come to the front, but has a limit.
unsafe fn limited_bias(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(Some(vk::Format::D16_UNORM))?;
    let plain = d.pipeline(&d.recipe(canvas.pass)?.tests_depth(vk::CompareOp::LESS))?;
    for (limit, want) in [(0.0, GREEN), (-0.001, RED)] {
        let mut recipe = d.recipe(canvas.pass)?.tests_depth(vk::CompareOp::LESS);
        recipe.raster =
            recipe.raster.depth_bias_enable(true).depth_bias_constant_factor(-10_000.0).depth_bias_clamp(limit);
        let biased = d.pipeline(&recipe)?;
        let got = d.picture(&canvas, plain, &[(ALL, 0.5, RED), (ALL, 0.55, GREEN)], |cmd| {
            d.rects(cmd, 0..1);
            d.cmd_bind_pipeline(cmd, GRAPHICS, biased);
            d.rects(cmd, 1..2);
        })?;
        same(got.at(8, 8), want)?;
    }
    Ok(())
}

unsafe fn outlines(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.raster = recipe.raster.polygon_mode(vk::PolygonMode::LINE);
    let pipe = d.pipeline(&recipe)?;
    is_outline(&d.picture(&canvas, pipe, &[([1.0, 1.0, 15.0, 15.0], 0.5, GREEN)], |cmd| d.rects(cmd, 0..1))?)
}

/// Lines around two triangles of 14 pixels.
pub(super) fn is_outline(got: &Picture) -> Outcome {
    same(got.at(4, 4), BLACK)?;
    let lit = got.count(GREEN);
    so((40..=90).contains(&lit), || format!("{lit} pixels belong to the lines"))
}

unsafe fn depth_bounds(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(Some(vk::Format::D16_UNORM))?;
    for (bounds, want) in [([0.5, 1.0], GREEN), ([0.0, 0.5], BLACK)] {
        let mut recipe = d.recipe(canvas.pass)?;
        recipe.depth =
            recipe.depth.depth_bounds_test_enable(true).min_depth_bounds(bounds[0]).max_depth_bounds(bounds[1]);
        let pipe = d.pipeline(&recipe)?;
        same(d.picture(&canvas, pipe, &[(ALL, 0.5, GREEN)], |cmd| d.rects(cmd, 0..1))?.at(8, 8), want)?;
    }
    Ok(())
}

pub(super) fn vertex(x: f32, y: f32, color: [u8; 4]) -> Vertex {
    corners(&([x, y, x, y], 0.5, color))[0]
}

/// A line across the picture.
pub(super) fn across() -> [Vertex; 2] {
    [vertex(0.0, 8.5, GREEN), vertex(16.0, 8.5, GREEN)]
}

unsafe fn wide_line(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let width = r.limits.line_width_range[1].min(5.0).floor();
    so(width >= 2.0, || format!("lines have at most {} pixels", r.limits.line_width_range[1]))?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.topology = vk::PrimitiveTopology::LINE_LIST;
    recipe.raster = recipe.raster.line_width(width);
    let pipe = d.pipeline(&recipe)?;
    let got = d.drawn(&canvas, pipe, d.filled(&across())?, |cmd| d.cmd_draw(cmd, 2, 1, 0, 0))?;
    let rows = (0..SIZE).filter(|&y| got.at(8, y) == GREEN).count();
    so(rows == width as usize, || format!("the line has {rows} pixels, not {width}"))
}

unsafe fn large_point(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let side = r.limits.point_size_range[1].min(6.0);
    so(side >= 2.0, || format!("points have at most {side} pixels"))?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.topology = vk::PrimitiveTopology::POINT_LIST;
    recipe.stages[0].1 = spv!("point.vert");
    let pipe = d.pipeline(&recipe)?;
    let got = d.drawn(&canvas, pipe, d.filled(&[vertex(8.0, 8.0, GREEN)])?, |cmd| {
        d.push(cmd, recipe.layout, &[side.to_bits()]);
        d.cmd_draw(cmd, 1, 1, 0, 0);
    })?;
    let (got, want) = (got.count(GREEN), (side * side) as usize);
    so(got == want, || format!("the point has {got} pixels, not {want}"))
}

unsafe fn alpha_to_one(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.samples = recipe.samples.alpha_to_one_enable(true);
    let pipe = d.pipeline(&recipe)?;
    same(d.picture(&canvas, pipe, &[(ALL, 0.5, [0, 255, 0, 64])], |cmd| d.rects(cmd, 0..1))?.at(8, 8), GREEN)
}

/// A square texture with all its levels, each in one color.
pub(super) unsafe fn levels(d: &Dev, colors: &[[u8; 4]]) -> Result<Image, String> {
    let size = 1 << (colors.len() - 1);
    let info = texture_info(FORMAT, size, size, vk::ImageUsageFlags::empty()).mip_levels(colors.len() as u32);
    let image = d.image(&info, vk::ImageViewType::TYPE_2D, COLOR)?;
    let parts: Vec<_> = colors
        .iter()
        .enumerate()
        .map(|(level, color)| {
            let side = size >> level;
            (level as u32, 0, extent(side, side), color.repeat((side * side) as usize))
        })
        .collect();
    d.fill(image.image, &parts)?;
    Ok(image)
}

/// From pixel to pixel it is eight texels to the right and one down. Without
/// the feature such a pixel sees level 3. With enough samples it sees level 0.
unsafe fn anisotropic(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let limit = r.limits.max_sampler_anisotropy.min(8.0);
    let sharp = 3 - (limit as u32).max(1).ilog2() as usize;
    let mut colors = [BLUE; 8];
    (colors[sharp], colors[3]) = (GREEN, RED);
    let image = levels(&d, &colors)?;
    let linear = nearest().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR);
    for (on, want) in [(false, RED), (true, GREEN)] {
        let sampler = d.sampler(&linear.anisotropy_enable(on).max_anisotropy(limit))?;
        let got = d.shaded(spv!("steep.frag"), &[&[Res::Texture(image.view, sampler)]], &[])?;
        same(got.at(8, 8), want)?;
    }
    Ok(())
}

/// A texture of one block, which has one color on the left and one on the right.
pub(super) unsafe fn block(d: &Dev, format: vk::Format, data: &[u8], left: [u8; 4], right: [u8; 4]) -> Outcome {
    let image = d.texture(format, 4, 4, data)?;
    let sampler = d.sampler(&nearest())?;
    for (x, want) in [(0.25, left), (0.75, right)] {
        same(d.texel(image.view, sampler, [x, 0.5, 0.0])?, want)
            .map_err(|e| format!("format {}: {e}", format.as_raw()))?;
    }
    Ok(())
}

unsafe fn etc2(r: &Rig) -> Outcome {
    block(&r.device(&[])?, vk::Format::ETC2_R8G8B8_UNORM_BLOCK, &blocks::ETC1, RED, GREEN)
}

unsafe fn astc(r: &Rig) -> Outcome {
    let color = [51, 255, 102, 204];
    block(&r.device(&[])?, vk::Format::ASTC_4X4_UNORM_BLOCK, &blocks::astc_color(color), color, color)
}

unsafe fn bc(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    block(&d, vk::Format::BC1_RGBA_UNORM_BLOCK, &blocks::BC1, RED, GREEN)?;
    block(&d, vk::Format::BC2_UNORM_BLOCK, &blocks::bc2(), RED, [0, 255, 0, 136])?;
    block(&d, vk::Format::BC3_UNORM_BLOCK, &blocks::bc3(), RED, [0, 255, 0, 0])?;
    block(&d, vk::Format::BC4_UNORM_BLOCK, &blocks::one_channel(true), RED, [0, 0, 0, 255])?;
    block(&d, vk::Format::BC5_UNORM_BLOCK, &blocks::bc5(), RED, GREEN)?;
    block(&d, vk::Format::BC6H_UFLOAT_BLOCK, &blocks::bc6h(), RED, GREEN)?;
    block(&d, vk::Format::BC7_UNORM_BLOCK, &blocks::bc7(), RED, GREEN)
}

unsafe fn counted_samples(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let pool = d.query_pool(vk::QueryType::OCCLUSION, 1)?;
    let vertices = d.vertices(&[([2.0, 3.0, 9.0, 14.0], 0.5, GREEN)])?;
    d.submit(|cmd| {
        d.cmd_reset_query_pool(cmd, pool, 0, 1);
        d.begin_pass(cmd, canvas.pass, canvas.fbo);
        d.bind(cmd, pipe, vertices);
        d.cmd_begin_query(cmd, pool, 0, vk::QueryControlFlags::PRECISE);
        d.rects(cmd, 0..1);
        d.cmd_end_query(cmd, pool, 0);
        d.cmd_end_render_pass(cmd);
    })?;
    let mut count = [0u32];
    d.get_query_pool_results(pool, 0, &mut count, vk::QueryResultFlags::WAIT).told("vkGetQueryPoolResults")?;
    so(count == [77], || format!("{} samples, not 77", count[0]))
}

/// A shader that counts how often it runs for a rectangle that fills the picture.
unsafe fn counted(r: &Rig, stage: usize, code: &[u8]) -> Result<u32, String> {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let count = d.buffer(16)?;
    let set = d.set(&[&[Res::Storage(count)]])?;
    let mut recipe = d.recipe(canvas.pass)?;
    (recipe.stages[stage].1, recipe.layout) = (code, set.layout);
    let pipe = d.pipeline(&recipe)?;
    let got = d.picture(&canvas, pipe, &[(ALL, 0.5, GREEN)], |cmd| {
        d.cmd_bind_descriptor_sets(cmd, GRAPHICS, set.layout, 0, &[set.set], &[]);
        d.rects(cmd, 0..1);
    })?;
    same(got.at(8, 8), GREEN)?;
    Ok(count.numbers(1)[0])
}

unsafe fn counted_vertices(r: &Rig) -> Outcome {
    let got = counted(r, 0, spv!("count.vert"))?;
    so((6..=64).contains(&got), || format!("the shader ran {got} times for 6 vertices"))
}

unsafe fn counted_pixels(r: &Rig) -> Outcome {
    let got = counted(r, 1, spv!("count.frag"))?;
    so(got == PIXELS as u32, || format!("the shader ran {got} times for {PIXELS} pixels"))
}

/// The four texels around the middle, moved by as much as a number says.
unsafe fn gathered(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let data: Vec<u8> = (0..16).flat_map(|i| [i * 10, 0, 0, 255]).collect();
    let image = d.texture(FORMAT, 4, 4, &data)?;
    let sampler = d.sampler(&nearest())?;
    let got = d.shaded(spv!("gather.frag"), &[&[Res::Texture(image.view, sampler)]], &[1.0, 1.0])?;
    same(got.at(8, 8), [140, 150, 110, 100])
}

/// An image of the size of the picture that shaders can write.
pub(super) unsafe fn storage(d: &Dev, format: vk::Format) -> Result<Image, String> {
    let info = texture_info(format, SIZE, SIZE, vk::ImageUsageFlags::STORAGE);
    let image = d.image(&info, vk::ImageViewType::TYPE_2D, COLOR)?;
    d.submit(|cmd| d.prepare(cmd, image.image, COLOR))?;
    Ok(image)
}

unsafe fn image_of_two_floats(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let (image, out) = (storage(&d, vk::Format::R16G16_SFLOAT)?, d.buffer(16)?);
    d.compute(spv!("image_rg16f.comp"), &[&[Res::Image(image.view)], &[Res::Storage(out)]], &[])?;
    let got = out.floats(4);
    so(got == [0.5, -2.0, 0.0, 1.0], || format!("the texel has {got:?}, not [0.5, -2.0, 0.0, 1.0]"))
}

unsafe fn read_any_format(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let (image, out) = (storage(&d, FORMAT)?, d.buffer(16)?);
    d.fill(image.image, &[(0, 0, extent(SIZE, SIZE), [10, 20, 30, 40].repeat(PIXELS))])?;
    d.compute(spv!("image_read.comp"), &[&[Res::Image(image.view)], &[Res::Storage(out)]], &[])?;
    same_numbers(&out.numbers(4), &[10, 20, 30, 40])
}

unsafe fn write_any_format(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let image = storage(&d, FORMAT)?;
    d.compute(spv!("image_write.comp"), &[&[Res::Image(image.view)]], &[])?;
    let got = d.read(image.image)?;
    same(got.at(3, 8), GREEN)
}

/// Lets a shader take the third one of four, and looks at the number that it found there.
unsafe fn third(d: &Dev, code: &[u8], four: &[Res]) -> Outcome {
    let out = d.buffer(16)?;
    d.compute(code, &[four, &[Res::Storage(out)]], &[2])?;
    same_numbers(&out.numbers(1), &[30])
}

unsafe fn chosen_uniform_buffer(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let four = [10u32, 20, 30, 40].map(|v| d.filled(&[v]).map(Res::Uniform));
    third(&d, spv!("array_uniform.comp"), &four.into_iter().collect::<Result<Vec<_>, _>>()?)
}

unsafe fn chosen_storage_buffer(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let four = [10u32, 20, 30, 40].map(|v| d.filled(&[v]).map(Res::Storage));
    third(&d, spv!("array_storage.comp"), &four.into_iter().collect::<Result<Vec<_>, _>>()?)
}

unsafe fn chosen_texture(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let sampler = d.sampler(&nearest())?;
    let four = [10, 20, 30, 40].map(|v| d.texture(FORMAT, 1, 1, &[v; 4]).map(|i| Res::Texture(i.view, sampler)));
    third(&d, spv!("array_texture.comp"), &four.into_iter().collect::<Result<Vec<_>, _>>()?)
}

unsafe fn chosen_image(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let mut four = Vec::new();
    for v in [10, 20, 30, 40] {
        let image = storage(&d, FORMAT)?;
        d.fill(image.image, &[(0, 0, extent(SIZE, SIZE), vec![v; PIXELS * 4])])?;
        four.push(Res::Image(image.view));
    }
    third(&d, spv!("array_image.comp"), &four)
}

unsafe fn clipped(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.stages[0].1 = spv!("clip.vert");
    let pipe = d.pipeline(&recipe)?;
    d.picture(&canvas, pipe, &[(ALL, 0.5, GREEN)], |cmd| d.rects(cmd, 0..1))?.halves(GREEN, BLACK)
}

/// 1 plus a number that is too small for a float to notice.
unsafe fn doubles(r: &Rig) -> Outcome {
    let tiny = 1.0f32 / (1u64 << 40) as f32;
    let d = r.device(&[])?;
    same_numbers(&d.numbers(spv!("float64.comp"), &[tiny.to_bits()], 1)?, &[tiny.to_bits()])
}

/// Three times 0x1FFFFFFFF, and one more.
unsafe fn long_numbers(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    same_numbers(&d.numbers(spv!("int64.comp"), &[0xFFFF_FFFF, 1], 2)?, &[0xFFFF_FFFE, 5])
}

/// 30000 plus 10000 does not fit, and starts again from below.
unsafe fn short_numbers(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    same_numbers(&d.numbers(spv!("int16.comp"), &[30_000, 10_000], 1)?, &[-25_536i32 as u32])
}
