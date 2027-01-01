//! Extensions that are about pipelines: what they leave open, what they can
//! do, how they are made, and how they get to their resources.

use super::features::{
    across, as_floats, behind_a_buffer, color_for_each_instance, combined, is_outline, layers_to_combine, vertex,
};
use super::passes::depth_stencil_format;
use super::*;

pub(super) const CHECKS: &[Check] = &[
    ("VK_EXT_extended_dynamic_state", first_states),
    ("VK_EXT_extended_dynamic_state2", second_states),
    ("VK_EXT_extended_dynamic_state3", third_states),
    ("VK_EXT_vertex_input_dynamic_state", vertices_from_a_command),
    ("VK_EXT_color_write_enable", one_picture_of_two),
    ("VK_EXT_line_rasterization", |r| unsafe { lines(r, c"vkCmdSetLineStippleEXT") }),
    ("VK_KHR_line_rasterization", |r| unsafe { lines(r, c"vkCmdSetLineStippleKHR") }),
    ("VK_EXT_provoking_vertex", color_of_the_last),
    ("VK_EXT_primitive_topology_list_restart", list_that_restarts),
    ("VK_EXT_index_type_uint8", small_indices),
    ("VK_KHR_index_type_uint8", small_indices),
    ("VK_EXT_vertex_attribute_divisor", color_for_two_instances),
    ("VK_KHR_vertex_attribute_divisor", color_for_two_instances),
    ("VK_EXT_depth_clip_enable", not_clipped),
    ("VK_EXT_depth_clip_control", depth_from_below_zero),
    ("VK_EXT_depth_clamp_zero_one", depth_within_one),
    ("VK_KHR_depth_clamp_zero_one", depth_within_one),
    ("VK_EXT_depth_clamp_control", depth_within_limits),
    ("VK_EXT_depth_bias_control", bias_as_a_number),
    ("VK_EXT_pipeline_robustness", robust_pipeline),
    ("VK_KHR_push_descriptor", pushed_buffers),
    ("VK_KHR_descriptor_update_template", templates),
    ("VK_EXT_inline_uniform_block", numbers_in_the_set),
    ("VK_KHR_pipeline_library", from_parts),
    ("VK_EXT_graphics_pipeline_library", from_parts),
    ("VK_KHR_pipeline_binary", from_a_binary),
    ("VK_KHR_pipeline_executable_properties", parts_of_a_pipeline),
    ("VK_EXT_pipeline_creation_cache_control", only_from_the_cache),
    ("VK_EXT_pipeline_creation_feedback", time_to_make_it),
    ("VK_EXT_shader_module_identifier", fingerprints),
];

const NOTHING: *const c_void = std::ptr::null();

// ---- What a pipeline leaves open ----

/// Everything that the pipeline says is wrong, and all that the commands say is right.
unsafe fn first_states(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.extended_dynamic_state, "extendedDynamicState")?;
    let t = table!(d, ext::extended_dynamic_state::DeviceFn);
    let canvas = d.canvas(Some(depth_stencil_format(&d)))?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
    recipe.raster = recipe.raster.cull_mode(vk::CullModeFlags::FRONT_AND_BACK);
    recipe.dynamic = vec![
        vk::DynamicState::VIEWPORT_WITH_COUNT,
        vk::DynamicState::SCISSOR_WITH_COUNT,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
        vk::DynamicState::PRIMITIVE_TOPOLOGY,
        vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
        vk::DynamicState::DEPTH_TEST_ENABLE,
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::DEPTH_COMPARE_OP,
        vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::STENCIL_OP,
    ];
    let pipe = d.pipeline(&recipe)?;
    // Each corner has as much room as two.
    let rects = [(ALL, 0.5, RED), (LEFT, 0.3, GREEN), (RIGHT, 0.7, BLUE), (ALL, 0.1, BLUE), (ALL, 0.1, BLUE)];
    let wide: Vec<Vertex> = rects.iter().flat_map(corners).flat_map(|v| [v, [0.0; 8]]).collect();
    let (wide, stride) = (d.filled(&wide)?, 2 * size_of::<Vertex>() as u64);
    let (both, keep) = (vk::StencilFaceFlags::FRONT_AND_BACK, vk::StencilOp::KEEP);
    d.submit(|cmd| {
        d.begin_pass(cmd, canvas.pass, canvas.fbo);
        d.cmd_bind_pipeline(cmd, GRAPHICS, pipe);
        (t.cmd_set_viewport_with_count_ext)(cmd, 1, &viewport());
        (t.cmd_set_scissor_with_count_ext)(cmd, 1, &area(ALL));
        (t.cmd_set_cull_mode_ext)(cmd, vk::CullModeFlags::BACK);
        (t.cmd_set_front_face_ext)(cmd, vk::FrontFace::CLOCKWISE);
        (t.cmd_set_primitive_topology_ext)(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
        (t.cmd_bind_vertex_buffers2_ext)(cmd, 0, 1, &wide.buffer, &0, std::ptr::null(), &stride);
        (t.cmd_set_depth_test_enable_ext)(cmd, vk::TRUE);
        (t.cmd_set_depth_write_enable_ext)(cmd, vk::TRUE);
        (t.cmd_set_depth_compare_op_ext)(cmd, vk::CompareOp::LESS);
        (t.cmd_set_depth_bounds_test_enable_ext)(cmd, vk::FALSE);
        (t.cmd_set_stencil_test_enable_ext)(cmd, vk::FALSE);
        (t.cmd_set_stencil_op_ext)(cmd, both, keep, keep, keep, vk::CompareOp::NEVER);
        d.rects(cmd, 0..3);
        // One more that shows its back, and one that the stencil stops.
        (t.cmd_set_front_face_ext)(cmd, vk::FrontFace::COUNTER_CLOCKWISE);
        d.rects(cmd, 3..4);
        (t.cmd_set_cull_mode_ext)(cmd, vk::CullModeFlags::NONE);
        (t.cmd_set_stencil_test_enable_ext)(cmd, vk::TRUE);
        d.rects(cmd, 4..5);
        d.cmd_end_render_pass(cmd);
    })?;
    d.read(canvas.color.image)?.halves(GREEN, RED)
}

/// A bias that brings things to the front and a pipeline that draws nothing,
/// until the commands say otherwise.
unsafe fn second_states(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.extended_dynamic_state2, "extendedDynamicState2")?;
    let t = table!(d, ext::extended_dynamic_state2::DeviceFn);
    let canvas = d.canvas(Some(vk::Format::D16_UNORM))?;
    let mut recipe = d.recipe(canvas.pass)?.tests_depth(vk::CompareOp::LESS);
    recipe.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
    recipe.raster = recipe.raster.rasterizer_discard_enable(true).depth_bias_constant_factor(-10_000.0);
    recipe.dynamic.extend([
        vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
        vk::DynamicState::DEPTH_BIAS_ENABLE,
        vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
    ]);
    let pipe = d.pipeline(&recipe)?;
    let rects = [
        (ALL, 0.5, RED),
        ([0.0, 0.0, 4.0, 16.0], 0.55, GREEN),
        ([12.0, 0.0, 16.0, 16.0], 0.55, GREEN),
        ([4.0, 0.0, 12.0, 16.0], 0.55, BLUE),
        (ALL, 0.1, BLUE),
    ];
    // Strips of four corners, and a number that ends each of them.
    let strips: Vec<u32> = (0..5).flat_map(|i| [i * 6, i * 6 + 1, i * 6 + 2, i * 6 + 5, !0]).collect();
    let strips = d.filled(&strips)?;
    let got = d.picture(&canvas, pipe, &rects, |cmd| {
        d.cmd_bind_index_buffer(cmd, strips.buffer, 0, vk::IndexType::UINT32);
        (t.cmd_set_rasterizer_discard_enable_ext)(cmd, vk::FALSE);
        (t.cmd_set_primitive_restart_enable_ext)(cmd, vk::FALSE);
        (t.cmd_set_depth_bias_enable_ext)(cmd, vk::FALSE);
        d.cmd_draw_indexed(cmd, 4, 1, 0, 0, 0);
        d.cmd_draw_indexed(cmd, 4, 1, 15, 0, 0);
        (t.cmd_set_primitive_restart_enable_ext)(cmd, vk::TRUE);
        (t.cmd_set_depth_bias_enable_ext)(cmd, vk::TRUE);
        d.cmd_draw_indexed(cmd, 9, 1, 5, 0, 0);
        (t.cmd_set_rasterizer_discard_enable_ext)(cmd, vk::TRUE);
        d.cmd_draw_indexed(cmd, 4, 1, 20, 0, 0);
    })?;
    for (x, want) in [(1, GREEN), (6, RED), (9, RED), (14, GREEN)] {
        same(got.at(x, 8), want)?;
    }
    Ok(())
}

/// As many of the states as the driver has.
unsafe fn third_states(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let d = r.device(chain!(f))?;
    let t = table!(d, ext::extended_dynamic_state3::DeviceFn, some);
    let on = |bits: &[vk::Bool32]| bits.iter().all(|&b| b == vk::TRUE);
    let mut tried = 0;
    let canvas = d.canvas(None)?;
    if on(&[
        f.extended_dynamic_state3_color_blend_enable,
        f.extended_dynamic_state3_color_blend_equation,
        f.extended_dynamic_state3_color_write_mask,
    ]) {
        tried += 1;
        let mut recipe = d.recipe(canvas.pass)?;
        recipe.dynamic.extend([
            vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
            vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
            vk::DynamicState::COLOR_WRITE_MASK_EXT,
        ]);
        let pipe = d.pipeline(&recipe)?;
        let one = vk::BlendFactor::ONE;
        let sum = vk::ColorBlendEquationEXT::default()
            .src_color_blend_factor(one)
            .dst_color_blend_factor(one)
            .src_alpha_blend_factor(one)
            .dst_alpha_blend_factor(one);
        let got = d.picture(&canvas, pipe, &[(ALL, 0.5, [51; 4]), (ALL, 0.5, [102; 4])], |cmd| {
            (t.cmd_set_color_blend_enable_ext)(cmd, 0, 1, &vk::FALSE);
            (t.cmd_set_color_blend_equation_ext)(cmd, 0, 1, &sum);
            (t.cmd_set_color_write_mask_ext)(cmd, 0, 1, &vk::ColorComponentFlags::RGBA);
            d.rects(cmd, 0..1);
            (t.cmd_set_color_blend_enable_ext)(cmd, 0, 1, &vk::TRUE);
            (t.cmd_set_color_write_mask_ext)(cmd, 0, 1, &vk::ColorComponentFlags::G);
            d.rects(cmd, 1..2);
        })?;
        same(got.at(8, 8), [51, 153, 51, 51]).map_err(|e| format!("blending: {e}"))?;
    }
    if on(&[
        f.extended_dynamic_state3_rasterization_samples,
        f.extended_dynamic_state3_sample_mask,
        f.extended_dynamic_state3_alpha_to_coverage_enable,
    ]) {
        tried += 1;
        let fine = d.canvas_with_samples()?;
        let mut recipe = d.recipe(fine.pass)?;
        recipe.dynamic.extend([
            vk::DynamicState::RASTERIZATION_SAMPLES_EXT,
            vk::DynamicState::SAMPLE_MASK_EXT,
            vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT,
        ]);
        let pipe = d.pipeline(&recipe)?;
        let rects = [(LEFT, 0.5, GREEN), (RIGHT, 0.5, [0, 255, 0, 128])];
        let got = d.picture(&fine, pipe, &rects, |cmd| {
            (t.cmd_set_rasterization_samples_ext)(cmd, FOUR);
            (t.cmd_set_sample_mask_ext)(cmd, FOUR, &0b0011);
            (t.cmd_set_alpha_to_coverage_enable_ext)(cmd, vk::FALSE);
            d.rects(cmd, 0..1);
            (t.cmd_set_sample_mask_ext)(cmd, FOUR, &0b1111);
            (t.cmd_set_alpha_to_coverage_enable_ext)(cmd, vk::TRUE);
            d.rects(cmd, 1..2);
        })?;
        same(got.at(3, 8), [0, 128, 0, 128]).map_err(|e| format!("half of the samples: {e}"))?;
        let some: u32 = (8..16).map(|x| u32::from(got.at(x, 8)[1])).sum::<u32>() / 8;
        so((60..=195).contains(&some), || format!("an alpha of a half covers {some} of 255"))?;
    }
    if on(&[f.extended_dynamic_state3_logic_op_enable]) && r.offers("logicOp") {
        tried += 1;
        let mut recipe = d.recipe(canvas.pass)?;
        recipe.logic = Some(vk::LogicOp::XOR);
        recipe.stages[1].1 = spv!("slow.frag");
        recipe.dynamic.push(vk::DynamicState::LOGIC_OP_ENABLE_EXT);
        let pipe = d.pipeline(&recipe)?;
        let mut rects = layers_to_combine();
        let layers = rects.len() as u32;
        rects.push((RIGHT, 0.5, [0xFF; 4]));
        let picture = || {
            d.picture(&canvas, pipe, &rects, |cmd| {
                (t.cmd_set_logic_op_enable_ext)(cmd, vk::TRUE);
                d.rects(cmd, 0..layers);
                (t.cmd_set_logic_op_enable_ext)(cmd, vk::FALSE);
                d.rects(cmd, layers..layers + 1);
            })
        };
        combined(picture, [0x0F; 4], [0xFF; 4]).map_err(|e| format!("exclusive or: {e}"))?;
    }
    if on(&[f.extended_dynamic_state3_polygon_mode]) && r.offers("fillModeNonSolid") {
        tried += 1;
        let mut recipe = d.recipe(canvas.pass)?;
        recipe.dynamic.push(vk::DynamicState::POLYGON_MODE_EXT);
        let pipe = d.pipeline(&recipe)?;
        let got = d.picture(&canvas, pipe, &[([1.0, 1.0, 15.0, 15.0], 0.5, GREEN)], |cmd| {
            (t.cmd_set_polygon_mode_ext)(cmd, vk::PolygonMode::LINE);
            d.rects(cmd, 0..1);
        })?;
        is_outline(&got)?;
    }
    if on(&[f.extended_dynamic_state3_depth_clamp_enable]) && r.offers("depthClamp") {
        tried += 1;
        let mut recipe = d.recipe(canvas.pass)?;
        recipe.dynamic.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
        let pipe = d.pipeline(&recipe)?;
        let got = d.picture(&canvas, pipe, &[(LEFT, 1.5, GREEN), (RIGHT, 1.5, GREEN)], |cmd| {
            (t.cmd_set_depth_clamp_enable_ext)(cmd, vk::TRUE);
            d.rects(cmd, 0..1);
            (t.cmd_set_depth_clamp_enable_ext)(cmd, vk::FALSE);
            d.rects(cmd, 1..2);
        })?;
        got.halves(GREEN, BLACK).map_err(|e| format!("beyond the far plane: {e}"))?;
    }
    so(tried > 0, || "none of its states that can be tried is there".into())
}

/// The color comes first and the place behind it, which the pipeline has never heard of.
unsafe fn vertices_from_a_command(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.vertex_input_dynamic_state, "vertexInputDynamicState")?;
    let t = table!(d, ext::vertex_input_dynamic_state::DeviceFn);
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.bindings.clear();
    recipe.attributes.clear();
    recipe.dynamic.push(vk::DynamicState::VERTEX_INPUT_EXT);
    let pipe = d.pipeline(&recipe)?;
    let turned = corners(&(LEFT, 0.5, GREEN)).map(|v| [v[4], v[5], v[6], v[7], v[0], v[1], v[2], v[3]]);
    let binding = vk::VertexInputBindingDescription2EXT::default()
        .stride(size_of::<Vertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)
        .divisor(1);
    let attributes = [(0, 16), (1, 0)].map(|(location, offset)| {
        vk::VertexInputAttributeDescription2EXT::default()
            .location(location)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(offset)
    });
    let got = d.drawn(&canvas, pipe, d.filled(&turned)?, |cmd| {
        (t.cmd_set_vertex_input_ext)(cmd, 1, &binding, 2, attributes.as_ptr());
        d.rects(cmd, 0..1);
    })?;
    got.halves(GREEN, BLACK)
}

unsafe fn one_picture_of_two(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceColorWriteEnableFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.color_write_enable, "colorWriteEnable")?;
    let t = table!(d, ext::color_write_enable::DeviceFn);
    let (pass, fbo, images) = d.two_pictures()?;
    let mut recipe = d.recipe(pass)?;
    recipe.stages[1].1 = spv!("two.frag");
    recipe.blend.push(recipe.blend[0]);
    recipe.dynamic.push(vk::DynamicState::COLOR_WRITE_ENABLE_EXT);
    let pipe = d.pipeline(&recipe)?;
    let vertices = d.vertices(&[(ALL, 0.5, GREEN)])?;
    d.submit(|cmd| {
        d.begin_pass_on(cmd, pass, fbo, &[clear_color(RED); 2]);
        d.bind(cmd, pipe, vertices);
        (t.cmd_set_color_write_enable_ext)(cmd, 2, [vk::TRUE, vk::FALSE].as_ptr());
        d.rects(cmd, 0..1);
        d.cmd_end_render_pass(cmd);
    })?;
    same(d.read(images[0].image)?.at(8, 8), GREEN)?;
    same(d.read(images[1].image)?.at(8, 8), RED)
}

// ---- What a pipeline can do ----

/// A line across the picture, with gaps if there can be any, and one that
/// rises and has one pixel in each column.
unsafe fn lines(r: &Rig, command: &CStr) -> Outcome {
    let mut f = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default();
    let d = r.device(chain!(f))?;
    let set_stipple: vk::PFN_vkCmdSetLineStippleKHR = d.command(command)?;
    let modes = [
        (vk::LineRasterizationModeKHR::RECTANGULAR, f.rectangular_lines, f.stippled_rectangular_lines),
        (vk::LineRasterizationModeKHR::BRESENHAM, f.bresenham_lines, f.stippled_bresenham_lines),
        (vk::LineRasterizationModeKHR::RECTANGULAR_SMOOTH, f.smooth_lines, f.stippled_smooth_lines),
    ];
    so(modes.iter().any(|m| m.1 == vk::TRUE), || "none of its lines is there".into())?;
    let canvas = d.canvas(None)?;
    for (mode, _, gaps) in modes.into_iter().filter(|m| m.1 == vk::TRUE) {
        let name = format!("lines of kind {}", mode.as_raw());
        for gaps in [false, true].into_iter().take(1 + gaps as usize) {
            let line = vk::PipelineRasterizationLineStateCreateInfoKHR::default()
                .line_rasterization_mode(mode)
                .stippled_line_enable(gaps)
                .line_stipple_factor(1);
            let mut recipe = d.recipe(canvas.pass)?;
            recipe.topology = vk::PrimitiveTopology::LINE_LIST;
            recipe.raster.p_next = (&raw const line).cast();
            recipe.dynamic.push(vk::DynamicState::LINE_STIPPLE_KHR);
            let pipe = d.pipeline(&recipe)?;
            let got = d.drawn(&canvas, pipe, d.filled(&across())?, |cmd| {
                set_stipple(cmd, 1, 0x0F0F);
                d.cmd_draw(cmd, 2, 1, 0, 0);
            })?;
            for (x, lit) in [(1, true), (5, !gaps), (9, true), (13, !gaps)] {
                // Smooth lines may mix their color with what is there.
                let there = got.at(x, 8)[1] > 100;
                so(there == lit, || format!("{name}: pixel {x} shows {:?}, with gaps: {gaps}", got.at(x, 8)))?;
            }
        }
        if mode == vk::LineRasterizationModeKHR::BRESENHAM {
            let line = vk::PipelineRasterizationLineStateCreateInfoKHR::default().line_rasterization_mode(mode);
            let mut recipe = d.recipe(canvas.pass)?;
            recipe.topology = vk::PrimitiveTopology::LINE_LIST;
            recipe.raster.p_next = (&raw const line).cast();
            let pipe = d.pipeline(&recipe)?;
            let rising = [vertex(0.5, 12.25, GREEN), vertex(15.5, 5.25, GREEN)];
            let got = d.drawn(&canvas, pipe, d.filled(&rising)?, |cmd| d.cmd_draw(cmd, 2, 1, 0, 0))?;
            for x in 1..15 {
                let lit = (0..SIZE).filter(|&y| got.at(x, y) == GREEN).count();
                so(lit == 1, || format!("{name}: {lit} pixels in column {x}"))?;
            }
        }
    }
    Ok(())
}

/// A color for each corner, of which a triangle takes the first or the last one.
unsafe fn color_of_the_last(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.provoking_vertex_last, "provokingVertexLast")?;
    let canvas = d.canvas(None)?;
    let mut corners = corners(&(ALL, 0.5, RED));
    for (i, color) in [GREEN, BLUE].into_iter().enumerate() {
        for triangle in 0..2 {
            corners[triangle * 3 + 1 + i] =
                [&corners[triangle * 3 + 1 + i][..4], &as_floats(&[color])[0]].concat().try_into().unwrap();
        }
    }
    let corners = d.filled(&corners)?;
    for (mode, want) in
        [(vk::ProvokingVertexModeEXT::LAST_VERTEX, BLUE), (vk::ProvokingVertexModeEXT::FIRST_VERTEX, RED)]
    {
        let choice = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default().provoking_vertex_mode(mode);
        let mut recipe = d.recipe(canvas.pass)?;
        recipe.raster.p_next = (&raw const choice).cast();
        (recipe.stages[0].1, recipe.stages[1].1) = (spv!("flat.vert"), spv!("flat.frag"));
        let pipe = d.pipeline(&recipe)?;
        d.drawn(&canvas, pipe, corners, |cmd| d.rects(cmd, 0..1))?.halves(want, want)?;
    }
    Ok(())
}

/// Two corners without a third one are left out when a list starts again.
unsafe fn list_that_restarts(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.primitive_topology_list_restart, "primitiveTopologyListRestart")?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.restart = true;
    let pipe = d.pipeline(&recipe)?;
    let indices = d.filled(&[6u32, 7, !0, 0, 1, 2, 3, 4, 5])?;
    d.picture(&canvas, pipe, &[(LEFT, 0.5, GREEN), (ALL, 0.5, RED)], |cmd| {
        d.cmd_bind_index_buffer(cmd, indices.buffer, 0, vk::IndexType::UINT32);
        d.cmd_draw_indexed(cmd, 9, 1, 0, 0, 0);
    })?
    .halves(GREEN, BLACK)
}

/// The corners of a green rectangle come behind those of a red one.
unsafe fn small_indices(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default();
    let d = r.device(chain!(f))?;
    must(f.index_type_uint8, "indexTypeUint8")?;
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let indices = d.filled(&[99u8, 6, 7, 8, 9, 10, 11])?;
    d.picture(&canvas, pipe, &[(ALL, 0.5, RED), (LEFT, 0.5, GREEN)], |cmd| {
        d.cmd_bind_index_buffer(cmd, indices.buffer, 0, vk::IndexType::UINT8_KHR);
        d.cmd_draw_indexed(cmd, 6, 1, 1, 0, 0);
    })?
    .halves(GREEN, BLACK)
}

/// The third instance has the second color if two of them share one. If the
/// number is 0, all of them have the first one.
unsafe fn color_for_two_instances(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
    let d = r.device(chain!(f))?;
    must(f.vertex_attribute_instance_rate_divisor, "vertexAttributeInstanceRateDivisor")?;
    let canvas = d.canvas(None)?;
    let colors = d.filled(&as_floats(&[RED, GREEN, BLUE]))?;
    for (divisor, want) in [(2, GREEN), (1, BLUE), (0, RED)] {
        if divisor == 0 && f.vertex_attribute_instance_rate_zero_divisor == vk::FALSE {
            continue;
        }
        let divisors = [vk::VertexInputBindingDivisorDescriptionKHR { binding: 1, divisor }];
        let state = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default().vertex_binding_divisors(&divisors);
        let mut recipe = d.recipe(canvas.pass)?;
        color_for_each_instance(&mut recipe);
        recipe.vertex_next = (&raw const state).cast();
        let pipe = d.pipeline(&recipe)?;
        let got = d.picture(&canvas, pipe, &[(LEFT, 0.5, BLUE)], |cmd| {
            d.cmd_bind_vertex_buffers(cmd, 1, &[colors.buffer], &[0]);
            d.cmd_draw(cmd, 6, 3, 0, 0);
        })?;
        got.halves(want, BLACK).map_err(|e| format!("one color for {divisor}: {e}"))?;
    }
    Ok(())
}

// ---- Depth ----

/// What lies beyond the far plane is there, or is not, whatever happens to its depth.
unsafe fn not_clipped(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.depth_clip_enable, "depthClipEnable")?;
    let canvas = d.canvas(None)?;
    for (clip, want) in [(false, GREEN), (true, BLACK)] {
        let state = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default().depth_clip_enable(clip);
        let mut recipe = d.recipe(canvas.pass)?;
        // Without this state, clamping would say the opposite.
        recipe.raster = recipe.raster.depth_clamp_enable(clip && r.offers("depthClamp"));
        recipe.raster.p_next = (&raw const state).cast();
        let pipe = d.pipeline(&recipe)?;
        d.picture(&canvas, pipe, &[(LEFT, 1.5, GREEN)], |cmd| d.rects(cmd, 0..1))?.halves(want, BLACK)?;
    }
    Ok(())
}

const DEEP: vk::Format = vk::Format::D32_SFLOAT;

/// Draws a rectangle on each side and returns the depth that both have.
unsafe fn depths(d: &Dev, canvas: &Canvas, recipe: &Recipe, left: f32, right: f32) -> Result<[f32; 2], String> {
    let pipe = d.pipeline(recipe)?;
    let rects = [(LEFT, left, RED), (RIGHT, right, GREEN)];
    d.picture(canvas, pipe, &rects, |cmd| d.rects(cmd, 0..2))?;
    let depth = canvas.depth.ok_or("there is no depth")?;
    let got = d.read_part(depth.image, DEPTH, 0, 0)?;
    Ok([got.at(3, 8), got.at(12, 8)].map(f32::from_ne_bytes))
}

fn these_depths(got: [f32; 2], want: [f32; 2]) -> Outcome {
    let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-4);
    so(near, || format!("the depths are {got:?}, not {want:?}"))
}

/// Depth goes from -1 to 1, as in OpenGL.
unsafe fn depth_from_below_zero(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDepthClipControlFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.depth_clip_control, "depthClipControl")?;
    let canvas = d.canvas(Some(DEEP))?;
    let state = vk::PipelineViewportDepthClipControlCreateInfoEXT::default().negative_one_to_one(true);
    let mut recipe = d.recipe(canvas.pass)?.tests_depth(vk::CompareOp::ALWAYS);
    recipe.viewport_next = (&raw const state).cast();
    these_depths(depths(&d, &canvas, &recipe, -0.5, 0.5)?, [0.25, 0.75])
}

/// The shader writes 1.5 on the left and -0.5 on the right.
unsafe fn depth_within_one(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.depth_clamp_zero_one, "depthClampZeroOne")?;
    let canvas = d.canvas(Some(DEEP))?;
    let mut recipe = d.recipe(canvas.pass)?.tests_depth(vk::CompareOp::ALWAYS);
    recipe.stages[1].1 = spv!("deep.frag");
    these_depths(depths(&d, &canvas, &recipe, 0.5, 0.5)?, [1.0, 0.0])
}

unsafe fn depth_within_limits(r: &Rig) -> Outcome {
    #[repr(C)]
    struct Clamp {
        kind: i32,
        next: *const c_void,
        mode: i32,
        range: *const [f32; 2],
    }
    let mut f = Feature::<1>::new(1_000_582_000);
    let d = r.device(chain!(f))?;
    must(f.bits[0], "depthClampControl")?;
    must(u32::from(r.offers("depthClamp")), "depthClamp")?;
    let canvas = d.canvas(Some(DEEP))?;
    let limits = [0.25, 0.75];
    // VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT
    let state = Clamp { kind: 1_000_582_001, next: NOTHING, mode: 1, range: &limits };
    let mut recipe = d.recipe(canvas.pass)?.tests_depth(vk::CompareOp::ALWAYS);
    recipe.raster = recipe.raster.depth_clamp_enable(true);
    recipe.viewport_next = (&raw const state).cast();
    these_depths(depths(&d, &canvas, &recipe, 0.1, 0.9)?, limits)
}

/// A bias of -0.1 is as much as it says, whatever the depth is made of.
unsafe fn bias_as_a_number(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.depth_bias_control, "depthBiasControl")?;
    let t = table!(d, ext::depth_bias_control::DeviceFn);
    let (kind, bias) = match (f.float_representation, f.least_representable_value_force_unorm_representation) {
        (vk::TRUE, _) => (vk::DepthBiasRepresentationEXT::FLOAT, -0.1),
        (_, vk::TRUE) => (vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM, -6554.0),
        _ => (vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT, -6554.0),
    };
    let canvas = d.canvas(Some(vk::Format::D16_UNORM))?;
    let mut recipe = d.recipe(canvas.pass)?.tests_depth(vk::CompareOp::LESS);
    recipe.raster = recipe.raster.depth_bias_enable(true);
    recipe.dynamic.push(vk::DynamicState::DEPTH_BIAS);
    let pipe = d.pipeline(&recipe)?;
    let mut kind = vk::DepthBiasRepresentationInfoEXT::default().depth_bias_representation(kind);
    let bias = vk::DepthBiasInfoEXT::default().depth_bias_constant_factor(bias).push_next(&mut kind);
    let rects = [(ALL, 0.5, RED), (LEFT, 0.55, GREEN), (RIGHT, 0.65, GREEN)];
    let got = d.picture(&canvas, pipe, &rects, |cmd| {
        d.cmd_set_depth_bias(cmd, 0.0, 0.0, 0.0);
        d.rects(cmd, 0..1);
        (t.cmd_set_depth_bias2_ext)(cmd, &bias);
        d.rects(cmd, 1..3);
    })?;
    got.halves(GREEN, RED)
}

// ---- How it gets to its resources ----

/// Only this pipeline is careful, and the device is not.
unsafe fn robust_pipeline(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.pipeline_robustness, "pipelineRobustness")?;
    let careful = vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS;
    let state = vk::PipelineRobustnessCreateInfoEXT::default()
        .storage_buffers(careful)
        .uniform_buffers(careful)
        .vertex_inputs(careful);
    behind_a_buffer(&d, (&raw const state).cast())
}

const FOUR_NUMBERS: [u32; 4] = [11, 22, 33, 44];
const THREE_TIMES: [u32; 4] = [33, 66, 99, 132];

/// Two storage buffers, one to read and one to write.
fn two_buffers() -> [vk::DescriptorSetLayoutBinding<'static>; 2] {
    [0, 1].map(|binding| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::ALL)
    })
}

fn all_of(b: Buffer) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo { buffer: b.buffer, offset: 0, range: vk::WHOLE_SIZE }
}

/// Two dispatches in one list of commands, with other buffers for each of them and no sets.
unsafe fn pushed_buffers(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::push_descriptor::DeviceFn, some);
    let bindings = two_buffers();
    let info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
        .bindings(&bindings);
    let layout = d.pipeline_layout(&[d.set_layout(&info)?])?;
    let pipe = d.compute_pipeline(spv!("triple.comp"), layout, Default::default(), NOTHING)?;
    let buffers = [d.filled(&FOUR_NUMBERS)?, d.buffer(16)?, d.buffer(16)?];
    d.submit(|cmd| {
        d.cmd_bind_pipeline(cmd, COMPUTE, pipe);
        for pair in buffers.windows(2) {
            let (from, to) = ([all_of(pair[0])], [all_of(pair[1])]);
            let writes = [&from, &to].map(|b| {
                vk::WriteDescriptorSet::default().descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(b)
            });
            let writes = [writes[0], writes[1].dst_binding(1)];
            (t.cmd_push_descriptor_set_khr)(cmd, COMPUTE, layout, 0, 2, writes.as_ptr());
            d.cmd_dispatch(cmd, 1, 1, 1);
            d.barrier(cmd);
        }
    })?;
    same_numbers(&buffers[2].numbers(4), &THREE_TIMES.map(|v| v * 3))
}

/// One call fills a set from a structure of ours, in which the buffers lie far apart.
unsafe fn templates(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::descriptor_update_template::DeviceFn, some);
    let (from, to, other) = (d.filled(&FOUR_NUMBERS)?, d.buffer(16)?, d.buffer(16)?);
    let set = d.set(&[&[Res::Storage(other)], &[Res::Storage(other)]])?;
    let entries = [0, 1].map(|i| vk::DescriptorUpdateTemplateEntry {
        dst_binding: i,
        dst_array_element: 0,
        descriptor_count: 1,
        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
        offset: 8 + i as usize * 64,
        stride: 24,
    });
    let info = vk::DescriptorUpdateTemplateCreateInfo::default()
        .descriptor_update_entries(&entries)
        .template_type(vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET)
        .descriptor_set_layout(set.dsl);
    let (device, mut template) = (d.device.handle(), vk::DescriptorUpdateTemplate::null());
    (t.create_descriptor_update_template_khr)(device, &info, std::ptr::null(), &mut template)
        .result()
        .told("vkCreateDescriptorUpdateTemplateKHR")?;
    let mut ours = [0u64; 16];
    for (i, b) in [from, to].into_iter().enumerate() {
        ours.as_mut_ptr().add(1 + i * 8).cast::<vk::DescriptorBufferInfo>().write(all_of(b));
    }
    (t.update_descriptor_set_with_template_khr)(device, set.set, template, ours.as_ptr().cast());
    (t.destroy_descriptor_update_template_khr)(device, template, std::ptr::null());
    let pipe = d.compute_pipeline(spv!("triple.comp"), set.layout, Default::default(), NOTHING)?;
    d.dispatch(pipe, &set, &[])?;
    same_numbers(&to.numbers(4), &THREE_TIMES)
}

/// A uniform block that lies in the set itself.
unsafe fn numbers_in_the_set(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceInlineUniformBlockFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.inline_uniform_block, "inlineUniformBlock")?;
    let kind = vk::DescriptorType::INLINE_UNIFORM_BLOCK;
    let mut bindings = two_buffers();
    (bindings[0].descriptor_type, bindings[0].descriptor_count) = (kind, 16);
    let dsl = d.set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings))?;
    let sizes = [(kind, 16), (vk::DescriptorType::STORAGE_BUFFER, 1)]
        .map(|(ty, descriptor_count)| vk::DescriptorPoolSize { ty, descriptor_count });
    let mut blocks = vk::DescriptorPoolInlineUniformBlockCreateInfo::default().max_inline_uniform_block_bindings(1);
    let info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes).push_next(&mut blocks);
    let pool = d.create_descriptor_pool(&info, None).told("vkCreateDescriptorPool")?;
    d.later(move |d| d.destroy_descriptor_pool(pool, None));
    let sets = [dsl];
    let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets);
    let set = d.allocate_descriptor_sets(&info).told("vkAllocateDescriptorSets")?[0];
    let (out, data) = (d.buffer(16)?, FOUR_NUMBERS.map(u32::to_ne_bytes).concat());
    let mut block = vk::WriteDescriptorSetInlineUniformBlock::default().data(&data);
    let mut first = vk::WriteDescriptorSet::default().dst_set(set).descriptor_type(kind).push_next(&mut block);
    first.descriptor_count = 16;
    let buffer = [all_of(out)];
    let second = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(1)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buffer);
    d.update_descriptor_sets(&[first, second], &[]);
    let set = Set { dsl, layout: d.pipeline_layout(&sets)?, set };
    let pipe = d.compute_pipeline(spv!("block.comp"), set.layout, Default::default(), NOTHING)?;
    d.dispatch(pipe, &set, &[])?;
    same_numbers(&out.numbers(4), &FOUR_NUMBERS)
}

// ---- How it is made ----

/// Four parts that are made one by one, and then put together.
unsafe fn from_parts(r: &Rig) -> Outcome {
    if !r.offers("VK_EXT_graphics_pipeline_library") {
        return unknown("nothing here makes the parts that it would put together");
    }
    let mut f = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
    let d = r.device_with(&["VK_EXT_graphics_pipeline_library"], chain!(f), std::ptr::null_mut())?;
    must(f.graphics_pipeline_library, "graphicsPipelineLibrary")?;
    let canvas = d.canvas(None)?;
    let recipe = d.recipe(canvas.pass)?;
    let mut stages = Vec::new();
    for (stage, code) in &recipe.stages {
        let module = d.shader(code)?;
        stages.push(vk::PipelineShaderStageCreateInfo::default().stage(*stage).module(module).name(c"main"));
    }
    let input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&recipe.bindings)
        .vertex_attribute_descriptions(&recipe.attributes);
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(recipe.topology);
    let view = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&recipe.blend);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&recipe.dynamic);
    let empty = vk::GraphicsPipelineCreateInfo::default;
    let drawing = || empty().layout(recipe.layout).render_pass(recipe.pass);
    let parts = [
        (
            vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE,
            empty().vertex_input_state(&input).input_assembly_state(&assembly),
        ),
        (
            vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS,
            drawing()
                .stages(&stages[..1])
                .viewport_state(&view)
                .rasterization_state(&recipe.raster)
                .dynamic_state(&dynamic),
        ),
        (
            vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            drawing().stages(&stages[1..]).depth_stencil_state(&recipe.depth).multisample_state(&recipe.samples),
        ),
        (
            vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE,
            empty().render_pass(recipe.pass).color_blend_state(&blend).multisample_state(&recipe.samples),
        ),
    ];
    let make = |info: vk::GraphicsPipelineCreateInfo, what: &str| {
        let pipe = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
        let pipe = pipe.map_err(|(_, e)| e).told(what)?[0];
        d.later(move |d| d.destroy_pipeline(pipe, None));
        Ok::<_, String>(pipe)
    };
    let mut made = Vec::new();
    for (flags, info) in parts {
        let mut which = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(flags);
        let info = info.flags(vk::PipelineCreateFlags::LIBRARY_KHR).push_next(&mut which);
        made.push(make(info, &format!("part {} of a pipeline", flags.as_raw()))?);
    }
    let mut parts = vk::PipelineLibraryCreateInfoKHR::default().libraries(&made);
    let pipe = make(empty().layout(recipe.layout).push_next(&mut parts), "the parts together")?;
    d.picture(&canvas, pipe, &[(LEFT, 0.5, GREEN)], |cmd| d.rects(cmd, 0..1))?.halves(GREEN, BLACK)
}

/// A pipeline that is made of nothing but what another one was turned into.
unsafe fn from_a_binary(r: &Rig) -> Outcome {
    #[repr(C)]
    struct Key {
        kind: i32,
        next: *mut c_void,
        size: u32,
        key: [u8; 32],
    }
    #[repr(C)]
    struct Data {
        size: usize,
        data: *const u8,
    }
    #[repr(C)]
    struct KeysAndData {
        count: u32,
        keys: *const Key,
        data: *const Data,
    }
    #[repr(C)]
    struct CreateInfo {
        kind: i32,
        next: *const c_void,
        keys_and_data: *const KeysAndData,
        pipeline: vk::Pipeline,
        info: *const c_void,
    }
    /// The same layout for what comes out and for what goes into a pipeline.
    #[repr(C)]
    struct Binaries {
        kind: i32,
        next: *mut c_void,
        count: u32,
        list: *mut u64,
    }
    #[repr(C)]
    struct Which {
        kind: i32,
        next: *mut c_void,
        binary: u64,
    }
    type Create = unsafe extern "system" fn(vk::Device, *const CreateInfo, *const c_void, *mut Binaries) -> vk::Result;
    type Get = unsafe extern "system" fn(vk::Device, *const Which, *mut Key, *mut usize, *mut u8) -> vk::Result;
    type Destroy = unsafe extern "system" fn(vk::Device, u64, *const c_void);

    let mut f = Feature::<1>::new(1_000_483_000);
    let mut g = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    let d = r.device(chain!(f, g))?;
    must(f.bits[0], "pipelineBinaries")?;
    let (create, get, destroy): (Create, Get, Destroy) = (
        d.command(c"vkCreatePipelineBinariesKHR")?,
        d.command(c"vkGetPipelineBinaryDataKHR")?,
        d.command(c"vkDestroyPipelineBinaryKHR")?,
    );
    let (from, to) = (d.filled(&FOUR_NUMBERS)?, d.buffer(16)?);
    let set = d.set(&[&[Res::Storage(from)], &[Res::Storage(to)]])?;
    // VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR
    let flags = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(1 << 31));
    let first = d.compute_pipeline(spv!("triple.comp"), set.layout, Default::default(), (&raw const flags).cast())?;
    let device = d.device.handle();
    let binaries = |from: &CreateInfo| -> Result<Vec<u64>, String> {
        let mut out =
            Binaries { kind: 1_000_483_009, next: std::ptr::null_mut(), count: 0, list: std::ptr::null_mut() };
        create(device, from, NOTHING, &mut out).result().told("vkCreatePipelineBinariesKHR")?;
        let mut list = vec![0; out.count as usize];
        out.list = list.as_mut_ptr();
        create(device, from, NOTHING, &mut out).result().told("vkCreatePipelineBinariesKHR")?;
        for &binary in &list {
            d.later(move |_| destroy(device, binary, NOTHING));
        }
        Ok(list)
    };
    let (none, kind) = (std::ptr::null(), 1_000_483_001);
    let made = binaries(&CreateInfo { kind, next: NOTHING, keys_and_data: none, pipeline: first, info: NOTHING })?;
    so(!made.is_empty(), || "the pipeline has no binaries".into())?;
    let (mut keys, mut data) = (Vec::new(), Vec::new());
    for binary in made {
        let which = Which { kind: 1_000_483_006, next: std::ptr::null_mut(), binary };
        let mut key = Key { kind: 1_000_483_003, next: std::ptr::null_mut(), size: 0, key: [0; 32] };
        let mut size = 0;
        get(device, &which, &mut key, &mut size, std::ptr::null_mut()).result().told("vkGetPipelineBinaryDataKHR")?;
        let mut bytes = vec![0u8; size];
        get(device, &which, &mut key, &mut size, bytes.as_mut_ptr()).result().told("vkGetPipelineBinaryDataKHR")?;
        keys.push(key);
        data.push(bytes);
    }
    let parts: Vec<Data> = data.iter().map(|b| Data { size: b.len(), data: b.as_ptr() }).collect();
    let all = KeysAndData { count: keys.len() as u32, keys: keys.as_ptr(), data: parts.as_ptr() };
    let pipeline = vk::Pipeline::null();
    let mut again = binaries(&CreateInfo { kind, next: NOTHING, keys_and_data: &all, pipeline, info: NOTHING })?;
    let info = Binaries {
        kind: 1_000_483_002,
        next: std::ptr::null_mut(),
        count: again.len() as u32,
        list: again.as_mut_ptr(),
    };
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).name(c"main");
    let mut whole = vk::ComputePipelineCreateInfo::default().stage(stage).layout(set.layout);
    whole.p_next = (&raw const info).cast();
    let pipe = d.create_compute_pipelines(vk::PipelineCache::null(), &[whole], None);
    let pipe = pipe.map_err(|(_, e)| e).told("a pipeline from binaries")?[0];
    d.later(move |d| d.destroy_pipeline(pipe, None));
    d.dispatch(pipe, &set, &[])?;
    same_numbers(&to.numbers(4), &THREE_TIMES)
}

/// A pipeline that draws has one or more parts with names, and numbers about them.
unsafe fn parts_of_a_pipeline(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let d = r.device(chain!(f))?;
    must(f.pipeline_executable_info, "pipelineExecutableInfo")?;
    let t = table!(d, khr::pipeline_executable_properties::DeviceFn);
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.flags =
        vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
    let pipeline = d.pipeline(&recipe)?;
    let (device, info) = (d.device.handle(), vk::PipelineInfoKHR::default().pipeline(pipeline));
    let mut parts = [vk::PipelineExecutablePropertiesKHR::default(); 16];
    let mut count = 16;
    (t.get_pipeline_executable_properties_khr)(device, &info, &mut count, parts.as_mut_ptr())
        .result()
        .told("vkGetPipelineExecutablePropertiesKHR")?;
    so(count > 0, || "the pipeline has no parts".into())?;
    let mut stages = vk::ShaderStageFlags::empty();
    for (i, part) in parts[..count as usize].iter().enumerate() {
        stages |= part.stages;
        let named = part.name_as_c_str().is_ok_and(|n| !n.is_empty());
        so(named, || format!("part {i} has no name"))?;
        let which = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(i as u32);
        let (mut statistics, mut others) = (0, 0);
        (t.get_pipeline_executable_statistics_khr)(device, &which, &mut statistics, std::ptr::null_mut())
            .result()
            .told("vkGetPipelineExecutableStatisticsKHR")?;
        (t.get_pipeline_executable_internal_representations_khr)(device, &which, &mut others, std::ptr::null_mut())
            .result()
            .told("vkGetPipelineExecutableInternalRepresentationsKHR")?;
        so(statistics > 0, || format!("there are no numbers about part {i}"))?;
    }
    let both = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
    so(stages.contains(both), || format!("the parts are of the stages 0x{:x}", stages.as_raw()))
}

/// The same shader in so many pipelines: nobody has compiled it with this number before.
fn never_seen() -> u32 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    now.map_or(1, |t| t.subsec_nanos() ^ t.as_secs() as u32) | 1
}

/// A pipeline that must not be compiled cannot be there. Once it was compiled, it may.
unsafe fn only_from_the_cache(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevicePipelineCreationCacheControlFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.pipeline_creation_cache_control, "pipelineCreationCacheControl")?;
    let info = vk::PipelineCacheCreateInfo::default().flags(vk::PipelineCacheCreateFlags::EXTERNALLY_SYNCHRONIZED);
    let cache = d.create_pipeline_cache(&info, None).told("vkCreatePipelineCache")?;
    d.later(move |d| d.destroy_pipeline_cache(cache, None));
    let (from, to) = (d.filled(&FOUR_NUMBERS)?, d.buffer(16)?);
    let set = d.set(&[&[Res::Storage(from)], &[Res::Storage(to)]])?;
    // The number becomes a part of the code.
    let (entry, number) = ([vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }], never_seen());
    let number = number.to_ne_bytes();
    let special = vk::SpecializationInfo::default().map_entries(&entry).data(&number);
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(d.shader(spv!("times.comp"))?)
        .name(c"main")
        .specialization_info(&special);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(set.layout);
    let fail =
        vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED | vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE;
    let first = d.create_compute_pipelines(cache, &[info.flags(fail)], None);
    match first {
        Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => {}
        // A driver without a compiler to wait for.
        Ok(pipes) => d.destroy_pipeline(pipes[0], None),
        Err((_, e)) => return Err(format!("{e:?} for a pipeline that must not be compiled")),
    }
    let pipe =
        d.create_compute_pipelines(cache, &[info], None).map_err(|(_, e)| e).told("vkCreateComputePipelines")?[0];
    d.later(move |d| d.destroy_pipeline(pipe, None));
    d.dispatch(pipe, &set, &[])?;
    same_numbers(&to.numbers(4), &FOUR_NUMBERS.map(|v| v.wrapping_mul(u32::from_ne_bytes(number))))
}

unsafe fn time_to_make_it(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let (mut all, mut each) = (vk::PipelineCreationFeedback::default(), [vk::PipelineCreationFeedback::default(); 2]);
    let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default()
        .pipeline_creation_feedback(&mut all)
        .pipeline_stage_creation_feedbacks(&mut each);
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.next = (&raw mut feedback).cast();
    d.pipeline(&recipe)?;
    let valid = vk::PipelineCreationFeedbackFlags::VALID;
    let all = (&raw const all).read_volatile();
    so(all.flags.contains(valid) && all.duration > 0, || {
        format!("flags 0x{:x} and {} ns for a pipeline", all.flags.as_raw(), all.duration)
    })
}

/// A shader has the same fingerprint before and after it was made, and another shader has another one.
unsafe fn fingerprints(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default();
    let mut g = vk::PhysicalDevicePipelineCreationCacheControlFeatures::default();
    let d = r.device(chain!(f, g))?;
    must(f.shader_module_identifier, "shaderModuleIdentifier")?;
    let t = table!(d, ext::shader_module_identifier::DeviceFn);
    let mut prints = Vec::new();
    for code in [spv!("triple.comp"), spv!("block.comp")] {
        let words = words(code);
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = d.shader(code)?;
        let (mut before, mut after) =
            (vk::ShaderModuleIdentifierEXT::default(), vk::ShaderModuleIdentifierEXT::default());
        (t.get_shader_module_create_info_identifier_ext)(d.device.handle(), &info, &mut before);
        (t.get_shader_module_identifier_ext)(d.device.handle(), module, &mut after);
        let [before, after] = [before, after].map(|i| i.identifier[..i.identifier_size.min(32) as usize].to_vec());
        so(!before.is_empty() && before == after, || format!("{before:02x?} before and {after:02x?} after"))?;
        prints.push(before);
    }
    so(prints[0] != prints[1], || "two shaders have the same fingerprint".into())
}
