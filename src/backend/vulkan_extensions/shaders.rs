//! Extensions that are about what shaders can do and how their data lies in memory.

use super::*;

pub(super) const CHECKS: &[Check] = &[
    ("VK_KHR_16bit_storage", numbers_of_16_bits),
    ("VK_KHR_8bit_storage", numbers_of_8_bits),
    ("VK_KHR_shader_float16_int8", short_arithmetic),
    ("VK_KHR_shader_float_controls", promises_about_floats),
    ("VK_KHR_shader_fma", rounded_once),
    ("VK_KHR_shader_integer_dot_product", four_products),
    ("VK_EXT_shader_atomic_float", floats_of_all),
    ("VK_KHR_storage_buffer_storage_class", |r| unsafe { triple(r, &[], spv!("class.comp")) }),
    ("VK_KHR_variable_pointers", chosen_place),
    ("VK_KHR_buffer_device_address", |r| unsafe { addresses(r, true) }),
    ("VK_EXT_buffer_device_address", |r| unsafe { addresses(r, false) }),
    ("VK_EXT_scalar_block_layout", without_gaps),
    ("VK_KHR_relaxed_block_layout", |r| unsafe { triple(r, &[], spv!("relaxed.comp")) }),
    ("VK_KHR_uniform_buffer_standard_layout", array_without_gaps),
    ("VK_EXT_shader_uniform_buffer_unsized_array", as_long_as_it_is),
    ("VK_KHR_workgroup_memory_explicit_layout", memory_with_two_faces),
    ("VK_KHR_zero_initialize_workgroup_memory", clean_memory),
    ("VK_KHR_vulkan_memory_model", seen_by_neighbors),
    ("VK_EXT_shader_subgroup_ballot", ballot),
    ("VK_EXT_shader_subgroup_vote", vote),
    ("VK_KHR_shader_subgroup_rotate", rotated),
    ("VK_KHR_shader_clock", time_that_passes),
    ("VK_KHR_shader_draw_parameters", which_draw),
    ("VK_KHR_shader_terminate_invocation", ended_early),
    ("VK_EXT_shader_demote_to_helper_invocation", helpful_neighbors),
    ("VK_EXT_shader_stencil_export", stencil_from_a_shader),
    ("VK_KHR_shader_expect_assume", hints),
    ("VK_KHR_shader_non_semantic_info", |r| unsafe { triple(r, &[], spv!("print.comp")) }),
    ("VK_KHR_shader_relaxed_extended_instruction", notes_about_notes),
    ("VK_EXT_shader_replicated_composites", one_number_four_times),
    ("VK_GOOGLE_decorate_string", |r| unsafe { triple(r, NAMES, spv!("strings.comp")) }),
    ("VK_GOOGLE_hlsl_functionality1", |r| unsafe { triple(r, NAMES, spv!("strings.comp")) }),
    ("VK_GOOGLE_user_type", |r| unsafe { triple(r, NAMES, spv!("strings.comp")) }),
];

/// None of these can say anything without the others.
const NAMES: &[&str] = &["VK_GOOGLE_decorate_string", "VK_GOOGLE_hlsl_functionality1", "VK_GOOGLE_user_type"];

const FOUR_NUMBERS: [u32; 4] = [11, 22, 33, 44];
const THREE_TIMES: [u32; 4] = [33, 66, 99, 132];

/// A shader that would be one of Vulkan 1.0 without the extension, and triples four numbers.
unsafe fn triple(r: &Rig, more: &[&str], code: &[u8]) -> Outcome {
    let d = r.device_with(more, &[], std::ptr::null_mut())?;
    same_numbers(&d.numbers(code, &FOUR_NUMBERS, 4)?, &THREE_TIMES)
}

// ---- Numbers ----

/// Three times each number. The numbers between the results stay 0.
unsafe fn numbers_of_16_bits(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevice16BitStorageFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.storage_buffer16_bit_access, "storageBuffer16BitAccess")?;
    let got = d.numbers(spv!("storage16.comp"), &[2000 << 16 | 1000, 7 << 16 | 30_000], 4)?;
    same_numbers(&got, &[3000 << 16, 6000 << 16, (90_000 - 65_536) << 16, 21 << 16])
}

unsafe fn numbers_of_8_bits(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevice8BitStorageFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.storage_buffer8_bit_access, "storageBuffer8BitAccess")?;
    let got = d.numbers(spv!("storage8.comp"), &[u32::from_le_bytes([10, 20, 100, 7])], 2)?;
    same_numbers(&got, &[u32::from_le_bytes([0, 30, 0, 60]), u32::from_le_bytes([0, 44, 0, 21])])
}

/// 2049 does not exist in 11 bits, and 300 does not in 8.
unsafe fn short_arithmetic(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let d = r.device(chain!(f))?;
    so(f.shader_float16 | f.shader_int8 == vk::TRUE, || "neither kind of number is there".into())?;
    if f.shader_float16 == vk::TRUE {
        let got = f32::from_bits(d.numbers(spv!("float16.comp"), &[2048.0, 1.0].map(f32::to_bits), 1)?[0]);
        so(got == 2048.0, || format!("2048 + 1 is {got} in 16 bits"))?;
    }
    if f.shader_int8 == vk::TRUE {
        // 200 stands for -56, a third of which is -18.
        same_numbers(&d.numbers(spv!("int8.comp"), &[200, 100], 2)?, &[44, -18i32 as u32])?;
    }
    Ok(())
}

/// What a driver may promise, whether it does, a shader that relies on it, two
/// numbers to add and two to multiply, and what has to come out.
type Promise = (&'static str, vk::Bool32, &'static [u8], [u32; 4], [u32; 2]);

/// Each promise that the driver makes has to be kept.
unsafe fn promises_about_floats(r: &Rig) -> Outcome {
    let mut p = vk::PhysicalDeviceFloatControlsProperties::default();
    r.properties(chain!(p))?;
    let d = r.device(&[])?;
    let (one, tiny) = (1.0f32.to_bits(), 0x0001_2345);
    let (half_more, next) = ((1.5 * f32::EPSILON).to_bits(), one + 1);
    let rounded = [one, half_more, 1.5f32.to_bits(), next];
    let nan = f32::NAN.to_bits();
    let promises: [Promise; 5] = [
        (
            "tiny numbers stay",
            p.shader_denorm_preserve_float32,
            spv!("float_preserve.comp"),
            [tiny, tiny, tiny, 2.0f32.to_bits()],
            [2 * tiny; 2],
        ),
        (
            "tiny numbers become 0",
            p.shader_denorm_flush_to_zero_float32,
            spv!("float_flush.comp"),
            [tiny, tiny, tiny, 2.0f32.to_bits()],
            [0; 2],
        ),
        (
            "-0 and no numbers",
            p.shader_signed_zero_inf_nan_preserve_float32,
            spv!("float_special.comp"),
            [(-0.0f32).to_bits(), (-0.0f32).to_bits(), f32::INFINITY.to_bits(), 0],
            [(-0.0f32).to_bits(), nan],
        ),
        (
            "rounded to the next one",
            p.shader_rounding_mode_rte_float32,
            spv!("float_even.comp"),
            rounded,
            [one + 2, 1.5f32.to_bits() + 2],
        ),
        (
            "rounded down",
            p.shader_rounding_mode_rtz_float32,
            spv!("float_cut.comp"),
            rounded,
            [one + 1, 1.5f32.to_bits() + 1],
        ),
    ];
    let mut kept = 0;
    for (name, there, code, input, want) in promises {
        if there == vk::TRUE {
            let got = d.numbers(code, &input, 2)?;
            let right = |(&got, want): (&u32, u32)| got == want || want == nan && f32::from_bits(got).is_nan();
            let all = got.iter().zip(want).all(right);
            so(all, || format!("{name}: {:08x} and {:08x}, not {:08x} and {:08x}", got[0], got[1], want[0], want[1]))?;
            kept += 1;
        }
    }
    if kept == 0 {
        unknown("the driver promises nothing about floats")
    } else {
        Ok(())
    }
}

/// The product has more digits than a float. Only if they are all kept, something is left.
unsafe fn rounded_once(r: &Rig) -> Outcome {
    let mut f = Feature::<3>::new(1_000_579_000);
    let d = r.device(chain!(f))?;
    must(f.bits[1], "shaderFmaFloat32")?;
    let a = 1.0 + 1.0 / 4096.0;
    let got = d.numbers(spv!("fma.comp"), &[a, a, -(1.0 + 1.0 / 2048.0), 0.0f32].map(f32::to_bits), 1)?;
    let (got, want) = (f32::from_bits(got[0]), 1.0 / 16_777_216.0);
    so(got == want, || format!("{got:e} is left, not {want:e}"))
}

/// Four pairs of bytes: without a sign, with one, and on top of a number that is full already.
unsafe fn four_products(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.shader_integer_dot_product, "shaderIntegerDotProduct")?;
    same_numbers(&d.numbers(spv!("dot.comp"), &[0x0102_0304, 0xFF00_0102], 3)?, &[266, 10, !0])
}

/// 16 shaders put a float into the same place and get what was there. Then they add to it.
unsafe fn floats_of_all(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    let (exchange, add) = (f.shader_buffer_float32_atomics, f.shader_buffer_float32_atomic_add);
    if exchange | add == vk::FALSE {
        return unknown("the driver only has it for images, for workgroups or for doubles");
    }
    if exchange == vk::TRUE {
        let out = d.buffer(80)?;
        d.compute(spv!("atomic_exchange.comp"), &[&[Res::Storage(out)]], &[])?;
        let mut got = out.floats(17);
        got.sort_by(f32::total_cmp);
        let right = got[0] == 0.0 && (1..17).all(|i| got[i] == i as f32 + 0.5);
        so(right, || format!("numbers got lost: {got:?}"))?;
    }
    if add == vk::TRUE {
        let out = d.buffer(80)?;
        d.compute(spv!("atomic_add.comp"), &[&[Res::Storage(out)]], &[])?;
        let sum = out.floats(1)[0];
        so(sum == 128.0, || format!("the sum is {sum}, not 128"))?;
    }
    Ok(())
}

// ---- Memory ----

unsafe fn chosen_place(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceVariablePointersFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.variable_pointers_storage_buffer, "variablePointersStorageBuffer")?;
    same_numbers(&d.numbers(spv!("pointers.comp"), &FOUR_NUMBERS, 4)?, &[33, 132, 99, 132])
}

/// A shader that only gets two addresses.
unsafe fn addresses(r: &Rig, khr: bool) -> Outcome {
    let mut new = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    let mut old = vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT::default();
    let d = if khr { r.device(chain!(new))? } else { r.device(chain!(old))? };
    must(new.buffer_device_address | old.buffer_device_address, "bufferDeviceAddress")?;
    let name = if khr { c"vkGetBufferDeviceAddressKHR" } else { c"vkGetBufferDeviceAddressEXT" };
    let ask: vk::PFN_vkGetBufferDeviceAddress = d.command(name)?;
    let flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let next = if khr { (&raw const flags).cast() } else { std::ptr::null() };
    let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let (mut buffers, mut push) = (Vec::new(), Vec::new());
    for _ in 0..2 {
        let b = d.special_buffer(4096, usage, std::ptr::null(), next)?;
        let address = ask(d.device.handle(), &vk::BufferDeviceAddressInfo::default().buffer(b.buffer));
        so(address != 0, || "a buffer has no address".into())?;
        // Not at the start, so that the address has to be a number that one can add to.
        push.extend([(address + 256) as u32, ((address + 256) >> 32) as u32]);
        buffers.push(b);
    }
    buffers[0].write(256, &FOUR_NUMBERS);
    let layout = d.pipeline_layout(&[])?;
    let pipe = d.compute_pipeline(spv!("address.comp"), layout, Default::default(), std::ptr::null())?;
    d.submit(|cmd| {
        d.cmd_bind_pipeline(cmd, COMPUTE, pipe);
        d.push(cmd, layout, &push);
        d.cmd_dispatch(cmd, 1, 1, 1);
    })?;
    same_numbers(&buffers[1].numbers(68)[64..], &THREE_TIMES)
}

fn counting(count: u32) -> Vec<u32> {
    (0..count).collect()
}

/// The second structure of six numbers: one, three and two.
unsafe fn without_gaps(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceScalarBlockLayoutFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.scalar_block_layout, "scalarBlockLayout")?;
    same_numbers(&d.numbers(spv!("scalar.comp"), &counting(12), 4)?, &[7, 8, 9, 11])
}

/// Lets a shader read a uniform buffer that has as many numbers as the list.
unsafe fn from_uniforms(d: &Dev, code: &[u8], input: &[u32], want: &[u32; 4]) -> Outcome {
    let (from, to) = (d.filled(input)?, d.buffer(16)?);
    d.compute(code, &[&[Res::Uniform(from)], &[Res::Storage(to)]], &[])?;
    same_numbers(&to.numbers(4), want)
}

unsafe fn array_without_gaps(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceUniformBufferStandardLayoutFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.uniform_buffer_standard_layout, "uniformBufferStandardLayout")?;
    from_uniforms(&d, spv!("tight.comp"), &counting(16), &[3, 6, 9, 12])
}

unsafe fn as_long_as_it_is(r: &Rig) -> Outcome {
    let mut f = Feature::<1>::new(1_000_642_000);
    let d = r.device(chain!(f))?;
    must(f.bits[0], "shaderUniformBufferUnsizedArray")?;
    let mut input = counting(32);
    input[0] = 2;
    from_uniforms(&d, spv!("unsized.comp"), &input, &[12, 17, 22, 27])
}

unsafe fn memory_with_two_faces(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
    let d = r.device(chain!(f))?;
    must(f.workgroup_memory_explicit_layout, "workgroupMemoryExplicitLayout")?;
    let out = d.buffer(64)?;
    d.compute(spv!("explicit.comp"), &[&[Res::Storage(out)]], &[])?;
    let want: Vec<u32> = (0..16).map(|i| ((3 - i / 4) * 4 + i % 4) * 5 + 2).collect();
    same_numbers(&out.numbers(16), &want)
}

/// One shader leaves something in the memory of its group, and the next one starts with zeros.
unsafe fn clean_memory(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.shader_zero_initialize_workgroup_memory, "shaderZeroInitializeWorkgroupMemory")?;
    let out = d.buffer(64)?;
    let set = d.set(&[&[Res::Storage(out)]])?;
    let [dirty, clean] = [spv!("dirty.comp"), spv!("zero.comp")]
        .map(|code| d.compute_pipeline(code, set.layout, Default::default(), std::ptr::null()));
    let (dirty, clean) = (dirty?, clean?);
    for _ in 0..3 {
        d.dispatch(dirty, &set, &[])?;
        d.dispatch(clean, &set, &[])?;
        same_numbers(&out.numbers(16), &[0; 16])?;
    }
    Ok(())
}

unsafe fn seen_by_neighbors(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.vulkan_memory_model, "vulkanMemoryModel")?;
    let out = d.buffer(64)?;
    d.compute(spv!("model.comp"), &[&[Res::Storage(out)]], &[])?;
    let want: Vec<u32> = (0..16).map(|i| (i + 1) % 16 * 7 + 1).collect();
    same_numbers(&out.numbers(16), &want)
}

// ---- Subgroups ----

/// What each of 32 shaders has to say, which is up to four numbers.
unsafe fn from_all(d: &Dev, code: &[u8], each: usize) -> Result<Vec<Vec<u32>>, String> {
    let out = d.buffer(32 * 16)?;
    d.compute(code, &[&[Res::Storage(out)]], &[])?;
    Ok(out.numbers(32 * each).chunks(each).map(<[u32]>::to_vec).collect())
}

/// Each shader knows the first one of its group, the size of the group, how
/// many odd ones it has, and its own place. All that has to fit together.
unsafe fn ballot(r: &Rig) -> Outcome {
    let all = from_all(&r.device(&[])?, spv!("ballot.comp"), 4)?;
    for (i, mine) in all.iter().enumerate() {
        let (first, size, odd, place) = (mine[0], mine[1], mine[2], mine[3]);
        let wrong = || format!("shader {i}: first {first}, {size} in a group, {odd} odd ones, place {place}");
        so(first < 32 && (1..=128).contains(&size) && place < size, wrong)?;
        let group: Vec<usize> = (0..32).filter(|&j| all[j][0] == first).collect();
        let odd_ones = group.iter().filter(|&&j| j % 2 == 1).count();
        let before = group.iter().filter(|&&j| all[j][3] < all[first as usize][3]).count();
        let same_place = group.iter().filter(|&&j| all[j][3] == place).count();
        so(group.len() <= size as usize && odd as usize == odd_ones && before == 0 && same_place == 1, wrong)?;
    }
    Ok(())
}

/// Whether anybody is the fifth one, whether all are not, and whether all say the same.
unsafe fn vote(r: &Rig) -> Outcome {
    let all = from_all(&r.device(&[])?, spv!("vote.comp"), 1)?;
    let all: Vec<u32> = all.into_iter().flatten().collect();
    so(all.iter().all(|&v| v == 0b101 || v == 0b110) && all[5] == 0b101, || format!("the votes are {all:?}"))
}

/// Each shader gets the number of the one behind it in its group.
unsafe fn rotated(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderSubgroupRotateFeaturesKHR::default();
    let d = r.device(chain!(f))?;
    must(f.shader_subgroup_rotate, "shaderSubgroupRotate")?;
    let all = from_all(&d, spv!("rotate.comp"), 4)?;
    let mut seen = [false; 32];
    for (i, mine) in all.iter().enumerate() {
        let (other, size, place) = (mine[0] as usize, mine[1], mine[2]);
        let right = other < 32 && size > 0 && !seen[other.min(31)] && all[other][2] == (place + 1) % size;
        so(right, || format!("shader {i} at place {place} of {size} got the number of shader {other}"))?;
        seen[other] = true;
    }
    Ok(())
}

// ---- Everything else ----

unsafe fn time_that_passes(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
    let d = r.device(chain!(f))?;
    must(f.shader_subgroup_clock, "shaderSubgroupClock")?;
    let got = d.numbers(spv!("clock.comp"), &[1, 2, 3, 4], 2)?;
    so(got[0] > 0 && got[1] == 0, || format!("0x{:x}{:08x} steps between two looks at the clock", got[1], got[0]))
}

/// The shader only takes the color if it knows where the vertices and the instances start.
unsafe fn which_draw(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(None)?;
    let mut recipe = d.recipe(canvas.pass)?;
    recipe.stages[0].1 = spv!("params.vert");
    let pipe = d.pipeline(&recipe)?;
    let indices = d.filled(&[0u32, 1, 2, 3, 4, 5])?;
    d.picture(&canvas, pipe, &[(ALL, 0.5, RED), (LEFT, 0.5, GREEN)], |cmd| {
        d.cmd_bind_index_buffer(cmd, indices.buffer, 0, vk::IndexType::UINT32);
        d.cmd_draw_indexed(cmd, 6, 1, 0, 6, 2);
    })?
    .halves(GREEN, BLACK)
}

/// The picture after a fragment shader has filled it, and perhaps left something out.
unsafe fn filled_by(d: &Dev, code: &[u8]) -> Result<Picture, String> {
    d.shaded(code, &[&[Res::Storage(d.buffer(16)?)]], &[])
}

unsafe fn ended_early(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderTerminateInvocationFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.shader_terminate_invocation, "shaderTerminateInvocation")?;
    filled_by(&d, spv!("terminate.frag"))?.halves(GREEN, BLACK)
}

/// Every other column is not drawn, but still there when the slope is asked for.
unsafe fn helpful_neighbors(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.shader_demote_to_helper_invocation, "shaderDemoteToHelperInvocation")?;
    let got = filled_by(&d, spv!("demote.frag"))?;
    for x in 0..SIZE {
        same(got.at(x, 5), if x % 2 == 0 { GREEN } else { BLACK }).map_err(|e| format!("column {x}: {e}"))?;
    }
    Ok(())
}

/// The shader writes 3 on the left and 5 on the right. Then only 3 is drawn.
unsafe fn stencil_from_a_shader(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let canvas = d.canvas(Some(passes::depth_stencil_format(&d)))?;
    let state = vk::StencilOpState {
        fail_op: vk::StencilOp::KEEP,
        pass_op: vk::StencilOp::REPLACE,
        depth_fail_op: vk::StencilOp::KEEP,
        compare_op: vk::CompareOp::ALWAYS,
        compare_mask: 0xFF,
        write_mask: 0xFF,
        reference: 9,
    };
    let mut first = d.recipe(canvas.pass)?;
    first.stages[1].1 = spv!("stencil.frag");
    first.depth = first.depth.stencil_test_enable(true).front(state).back(state);
    first.blend[0].color_write_mask = vk::ColorComponentFlags::empty();
    let equal =
        vk::StencilOpState { pass_op: vk::StencilOp::KEEP, compare_op: vk::CompareOp::EQUAL, reference: 3, ..state };
    let mut second = d.recipe(canvas.pass)?;
    second.depth = second.depth.stencil_test_enable(true).front(equal).back(equal);
    let (first, second) = (d.pipeline(&first)?, d.pipeline(&second)?);
    d.picture(&canvas, first, &[(ALL, 0.5, GREEN)], |cmd| {
        d.rects(cmd, 0..1);
        d.cmd_bind_pipeline(cmd, GRAPHICS, second);
        d.rects(cmd, 0..1);
    })?
    .halves(GREEN, BLACK)
}

unsafe fn hints(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceShaderExpectAssumeFeaturesKHR::default();
    let d = r.device(chain!(f))?;
    must(f.shader_expect_assume, "shaderExpectAssume")?;
    same_numbers(&d.numbers(spv!("assume.comp"), &FOUR_NUMBERS, 4)?, &[11, 66, 99, 132])
}

unsafe fn notes_about_notes(r: &Rig) -> Outcome {
    let mut f = Feature::<1>::new(1_000_558_000);
    let d = r.device_with(&["VK_KHR_shader_non_semantic_info"], chain!(f), std::ptr::null_mut())?;
    must(f.bits[0], "shaderRelaxedExtendedInstruction")?;
    same_numbers(&d.numbers(spv!("forward.comp"), &FOUR_NUMBERS, 4)?, &THREE_TIMES)
}

unsafe fn one_number_four_times(r: &Rig) -> Outcome {
    let mut f = Feature::<1>::new(1_000_564_000);
    let d = r.device(chain!(f))?;
    must(f.bits[0], "shaderReplicatedComposites")?;
    same_numbers(&d.numbers(spv!("replicate.comp"), &FOUR_NUMBERS, 4)?, &THREE_TIMES)
}
