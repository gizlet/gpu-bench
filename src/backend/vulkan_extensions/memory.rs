//! Extensions that are about memory, objects, and waiting for each other.

use super::*;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

pub(super) const CHECKS: &[Check] = &[
    ("VK_KHR_get_physical_device_properties2", second_questions),
    ("VK_KHR_driver_properties", driver_name),
    ("VK_KHR_maintenance3", layout_support),
    ("VK_KHR_format_feature_flags2", format_features),
    ("VK_EXT_tooling_info", tools),
    ("VK_EXT_physical_device_drm", device_files),
    ("VK_KHR_device_group_creation", device_groups),
    ("VK_KHR_device_group", dispatch_from_a_base),
    ("VK_KHR_get_memory_requirements2", requirements),
    ("VK_KHR_dedicated_allocation", dedicated),
    ("VK_KHR_bind_memory2", bound_together),
    ("VK_KHR_map_memory2", mapped),
    ("VK_EXT_map_memory_placed", mapped_at_a_place),
    ("VK_EXT_memory_budget", budget),
    ("VK_EXT_device_memory_report", reported_memory),
    ("VK_EXT_device_address_binding_report", reported_addresses),
    ("VK_EXT_zero_initialize_device_memory", zeros),
    ("VK_KHR_external_memory_capabilities", |r| unsafe {
        shared_memory(r, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
    }),
    ("VK_KHR_external_memory", |r| unsafe { shared_memory(r, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD) }),
    ("VK_KHR_external_memory_fd", |r| unsafe { shared_memory(r, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD) }),
    ("VK_EXT_external_memory_dma_buf", |r| unsafe { shared_memory(r, vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT) }),
    ("VK_EXT_queue_family_foreign", |r| unsafe { handed_over(r, false) }),
    ("VK_EXT_external_memory_acquire_unmodified", |r| unsafe { handed_over(r, true) }),
    ("VK_KHR_external_fence_capabilities", shared_fence),
    ("VK_KHR_external_fence", shared_fence),
    ("VK_KHR_external_fence_fd", shared_fence),
    ("VK_KHR_external_semaphore_capabilities", shared_semaphore),
    ("VK_KHR_external_semaphore", shared_semaphore),
    ("VK_KHR_external_semaphore_fd", shared_semaphore),
    ("VK_KHR_timeline_semaphore", timeline),
    ("VK_KHR_synchronization2", second_barriers),
    ("VK_EXT_host_query_reset", reset_by_the_cpu),
    ("VK_EXT_calibrated_timestamps", |r| unsafe { two_clocks(r, false) }),
    ("VK_KHR_calibrated_timestamps", |r| unsafe { two_clocks(r, true) }),
    ("VK_EXT_private_data", private_data),
    ("VK_EXT_global_priority", priority),
    ("VK_KHR_global_priority", priority),
    ("VK_EXT_global_priority_query", priorities),
    ("VK_EXT_debug_report", reported_message),
    ("VK_EXT_debug_utils", message),
    ("VK_EXT_debug_marker", markers),
];

const NOWHERE: *const c_void = std::ptr::null();

// ---- Questions ----

unsafe fn second_questions(r: &Rig) -> Outcome {
    let ask = table!(r, khr::get_physical_device_properties2::InstanceFn);
    let first = r.instance.get_physical_device_properties(r.physical);
    let mut second = vk::PhysicalDeviceProperties2::default();
    (ask.get_physical_device_properties2_khr)(r.physical, &mut second);
    let second = second.properties;
    so(first.pipeline_cache_uuid == second.pipeline_cache_uuid && first.api_version == second.api_version, || {
        "both answers differ".into()
    })?;
    let mut memory = vk::PhysicalDeviceMemoryProperties2::default();
    (ask.get_physical_device_memory_properties2_khr)(r.physical, &mut memory);
    let (types, want) = (memory.memory_properties.memory_type_count, r.memory.memory_type_count);
    so(types == want, || format!("{types} types of memory, not {want}"))
}

unsafe fn driver_name(r: &Rig) -> Outcome {
    let mut p = vk::PhysicalDeviceDriverProperties::default();
    r.properties(chain!(p))?;
    let name = p.driver_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    so(!name.is_empty() && p.driver_id.as_raw() != 0, || format!("driver {} is called {name:?}", p.driver_id.as_raw()))
}

unsafe fn layout_support(r: &Rig) -> Outcome {
    let mut p = vk::PhysicalDeviceMaintenance3Properties::default();
    r.properties(chain!(p))?;
    so(p.max_memory_allocation_size >= 1 << 27, || format!("at most {} bytes", p.max_memory_allocation_size))?;
    let d = r.device(&[])?;
    let t = table!(d, khr::maintenance3::DeviceFn);
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .descriptor_count(2)
        .stage_flags(vk::ShaderStageFlags::ALL)];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
    let mut support = vk::DescriptorSetLayoutSupport::default();
    (t.get_descriptor_set_layout_support_khr)(d.device.handle(), &info, &mut support);
    so(support.supported == vk::TRUE, || "two uniform buffers are too much".into())
}

/// What the short answer says has to be in the long one.
unsafe fn format_features(r: &Rig) -> Outcome {
    let ask = table!(r, khr::get_physical_device_properties2::InstanceFn);
    let mut long = vk::FormatProperties3::default();
    let mut short = vk::FormatProperties2::default();
    short.p_next = (&raw mut long).cast();
    (ask.get_physical_device_format_properties2_khr)(r.physical, FORMAT, &mut short);
    let short = u64::from(short.format_properties.optimal_tiling_features.as_raw());
    let long = long.optimal_tiling_features.as_raw();
    so(short != 0 && long & short == short, || format!("0x{long:x} lacks some of 0x{short:x}"))
}

unsafe fn tools(r: &Rig) -> Outcome {
    let ask = table!(r, ext::tooling_info::InstanceFn);
    let mut count = 77_777;
    let result = (ask.get_physical_device_tool_properties_ext)(r.physical, &mut count, std::ptr::null_mut());
    result.result().told("vkGetPhysicalDeviceToolPropertiesEXT")?;
    so(count < 100, || format!("{count} tools"))
}

/// The numbers of the device are those of a file.
unsafe fn device_files(r: &Rig) -> Outcome {
    let mut p = vk::PhysicalDeviceDrmPropertiesEXT::default();
    r.properties(chain!(p))?;
    so(p.has_render == vk::TRUE || p.has_primary == vk::TRUE, || "no file at all".into())?;
    #[cfg(target_os = "linux")]
    if p.has_render == vk::TRUE {
        use std::os::unix::fs::MetadataExt;
        let path = format!("/dev/dri/renderD{}", p.render_minor);
        let file = std::fs::metadata(&path).map_err(|e| format!("{path}: {e}"))?.rdev();
        let (major, minor) = (libc::major(file as _) as i64, libc::minor(file as _) as i64);
        return so((major, minor) == (p.render_major, p.render_minor), || {
            format!("{path} is {major}:{minor}, not {}:{}", p.render_major, p.render_minor)
        });
    }
    Ok(())
}

unsafe fn device_groups(r: &Rig) -> Outcome {
    let ask = table!(r, khr::device_group_creation::InstanceFn);
    let mut groups = [vk::PhysicalDeviceGroupProperties::default(); 8];
    let mut count = 8;
    let result = (ask.enumerate_physical_device_groups_khr)(r.instance.handle(), &mut count, groups.as_mut_ptr());
    so(result.as_raw() >= 0, || format!("{result:?}"))?;
    let found = groups[..count.min(8) as usize]
        .iter()
        .any(|g| g.physical_devices[..g.physical_device_count.min(32) as usize].contains(&r.physical));
    so(found, || format!("the GPU is in none of {count} groups"))
}

/// Groups that start counting at 3.
unsafe fn dispatch_from_a_base(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let (mask, dispatch): (unsafe extern "system" fn(vk::CommandBuffer, u32), vk::PFN_vkCmdDispatchBase) =
        (d.command(c"vkCmdSetDeviceMaskKHR")?, d.command(c"vkCmdDispatchBaseKHR")?);
    let out = d.buffer(32)?;
    let set = d.set(&[&[Res::Storage(out)]])?;
    let flags = vk::PipelineCreateFlags::DISPATCH_BASE;
    let pipe = d.compute_pipeline(spv!("group.comp"), set.layout, flags, NOWHERE)?;
    d.submit(|cmd| {
        mask(cmd, 1);
        d.cmd_bind_pipeline(cmd, COMPUTE, pipe);
        d.cmd_bind_descriptor_sets(cmd, COMPUTE, set.layout, 0, &[set.set], &[]);
        dispatch(cmd, 3, 0, 0, 2, 1, 1);
    })?;
    same_numbers(&out.numbers(8), &[0, 0, 0, 103, 104, 0, 0, 0])
}

// ---- Memory ----

unsafe fn requirements(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::get_memory_requirements2::DeviceFn);
    let (b, image) = (d.buffer(1000)?, d.color(FORMAT)?);
    let mut two = [vk::MemoryRequirements2::default(); 2];
    let [first, second] = &mut two;
    (t.get_buffer_memory_requirements2_khr)(
        d.device.handle(),
        &vk::BufferMemoryRequirementsInfo2::default().buffer(b.buffer),
        first,
    );
    (t.get_image_memory_requirements2_khr)(
        d.device.handle(),
        &vk::ImageMemoryRequirementsInfo2::default().image(image.image),
        second,
    );
    let want = [d.get_buffer_memory_requirements(b.buffer), d.get_image_memory_requirements(image.image)];
    for (got, want) in two.iter().zip(want) {
        let got = got.memory_requirements;
        let equal = got.size == want.size && got.memory_type_bits == want.memory_type_bits;
        so(equal, || format!("{} bytes of types 0x{:x}, not {}", got.size, got.memory_type_bits, want.size))?;
    }
    Ok(())
}

/// An image that has its memory for itself.
unsafe fn dedicated(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let info = texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::empty());
    let image = d.create_image(&info, None).told("vkCreateImage")?;
    d.later(move |d| d.destroy_image(image, None));
    let only = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let need = d.get_image_memory_requirements(image);
    let memory = d.allocate(need, Default::default(), (&raw const only).cast())?;
    d.bind_image_memory(image, memory, 0).told("vkBindImageMemory")?;
    d.fill(image, &[(0, 0, extent(SIZE, SIZE), GREEN.repeat(PIXELS))])?;
    same(d.read(image)?.at(8, 8), GREEN)
}

/// Two buffers in one call, in different parts of the same memory.
unsafe fn bound_together(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::bind_memory2::DeviceFn);
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let info = vk::BufferCreateInfo::default().size(256).usage(usage);
    let mut buffers = [vk::Buffer::null(); 2];
    for b in &mut buffers {
        let buffer = d.create_buffer(&info, None).told("vkCreateBuffer")?;
        d.later(move |d| d.destroy_buffer(buffer, None));
        *b = buffer;
    }
    let mut need = d.get_buffer_memory_requirements(buffers[0]);
    let second = need.size.next_multiple_of(need.alignment);
    need.size = second * 2;
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let memory = d.allocate(need, visible, NOWHERE)?;
    let binds = [0, second]
        .map(|offset| vk::BindBufferMemoryInfo::default().memory(memory).memory_offset(offset))
        .into_iter()
        .zip(buffers)
        .map(|(bind, buffer)| bind.buffer(buffer))
        .collect::<Vec<_>>();
    (t.bind_buffer_memory2_khr)(d.device.handle(), 2, binds.as_ptr()).result().told("vkBindBufferMemory2KHR")?;
    let p = d.map_memory(memory, 0, vk::WHOLE_SIZE, Default::default()).told("vkMapMemory")?.cast::<u8>();
    p.cast::<[u32; 4]>().write([11, 22, 33, 44]);
    p.add(second as usize).write_bytes(0, 16);
    let region = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 };
    d.submit(|cmd| {
        d.barrier(cmd);
        d.cmd_copy_buffer(cmd, buffers[0], buffers[1], &[region]);
    })?;
    same_numbers(&p.add(second as usize).cast::<[u32; 4]>().read(), &[11, 22, 33, 44])
}

/// Memory that the CPU can see, but does not see yet.
unsafe fn unmapped(d: &Dev, size: u64) -> Result<vk::DeviceMemory, String> {
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    d.allocate(vk::MemoryRequirements { size, alignment: 1, memory_type_bits: !0 }, visible, NOWHERE)
}

unsafe fn mapped(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, khr::map_memory2::DeviceFn);
    let memory = unmapped(&d, 4096)?;
    let info = vk::MemoryMapInfoKHR::default().memory(memory).size(vk::WHOLE_SIZE);
    for round in 0..2 {
        let mut p = std::ptr::null_mut();
        (t.map_memory2_khr)(d.device.handle(), &info, &mut p).result().told("vkMapMemory2KHR")?;
        so(!p.is_null(), || "no address".into())?;
        if round == 1 {
            return same_numbers(&p.cast::<[u32; 2]>().read(), &[47, 11]);
        }
        p.cast::<[u32; 2]>().write([47, 11]);
        let info = vk::MemoryUnmapInfoKHR::default().memory(memory);
        (t.unmap_memory2_khr)(d.device.handle(), &info).result().told("vkUnmapMemory2KHR")?;
    }
    Ok(())
}

#[cfg(unix)]
unsafe fn mapped_at_a_place(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.memory_map_placed, "memoryMapPlaced")?;
    let mut p = vk::PhysicalDeviceMapMemoryPlacedPropertiesEXT::default();
    r.properties(chain!(p))?;
    let page = (p.min_placed_memory_map_alignment as usize).max(4096);
    let t = table!(d, khr::map_memory2::DeviceFn);
    let memory = unmapped(&d, page as u64)?;
    let private = libc::MAP_PRIVATE | libc::MAP_ANON;
    let room = libc::mmap(std::ptr::null_mut(), page * 3, libc::PROT_NONE, private, -1, 0);
    so(room != libc::MAP_FAILED, || "no room in the address space".into())?;
    let place = (room as usize).next_multiple_of(page) as *mut c_void;
    let wish = vk::MemoryMapPlacedInfoEXT::default().placed_address(place);
    let mut info =
        vk::MemoryMapInfoKHR::default().memory(memory).size(vk::WHOLE_SIZE).flags(vk::MemoryMapFlags::PLACED_EXT);
    info.p_next = (&raw const wish).cast();
    let mut p = std::ptr::null_mut();
    (t.map_memory2_khr)(d.device.handle(), &info, &mut p).result().told("vkMapMemory2KHR")?;
    so(p == place, || format!("the memory is at {p:?}, not {place:?}"))?;
    p.cast::<u32>().write_volatile(4711);
    same_numbers(&[p.cast::<u32>().read_volatile()], &[4711])
}

#[cfg(not(unix))]
unsafe fn mapped_at_a_place(_: &Rig) -> Outcome {
    unknown("nobody tries this on Windows")
}

/// The driver notices that 32 MiB are in use. More than one try, because others
/// may give some back at the same time, and the system may still have some at hand.
unsafe fn budget(r: &Rig) -> Outcome {
    let ask = table!(r, khr::get_physical_device_properties2::InstanceFn);
    let now = || {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut memory = vk::PhysicalDeviceMemoryProperties2::default();
        memory.p_next = (&raw mut b).cast();
        (ask.get_physical_device_memory_properties2_khr)(r.physical, &mut memory);
        b
    };
    let (size, heaps) = (32 << 20, r.memory.memory_heap_count as usize);
    let mut seen = [0, 0];
    let d = r.device(&[])?;
    for _ in 0..4 {
        let before = now();
        so(before.heap_budget[0] > 0, || "no budget at all".into())?;
        let b = d.buffer(size)?;
        std::ptr::write_bytes(b.address, 1, size as usize);
        d.submit(|cmd| d.cmd_fill_buffer(cmd, b.buffer, 0, vk::WHOLE_SIZE, 7))?;
        let after = now();
        if (0..heaps).any(|i| after.heap_usage[i] >= before.heap_usage[i] + size / 2) {
            return Ok(());
        }
        seen = [before.heap_usage[0], after.heap_usage[0]];
    }
    Err(format!("{} bytes in use before, {} after", seen[0], seen[1]))
}

static REPORTED: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn hear_memory(data: *const vk::DeviceMemoryReportCallbackDataEXT, _user: *mut c_void) {
    if (*data).ty == vk::DeviceMemoryReportEventTypeEXT::ALLOCATE {
        REPORTED.fetch_max((*data).size, SeqCst);
    }
}

unsafe fn reported_memory(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default();
    let mut callback = vk::DeviceDeviceMemoryReportCreateInfoEXT::default().pfn_user_callback(Some(hear_memory));
    let d = r.device_with(&[], chain!(f), (&raw mut callback).cast())?;
    must(f.device_memory_report, "deviceMemoryReport")?;
    d.buffer(5 << 20)?;
    let got = REPORTED.load(SeqCst);
    so(got >= 5 << 20, || format!("the largest report has {got} bytes"))
}

static ADDRESSES: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn hear_addresses(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    _data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user: *mut c_void,
) -> vk::Bool32 {
    if kind.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) {
        ADDRESSES.fetch_add(1, SeqCst);
    }
    vk::FALSE
}

unsafe fn reported_addresses(r: &Rig) -> Outcome {
    let t = table!(r, ext::debug_utils::InstanceFn);
    let mut f = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.report_address_binding, "reportAddressBinding")?;
    let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::from_raw(0x1111))
        .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
        .pfn_user_callback(Some(hear_addresses));
    let (instance, mut messenger) = (r.instance.handle(), vk::DebugUtilsMessengerEXT::null());
    let made = (t.create_debug_utils_messenger_ext)(instance, &info, std::ptr::null(), &mut messenger);
    made.result().told("vkCreateDebugUtilsMessengerEXT")?;
    let b = d.buffer(65_536);
    (t.destroy_debug_utils_messenger_ext)(instance, messenger, std::ptr::null());
    b?;
    so(ADDRESSES.load(SeqCst) > 0, || "no report for a new buffer".into())
}

/// New memory has nothing in it, although someone else has written there before.
unsafe fn zeros(r: &Rig) -> Outcome {
    let mut f = Feature::<1>::new(1_000_620_000);
    let d = r.device_with(&["VK_KHR_device_group"], chain!(f), std::ptr::null_mut())?;
    must(f.bits[0], "zeroInitializeDeviceMemory")?;
    let size = 1usize << 20;
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut info =
        vk::MemoryAllocateInfo::default().allocation_size(size as u64).memory_type_index(r.memory_type(!0, visible)?);
    for round in 0..4 {
        let memory = d.allocate_memory(&info, None).told("vkAllocateMemory")?;
        let p = d.map_memory(memory, 0, vk::WHOLE_SIZE, Default::default()).told("vkMapMemory")?.cast::<u8>();
        let clean = round < 3 || std::slice::from_raw_parts(p, size).iter().all(|&b| b == 0);
        std::ptr::write_bytes(p, 0x5A, size);
        d.free_memory(memory, None);
        so(clean, || "the memory still has what somebody wrote before".into())?;
        // VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT, for the last round only
        let wish =
            Box::leak(Box::new(vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::from_raw(8))));
        if round == 2 {
            info.p_next = (wish as *const vk::MemoryAllocateFlagsInfo).cast();
        }
    }
    Ok(())
}

// ---- What other processes and devices can see ----

/// Numbers that one buffer has written are in another one, whose memory came in as a file.
#[cfg(unix)]
unsafe fn shared_memory(r: &Rig, kind: vk::ExternalMemoryHandleTypeFlags) -> Outcome {
    if !r.offers("VK_KHR_external_memory_fd") {
        return unknown("nothing here makes a file of memory");
    }
    let d = r.device_with(&["VK_KHR_external_memory_fd"], &[], std::ptr::null_mut())?;
    let t = table!(d, khr::external_memory_fd::DeviceFn);
    let ask = table!(r, khr::external_memory_capabilities::InstanceFn);
    let about = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .handle_type(kind);
    let mut can = vk::ExternalBufferProperties::default();
    (ask.get_physical_device_external_buffer_properties_khr)(r.physical, &about, &mut can);
    let can = can.external_memory_properties.external_memory_features;
    let (give, take) = (vk::ExternalMemoryFeatureFlags::EXPORTABLE, vk::ExternalMemoryFeatureFlags::IMPORTABLE);
    #[cfg(target_os = "linux")]
    if kind == vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT && can & (give | take) == take {
        return memory_of_others(&d, &t);
    }
    so(can.contains(give | take), || format!("the driver says 0x{:x} about such files", can.as_raw()))?;

    let external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
    let export = vk::ExportMemoryAllocateInfo::default().handle_types(kind);
    let external = (&raw const external).cast();
    let first = d.special_buffer(4096, Default::default(), external, (&raw const export).cast())?;
    let info = vk::MemoryGetFdInfoKHR::default().memory(first.memory).handle_type(kind);
    let mut fd = -1;
    (t.get_memory_fd_khr)(d.device.handle(), &info, &mut fd).result().told("vkGetMemoryFdKHR")?;
    so(fd >= 0, || format!("the file is {fd}"))?;
    let import = vk::ImportMemoryFdInfoKHR::default().handle_type(kind).fd(fd);
    // `special_buffer` clears the memory, so the numbers come after it.
    let second = d.special_buffer(4096, Default::default(), external, (&raw const import).cast())?;
    let from = d.filled(&[11u32, 22, 33, 44])?;
    let to = d.buffer(16)?;
    let region = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 };
    d.submit(|cmd| {
        d.cmd_copy_buffer(cmd, from.buffer, first.buffer, &[region]);
        d.barrier(cmd);
        d.cmd_copy_buffer(cmd, second.buffer, to.buffer, &[region]);
    })?;
    same_numbers(&to.numbers(4), &[11, 22, 33, 44])
}

/// A buffer whose memory does not come from the driver. It has a green picture.
#[cfg(target_os = "linux")]
unsafe fn memory_of_others(d: &Dev, t: &ash::khr::external_memory_fd::DeviceFn) -> Outcome {
    let kind = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let picture = crate::backend::outside::system_memory()?;
    let size = libc::lseek(picture.fd, 0, libc::SEEK_END) as u64;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
    let usage = vk::BufferUsageFlags::TRANSFER_SRC;
    let info = vk::BufferCreateInfo::default().size(64).usage(usage).push_next(&mut external);
    let from = d.create_buffer(&info, None).told("vkCreateBuffer")?;
    d.later(move |d| d.destroy_buffer(from, None));
    let mut can = vk::MemoryFdPropertiesKHR::default();
    (t.get_memory_fd_properties_khr)(d.device.handle(), kind, picture.fd, &mut can)
        .result()
        .told("vkGetMemoryFdPropertiesKHR")?;
    let mut need = d.get_buffer_memory_requirements(from);
    (need.size, need.memory_type_bits) = (size, need.memory_type_bits & can.memory_type_bits);
    let import = vk::ImportMemoryFdInfoKHR::default().handle_type(kind).fd(picture.fd);
    let memory = d.allocate(need, Default::default(), (&raw const import).cast())?;
    d.bind_buffer_memory(from, memory, 0).told("vkBindBufferMemory")?;
    let to = d.buffer(64)?;
    d.submit(|cmd| d.cmd_copy_buffer(cmd, from, to.buffer, &[vk::BufferCopy { size: 64, ..Default::default() }]))?;
    same_numbers(&to.numbers(16), &[u32::from_ne_bytes(GREEN); 16])
}

#[cfg(not(unix))]
unsafe fn shared_memory(_: &Rig, _: vk::ExternalMemoryHandleTypeFlags) -> Outcome {
    unknown("memory is no file on Windows")
}

/// A buffer goes to a device that Vulkan knows nothing about, and comes back.
unsafe fn handed_over(r: &Rig, unmodified: bool) -> Outcome {
    let more: &[&str] = if unmodified { &["VK_EXT_queue_family_foreign"] } else { &[] };
    let d = r.device_with(more, &[], std::ptr::null_mut())?;
    let (from, to) = (d.filled(&[11u32, 22, 33, 44])?, d.buffer(16)?);
    let mut same_still = vk::ExternalMemoryAcquireUnmodifiedEXT::default().acquire_unmodified_memory(true);
    let region = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 };
    let family = r.family;
    d.submit(|cmd| {
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        for (source, target) in [(family, vk::QUEUE_FAMILY_FOREIGN_EXT), (vk::QUEUE_FAMILY_FOREIGN_EXT, family)] {
            let mut change = vk::BufferMemoryBarrier::default()
                .buffer(from.buffer)
                .size(vk::WHOLE_SIZE)
                .src_queue_family_index(source)
                .dst_queue_family_index(target)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ);
            if unmodified && target == family {
                change.p_next = (&raw mut same_still).cast();
            }
            d.cmd_pipeline_barrier(cmd, stage, stage, Default::default(), &[], &[change], &[]);
        }
        d.cmd_copy_buffer(cmd, from.buffer, to.buffer, &[region]);
    })?;
    same_numbers(&to.numbers(4), &[11, 22, 33, 44])
}

/// The GPU sets one fence, and the CPU waits for another one that came from it as a file.
#[cfg(unix)]
unsafe fn shared_fence(r: &Rig) -> Outcome {
    if !r.offers("VK_KHR_external_fence_fd") {
        return unknown("nothing here makes a file of a fence");
    }
    let ask = table!(r, khr::external_fence_capabilities::InstanceFn);
    let both = vk::ExternalFenceFeatureFlags::EXPORTABLE | vk::ExternalFenceFeatureFlags::IMPORTABLE;
    let kinds = [vk::ExternalFenceHandleTypeFlags::SYNC_FD, vk::ExternalFenceHandleTypeFlags::OPAQUE_FD];
    let kind = kinds.into_iter().find(|&kind| {
        let about = vk::PhysicalDeviceExternalFenceInfo::default().handle_type(kind);
        let mut can = vk::ExternalFenceProperties::default();
        (ask.get_physical_device_external_fence_properties_khr)(r.physical, &about, &mut can);
        can.external_fence_features.contains(both)
    });
    let kind = kind.ok_or("the driver neither hands out files nor takes them")?;
    let d = r.device_with(&["VK_KHR_external_fence_fd"], &[], std::ptr::null_mut())?;
    let t = table!(d, khr::external_fence_fd::DeviceFn);
    let mut export = vk::ExportFenceCreateInfo::default().handle_types(kind);
    let mut fences = [vk::Fence::null(); 2];
    for (fence, info) in
        fences.iter_mut().zip([vk::FenceCreateInfo::default().push_next(&mut export), vk::FenceCreateInfo::default()])
    {
        let new = d.create_fence(&info, None).told("vkCreateFence")?;
        d.later(move |d| d.destroy_fence(new, None));
        *fence = new;
    }
    let b = d.buffer(16)?;
    d.begin()?;
    d.cmd_fill_buffer(d.cmd, b.buffer, 0, 16, 7);
    d.barrier(d.cmd);
    d.end_command_buffer(d.cmd).told("vkEndCommandBuffer")?;
    let cmds = [d.cmd];
    d.queue_submit(d.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fences[0]).told("vkQueueSubmit")?;
    let info = vk::FenceGetFdInfoKHR::default().fence(fences[0]).handle_type(kind);
    let mut fd = -2;
    (t.get_fence_fd_khr)(d.device.handle(), &info, &mut fd).result().told("vkGetFenceFdKHR")?;
    // -1 stands for a fence that is set already, and may come back in as such.
    let import = vk::ImportFenceFdInfoKHR::default()
        .fence(fences[1])
        .handle_type(kind)
        .fd(fd)
        .flags(vk::FenceImportFlags::TEMPORARY);
    (t.import_fence_fd_khr)(d.device.handle(), &import).result().told("vkImportFenceFdKHR")?;
    d.wait_for_fences(&fences[1..], true, 3_000_000_000).told("waiting for the fence that came in")?;
    same_numbers(&b.numbers(4), &[7; 4])
}

#[cfg(not(unix))]
unsafe fn shared_fence(_: &Rig) -> Outcome {
    unknown("a fence is no file on Windows")
}

/// One semaphore is set, and another one that came from it as a file is waited for.
#[cfg(unix)]
unsafe fn shared_semaphore(r: &Rig) -> Outcome {
    if !r.offers("VK_KHR_external_semaphore_fd") {
        return unknown("nothing here makes a file of a semaphore");
    }
    let ask = table!(r, khr::external_semaphore_capabilities::InstanceFn);
    let both = vk::ExternalSemaphoreFeatureFlags::EXPORTABLE | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE;
    let kinds = [vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD, vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD];
    let kind = kinds.into_iter().find(|&kind| {
        let about = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(kind);
        let mut can = vk::ExternalSemaphoreProperties::default();
        (ask.get_physical_device_external_semaphore_properties_khr)(r.physical, &about, &mut can);
        can.external_semaphore_features.contains(both)
    });
    let kind = kind.ok_or("the driver neither hands out files nor takes them")?;
    let d = r.device_with(&["VK_KHR_external_semaphore_fd"], &[], std::ptr::null_mut())?;
    let t = table!(d, khr::external_semaphore_fd::DeviceFn);
    let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(kind);
    let first = d.semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut export))?;
    let second = d.semaphore(&vk::SemaphoreCreateInfo::default())?;
    let b = d.buffer(16)?;
    let sets = [first];
    d.queue_submit(d.queue, &[vk::SubmitInfo::default().signal_semaphores(&sets)], vk::Fence::null())
        .told("vkQueueSubmit")?;
    let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(first).handle_type(kind);
    let mut fd = -2;
    (t.get_semaphore_fd_khr)(d.device.handle(), &info, &mut fd).result().told("vkGetSemaphoreFdKHR")?;
    let import = vk::ImportSemaphoreFdInfoKHR::default()
        .semaphore(second)
        .handle_type(kind)
        .fd(fd)
        .flags(vk::SemaphoreImportFlags::TEMPORARY);
    (t.import_semaphore_fd_khr)(d.device.handle(), &import).result().told("vkImportSemaphoreFdKHR")?;
    d.begin()?;
    d.cmd_fill_buffer(d.cmd, b.buffer, 0, 16, 7);
    d.barrier(d.cmd);
    d.end_command_buffer(d.cmd).told("vkEndCommandBuffer")?;
    let (cmds, waits, stages) = ([d.cmd], [second], [vk::PipelineStageFlags::ALL_COMMANDS]);
    let info = vk::SubmitInfo::default().command_buffers(&cmds).wait_semaphores(&waits).wait_dst_stage_mask(&stages);
    d.queue_submit(d.queue, &[info], d.fence).told("vkQueueSubmit")?;
    d.wait()?;
    same_numbers(&b.numbers(4), &[7; 4])
}

#[cfg(not(unix))]
unsafe fn shared_semaphore(_: &Rig) -> Outcome {
    unknown("a semaphore is no file on Windows")
}

// ---- Waiting ----

/// The GPU waits for 10, which the CPU says, and answers with 11.
unsafe fn timeline(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.timeline_semaphore, "timelineSemaphore")?;
    let t = table!(d, khr::timeline_semaphore::DeviceFn);
    let device = d.device.handle();
    let kind = vk::SemaphoreType::TIMELINE;
    let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(kind).initial_value(5);
    let s = [d.semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty))?];
    let value = || {
        let mut v = 77;
        (t.get_semaphore_counter_value_khr)(device, s[0], &mut v).result().map(|()| v)
    };
    let signal = |v| {
        let info = vk::SemaphoreSignalInfo::default().semaphore(s[0]).value(v);
        (t.signal_semaphore_khr)(device, &info).result().told("vkSignalSemaphoreKHR")
    };
    let wait = |v, time| {
        let values = [v];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&s).values(&values);
        (t.wait_semaphores_khr)(device, &info, time)
    };
    so(value() == Ok(5), || format!("it starts with {:?}, not 5", value()))?;
    signal(7)?;
    so(value() == Ok(7), || format!("it has {:?}, not 7", value()))?;
    let got = [wait(6, 0), wait(9, 1_000_000)];
    so(got == [vk::Result::SUCCESS, vk::Result::TIMEOUT], || format!("{got:?} for 6 and for 9"))?;
    let (waits, signals, stages) = ([10], [11], [vk::PipelineStageFlags::ALL_COMMANDS]);
    let mut values =
        vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&waits).signal_semaphore_values(&signals);
    let info = vk::SubmitInfo::default()
        .wait_semaphores(&s)
        .wait_dst_stage_mask(&stages)
        .signal_semaphores(&s)
        .push_next(&mut values);
    d.queue_submit(d.queue, &[info], vk::Fence::null()).told("vkQueueSubmit")?;
    signal(10)?;
    let got = wait(11, 3_000_000_000);
    so(got == vk::Result::SUCCESS, || format!("{got:?} while waiting for the GPU"))
}

/// A picture goes into an image and back, with nothing but the new commands around it.
unsafe fn second_barriers(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceSynchronization2Features::default();
    let d = r.device(chain!(f))?;
    must(f.synchronization2, "synchronization2")?;
    let t = table!(d, khr::synchronization2::DeviceFn, some);
    let image = d.bare_image(&texture_info(FORMAT, SIZE, SIZE, vk::ImageUsageFlags::empty()))?;
    let (from, to) = (d.filled(&[GREEN; PIXELS])?, d.buffer((PIXELS * 4) as u64)?);
    let event = d.create_event(&vk::EventCreateInfo::default(), None).told("vkCreateEvent")?;
    d.later(move |d| d.destroy_event(event, None));
    let region = vk::BufferImageCopy {
        image_subresource: layer(COLOR, 0, 0),
        image_extent: extent(SIZE, SIZE),
        ..Default::default()
    };
    let all = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
    let change = [vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(whole(COLOR))
        .new_layout(GENERAL)
        .dst_stage_mask(all.0)
        .dst_access_mask(all.1)];
    let memory = [vk::MemoryBarrier2::default()
        .src_stage_mask(all.0)
        .src_access_mask(all.1)
        .dst_stage_mask(all.0 | vk::PipelineStageFlags2::HOST)
        .dst_access_mask(all.1)];
    let (first, then) = (
        vk::DependencyInfo::default().image_memory_barriers(&change),
        vk::DependencyInfo::default().memory_barriers(&memory),
    );
    d.begin()?;
    let cmd = d.cmd;
    (t.cmd_pipeline_barrier2_khr)(cmd, &first);
    d.cmd_copy_buffer_to_image(cmd, from.buffer, image, GENERAL, &[region]);
    (t.cmd_pipeline_barrier2_khr)(cmd, &then);
    d.cmd_copy_image_to_buffer(cmd, image, GENERAL, to.buffer, &[region]);
    (t.cmd_set_event2_khr)(cmd, event, &then);
    (t.cmd_pipeline_barrier2_khr)(cmd, &then);
    d.end_command_buffer(cmd).told("vkEndCommandBuffer")?;
    let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
    let info = vk::SubmitInfo2::default().command_buffer_infos(&cmds);
    (t.queue_submit2_khr)(d.queue, 1, &info, d.fence).result().told("vkQueueSubmit2KHR")?;
    d.wait()?;
    same(to.numbers(PIXELS)[100].to_ne_bytes(), GREEN)?;
    so(d.get_event_status(event) == Ok(true), || "vkCmdSetEvent2KHR does not set its event".into())
}

unsafe fn reset_by_the_cpu(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceHostQueryResetFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.host_query_reset, "hostQueryReset")?;
    let t = table!(d, ext::host_query_reset::DeviceFn);
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let pool = d.query_pool(vk::QueryType::OCCLUSION, 1)?;
    let vertices = d.vertices(&[(ALL, 0.5, GREEN)])?;
    (t.reset_query_pool_ext)(d.device.handle(), pool, 0, 1);
    d.submit(|cmd| {
        d.begin_pass(cmd, canvas.pass, canvas.fbo);
        d.bind(cmd, pipe, vertices);
        d.cmd_begin_query(cmd, pool, 0, Default::default());
        d.rects(cmd, 0..1);
        d.cmd_end_query(cmd, pool, 0);
        d.cmd_end_render_pass(cmd);
    })?;
    let mut count = [0u32];
    let first = d.get_query_pool_results(pool, 0, &mut count, Default::default());
    so(first.is_ok() && count[0] > 0, || format!("{first:?} with {} for a visible rectangle", count[0]))?;
    (t.reset_query_pool_ext)(d.device.handle(), pool, 0, 1);
    let after = d.get_query_pool_results(pool, 0, &mut count, Default::default());
    so(after == Err(vk::Result::NOT_READY), || format!("{after:?} for results after the reset"))
}

/// The clock of the CPU and the one of the GPU, twice. Both go on.
unsafe fn two_clocks(r: &Rig, khr: bool) -> Outcome {
    let suffix = if khr { "KHR" } else { "EXT" };
    let name = |n: &str| CString::new(format!("{n}{suffix}")).unwrap();
    let domains = r.address(&name("vkGetPhysicalDeviceCalibrateableTimeDomains"));
    so(!domains.is_null(), || "nobody can be asked for the clocks".into())?;
    let domains: vk::PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR = std::mem::transmute(domains);
    let d = r.device(&[])?;
    let get: vk::PFN_vkGetCalibratedTimestampsKHR = d.command(&name("vkGetCalibratedTimestamps"))?;
    let (mut count, mut list) = (8, [vk::TimeDomainKHR::DEVICE; 8]);
    domains(r.physical, &mut count, list.as_mut_ptr()).result().told("the clocks")?;
    let list = &list[..count.min(8) as usize];
    so(list.contains(&vk::TimeDomainKHR::DEVICE), || format!("{count} clocks, but not that of the GPU"))?;
    let cpu = [vk::TimeDomainKHR::CLOCK_MONOTONIC, vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW]
        .into_iter()
        .find(|c| list.contains(c));
    let asked: Vec<_> = [Some(vk::TimeDomainKHR::DEVICE), cpu]
        .into_iter()
        .flatten()
        .map(|c| vk::CalibratedTimestampInfoKHR::default().time_domain(c))
        .collect();
    let now = || {
        let (mut times, mut error) = ([0u64; 2], 0);
        get(d.device.handle(), asked.len() as u32, asked.as_ptr(), times.as_mut_ptr(), &mut error)
            .result()
            .told("the time")
            .map(|()| times)
    };
    let first = now()?;
    std::thread::sleep(std::time::Duration::from_millis(3));
    let second = now()?;
    so(second[0] > first[0], || format!("the GPU says {} and then {}", first[0], second[0]))?;
    let passed = second[1].wrapping_sub(first[1]);
    so(cpu.is_none() || (2_000_000..3_000_000_000).contains(&passed), || format!("{passed} ns instead of 3 ms"))
}

// ---- Everything else ----

unsafe fn private_data(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDevicePrivateDataFeatures::default();
    let d = r.device(chain!(f))?;
    must(f.private_data, "privateData")?;
    let t = table!(d, ext::private_data::DeviceFn);
    let (device, mut slot) = (d.device.handle(), vk::PrivateDataSlot::null());
    let info = vk::PrivateDataSlotCreateInfo::default();
    (t.create_private_data_slot_ext)(device, &info, std::ptr::null(), &mut slot)
        .result()
        .told("vkCreatePrivateDataSlotEXT")?;
    let buffers = [d.buffer(16)?, d.buffer(16)?].map(|b| b.buffer.as_raw());
    let set = (t.set_private_data_ext)(device, vk::ObjectType::BUFFER, buffers[0], slot, 4711);
    let got = buffers.map(|b| {
        let mut v = 77;
        (t.get_private_data_ext)(device, vk::ObjectType::BUFFER, b, slot, &mut v);
        v
    });
    (t.destroy_private_data_slot_ext)(device, slot, std::ptr::null());
    set.result().told("vkSetPrivateDataEXT")?;
    so(got == [4711, 0], || format!("{got:?} for a buffer with a number and one without"))
}

/// A device whose queue asks to come first. The system may not allow it, and
/// not every device can do it.
unsafe fn priority(r: &Rig) -> Outcome {
    for level in [vk::QueueGlobalPriorityKHR::HIGH, vk::QueueGlobalPriorityKHR::MEDIUM] {
        let mut wish = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(level);
        let priority = [1.0];
        let queue = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(r.family)
            .queue_priorities(&priority)
            .push_next(&mut wish)];
        let name = CString::new(r.name).unwrap();
        let names = [name.as_ptr()];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queue).enabled_extension_names(&names);
        match r.instance.create_device(r.physical, &info, None) {
            Err(vk::Result::ERROR_NOT_PERMITTED_KHR | vk::Result::ERROR_INITIALIZATION_FAILED)
                if level == vk::QueueGlobalPriorityKHR::HIGH =>
            {
                continue
            }
            device => {
                let d = Dev::new(r.driver, device.told("vkCreateDevice")?)?;
                let b = d.buffer(16)?;
                d.submit(|cmd| d.cmd_fill_buffer(cmd, b.buffer, 0, 16, 7))?;
                return same_numbers(&b.numbers(4), &[7; 4]);
            }
        }
    }
    Err("the queue is not even allowed to be like all others".into())
}

unsafe fn priorities(r: &Rig) -> Outcome {
    let mut f = vk::PhysicalDeviceGlobalPriorityQueryFeaturesKHR::default();
    r.device(chain!(f))?;
    must(f.global_priority_query, "globalPriorityQuery")?;
    let ask = table!(r, khr::get_physical_device_properties2::InstanceFn);
    let mut levels = [vk::QueueFamilyGlobalPriorityPropertiesKHR::default(); 8];
    let mut families = [vk::QueueFamilyProperties2::default(); 8];
    for (family, levels) in families.iter_mut().zip(&mut levels) {
        family.p_next = (levels as *mut vk::QueueFamilyGlobalPriorityPropertiesKHR).cast();
    }
    let mut count = 8;
    (ask.get_physical_device_queue_family_properties2_khr)(r.physical, &mut count, families.as_mut_ptr());
    let n = levels[r.family as usize % 8].priority_count;
    so((1..=16).contains(&n), || format!("the queue has {n} levels"))
}

static HEARD: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn hear_report(
    _flags: vk::DebugReportFlagsEXT,
    _kind: vk::DebugReportObjectTypeEXT,
    _object: u64,
    _location: usize,
    code: i32,
    _layer: *const std::ffi::c_char,
    _message: *const std::ffi::c_char,
    _user: *mut c_void,
) -> vk::Bool32 {
    HEARD.store(code as u32, SeqCst);
    vk::FALSE
}

unsafe fn reported_message(r: &Rig) -> Outcome {
    let t = table!(r, ext::debug_report::InstanceFn);
    let (instance, mut callback) = (r.instance.handle(), vk::DebugReportCallbackEXT::null());
    let flags = vk::DebugReportFlagsEXT::from_raw(0x1F);
    let info = vk::DebugReportCallbackCreateInfoEXT::default().flags(flags).pfn_callback(Some(hear_report));
    (t.create_debug_report_callback_ext)(instance, &info, std::ptr::null(), &mut callback)
        .result()
        .told("vkCreateDebugReportCallbackEXT")?;
    let (kind, text) = (vk::DebugReportObjectTypeEXT::UNKNOWN, c"hello".as_ptr());
    (t.debug_report_message_ext)(instance, vk::DebugReportFlagsEXT::WARNING, kind, 0, 0, 4711, text, text);
    (t.destroy_debug_report_callback_ext)(instance, callback, std::ptr::null());
    so(HEARD.load(SeqCst) == 4711, || "a message does not arrive".into())
}

unsafe extern "system" fn hear_message(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user: *mut c_void,
) -> vk::Bool32 {
    HEARD.store((*data).message_id_number as u32, SeqCst);
    vk::FALSE
}

unsafe fn message(r: &Rig) -> Outcome {
    let t = table!(r, ext::debug_utils::InstanceFn);
    let (severity, kind) = (vk::DebugUtilsMessageSeverityFlagsEXT::WARNING, vk::DebugUtilsMessageTypeFlagsEXT::GENERAL);
    let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(severity)
        .message_type(kind)
        .pfn_user_callback(Some(hear_message));
    let (instance, mut messenger) = (r.instance.handle(), vk::DebugUtilsMessengerEXT::null());
    (t.create_debug_utils_messenger_ext)(instance, &info, std::ptr::null(), &mut messenger)
        .result()
        .told("vkCreateDebugUtilsMessengerEXT")?;
    let data = vk::DebugUtilsMessengerCallbackDataEXT::default().message_id_number(815).message(c"hello");
    (t.submit_debug_utils_message_ext)(instance, severity, kind, &data);
    (t.destroy_debug_utils_messenger_ext)(instance, messenger, std::ptr::null());
    so(HEARD.load(SeqCst) == 815, || "a message does not arrive".into())
}

/// Names and regions change nothing about a picture.
unsafe fn markers(r: &Rig) -> Outcome {
    let d = r.device(&[])?;
    let t = table!(d, ext::debug_marker::DeviceFn);
    let canvas = d.canvas(None)?;
    let pipe = d.pipeline(&d.recipe(canvas.pass)?)?;
    let name = vk::DebugMarkerObjectNameInfoEXT::default()
        .object_type(vk::DebugReportObjectTypeEXT::IMAGE)
        .object(canvas.color.image.as_raw())
        .object_name(c"the picture");
    (t.debug_marker_set_object_name_ext)(d.device.handle(), &name).result().told("vkDebugMarkerSetObjectNameEXT")?;
    let marker = vk::DebugMarkerMarkerInfoEXT::default().marker_name(c"a rectangle");
    let got = d.picture(&canvas, pipe, &[(ALL, 0.5, GREEN)], |cmd| {
        (t.cmd_debug_marker_begin_ext)(cmd, &marker);
        (t.cmd_debug_marker_insert_ext)(cmd, &marker);
        d.rects(cmd, 0..1);
        (t.cmd_debug_marker_end_ext)(cmd);
    })?;
    same(got.at(8, 8), GREEN)
}
