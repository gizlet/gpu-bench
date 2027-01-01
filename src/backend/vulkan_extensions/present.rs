//! Extensions that are about showing pictures. They are tried with a surface
//! that has no screen behind it, so that nothing appears anywhere.

use super::*;

pub(super) const CHECKS: &[Check] = &[
    ("VK_KHR_surface", surface_without_a_screen),
    ("VK_EXT_headless_surface", surface_without_a_screen),
    ("VK_KHR_get_surface_capabilities2", second_answers),
    ("VK_EXT_display_surface_counter", answers_with_counters),
    ("VK_EXT_surface_maintenance1", related_modes),
    ("VK_KHR_surface_maintenance1", related_modes),
    ("VK_KHR_swapchain", shown),
    ("VK_KHR_swapchain_mutable_format", shown_in_two_formats),
    ("VK_EXT_swapchain_maintenance1", |r| unsafe { given_back(r, c"vkReleaseSwapchainImagesEXT") }),
    ("VK_KHR_swapchain_maintenance1", |r| unsafe { given_back(r, c"vkReleaseSwapchainImagesKHR") }),
    ("VK_KHR_present_id", |r| unsafe { numbered(r, false) }),
    ("VK_KHR_present_wait", |r| unsafe { numbered(r, true) }),
    ("VK_KHR_present_id2", |r| unsafe { numbered_again(r, false) }),
    ("VK_KHR_present_wait2", |r| unsafe { numbered_again(r, true) }),
    ("VK_EXT_present_timing", times_of_pictures),
    ("VK_EXT_hdr_metadata", bright_pictures),
    ("VK_KHR_display", screens),
    ("VK_KHR_get_display_properties2", screens_again),
    ("VK_EXT_display_control", |_| unknown(HANDS_OFF)),
    ("VK_EXT_direct_mode_display", |_| unknown(HANDS_OFF)),
    ("VK_EXT_acquire_drm_display", |_| unknown(HANDS_OFF)),
    ("VK_EXT_acquire_xlib_display", |_| unknown(HANDS_OFF)),
    ("VK_KHR_wayland_surface", wayland),
    ("VK_KHR_xlib_surface", xlib),
    ("VK_KHR_xcb_surface", xcb),
];

const HANDS_OFF: &str = "it would take a screen away from whoever uses it";

// ---- Surfaces ----

struct Surface<'a> {
    driver: &'a Driver,
    surface: vk::SurfaceKHR,
}

impl Drop for Surface<'_> {
    fn drop(&mut self) {
        unsafe {
            let p = self.driver.address(c"vkDestroySurfaceKHR");
            if !p.is_null() {
                let destroy: vk::PFN_vkDestroySurfaceKHR = std::mem::transmute(p);
                destroy(self.driver.instance.handle(), self.surface, std::ptr::null());
            }
        }
    }
}

unsafe fn without_a_screen<'a>(r: &Rig<'a>) -> Result<Surface<'a>, String> {
    if !r.offers("VK_EXT_headless_surface") {
        unknown("without a window there is no surface to try it with")?;
    }
    let t = table!(r, ext::headless_surface::InstanceFn);
    let (info, mut surface) = (vk::HeadlessSurfaceCreateInfoEXT::default(), vk::SurfaceKHR::null());
    (t.create_headless_surface_ext)(r.instance.handle(), &info, std::ptr::null(), &mut surface)
        .result()
        .told("vkCreateHeadlessSurfaceEXT")?;
    Ok(Surface { driver: r.driver, surface })
}

/// The queue can show pictures there, one after the other, and the surface says which ones.
unsafe fn ask(
    r: &Driver,
    surface: vk::SurfaceKHR,
) -> Result<(vk::SurfaceCapabilitiesKHR, vk::SurfaceFormatKHR), String> {
    let t = table!(r, khr::surface::InstanceFn);
    let mut can = vk::FALSE;
    (t.get_physical_device_surface_support_khr)(r.physical, r.family, surface, &mut can)
        .result()
        .told("vkGetPhysicalDeviceSurfaceSupportKHR")?;
    so(can == vk::TRUE, || "the queue cannot show anything there".into())?;
    let mut about = vk::SurfaceCapabilitiesKHR::default();
    (t.get_physical_device_surface_capabilities_khr)(r.physical, surface, &mut about)
        .result()
        .told("vkGetPhysicalDeviceSurfaceCapabilitiesKHR")?;
    so(about.min_image_count > 0 && about.max_image_extent.width > 0, || {
        format!("{} images, {} wide", about.min_image_count, about.max_image_extent.width)
    })?;
    let (mut count, mut formats) = (64, [vk::SurfaceFormatKHR::default(); 64]);
    (t.get_physical_device_surface_formats_khr)(r.physical, surface, &mut count, formats.as_mut_ptr())
        .result()
        .told("vkGetPhysicalDeviceSurfaceFormatsKHR")?;
    let formats = &formats[..count.min(64) as usize];
    let format = formats.iter().find(|f| f.format == FORMAT).or(formats.first()).ok_or("no formats")?;
    let (mut count, mut modes) = (16, [vk::PresentModeKHR::default(); 16]);
    (t.get_physical_device_surface_present_modes_khr)(r.physical, surface, &mut count, modes.as_mut_ptr())
        .result()
        .told("vkGetPhysicalDeviceSurfacePresentModesKHR")?;
    let fifo = modes[..count.min(16) as usize].contains(&vk::PresentModeKHR::FIFO);
    so(fifo, || "pictures cannot be shown one after the other".into())?;
    Ok((about, *format))
}

unsafe fn surface_without_a_screen(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    ask(r, s.surface).map(|_| ())
}

fn same_size(a: &vk::SurfaceCapabilitiesKHR, images: u32, size: vk::Extent2D) -> Outcome {
    so(a.min_image_count == images && a.max_image_extent == size, || {
        format!("{images} images of {}, not {} of {}", size.width, a.min_image_count, a.max_image_extent.width)
    })
}

unsafe fn second_answers(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    let (first, format) = ask(r, s.surface)?;
    let t = table!(r, khr::get_surface_capabilities2::InstanceFn);
    let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(s.surface);
    let mut second = vk::SurfaceCapabilities2KHR::default();
    (t.get_physical_device_surface_capabilities2_khr)(r.physical, &info, &mut second)
        .result()
        .told("vkGetPhysicalDeviceSurfaceCapabilities2KHR")?;
    let second = second.surface_capabilities;
    same_size(&first, second.min_image_count, second.max_image_extent)?;
    let (mut count, mut formats) = (64, [vk::SurfaceFormat2KHR::default(); 64]);
    (t.get_physical_device_surface_formats2_khr)(r.physical, &info, &mut count, formats.as_mut_ptr())
        .result()
        .told("vkGetPhysicalDeviceSurfaceFormats2KHR")?;
    let found = formats[..count.min(64) as usize].iter().any(|f| f.surface_format == format);
    so(found, || "one of the formats is gone".into())
}

unsafe fn answers_with_counters(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    let (first, _) = ask(r, s.surface)?;
    let t = table!(r, ext::display_surface_counter::InstanceFn);
    let mut second = vk::SurfaceCapabilities2EXT::default();
    (t.get_physical_device_surface_capabilities2_ext)(r.physical, s.surface, &mut second)
        .result()
        .told("vkGetPhysicalDeviceSurfaceCapabilities2EXT")?;
    same_size(&first, second.min_image_count, second.max_image_extent)
}

/// Each mode is at least related to itself.
unsafe fn related_modes(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    let t = table!(r, khr::get_surface_capabilities2::InstanceFn);
    let mut mode = vk::SurfacePresentModeEXT::default().present_mode(vk::PresentModeKHR::FIFO);
    let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(s.surface).push_next(&mut mode);
    let mut modes = [vk::PresentModeKHR::from_raw(-1); 16];
    let mut related = vk::SurfacePresentModeCompatibilityEXT::default().present_modes(&mut modes);
    let mut about = vk::SurfaceCapabilities2KHR::default().push_next(&mut related);
    (t.get_physical_device_surface_capabilities2_khr)(r.physical, &info, &mut about)
        .result()
        .told("vkGetPhysicalDeviceSurfaceCapabilities2KHR")?;
    let count = related.present_mode_count;
    so(modes[..count.min(16) as usize].contains(&vk::PresentModeKHR::FIFO), || {
        format!("{count} related modes, and the asked one is not among them")
    })
}

// ---- Swapchains ----

struct Chain<'a, 'b> {
    d: &'b Dev<'a>,
    t: ash::khr::swapchain::DeviceFn,
    chain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
}

impl<'a, 'b> Chain<'a, 'b> {
    unsafe fn new(
        d: &'b Dev<'a>,
        surface: vk::SurfaceKHR,
        flags: vk::SwapchainCreateFlagsKHR,
        next: *const c_void,
    ) -> Result<Self, String> {
        let (about, format) = ask(d.driver, surface)?;
        let t = table!(d, khr::swapchain::DeviceFn, some);
        let (min, max) = (about.min_image_extent, about.max_image_extent);
        let size = if about.current_extent.width == u32::MAX {
            vk::Extent2D { width: SIZE.clamp(min.width, max.width), height: SIZE.clamp(min.height, max.height) }
        } else {
            about.current_extent
        };
        let most = if about.max_image_count == 0 { u32::MAX } else { about.max_image_count };
        let wish = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED;
        so(about.supported_usage_flags.contains(wish), || {
            format!("the images can only be used for 0x{:x}", about.supported_usage_flags.as_raw())
        })?;
        let see_through = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|&a| about.supported_composite_alpha.contains(a));
        let mut info = vk::SwapchainCreateInfoKHR::default()
            .flags(flags)
            .surface(surface)
            .min_image_count(3.clamp(about.min_image_count, most))
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(size)
            .image_array_layers(1)
            .image_usage(wish)
            .pre_transform(about.current_transform)
            .composite_alpha(see_through.unwrap_or_default())
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true);
        info.p_next = next;
        let (device, mut chain) = (d.device.handle(), vk::SwapchainKHR::null());
        (t.create_swapchain_khr)(device, &info, std::ptr::null(), &mut chain).result().told("vkCreateSwapchainKHR")?;
        let destroy = t.destroy_swapchain_khr;
        d.later(move |_| destroy(device, chain, std::ptr::null()));
        let (mut count, mut images) = (16, vec![vk::Image::null(); 16]);
        (t.get_swapchain_images_khr)(device, chain, &mut count, images.as_mut_ptr())
            .result()
            .told("vkGetSwapchainImagesKHR")?;
        images.truncate(count as usize);
        so(count >= about.min_image_count, || format!("{count} images, not {}", about.min_image_count))?;
        Ok(Self { d, t, chain, images, format: format.format })
    }

    /// The image whose turn it is.
    unsafe fn take(&self) -> Result<u32, String> {
        let (d, mut i) = (self.d, u32::MAX);
        let none = vk::Semaphore::null();
        let got = (self.t.acquire_next_image_khr)(d.device.handle(), self.chain, 2_000_000_000, none, d.fence, &mut i);
        so(matches!(got, vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR), || {
            format!("vkAcquireNextImageKHR: {got:?}")
        })?;
        d.wait()?;
        so((i as usize) < self.images.len(), || format!("image {i} of {}", self.images.len()))?;
        Ok(i)
    }

    /// Paints the next image in a color, looks at it, and shows it.
    unsafe fn show(&self, color: [u8; 4], next: *const c_void) -> Outcome {
        let (d, i) = (self.d, self.take()?);
        let image = self.images[i as usize];
        let paint = vk::ClearColorValue { float32: color.map(|c| f32::from(c) / 255.0) };
        let (out, to) = (d.buffer(16)?, vk::ImageLayout::PRESENT_SRC_KHR);
        let pixel = vk::BufferImageCopy {
            image_subresource: layer(COLOR, 0, 0),
            image_offset: vk::Offset3D { x: 3, y: 3, z: 0 },
            image_extent: extent(1, 1),
            ..Default::default()
        };
        d.submit(|cmd| {
            d.prepare(cmd, image, COLOR);
            d.cmd_clear_color_image(cmd, image, GENERAL, &paint, &[whole(COLOR)]);
            d.barrier(cmd);
            d.cmd_copy_image_to_buffer(cmd, image, GENERAL, out.buffer, &[pixel]);
            d.relayout(cmd, image, COLOR, GENERAL, to);
        })?;
        // Red and blue may have changed places.
        let got = out.numbers(1)[0].to_ne_bytes();
        so(got[1].abs_diff(color[1]) <= 3, || format!("the image shows {got:?}, not {color:?}"))?;
        let (chains, indices) = ([self.chain], [i]);
        let mut info = vk::PresentInfoKHR::default().swapchains(&chains).image_indices(&indices);
        info.p_next = next;
        let got = (self.t.queue_present_khr)(d.queue, &info);
        so(matches!(got, vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR), || format!("vkQueuePresentKHR: {got:?}"))
    }
}

/// More pictures than there are images.
unsafe fn shown(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    let d = r.device(&[])?;
    let chain = Chain::new(&d, s.surface, Default::default(), std::ptr::null())?;
    for i in 0..chain.images.len() + 3 {
        chain.show(if i % 2 == 0 { GREEN } else { BLUE }, std::ptr::null())?;
    }
    Ok(())
}

/// The same image with and without a curve.
unsafe fn shown_in_two_formats(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    let d = r.device(&[])?;
    let (_, format) = ask(r, s.surface)?;
    let curved = match format.format {
        vk::Format::R8G8B8A8_UNORM => vk::Format::R8G8B8A8_SRGB,
        vk::Format::B8G8R8A8_UNORM => vk::Format::B8G8R8A8_SRGB,
        other => return unknown(&format!("format {} has no partner", other.as_raw())),
    };
    let formats = [format.format, curved];
    let list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    let chain = Chain::new(&d, s.surface, vk::SwapchainCreateFlagsKHR::MUTABLE_FORMAT, (&raw const list).cast())?;
    let (image, sampler) = (chain.images[chain.take()? as usize], d.sampler(&nearest())?);
    d.submit(|cmd| {
        d.prepare(cmd, image, COLOR);
        let gray = vk::ClearColorValue { float32: [188.0 / 255.0; 4] };
        d.cmd_clear_color_image(cmd, image, GENERAL, &gray, &[whole(COLOR)]);
    })?;
    for (format, want) in formats.into_iter().zip([188, 128]) {
        let view = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(whole(COLOR));
        same(d.texel(d.view(&view)?, sampler, [0.5, 0.5, 0.0])?, [want, want, want, 188])?;
    }
    so(chain.format == formats[0], || "the chain has another format".into())
}

/// A fence says when a picture was shown, and an image that nobody needs goes back.
unsafe fn given_back(r: &Rig, command: &CStr) -> Outcome {
    let s = without_a_screen(r)?;
    let mut f = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
    let d = r.device(chain!(f))?;
    must(f.swapchain_maintenance1, "swapchainMaintenance1")?;
    let release: vk::PFN_vkReleaseSwapchainImagesEXT = d.command(command)?;
    let chain = Chain::new(&d, s.surface, Default::default(), std::ptr::null())?;
    let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).told("vkCreateFence")?;
    d.later(move |d| d.destroy_fence(fence, None));
    let fences = [fence];
    let wish = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
    chain.show(GREEN, (&raw const wish).cast())?;
    d.wait_for_fences(&fences, true, 2_000_000_000).told("waiting for the picture to be shown")?;
    for _ in 0..chain.images.len() * 2 {
        let taken = [chain.take()?];
        let info = vk::ReleaseSwapchainImagesInfoEXT::default().swapchain(chain.chain).image_indices(&taken);
        release(d.device.handle(), &info).result().told(&command.to_string_lossy())?;
    }
    Ok(())
}

/// Pictures with numbers, and perhaps somebody who waits until the last one was shown.
unsafe fn numbered(r: &Rig, wait: bool) -> Outcome {
    let s = without_a_screen(r)?;
    let mut f = vk::PhysicalDevicePresentIdFeaturesKHR::default();
    let mut g = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
    let d = if wait { r.device(chain!(f, g))? } else { r.device(chain!(f))? };
    must(f.present_id, "presentId")?;
    let chain = Chain::new(&d, s.surface, Default::default(), std::ptr::null())?;
    for id in 1..=4 {
        let ids = [id];
        let number = vk::PresentIdKHR::default().present_ids(&ids);
        chain.show(GREEN, (&raw const number).cast())?;
    }
    if wait {
        must(g.present_wait, "presentWait")?;
        let t = table!(d, khr::present_wait::DeviceFn);
        let got = [(4, 2_000_000_000), (99, 1_000_000)]
            .map(|(id, time)| (t.wait_for_present_khr)(d.device.handle(), chain.chain, id, time));
        so(got == [vk::Result::SUCCESS, vk::Result::TIMEOUT], || format!("{got:?} for pictures 4 and 99"))?;
    }
    Ok(())
}

/// The same for surfaces that say whether they can do it.
unsafe fn numbered_again(r: &Rig, wait: bool) -> Outcome {
    #[repr(C)]
    struct Numbers {
        kind: i32,
        next: *const c_void,
        count: u32,
        ids: *const u64,
    }
    #[repr(C)]
    struct Wait {
        kind: i32,
        next: *const c_void,
        id: u64,
        timeout: u64,
    }
    let s = without_a_screen(r)?;
    let (mut ids, mut waits) = (Feature::<1>::new(1_000_479_000), Feature::<1>::new(1_000_480_000));
    let t = table!(r, khr::get_surface_capabilities2::InstanceFn);
    let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(s.surface);
    let mut about = vk::SurfaceCapabilities2KHR::default();
    about.p_next = if wait { join(chain!(ids, waits)) } else { join(chain!(ids)) };
    (t.get_physical_device_surface_capabilities2_khr)(r.physical, &info, &mut about)
        .result()
        .told("vkGetPhysicalDeviceSurfaceCapabilities2KHR")?;
    if ids.bits[0] == vk::FALSE || wait && waits.bits[0] == vk::FALSE {
        return unknown("a surface without a screen does not have it");
    }
    let (mut f, mut g) = (Feature::<1>::new(1_000_479_002), Feature::<1>::new(1_000_480_001));
    let d = if wait { r.device(chain!(f, g))? } else { r.device(chain!(f))? };
    must(f.bits[0], "presentId2")?;
    // VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR and VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR
    let flags = vk::SwapchainCreateFlagsKHR::from_raw(if wait { 0xC0 } else { 0x40 });
    let chain = Chain::new(&d, s.surface, flags, std::ptr::null())?;
    for id in 1..=4u64 {
        let number = Numbers { kind: 1_000_479_001, next: std::ptr::null(), count: 1, ids: &id };
        chain.show(GREEN, (&raw const number).cast())?;
    }
    if wait {
        must(g.bits[0], "presentWait2")?;
        let wait: unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const Wait) -> vk::Result =
            d.command(c"vkWaitForPresent2KHR")?;
        let got = [(4, 2_000_000_000), (99, 1_000_000)].map(|(id, timeout)| {
            let info = Wait { kind: 1_000_480_002, next: std::ptr::null(), id, timeout };
            wait(d.device.handle(), chain.chain, &info)
        });
        so(got == [vk::Result::SUCCESS, vk::Result::TIMEOUT], || format!("{got:?} for pictures 4 and 99"))?;
    }
    Ok(())
}

/// Only a screen has a time at which it shows something.
unsafe fn times_of_pictures(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    let t = table!(r, khr::get_surface_capabilities2::InstanceFn);
    let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(s.surface);
    let (mut times, mut about) = (Feature::<4>::new(1_000_208_008), vk::SurfaceCapabilities2KHR::default());
    about.p_next = (&raw mut times).cast();
    (t.get_physical_device_surface_capabilities2_khr)(r.physical, &info, &mut about)
        .result()
        .told("vkGetPhysicalDeviceSurfaceCapabilities2KHR")?;
    unknown("a surface without a screen does not have it")
}

/// Says how bright the pictures get. There is nobody who could see it.
unsafe fn bright_pictures(r: &Rig) -> Outcome {
    let s = without_a_screen(r)?;
    let d = r.device(&[])?;
    let t = table!(d, ext::hdr_metadata::DeviceFn);
    let chain = Chain::new(&d, s.surface, Default::default(), std::ptr::null())?;
    let about = vk::HdrMetadataEXT::default().max_luminance(1000.0).min_luminance(0.01).max_content_light_level(800.0);
    (t.set_hdr_metadata_ext)(d.device.handle(), 1, &chain.chain, &about);
    (0..4).try_for_each(|_| chain.show(GREEN, std::ptr::null()))
}

// ---- Screens and windows ----

/// The screens of the GPU, if it has any.
unsafe fn all_screens(r: &Rig) -> Result<Vec<vk::DisplayPropertiesKHR<'static>>, String> {
    let t = table!(r, khr::display::InstanceFn);
    let (mut count, mut list) = (8, vec![vk::DisplayPropertiesKHR::default(); 8]);
    let got = (t.get_physical_device_display_properties_khr)(r.physical, &mut count, list.as_mut_ptr());
    so(got.as_raw() >= 0, || format!("vkGetPhysicalDeviceDisplayPropertiesKHR: {got:?}"))?;
    list.truncate(count as usize);
    if list.is_empty() {
        unknown("no screen belongs to this GPU")?;
    }
    Ok(list)
}

/// Each screen has a size, a mode that fills it, and some plane that can show something.
unsafe fn screens(r: &Rig) -> Outcome {
    let t = table!(r, khr::display::InstanceFn);
    for screen in all_screens(r)? {
        let size = screen.physical_resolution;
        so(size.width > 0 && size.height > 0, || format!("a screen of {}×{}", size.width, size.height))?;
        let (mut count, mut modes) = (64, [vk::DisplayModePropertiesKHR::default(); 64]);
        let got = (t.get_display_mode_properties_khr)(r.physical, screen.display, &mut count, modes.as_mut_ptr());
        so(got.as_raw() >= 0, || format!("vkGetDisplayModePropertiesKHR: {got:?}"))?;
        let fills = modes[..count.min(64) as usize].iter().any(|m| m.parameters.visible_region == size);
        so(fills, || format!("none of {count} modes has {}×{}", size.width, size.height))?;
    }
    let (mut count, mut planes) = (16, [vk::DisplayPlanePropertiesKHR::default(); 16]);
    let got = (t.get_physical_device_display_plane_properties_khr)(r.physical, &mut count, planes.as_mut_ptr());
    so(got.as_raw() >= 0 && count > 0, || format!("{count} planes, {got:?}"))
}

unsafe fn screens_again(r: &Rig) -> Outcome {
    let first = all_screens(r)?;
    let t = table!(r, khr::get_display_properties2::InstanceFn);
    let (mut count, mut list) = (8, [vk::DisplayProperties2KHR::default(); 8]);
    let got = (t.get_physical_device_display_properties2_khr)(r.physical, &mut count, list.as_mut_ptr());
    so(got.as_raw() >= 0, || format!("vkGetPhysicalDeviceDisplayProperties2KHR: {got:?}"))?;
    let second: Vec<_> =
        list[..count.min(8) as usize].iter().map(|p| p.display_properties.physical_resolution).collect();
    let equal = first.iter().map(|p| p.physical_resolution).eq(second);
    so(equal, || "both answers differ".into())
}

/// A command of a library that may not be there.
#[cfg(target_os = "linux")]
unsafe fn from_library<F: Copy>(library: &CStr, name: &CStr) -> Option<F> {
    let handle = libc::dlopen(library.as_ptr(), libc::RTLD_NOW);
    if handle.is_null() {
        return None;
    }
    let p = libc::dlsym(handle, name.as_ptr());
    (!p.is_null()).then(|| std::mem::transmute_copy(&p))
}

#[cfg(target_os = "linux")]
type Object = *mut c_void;

/// A surface of a compositor. Without a role it never shows up anywhere.
#[cfg(target_os = "linux")]
unsafe fn wayland(r: &Rig) -> Outcome {
    unsafe extern "C" fn found(data: Object, registry: Object, name: u32, interface: *const libc::c_char, _: u32) {
        let data = &mut *data.cast::<(u32, Object)>();
        if CStr::from_ptr(interface) == c"wl_compositor" {
            *data = (name, registry);
        }
    }
    unsafe extern "C" fn lost(_: Object, _: Object, _: u32) {}
    type Make = unsafe extern "C" fn(Object, u32, *const c_void, ...) -> Object;
    type Listen = unsafe extern "C" fn(Object, *const *const c_void, Object) -> i32;
    const LIBRARY: &CStr = c"libwayland-client.so.0";
    let commands = (
        from_library::<unsafe extern "C" fn(*const libc::c_char) -> Object>(LIBRARY, c"wl_display_connect"),
        from_library::<unsafe extern "C" fn(Object) -> i32>(LIBRARY, c"wl_display_roundtrip"),
        from_library::<unsafe extern "C" fn(Object)>(LIBRARY, c"wl_display_disconnect"),
        from_library::<Make>(LIBRARY, c"wl_proxy_marshal_constructor"),
        from_library::<Listen>(LIBRARY, c"wl_proxy_add_listener"),
        from_library::<*const c_void>(LIBRARY, c"wl_registry_interface"),
        from_library::<*const *const libc::c_char>(LIBRARY, c"wl_compositor_interface"),
        from_library::<*const c_void>(LIBRARY, c"wl_surface_interface"),
    );
    let (
        Some(connect),
        Some(sync),
        Some(leave),
        Some(make),
        Some(listen),
        Some(registry),
        Some(compositor),
        Some(surface),
    ) = commands
    else {
        return unknown("there is no library for compositors");
    };
    let display = connect(std::ptr::null());
    if display.is_null() {
        return unknown("there is no compositor");
    }
    let nothing: Object = std::ptr::null_mut();
    let mut place = (0u32, nothing);
    let listener = [found as *const c_void, lost as *const c_void];
    let list = make(display, 1, registry, nothing); // wl_display.get_registry
    listen(list, listener.as_ptr(), (&raw mut place).cast());
    sync(display);
    let outcome = if place.1.is_null() {
        unknown("the compositor makes no surfaces")
    } else {
        // wl_registry.bind and wl_compositor.create_surface
        let maker = make(list, 0, compositor.cast(), place.0, *compositor, 1u32, nothing);
        let window = make(maker, 0, surface, nothing);
        on_wayland(r, display, window)
    };
    leave(display);
    outcome
}

#[cfg(target_os = "linux")]
unsafe fn on_wayland(r: &Rig, display: Object, window: Object) -> Outcome {
    let t = table!(r, khr::wayland_surface::InstanceFn);
    let can = (t.get_physical_device_wayland_presentation_support_khr)(r.physical, r.family, display);
    must(can, "showing pictures with a compositor")?;
    let info = vk::WaylandSurfaceCreateInfoKHR::default().display(display).surface(window);
    let mut surface = vk::SurfaceKHR::null();
    (t.create_wayland_surface_khr)(r.instance.handle(), &info, std::ptr::null(), &mut surface)
        .result()
        .told("vkCreateWaylandSurfaceKHR")?;
    let s = Surface { driver: r.driver, surface };
    ask(r, s.surface).map(|_| ())
}

/// The window behind all others, which is only asked what it could show.
#[cfg(target_os = "linux")]
unsafe fn xlib(r: &Rig) -> Outcome {
    const LIBRARY: &CStr = c"libX11.so.6";
    let commands = (
        from_library::<unsafe extern "C" fn(*const libc::c_char) -> Object>(LIBRARY, c"XOpenDisplay"),
        from_library::<unsafe extern "C" fn(Object) -> libc::c_ulong>(LIBRARY, c"XDefaultRootWindow"),
        from_library::<unsafe extern "C" fn(Object) -> i32>(LIBRARY, c"XCloseDisplay"),
    );
    let (Some(open), Some(root), Some(close)) = commands else { return unknown("there is no library for X") };
    let display = open(std::ptr::null());
    if display.is_null() {
        return unknown("there is no X server");
    }
    let window = root(display);
    let outcome = (|| {
        let t = table!(r, khr::xlib_surface::InstanceFn);
        let info = vk::XlibSurfaceCreateInfoKHR::default().dpy(display).window(window);
        let mut surface = vk::SurfaceKHR::null();
        (t.create_xlib_surface_khr)(r.instance.handle(), &info, std::ptr::null(), &mut surface)
            .result()
            .told("vkCreateXlibSurfaceKHR")?;
        let s = Surface { driver: r.driver, surface };
        ask(r, s.surface).map(|_| ())
    })();
    close(display);
    outcome
}

#[cfg(target_os = "linux")]
unsafe fn xcb(r: &Rig) -> Outcome {
    /// `xcb_screen_iterator_t`. A screen starts with the number of its window.
    #[repr(C)]
    struct Screens {
        first: *const u32,
        rest: i32,
        index: i32,
    }
    type Connect = unsafe extern "C" fn(*const libc::c_char, *mut i32) -> Object;
    const LIBRARY: &CStr = c"libxcb.so.1";
    let commands = (
        from_library::<Connect>(LIBRARY, c"xcb_connect"),
        from_library::<unsafe extern "C" fn(Object) -> i32>(LIBRARY, c"xcb_connection_has_error"),
        from_library::<unsafe extern "C" fn(Object) -> Object>(LIBRARY, c"xcb_get_setup"),
        from_library::<unsafe extern "C" fn(Object) -> Screens>(LIBRARY, c"xcb_setup_roots_iterator"),
        from_library::<unsafe extern "C" fn(Object)>(LIBRARY, c"xcb_disconnect"),
    );
    let (Some(connect), Some(failed), Some(setup), Some(screens), Some(leave)) = commands else {
        return unknown("there is no library for X");
    };
    let connection = connect(std::ptr::null(), std::ptr::null_mut());
    let outcome = if failed(connection) != 0 {
        unknown("there is no X server")
    } else {
        let window = *screens(setup(connection)).first;
        (|| {
            let t = table!(r, khr::xcb_surface::InstanceFn);
            let info = vk::XcbSurfaceCreateInfoKHR::default().connection(connection).window(window);
            let mut surface = vk::SurfaceKHR::null();
            (t.create_xcb_surface_khr)(r.instance.handle(), &info, std::ptr::null(), &mut surface)
                .result()
                .told("vkCreateXcbSurfaceKHR")?;
            let s = Surface { driver: r.driver, surface };
            ask(r, s.surface).map(|_| ())
        })()
    };
    leave(connection);
    outcome
}

#[cfg(not(target_os = "linux"))]
unsafe fn wayland(_: &Rig) -> Outcome {
    unknown("there is no compositor")
}

#[cfg(not(target_os = "linux"))]
unsafe fn xlib(_: &Rig) -> Outcome {
    unknown("there is no X server")
}

#[cfg(not(target_os = "linux"))]
unsafe fn xcb(_: &Rig) -> Outcome {
    unknown("there is no X server")
}
