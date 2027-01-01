//! Uses each optional feature and each extension of Vulkan that a driver
//! offers, and looks at what it did.
//!
//! Every check makes a device of its own, on which nothing is switched on but
//! what it tries and what that needs. Most of them draw a picture of 16 by 16
//! pixels or let a shader write some numbers, in a way that only works with
//! the extension. Their shaders lie in `shaders/ext`.
//!
//! The device stays one of Vulkan 1.0, like everywhere in this program: what
//! later versions took into the core is used under the name of its extension.

// Chains of structures are put together by hand.
#![allow(clippy::field_reassign_with_default)]

use super::extensions::{unknown, wanted, Event, Outcome};
use super::{driver_features, vulkan_ffi};
use ash::vk::{self, Handle};
use std::cell::RefCell;
use std::ffi::{c_void, CStr, CString};
use std::ops::Deref;

mod features;
mod memory;
mod passes;
mod pipelines;
mod present;
mod shaders;
mod textures;

/// An extension or an optional feature, and how to see it at work.
type Check = (&'static str, unsafe fn(&Rig) -> Outcome);

fn checks() -> impl Iterator<Item = &'static Check> {
    let all = [
        features::CHECKS,
        memory::CHECKS,
        passes::CHECKS,
        pipelines::CHECKS,
        textures::CHECKS,
        shaders::CHECKS,
        present::CHECKS,
    ];
    all.into_iter().flatten().filter(|c| wanted(c.0))
}

/// Side length of the picture that the checks draw.
const SIZE: u32 = 16;
const PIXELS: usize = (SIZE * SIZE) as usize;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
const GRAPHICS: vk::PipelineBindPoint = vk::PipelineBindPoint::GRAPHICS;
const COMPUTE: vk::PipelineBindPoint = vk::PipelineBindPoint::COMPUTE;
const ONE: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_1;
const FOUR: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

const BLACK: [u8; 4] = [0, 0, 0, 0];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

/// Tries what the driver offers, except the first `skip` of it.
pub fn run(allow_software: bool, skip: usize, tell: &mut dyn FnMut(Event)) -> Result<(), String> {
    // The choice of the GPU is the same as for every other test.
    let info = vulkan_ffi::create_context(allow_software).map_err(|(en, _)| en)?.info.clone();
    tell(Event::Info(info.clone()));
    let driver = unsafe { Driver::new(&info.driver_renderer) }?;
    let (due, absent): (Vec<&Check>, Vec<&Check>) = checks().partition(|c| driver.offers(c.0));
    tell(Event::Plan(due.len(), absent.iter().map(|c| c.0.to_string()).collect()));
    for &&(name, check) in due.iter().skip(skip) {
        tell(Event::Start(name.into()));
        let outcome = unsafe { check(&Rig { driver: &driver, name }) };
        tell(Event::Done(name.into(), outcome.err()));
    }
    Ok(())
}

/// The command behind a result that is an error.
trait Told<T> {
    fn told(self, command: &str) -> Result<T, String>;
}

impl<T> Told<T> for Result<T, vk::Result> {
    fn told(self, command: &str) -> Result<T, String> {
        self.map_err(|e| format!("{command}: {e:?}"))
    }
}

/// Anything that has to be true.
fn so(right: bool, why: impl FnOnce() -> String) -> Outcome {
    right.then_some(()).ok_or_else(why)
}

/// A bit that says whether a part of the extension is there. Some have to be.
fn must(bit: vk::Bool32, name: &str) -> Outcome {
    so(bit == vk::TRUE, || format!("the feature {name} is not there"))
}

fn same(got: [u8; 4], want: [u8; 4]) -> Outcome {
    let near = got.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 3);
    so(near, || format!("the picture shows {got:?}, not {want:?}"))
}

fn same_numbers(got: &[u32], want: &[u32]) -> Outcome {
    so(got == want, || format!("the buffer has {got:?}, not {want:?}"))
}

/// A structure for a chain, whatever its type is.
macro_rules! chain {
    ($($s:expr),* $(,)?) => { &[$((&raw mut $s).cast::<c_void>()),*] };
}
use chain;

/// The commands of an extension. All of them have to be there, unless `some`
/// says that a few belong to other extensions as well.
macro_rules! table {
    ($d:expr, $($path:ident)::+, some) => {
        ash::$($path)::+::load(|name: &CStr| $d.address(name))
    };
    ($d:expr, $($path:ident)::+) => {{
        let mut missing = None;
        let table = ash::$($path)::+::load(|name: &CStr| {
            let p = $d.address(name);
            if p.is_null() {
                missing.get_or_insert(format!("{} is missing", name.to_string_lossy()));
            }
            p
        });
        if let Some(missing) = missing {
            return Err(missing);
        }
        table
    }};
}
use table;

/// The features of an extension that the crate does not know: as many bits as it has.
#[repr(C)]
struct Feature<const N: usize> {
    kind: i32,
    next: *mut c_void,
    bits: [vk::Bool32; N],
}

impl<const N: usize> Feature<N> {
    fn new(kind: i32) -> Self {
        Self { kind, next: std::ptr::null_mut(), bits: [0; N] }
    }
}

/// The code of a shader of `shaders/ext`.
macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/ext/", $name, ".spv")).as_slice()
    };
}
use spv;

// ---- The driver ----

/// What is there before there is a device.
struct Driver {
    entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    /// The queues that draw.
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    /// The extensions of the instance, all of which are switched on if they are in `INSTANCE`.
    of_instance: Vec<String>,
    of_device: Vec<String>,
    optional: Vec<String>,
}

/// Extensions of the instance that the checks use.
const INSTANCE: &[&str] = &[
    "VK_KHR_get_physical_device_properties2",
    "VK_KHR_device_group_creation",
    "VK_KHR_external_memory_capabilities",
    "VK_KHR_external_fence_capabilities",
    "VK_KHR_external_semaphore_capabilities",
    "VK_KHR_surface",
    "VK_KHR_get_surface_capabilities2",
    "VK_KHR_surface_maintenance1",
    "VK_KHR_display",
    "VK_KHR_get_display_properties2",
    "VK_KHR_wayland_surface",
    "VK_KHR_xlib_surface",
    "VK_KHR_xcb_surface",
    "VK_KHR_portability_enumeration",
    "VK_EXT_headless_surface",
    "VK_EXT_display_surface_counter",
    "VK_EXT_surface_maintenance1",
    "VK_EXT_debug_report",
    "VK_EXT_debug_utils",
];

fn name_of(p: &vk::ExtensionProperties) -> String {
    p.extension_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn pointers(names: &[CString]) -> Vec<*const std::ffi::c_char> {
    names.iter().map(|n| n.as_ptr()).collect()
}

impl Driver {
    unsafe fn new(gpu: &str) -> Result<Self, String> {
        let get_instance_proc_addr = vulkan_ffi::loader().ok_or("no Vulkan loader")?;
        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: std::mem::transmute::<*const c_void, vk::PFN_vkGetInstanceProcAddr>(
                get_instance_proc_addr,
            ),
        });
        let of_instance: Vec<String> = entry
            .enumerate_instance_extension_properties(None)
            .told("vkEnumerateInstanceExtensionProperties")?
            .iter()
            .map(name_of)
            .collect();
        let names: Vec<CString> = INSTANCE
            .iter()
            .filter(|n| of_instance.iter().any(|o| o == *n))
            .map(|n| CString::new(*n).unwrap())
            .collect();
        let portable = of_instance.iter().any(|n| n == "VK_KHR_portability_enumeration");
        let flags = if portable {
            vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
        } else {
            vk::InstanceCreateFlags::empty()
        };
        let app = vk::ApplicationInfo::default().application_name(c"gizlet-gpu-bench").api_version(vk::API_VERSION_1_0);
        let names = pointers(&names);
        let info =
            vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&names).flags(flags);
        let instance = entry.create_instance(&info, None).told("vkCreateInstance")?;
        let physical = instance
            .enumerate_physical_devices()
            .told("vkEnumeratePhysicalDevices")?
            .into_iter()
            .find(|&p| {
                let name = instance.get_physical_device_properties(p);
                name.device_name_as_c_str().is_ok_and(|n| n.to_string_lossy().trim() == gpu)
            })
            .ok_or_else(|| format!("{gpu} is gone"))?;
        let families = instance.get_physical_device_queue_family_properties(physical);
        let draws = |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let family = families.iter().position(draws).ok_or("no queue that draws")?;
        let of_device = instance
            .enumerate_device_extension_properties(physical)
            .told("vkEnumerateDeviceExtensionProperties")?
            .iter()
            .map(name_of)
            .collect();
        let bits = instance.get_physical_device_features(physical);
        let bits: [vk::Bool32; 55] = std::mem::transmute(bits);
        let optional = driver_features::OPTIONAL.iter().zip(bits).filter(|(_, b)| *b == vk::TRUE);
        Ok(Self {
            memory: instance.get_physical_device_memory_properties(physical),
            limits: instance.get_physical_device_properties(physical).limits,
            family: family as u32,
            optional: optional.map(|(n, _)| n.to_string()).collect(),
            entry,
            instance,
            physical,
            of_instance,
            of_device,
        })
    }

    fn offers(&self, name: &str) -> bool {
        [&self.of_device, &self.of_instance, &self.optional].into_iter().flatten().any(|n| n == name)
    }

    /// The address of a command of the instance.
    unsafe fn address(&self, name: &CStr) -> *const c_void {
        let get = self.entry.static_fn().get_instance_proc_addr;
        std::mem::transmute(get(self.instance.handle(), name.as_ptr()))
    }

    /// More about the device, as far as it is known to the structures of the chain.
    unsafe fn properties(&self, chain: &[*mut c_void]) -> Outcome {
        so(self.offers("VK_KHR_get_physical_device_properties2"), || "nobody can be asked about it".into())?;
        let ask = table!(self, khr::get_physical_device_properties2::InstanceFn);
        let mut all = vk::PhysicalDeviceProperties2::default();
        all.p_next = join(chain);
        (ask.get_physical_device_properties2_khr)(self.physical, &mut all);
        Ok(())
    }

    fn memory_type(&self, types: u32, flags: vk::MemoryPropertyFlags) -> Result<u32, String> {
        let fits =
            |i: &u32| types >> i & 1 == 1 && self.memory.memory_types[*i as usize].property_flags.contains(flags);
        (0..self.memory.memory_type_count).find(fits).ok_or_else(|| "no memory of this kind".into())
    }
}

/// Makes a chain of structures and returns its start.
unsafe fn join(chain: &[*mut c_void]) -> *mut c_void {
    for pair in chain.windows(2) {
        (*pair[0].cast::<vk::BaseOutStructure>()).p_next = pair[1].cast();
    }
    chain.first().copied().unwrap_or(std::ptr::null_mut())
}

/// The extensions that an extension needs on a device of Vulkan 1.0, from Khronos' registry.
const NEEDS: &[(&str, &[&str])] = &[
    ("VK_EXT_attachment_feedback_loop_dynamic_state", &["VK_EXT_attachment_feedback_loop_layout"]),
    ("VK_EXT_border_color_swizzle", &["VK_EXT_custom_border_color"]),
    ("VK_EXT_display_control", &["VK_KHR_swapchain"]),
    ("VK_EXT_dynamic_rendering_unused_attachments", &["VK_KHR_dynamic_rendering"]),
    ("VK_EXT_external_memory_acquire_unmodified", &["VK_KHR_external_memory"]),
    ("VK_EXT_external_memory_dma_buf", &["VK_KHR_external_memory_fd"]),
    ("VK_EXT_global_priority_query", &["VK_EXT_global_priority"]),
    ("VK_EXT_graphics_pipeline_library", &["VK_KHR_pipeline_library"]),
    ("VK_EXT_hdr_metadata", &["VK_KHR_swapchain"]),
    ("VK_EXT_host_image_copy", &["VK_KHR_copy_commands2", "VK_KHR_format_feature_flags2"]),
    ("VK_EXT_image_2d_view_of_3d", &["VK_KHR_maintenance1"]),
    (
        "VK_EXT_image_drm_format_modifier",
        &["VK_KHR_bind_memory2", "VK_KHR_sampler_ycbcr_conversion", "VK_KHR_image_format_list"],
    ),
    ("VK_EXT_image_sliced_view_of_3d", &["VK_KHR_maintenance1"]),
    ("VK_EXT_inline_uniform_block", &["VK_KHR_maintenance1"]),
    ("VK_EXT_map_memory_placed", &["VK_KHR_map_memory2"]),
    ("VK_EXT_multisampled_render_to_single_sampled", &["VK_KHR_create_renderpass2", "VK_KHR_depth_stencil_resolve"]),
    ("VK_EXT_present_timing", &["VK_KHR_swapchain", "VK_KHR_present_id2", "VK_KHR_calibrated_timestamps"]),
    ("VK_EXT_queue_family_foreign", &["VK_KHR_external_memory"]),
    ("VK_EXT_shader_module_identifier", &["VK_EXT_pipeline_creation_cache_control"]),
    ("VK_EXT_swapchain_maintenance1", &["VK_KHR_swapchain"]),
    ("VK_KHR_16bit_storage", &["VK_KHR_storage_buffer_storage_class"]),
    ("VK_KHR_8bit_storage", &["VK_KHR_storage_buffer_storage_class"]),
    ("VK_KHR_buffer_device_address", &["VK_KHR_device_group"]),
    ("VK_KHR_create_renderpass2", &["VK_KHR_multiview", "VK_KHR_maintenance2"]),
    ("VK_KHR_dedicated_allocation", &["VK_KHR_get_memory_requirements2"]),
    ("VK_KHR_depth_stencil_resolve", &["VK_KHR_create_renderpass2"]),
    ("VK_KHR_dynamic_rendering", &["VK_KHR_depth_stencil_resolve"]),
    ("VK_KHR_dynamic_rendering_local_read", &["VK_KHR_dynamic_rendering"]),
    ("VK_KHR_external_fence_fd", &["VK_KHR_external_fence"]),
    ("VK_KHR_external_memory_fd", &["VK_KHR_external_memory"]),
    ("VK_KHR_external_semaphore_fd", &["VK_KHR_external_semaphore"]),
    ("VK_KHR_imageless_framebuffer", &["VK_KHR_maintenance2", "VK_KHR_image_format_list"]),
    ("VK_KHR_pipeline_binary", &["VK_KHR_maintenance5"]),
    ("VK_KHR_present_id", &["VK_KHR_swapchain"]),
    ("VK_KHR_present_id2", &["VK_KHR_swapchain"]),
    ("VK_KHR_present_wait", &["VK_KHR_swapchain", "VK_KHR_present_id"]),
    ("VK_KHR_present_wait2", &["VK_KHR_swapchain", "VK_KHR_present_id2"]),
    (
        "VK_KHR_sampler_ycbcr_conversion",
        &["VK_KHR_maintenance1", "VK_KHR_bind_memory2", "VK_KHR_get_memory_requirements2"],
    ),
    ("VK_KHR_separate_depth_stencil_layouts", &["VK_KHR_create_renderpass2"]),
    ("VK_KHR_swapchain_maintenance1", &["VK_KHR_swapchain"]),
    ("VK_KHR_swapchain_mutable_format", &["VK_KHR_swapchain", "VK_KHR_maintenance2", "VK_KHR_image_format_list"]),
    ("VK_KHR_variable_pointers", &["VK_KHR_storage_buffer_storage_class"]),
];

// ---- A device ----

/// What a check starts from: the driver, and the name of what it has to try.
struct Rig<'a> {
    driver: &'a Driver,
    name: &'static str,
}

impl Deref for Rig<'_> {
    type Target = Driver;
    fn deref(&self) -> &Driver {
        self.driver
    }
}

type Trash = Box<dyn FnOnce(&ash::Device)>;

struct Dev<'a> {
    driver: &'a Driver,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// What has to go before the device does, the last one first.
    trash: RefCell<Vec<Trash>>,
}

impl Deref for Dev<'_> {
    type Target = ash::Device;
    fn deref(&self) -> &ash::Device {
        &self.device
    }
}

impl Drop for Dev<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for forget in self.trash.take().into_iter().rev() {
                forget(&self.device);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
        }
    }
}

impl<'a> Rig<'a> {
    /// A device with the extension, and with the features in the chain as far as there are any.
    unsafe fn device(&self, features: &[*mut c_void]) -> Result<Dev<'a>, String> {
        self.device_with(&[], features, std::ptr::null_mut())
    }

    /// The same with more extensions, and with something else for `VkDeviceCreateInfo`.
    unsafe fn device_with(
        &self,
        more: &[&str],
        features: &[*mut c_void],
        next: *mut c_void,
    ) -> Result<Dev<'a>, String> {
        let mut names: Vec<&str> = more.to_vec();
        if self.of_device.iter().any(|n| n == self.name) {
            names.push(self.name);
        }
        let mut i = 0;
        while i < names.len() {
            let name = names[i];
            for need in NEEDS.iter().filter(|(n, _)| *n == name).flat_map(|(_, needs)| needs.iter()) {
                if !names.contains(need) {
                    names.push(need);
                }
            }
            i += 1;
        }
        // What a shader reads behind a buffer is nobody's business but that of two checks.
        let robust = self.name == "robustBufferAccess";
        if let Some(missing) = names.iter().find(|n| !self.of_device.iter().any(|o| o == *n)) {
            return Err(format!("it needs {missing}, which the driver does not offer"));
        }
        if self.offers("VK_KHR_portability_subset") {
            names.push("VK_KHR_portability_subset");
        }
        let names: Vec<CString> = names.iter().map(|n| CString::new(*n).unwrap()).collect();
        let names = pointers(&names);
        let mut all = vk::PhysicalDeviceFeatures2::default();
        let ask_more = self.of_instance.iter().any(|n| n == "VK_KHR_get_physical_device_properties2");
        if ask_more {
            let ask = table!(self, khr::get_physical_device_properties2::InstanceFn);
            all.p_next = join(features);
            (ask.get_physical_device_features2_khr)(self.physical, &mut all);
            all.features.robust_buffer_access &= u32::from(robust);
            if let (Some(last), false) = (features.last(), next.is_null()) {
                (*last.cast::<vk::BaseOutStructure>()).p_next = next.cast();
            } else if features.is_empty() {
                all.p_next = next;
            }
        } else if !features.is_empty() {
            return Err("nobody can be asked about its features".into());
        } else {
            all.features = self.instance.get_physical_device_features(self.physical);
            all.features.robust_buffer_access &= u32::from(robust);
        }
        let priority = [1.0];
        let queue = [vk::DeviceQueueCreateInfo::default().queue_family_index(self.family).queue_priorities(&priority)];
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queue).enabled_extension_names(&names);
        if ask_more {
            info.p_next = (&raw const all).cast();
        } else {
            info = info.enabled_features(&all.features);
            info.p_next = next;
        }
        let device = self.instance.create_device(self.physical, &info, None).told("vkCreateDevice")?;
        Dev::new(self.driver, device)
    }
}

/// Memory that the CPU sees as well.
#[derive(Clone, Copy)]
struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: *mut u8,
}

impl Buffer {
    unsafe fn numbers(&self, count: usize) -> Vec<u32> {
        std::slice::from_raw_parts(self.address.cast::<u32>(), count).to_vec()
    }

    unsafe fn floats(&self, count: usize) -> Vec<f32> {
        std::slice::from_raw_parts(self.address.cast::<f32>(), count).to_vec()
    }

    unsafe fn write<T: Copy>(&self, offset: usize, data: &[T]) {
        std::ptr::copy_nonoverlapping(data.as_ptr().cast(), self.address.add(offset), size_of_val(data));
    }
}

#[derive(Clone, Copy)]
struct Image {
    image: vk::Image,
    view: vk::ImageView,
}

/// A picture that can be drawn, perhaps with a depth.
#[derive(Clone, Copy)]
struct Canvas {
    color: Image,
    depth: Option<Image>,
    pass: vk::RenderPass,
    fbo: vk::Framebuffer,
}

/// What a shader gets to see.
#[derive(Clone, Copy)]
enum Res {
    Storage(Buffer),
    Uniform(Buffer),
    Texture(vk::ImageView, vk::Sampler),
    Image(vk::ImageView),
    /// A texture in a layout of its own.
    TextureIn(vk::ImageView, vk::Sampler, vk::ImageLayout),
    /// A texture whose sampler is a part of the layout.
    TextureWith(vk::ImageView, vk::Sampler),
    /// What the render pass has drawn at the same place.
    Input(vk::ImageView),
    /// A buffer whose numbers are texels.
    Texels(vk::BufferView),
}

impl Res {
    fn kind(&self) -> vk::DescriptorType {
        match self {
            Res::Storage(_) => vk::DescriptorType::STORAGE_BUFFER,
            Res::Uniform(_) => vk::DescriptorType::UNIFORM_BUFFER,
            Res::Texture(..) | Res::TextureIn(..) | Res::TextureWith(..) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Res::Image(_) => vk::DescriptorType::STORAGE_IMAGE,
            Res::Input(_) => vk::DescriptorType::INPUT_ATTACHMENT,
            Res::Texels(_) => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        }
    }
}

#[derive(Clone, Copy)]
struct Set {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
}

/// A rectangle in pixels, its depth and its color.
type Rect = ([f32; 4], f32, [u8; 4]);

const LEFT: [f32; 4] = [0.0, 0.0, 8.0, 16.0];
const RIGHT: [f32; 4] = [8.0, 0.0, 16.0, 16.0];
const TOP: [f32; 4] = [0.0, 0.0, 16.0, 8.0];
const ALL: [f32; 4] = [0.0, 0.0, 16.0, 16.0];
/// The edge runs through the middle of a column of pixels.
const TO_THE_MIDDLE: [f32; 4] = [0.0, 0.0, 8.5, 16.0];

/// Four numbers for the place and four for the color.
type Vertex = [f32; 8];

fn corners(&([x0, y0, x1, y1], z, color): &Rect) -> [Vertex; 6] {
    let [r, g, b, a] = color.map(|c| f32::from(c) / 255.0);
    [(x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)]
        .map(|(x, y)| [x / 8.0 - 1.0, y / 8.0 - 1.0, z, 1.0, r, g, b, a])
}

/// The pixels of a picture, row by row from the top.
struct Picture(Vec<[u8; 4]>);

impl Picture {
    fn at(&self, x: u32, y: u32) -> [u8; 4] {
        self.0[(y * SIZE + x) as usize]
    }

    /// The left and the right half are right.
    fn halves(&self, left: [u8; 4], right: [u8; 4]) -> Outcome {
        same(self.at(3, 8), left)?;
        same(self.at(12, 8), right)
    }

    fn count(&self, color: [u8; 4]) -> usize {
        self.0.iter().filter(|&&p| same(p, color).is_ok()).count()
    }

    /// Green on the left, nothing on the right, and something between them in the middle.
    fn smooth(&self) -> Outcome {
        self.halves(GREEN, BLACK)?;
        let edge = self.at(8, 8);
        so((60..=195).contains(&edge[1]), || format!("the edge shows {edge:?}, which has no samples"))
    }
}

/// Everything about a pipeline that a check may want to change.
struct Recipe<'a> {
    stages: Vec<(vk::ShaderStageFlags, &'a [u8])>,
    bindings: Vec<vk::VertexInputBindingDescription>,
    attributes: Vec<vk::VertexInputAttributeDescription>,
    vertex_next: *const c_void,
    topology: vk::PrimitiveTopology,
    restart: bool,
    viewport_next: *const c_void,
    raster: vk::PipelineRasterizationStateCreateInfo<'a>,
    samples: vk::PipelineMultisampleStateCreateInfo<'a>,
    depth: vk::PipelineDepthStencilStateCreateInfo<'a>,
    blend: Vec<vk::PipelineColorBlendAttachmentState>,
    logic: Option<vk::LogicOp>,
    dynamic: Vec<vk::DynamicState>,
    layout: vk::PipelineLayout,
    pass: vk::RenderPass,
    flags: vk::PipelineCreateFlags,
    next: *const c_void,
}

impl Recipe<'_> {
    fn blend_sum(mut self) -> Self {
        for b in &mut self.blend {
            b.blend_enable = vk::TRUE;
            (b.src_color_blend_factor, b.dst_color_blend_factor) = (vk::BlendFactor::ONE, vk::BlendFactor::ONE);
            (b.src_alpha_blend_factor, b.dst_alpha_blend_factor) = (vk::BlendFactor::ONE, vk::BlendFactor::ONE);
        }
        self
    }

    fn tests_depth(mut self, compare: vk::CompareOp) -> Self {
        self.depth = self.depth.depth_test_enable(true).depth_write_enable(true).depth_compare_op(compare);
        self
    }
}

fn whole(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: vk::REMAINING_ARRAY_LAYERS,
    }
}

fn layer(aspect: vk::ImageAspectFlags, level: u32, layer: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: level, base_array_layer: layer, layer_count: 1 }
}

fn extent(w: u32, h: u32) -> vk::Extent3D {
    vk::Extent3D { width: w, height: h, depth: 1 }
}

fn area([x0, y0, x1, y1]: [f32; 4]) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 },
        extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 },
    }
}

fn viewport() -> vk::Viewport {
    vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }
}

fn clear_color(c: [u8; 4]) -> vk::ClearValue {
    vk::ClearValue { color: vk::ClearColorValue { float32: c.map(|c| f32::from(c) / 255.0) } }
}

const FAR: vk::ClearValue = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } };

impl<'a> Dev<'a> {
    unsafe fn new(driver: &'a Driver, device: ash::Device) -> Result<Self, String> {
        let pool = vk::CommandPoolCreateInfo::default()
            .queue_family_index(driver.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = device.create_command_pool(&pool, None).told("vkCreateCommandPool")?;
        let cmd = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        let cmd = device.allocate_command_buffers(&cmd).told("vkAllocateCommandBuffers")?[0];
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).told("vkCreateFence")?;
        let queue = device.get_device_queue(driver.family, 0);
        Ok(Self { driver, device, queue, pool, cmd, fence, trash: RefCell::default() })
    }

    unsafe fn address(&self, name: &CStr) -> *const c_void {
        std::mem::transmute((self.driver.instance.fp_v1_0().get_device_proc_addr)(self.device.handle(), name.as_ptr()))
    }

    /// The address of a command that the crate does not know.
    unsafe fn command<F: Copy>(&self, name: &CStr) -> Result<F, String> {
        let p = self.address(name);
        so(!p.is_null(), || format!("{} is missing", name.to_string_lossy()))?;
        Ok(std::mem::transmute_copy(&p))
    }

    fn later(&self, forget: impl FnOnce(&ash::Device) + 'static) {
        self.trash.borrow_mut().push(Box::new(forget));
    }

    // ---- Running ----

    unsafe fn begin(&self) -> Outcome {
        let once = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        let info = vk::CommandBufferBeginInfo::default().flags(once);
        self.begin_command_buffer(self.cmd, &info).told("vkBeginCommandBuffer")
    }

    /// Records commands, runs them and waits for them.
    unsafe fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Outcome {
        self.begin()?;
        record(self.cmd);
        self.barrier(self.cmd);
        self.end_command_buffer(self.cmd).told("vkEndCommandBuffer")?;
        let cmds = [self.cmd];
        let info = [vk::SubmitInfo::default().command_buffers(&cmds)];
        self.queue_submit(self.queue, &info, self.fence).told("vkQueueSubmit")?;
        self.wait()
    }

    unsafe fn wait(&self) -> Outcome {
        self.wait_for_fences(&[self.fence], true, 5_000_000_000).told("the GPU does not finish")?;
        self.reset_fences(&[self.fence]).told("vkResetFences")
    }

    /// Everything after it sees everything before it.
    unsafe fn barrier(&self, cmd: vk::CommandBuffer) {
        let all = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        let to = stage | vk::PipelineStageFlags::HOST;
        self.cmd_pipeline_barrier(cmd, stage, to, vk::DependencyFlags::empty(), &[all], &[], &[]);
    }

    /// Changes the layout of an image.
    unsafe fn relayout(
        &self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        let change = vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(whole(aspect))
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        self.cmd_pipeline_barrier(cmd, stage, stage, vk::DependencyFlags::empty(), &[], &[], &[change]);
    }

    unsafe fn prepare(&self, cmd: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags) {
        self.relayout(cmd, image, aspect, vk::ImageLayout::UNDEFINED, GENERAL);
    }

    // ---- Memory ----

    unsafe fn allocate(
        &self,
        need: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
        next: *const c_void,
    ) -> Result<vk::DeviceMemory, String> {
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(need.size)
            .memory_type_index(self.driver.memory_type(need.memory_type_bits, flags)?);
        info.p_next = next;
        let memory = self.allocate_memory(&info, None).told("vkAllocateMemory")?;
        self.later(move |d| d.free_memory(memory, None));
        Ok(memory)
    }

    /// A buffer for everything, filled with zeros.
    unsafe fn buffer(&self, size: u64) -> Result<Buffer, String> {
        self.special_buffer(size, vk::BufferUsageFlags::empty(), std::ptr::null(), std::ptr::null())
    }

    unsafe fn special_buffer(
        &self,
        size: u64,
        more: vk::BufferUsageFlags,
        next: *const c_void,
        memory_next: *const c_void,
    ) -> Result<Buffer, String> {
        let usage = vk::BufferUsageFlags::from_raw(0x1FF);
        let mut info = vk::BufferCreateInfo::default().size(size).usage(usage | more);
        info.p_next = next;
        let buffer = self.create_buffer(&info, None).told("vkCreateBuffer")?;
        self.later(move |d| d.destroy_buffer(buffer, None));
        let need = self.get_buffer_memory_requirements(buffer);
        let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let memory = self.allocate(need, visible, memory_next)?;
        self.bind_buffer_memory(buffer, memory, 0).told("vkBindBufferMemory")?;
        let none = vk::MemoryMapFlags::empty();
        let address = self.map_memory(memory, 0, vk::WHOLE_SIZE, none).told("vkMapMemory")?.cast::<u8>();
        std::ptr::write_bytes(address, 0, size as usize);
        Ok(Buffer { buffer, memory, address })
    }

    unsafe fn filled<T: Copy>(&self, data: &[T]) -> Result<Buffer, String> {
        let b = self.buffer((size_of_val(data) as u64).next_multiple_of(16))?;
        b.write(0, data);
        Ok(b)
    }

    /// An image in memory of the GPU, without a view.
    unsafe fn bare_image(&self, info: &vk::ImageCreateInfo) -> Result<vk::Image, String> {
        let image = self.create_image(info, None).told("vkCreateImage")?;
        self.later(move |d| d.destroy_image(image, None));
        let need = self.get_image_memory_requirements(image);
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let flags = self.driver.memory_type(need.memory_type_bits, local).map_or(Default::default(), |_| local);
        let memory = self.allocate(need, flags, std::ptr::null())?;
        self.bind_image_memory(image, memory, 0).told("vkBindImageMemory")?;
        Ok(image)
    }

    unsafe fn view(&self, info: &vk::ImageViewCreateInfo) -> Result<vk::ImageView, String> {
        let view = self.create_image_view(info, None).told("vkCreateImageView")?;
        self.later(move |d| d.destroy_image_view(view, None));
        Ok(view)
    }

    /// An image with a view of all of it.
    unsafe fn image(
        &self,
        info: &vk::ImageCreateInfo,
        kind: vk::ImageViewType,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image, String> {
        let image = self.bare_image(info)?;
        let view = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(kind)
            .format(info.format)
            .subresource_range(whole(aspect));
        Ok(Image { image, view: self.view(&view)? })
    }

    /// An image of the size of the picture for everything.
    unsafe fn color(&self, format: vk::Format) -> Result<Image, String> {
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::INPUT_ATTACHMENT;
        self.image(&texture_info(format, SIZE, SIZE, usage), vk::ImageViewType::TYPE_2D, COLOR)
    }

    /// Fills levels and layers of an image, which stays in the general layout.
    unsafe fn fill(&self, image: vk::Image, parts: &[(u32, u32, vk::Extent3D, Vec<u8>)]) -> Outcome {
        let mut data: Vec<u8> = Vec::new();
        let regions: Vec<_> = parts
            .iter()
            .map(|(level, at, size, bytes)| {
                let offset = data.len() as u64;
                data.extend(bytes);
                data.resize(data.len().next_multiple_of(16), 0);
                vk::BufferImageCopy {
                    buffer_offset: offset,
                    image_subresource: layer(COLOR, *level, *at),
                    image_extent: *size,
                    ..Default::default()
                }
            })
            .collect();
        let from = self.filled(&data)?;
        self.submit(|cmd| {
            self.prepare(cmd, image, COLOR);
            self.cmd_copy_buffer_to_image(cmd, from.buffer, image, GENERAL, &regions);
        })
    }

    /// A texture with one level.
    unsafe fn texture(&self, format: vk::Format, w: u32, h: u32, data: &[u8]) -> Result<Image, String> {
        let info = texture_info(format, w, h, vk::ImageUsageFlags::empty());
        let image = self.image(&info, vk::ImageViewType::TYPE_2D, COLOR)?;
        self.fill(image.image, &[(0, 0, extent(w, h), data.to_vec())])?;
        Ok(image)
    }

    unsafe fn sampler(&self, info: &vk::SamplerCreateInfo) -> Result<vk::Sampler, String> {
        let sampler = self.create_sampler(info, None).told("vkCreateSampler")?;
        self.later(move |d| d.destroy_sampler(sampler, None));
        Ok(sampler)
    }

    unsafe fn read(&self, image: vk::Image) -> Result<Picture, String> {
        self.read_part(image, COLOR, 0, 0)
    }

    /// One layer of an image of the size of the picture, in four bytes for each texel.
    unsafe fn read_part(
        &self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        level: u32,
        at: u32,
    ) -> Result<Picture, String> {
        let to = self.buffer((PIXELS * 4) as u64)?;
        let region = vk::BufferImageCopy {
            image_subresource: layer(aspect, level, at),
            image_extent: extent(SIZE, SIZE),
            ..Default::default()
        };
        self.submit(|cmd| {
            self.barrier(cmd);
            self.cmd_copy_image_to_buffer(cmd, image, GENERAL, to.buffer, &[region]);
        })?;
        Ok(Picture(to.numbers(PIXELS).into_iter().map(u32::to_ne_bytes).collect()))
    }

    // ---- Shaders ----

    unsafe fn shader(&self, code: &[u8]) -> Result<vk::ShaderModule, String> {
        let words = words(code);
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = self.create_shader_module(&info, None).told("vkCreateShaderModule")?;
        self.later(move |d| d.destroy_shader_module(module, None));
        Ok(module)
    }

    unsafe fn set_layout(&self, info: &vk::DescriptorSetLayoutCreateInfo) -> Result<vk::DescriptorSetLayout, String> {
        let dsl = self.create_descriptor_set_layout(info, None).told("vkCreateDescriptorSetLayout")?;
        self.later(move |d| d.destroy_descriptor_set_layout(dsl, None));
        Ok(dsl)
    }

    /// A pipeline layout with 128 bytes of push constants for all stages.
    unsafe fn pipeline_layout(&self, sets: &[vk::DescriptorSetLayout]) -> Result<vk::PipelineLayout, String> {
        let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: 128 }];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(sets).push_constant_ranges(&push);
        let layout = self.create_pipeline_layout(&info, None).told("vkCreatePipelineLayout")?;
        self.later(move |d| d.destroy_pipeline_layout(layout, None));
        Ok(layout)
    }

    unsafe fn descriptor_pool(&self) -> Result<vk::DescriptorPool, String> {
        let sizes = [
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::INPUT_ATTACHMENT,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        ]
        .map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 16 });
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(4).pool_sizes(&sizes);
        let pool = self.create_descriptor_pool(&info, None).told("vkCreateDescriptorPool")?;
        self.later(move |d| d.destroy_descriptor_pool(pool, None));
        Ok(pool)
    }

    /// Each resource at the binding that is its place in the list. Resources of
    /// the same kind in one entry are an array.
    unsafe fn set(&self, resources: &[&[Res]]) -> Result<Set, String> {
        let bindings: Vec<_> = resources
            .iter()
            .enumerate()
            .map(|(i, r)| vk::DescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: r[0].kind(),
                descriptor_count: r.len() as u32,
                p_immutable_samplers: match &r[0] {
                    Res::TextureWith(_, sampler) => sampler,
                    _ => std::ptr::null(),
                },
                stage_flags: match r[0] {
                    Res::Input(_) => vk::ShaderStageFlags::FRAGMENT,
                    _ => vk::ShaderStageFlags::ALL,
                },
                ..Default::default()
            })
            .collect();
        let dsl = self.set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings))?;
        let pool = self.descriptor_pool()?;
        let sets = [dsl];
        let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets);
        let set = self.allocate_descriptor_sets(&info).told("vkAllocateDescriptorSets")?[0];
        for (i, resources) in resources.iter().enumerate() {
            for (n, r) in resources.iter().enumerate() {
                let mut buffer = [vk::DescriptorBufferInfo::default()];
                let mut image = [vk::DescriptorImageInfo::default()];
                let mut texels = [vk::BufferView::null()];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .dst_array_element(n as u32)
                    .descriptor_type(r.kind());
                let write = match *r {
                    Res::Storage(b) | Res::Uniform(b) => {
                        buffer[0] = vk::DescriptorBufferInfo { buffer: b.buffer, offset: 0, range: vk::WHOLE_SIZE };
                        write.buffer_info(&buffer)
                    }
                    Res::Texture(image_view, sampler) => {
                        image[0] = vk::DescriptorImageInfo { sampler, image_view, image_layout: GENERAL };
                        write.image_info(&image)
                    }
                    Res::TextureIn(image_view, sampler, image_layout) => {
                        image[0] = vk::DescriptorImageInfo { sampler, image_view, image_layout };
                        write.image_info(&image)
                    }
                    Res::Texels(view) => {
                        texels[0] = view;
                        write.texel_buffer_view(&texels)
                    }
                    Res::Image(image_view) | Res::Input(image_view) | Res::TextureWith(image_view, _) => {
                        (image[0].image_view, image[0].image_layout) = (image_view, GENERAL);
                        write.image_info(&image)
                    }
                };
                self.update_descriptor_sets(&[write], &[]);
            }
        }
        Ok(Set { dsl, layout: self.pipeline_layout(&sets)?, set })
    }

    unsafe fn compute_pipeline(
        &self,
        code: &[u8],
        layout: vk::PipelineLayout,
        flags: vk::PipelineCreateFlags,
        next: *const c_void,
    ) -> Result<vk::Pipeline, String> {
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.shader(code)?)
            .name(c"main");
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(flags);
        info.p_next = next;
        let pipe = self.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        let pipe = pipe.map_err(|(_, e)| e).told("vkCreateComputePipelines")?[0];
        self.later(move |d| d.destroy_pipeline(pipe, None));
        Ok(pipe)
    }

    /// Runs one group of a compute shader.
    unsafe fn compute(&self, code: &[u8], resources: &[&[Res]], push: &[u32]) -> Outcome {
        let set = self.set(resources)?;
        let pipe = self.compute_pipeline(code, set.layout, Default::default(), std::ptr::null())?;
        self.dispatch(pipe, &set, push)
    }

    unsafe fn dispatch(&self, pipe: vk::Pipeline, set: &Set, push: &[u32]) -> Outcome {
        self.submit(|cmd| {
            self.barrier(cmd);
            self.cmd_bind_pipeline(cmd, COMPUTE, pipe);
            self.cmd_bind_descriptor_sets(cmd, COMPUTE, set.layout, 0, &[set.set], &[]);
            self.push(cmd, set.layout, push);
            self.cmd_dispatch(cmd, 1, 1, 1);
        })
    }

    unsafe fn push(&self, cmd: vk::CommandBuffer, layout: vk::PipelineLayout, numbers: &[u32]) {
        if !numbers.is_empty() {
            let bytes = std::slice::from_raw_parts(numbers.as_ptr().cast(), size_of_val(numbers));
            self.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, bytes);
        }
    }

    /// Lets a compute shader turn the numbers of one buffer into those of another.
    unsafe fn numbers(&self, code: &[u8], input: &[u32], count: usize) -> Result<Vec<u32>, String> {
        let (from, to) = (self.filled(input)?, self.buffer((count * 4) as u64)?);
        self.compute(code, &[&[Res::Storage(from)], &[Res::Storage(to)]], &[])?;
        Ok(to.numbers(count))
    }

    // ---- Pictures ----

    unsafe fn render_pass(&self, info: &vk::RenderPassCreateInfo) -> Result<vk::RenderPass, String> {
        let pass = self.create_render_pass(info, None).told("vkCreateRenderPass")?;
        self.later(move |d| d.destroy_render_pass(pass, None));
        Ok(pass)
    }

    unsafe fn framebuffer(&self, pass: vk::RenderPass, views: &[vk::ImageView]) -> Result<vk::Framebuffer, String> {
        self.framebuffer_of(SIZE, pass, views)
    }

    unsafe fn framebuffer_of(
        &self,
        side: u32,
        pass: vk::RenderPass,
        views: &[vk::ImageView],
    ) -> Result<vk::Framebuffer, String> {
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(pass)
            .attachments(views)
            .width(side)
            .height(side)
            .layers(1);
        let fbo = self.create_framebuffer(&info, None).told("vkCreateFramebuffer")?;
        self.later(move |d| d.destroy_framebuffer(fbo, None));
        Ok(fbo)
    }

    /// A picture that starts black, perhaps with a depth that starts at 1.
    unsafe fn canvas(&self, depth: Option<vk::Format>) -> Result<Canvas, String> {
        let color = self.color(FORMAT)?;
        let depth = match depth {
            Some(format) => Some((format, self.depth(format, ONE)?)),
            None => None,
        };
        let mut attachments = vec![attachment(FORMAT, ONE)];
        attachments.extend(depth.map(|(format, _)| attachment(format, ONE)));
        let references = [reference(0)];
        let depth_reference = reference(1);
        let mut subpass = vk::SubpassDescription::default().color_attachments(&references);
        if depth.is_some() {
            subpass = subpass.depth_stencil_attachment(&depth_reference);
        }
        let subpasses = [subpass];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        let pass = self.render_pass(&info)?;
        let depth = depth.map(|(_, image)| image);
        let views: Vec<_> = [Some(color), depth].into_iter().flatten().map(|i| i.view).collect();
        Ok(Canvas { color, depth, pass, fbo: self.framebuffer(pass, &views)? })
    }

    /// The same with four samples for each pixel, which are resolved into it.
    unsafe fn canvas_with_samples(&self) -> Result<Canvas, String> {
        let color = self.color(FORMAT)?;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let info = vk::ImageCreateInfo { usage, samples: FOUR, ..texture_info(FORMAT, SIZE, SIZE, usage) };
        let fine = self.image(&info, vk::ImageViewType::TYPE_2D, COLOR)?;
        let attachments = [attachment(FORMAT, FOUR), attachment(FORMAT, ONE)];
        let (from, to) = ([reference(0)], [reference(1)]);
        let subpass = [vk::SubpassDescription::default().color_attachments(&from).resolve_attachments(&to)];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass);
        let pass = self.render_pass(&info)?;
        Ok(Canvas { color, depth: None, pass, fbo: self.framebuffer(pass, &[fine.view, color.view])? })
    }

    /// Two pictures that are drawn at once.
    unsafe fn two_pictures(&self) -> Result<(vk::RenderPass, vk::Framebuffer, [Image; 2]), String> {
        let images = [self.color(FORMAT)?, self.color(FORMAT)?];
        let (attachments, references) = ([attachment(FORMAT, ONE); 2], [reference(0), reference(1)]);
        let subpass = [vk::SubpassDescription::default().color_attachments(&references)];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpass);
        let pass = self.render_pass(&info)?;
        Ok((pass, self.framebuffer(pass, &images.map(|i| i.view))?, images))
    }

    unsafe fn semaphore(&self, info: &vk::SemaphoreCreateInfo) -> Result<vk::Semaphore, String> {
        let semaphore = self.create_semaphore(info, None).told("vkCreateSemaphore")?;
        self.later(move |d| d.destroy_semaphore(semaphore, None));
        Ok(semaphore)
    }

    unsafe fn query_pool(&self, kind: vk::QueryType, count: u32) -> Result<vk::QueryPool, String> {
        let info = vk::QueryPoolCreateInfo::default().query_type(kind).query_count(count);
        let pool = self.create_query_pool(&info, None).told("vkCreateQueryPool")?;
        self.later(move |d| d.destroy_query_pool(pool, None));
        Ok(pool)
    }

    unsafe fn depth(&self, format: vk::Format, samples: vk::SampleCountFlags) -> Result<Image, String> {
        let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        let info = vk::ImageCreateInfo { usage, samples, ..texture_info(format, SIZE, SIZE, usage) };
        self.image(&info, vk::ImageViewType::TYPE_2D, aspects(format))
    }

    /// Draws colored triangles without any tests.
    unsafe fn recipe(&self, pass: vk::RenderPass) -> Result<Recipe<'static>, String> {
        let attribute = |location, offset| vk::VertexInputAttributeDescription {
            location,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset,
        };
        Ok(Recipe {
            stages: vec![
                (vk::ShaderStageFlags::VERTEX, spv!("paint.vert")),
                (vk::ShaderStageFlags::FRAGMENT, spv!("paint.frag")),
            ],
            bindings: vec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: size_of::<Vertex>() as u32,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
            attributes: vec![attribute(0, 0), attribute(1, 16)],
            vertex_next: std::ptr::null(),
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            restart: false,
            viewport_next: std::ptr::null(),
            raster: vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0),
            samples: vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(ONE),
            depth: vk::PipelineDepthStencilStateCreateInfo::default(),
            blend: vec![vk::PipelineColorBlendAttachmentState {
                color_write_mask: vk::ColorComponentFlags::RGBA,
                ..Default::default()
            }],
            logic: None,
            dynamic: vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR],
            layout: self.pipeline_layout(&[])?,
            pass,
            flags: vk::PipelineCreateFlags::empty(),
            next: std::ptr::null(),
        })
    }

    unsafe fn pipeline(&self, r: &Recipe) -> Result<vk::Pipeline, String> {
        let mut stages = Vec::new();
        for (stage, code) in &r.stages {
            let module = self.shader(code)?;
            stages.push(vk::PipelineShaderStageCreateInfo::default().stage(*stage).module(module).name(c"main"));
        }
        let mut vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&r.bindings)
            .vertex_attribute_descriptions(&r.attributes);
        vertex.p_next = r.vertex_next;
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(r.topology)
            .primitive_restart_enable(r.restart);
        let counted = r.dynamic.contains(&vk::DynamicState::VIEWPORT_WITH_COUNT);
        let count = u32::from(!counted);
        let mut view = vk::PipelineViewportStateCreateInfo::default().viewport_count(count).scissor_count(count);
        view.p_next = r.viewport_next;
        let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&r.blend);
        if let Some(op) = r.logic {
            blend = blend.logic_op_enable(true).logic_op(op);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&r.dynamic);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .viewport_state(&view)
            .rasterization_state(&r.raster)
            .multisample_state(&r.samples)
            .depth_stencil_state(&r.depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(r.layout)
            .render_pass(r.pass)
            .flags(r.flags);
        info.p_next = r.next;
        let pipe = self.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
        let pipe = pipe.map_err(|(_, e)| e).told("vkCreateGraphicsPipelines")?[0];
        self.later(move |d| d.destroy_pipeline(pipe, None));
        Ok(pipe)
    }

    unsafe fn vertices(&self, rects: &[Rect]) -> Result<Buffer, String> {
        self.filled(&rects.iter().flat_map(corners).collect::<Vec<_>>())
    }

    /// Binds a pipeline, the vertices, and the state that changes for no check.
    unsafe fn bind(&self, cmd: vk::CommandBuffer, pipe: vk::Pipeline, vertices: Buffer) {
        self.cmd_bind_pipeline(cmd, GRAPHICS, pipe);
        self.cmd_set_viewport(cmd, 0, &[viewport()]);
        self.cmd_set_scissor(cmd, 0, &[area(ALL)]);
        self.cmd_bind_vertex_buffers(cmd, 0, &[vertices.buffer], &[0]);
    }

    /// Draws some of the rectangles.
    unsafe fn rects(&self, cmd: vk::CommandBuffer, which: std::ops::Range<u32>) {
        self.cmd_draw(cmd, which.len() as u32 * 6, 1, which.start * 6, 0);
    }

    unsafe fn begin_pass(&self, cmd: vk::CommandBuffer, pass: vk::RenderPass, fbo: vk::Framebuffer) {
        self.begin_pass_on(cmd, pass, fbo, &[clear_color(BLACK), FAR]);
    }

    unsafe fn begin_pass_on(
        &self,
        cmd: vk::CommandBuffer,
        pass: vk::RenderPass,
        fbo: vk::Framebuffer,
        clear: &[vk::ClearValue],
    ) {
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(pass)
            .framebuffer(fbo)
            .render_area(area(ALL))
            .clear_values(clear);
        self.cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE);
    }

    /// The picture after a render pass with these rectangles at hand.
    unsafe fn picture(
        &self,
        canvas: &Canvas,
        pipe: vk::Pipeline,
        rects: &[Rect],
        draw: impl FnOnce(vk::CommandBuffer),
    ) -> Result<Picture, String> {
        self.drawn(canvas, pipe, self.vertices(rects)?, draw)
    }

    /// The two halves of a picture that is much larger, pixel by pixel. What is wrong with layers that cover each
    /// other may only show here: a GPU that works tile by tile can treat a picture of a single tile differently.
    unsafe fn large_halves(
        &self,
        pass: vk::RenderPass,
        pipe: vk::Pipeline,
        rects: &[Rect],
        draw: impl FnOnce(vk::CommandBuffer),
        (left, right): ([u8; 4], [u8; 4]),
    ) -> Outcome {
        const SIDE: u32 = 64;
        let info = texture_info(FORMAT, SIDE, SIDE, vk::ImageUsageFlags::COLOR_ATTACHMENT);
        let color = self.image(&info, vk::ImageViewType::TYPE_2D, COLOR)?;
        let fbo = self.framebuffer_of(SIDE, pass, &[color.view])?;
        let (vertices, to) = (self.vertices(rects)?, self.buffer(u64::from(SIDE * SIDE) * 4)?);
        let all = area([0.0, 0.0, SIDE as f32, SIDE as f32]);
        let clear = [clear_color(BLACK)];
        let info =
            vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(fbo).render_area(all).clear_values(&clear);
        let region = vk::BufferImageCopy {
            image_subresource: layer(COLOR, 0, 0),
            image_extent: extent(SIDE, SIDE),
            ..Default::default()
        };
        self.submit(|cmd| {
            self.cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE);
            self.bind(cmd, pipe, vertices);
            self.cmd_set_viewport(cmd, 0, &[vk::Viewport { width: SIDE as f32, height: SIDE as f32, ..viewport() }]);
            self.cmd_set_scissor(cmd, 0, &[all]);
            draw(cmd);
            self.cmd_end_render_pass(cmd);
            self.barrier(cmd);
            self.cmd_copy_image_to_buffer(cmd, color.image, GENERAL, to.buffer, &[region]);
        })?;
        let pixels = to.numbers((SIDE * SIDE) as usize).into_iter().map(u32::to_ne_bytes);
        let wrong: Vec<_> = (0..)
            .zip(pixels)
            .filter_map(|(i, p)| same(p, if i % SIDE < SIDE / 2 { left } else { right }).err())
            .collect();
        so(wrong.is_empty(), || format!("{} of {} pixels are wrong: {}", wrong.len(), SIDE * SIDE, wrong[0]))
    }

    unsafe fn drawn(
        &self,
        canvas: &Canvas,
        pipe: vk::Pipeline,
        vertices: Buffer,
        draw: impl FnOnce(vk::CommandBuffer),
    ) -> Result<Picture, String> {
        self.submit(|cmd| {
            self.begin_pass(cmd, canvas.pass, canvas.fbo);
            self.bind(cmd, pipe, vertices);
            draw(cmd);
            self.cmd_end_render_pass(cmd);
        })?;
        self.read(canvas.color.image)
    }

    /// The picture after a shader with resources has filled it.
    unsafe fn shaded(&self, code: &[u8], resources: &[&[Res]], push: &[f32]) -> Result<Picture, String> {
        let canvas = self.canvas(None)?;
        let set = self.set(resources)?;
        let mut recipe = self.recipe(canvas.pass)?;
        (recipe.stages[1].1, recipe.layout) = (code, set.layout);
        let pipe = self.pipeline(&recipe)?;
        let numbers: Vec<u32> = push.iter().map(|f| f.to_bits()).collect();
        self.picture(&canvas, pipe, &[(ALL, 0.5, GREEN)], |cmd| {
            self.cmd_bind_descriptor_sets(cmd, GRAPHICS, set.layout, 0, &[set.set], &[]);
            self.push(cmd, set.layout, &numbers);
            self.rects(cmd, 0..1);
        })
    }

    /// What a texture shows at some place of some level.
    unsafe fn texel(&self, view: vk::ImageView, sampler: vk::Sampler, at: [f32; 3]) -> Result<[u8; 4], String> {
        let push = [at[0], at[1], at[2], 0.0];
        Ok(self.shaded(spv!("texel.frag"), &[&[Res::Texture(view, sampler)]], &push)?.at(8, 8))
    }
}

/// The code of a shader as Vulkan wants to have it.
fn words(code: &[u8]) -> Vec<u32> {
    code.as_chunks().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// No filter, and the last texel goes on outside.
fn nearest() -> vk::SamplerCreateInfo<'static> {
    let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
    vk::SamplerCreateInfo::default()
        .address_mode_u(edge)
        .address_mode_v(edge)
        .address_mode_w(edge)
        .max_lod(vk::LOD_CLAMP_NONE)
}

fn texture_info(format: vk::Format, w: u32, h: u32, more: vk::ImageUsageFlags) -> vk::ImageCreateInfo<'static> {
    let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(extent(w, h))
        .mip_levels(1)
        .array_layers(1)
        .samples(ONE)
        .usage(usage | more)
}

/// Starts cleared and is kept in the general layout.
fn attachment(format: vk::Format, samples: vk::SampleCountFlags) -> vk::AttachmentDescription {
    vk::AttachmentDescription {
        format,
        samples,
        load_op: vk::AttachmentLoadOp::CLEAR,
        store_op: vk::AttachmentStoreOp::STORE,
        stencil_load_op: vk::AttachmentLoadOp::CLEAR,
        stencil_store_op: vk::AttachmentStoreOp::STORE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        final_layout: GENERAL,
        ..Default::default()
    }
}

fn reference(attachment: u32) -> vk::AttachmentReference {
    vk::AttachmentReference { attachment, layout: GENERAL }
}

/// The aspects of a format for depth, perhaps with a stencil.
fn aspects(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => DEPTH,
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => DEPTH | vk::ImageAspectFlags::STENCIL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the program of the same name prints for a file.
    fn cksum(data: &[u8]) -> u32 {
        let length = data.len().to_le_bytes();
        let length = length[..8 - data.len().leading_zeros() as usize / 8].iter();
        let crc = data.iter().chain(length).fold(0u32, |crc, byte| {
            (0..8).rev().fold(crc, |crc, bit| {
                let carry = (crc >> 31) as u8 != byte >> bit & 1;
                crc << 1 ^ if carry { 0x04C1_1DB7 } else { 0 }
            })
        });
        !crc
    }

    #[test]
    fn every_shader_was_compiled_after_its_last_change() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/ext");
        let list = std::fs::read_to_string(dir.join("sources.cksum")).unwrap().replace("\r\n", "\n");
        let mut names: Vec<String> =
            std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        names.retain(|n| n != "sources.cksum");
        let (compiled, sources): (Vec<String>, Vec<String>) = names.into_iter().partition(|n| n.ends_with(".spv"));
        assert_eq!((compiled.len(), sources.len()), (sources.len(), list.lines().count()));
        for name in sources {
            let text = std::fs::read_to_string(dir.join(&name)).unwrap().replace("\r\n", "\n");
            let line = format!("{} {} {name}", cksum(text.as_bytes()), text.len());
            assert!(list.lines().any(|l| l == line), "run scripts/ext-shaders.sh: {line}");
            assert!(compiled.contains(&format!("{}.spv", name.trim_end_matches(".spvasm"))), "{name}");
        }
    }

    #[test]
    fn everything_is_there_once() {
        let mut names: Vec<_> = checks().map(|c| c.0).collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count);
        for name in names {
            assert!(name.starts_with("VK_") || driver_features::OPTIONAL.contains(&name), "{name}");
        }
    }
}
