//! Every command of Vulkan 1.0, from Khronos' `vk.xml`. `vulkan_sweep` calls
//! each one and looks at what it did.

#![allow(non_snake_case, clippy::too_many_arguments, clippy::missing_transmute_annotations)]

use super::vulkan_ffi::*;
use std::ffi::{c_char, c_void, CStr};

/// What a command that does not exist answers.
pub trait Nothing {
    const NOTHING: Self;
}
impl Nothing for () {
    const NOTHING: Self = ();
}
impl Nothing for VkResult {
    const NOTHING: Self = -13; // VK_ERROR_UNKNOWN
}
impl Nothing for *const c_void {
    const NOTHING: Self = std::ptr::null();
}

/// Calls a command of the table. One that does not exist answers with nothing.
macro_rules! vk {
    ($c:expr, $name:ident($($arg:expr),* $(,)?)) => {
        match $c.$name {
            #[allow(clippy::macro_metavars_in_unsafe)]
            Some(f) => unsafe { f($($arg),*) },
            None => $crate::backend::vulkan_table::Nothing::NOTHING,
        }
    };
}
pub(crate) use vk;

/// Whom to ask for the address of a command: nobody, an instance or a device.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub enum Level {
    global,
    instance,
    device,
}

macro_rules! commands {
    ($($level:ident $name:ident($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        pub const COMMANDS: &[&str] = &[$(stringify!($name),)*];

        /// The address of each command, as far as the driver gives one.
        pub struct Commands {
            $(pub $name: Option<unsafe extern "system" fn($($arg),*) $(-> $ret)?>,)*
        }

        impl Commands {
            pub fn load(get: &dyn Fn(Level, &CStr) -> *const c_void) -> Self {
                Self {
                    $($name: {
                        let name = CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).unwrap();
                        let p = get(Level::$level, name);
                        if p.is_null() { None } else { Some(unsafe { std::mem::transmute(p) }) }
                    },)*
                }
            }

            pub fn exists(&self, name: &str) -> bool {
                match name {
                    $(stringify!($name) => self.$name.is_some(),)*
                    _ => false,
                }
            }
        }
    };
}

commands! {
    global vkCreateInstance(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
    instance vkDestroyInstance(VkInstance, *const c_void);
    instance vkEnumeratePhysicalDevices(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
    instance vkGetPhysicalDeviceFeatures(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures);
    instance vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice, u32, *mut VkFormatProperties);
    instance vkGetPhysicalDeviceImageFormatProperties(VkPhysicalDevice, u32, u32, u32, VkFlags, VkFlags, *mut VkImageFormatProperties) -> VkResult;
    instance vkGetPhysicalDeviceProperties(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
    instance vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
    instance vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
    global vkGetInstanceProcAddr(VkInstance, *const c_char) -> *const c_void;
    instance vkGetDeviceProcAddr(VkDevice, *const c_char) -> *const c_void;
    instance vkCreateDevice(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
    device vkDestroyDevice(VkDevice, *const c_void);
    global vkEnumerateInstanceExtensionProperties(*const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
    instance vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, *const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
    global vkEnumerateInstanceLayerProperties(*mut u32, *mut VkLayerProperties) -> VkResult;
    instance vkEnumerateDeviceLayerProperties(VkPhysicalDevice, *mut u32, *mut VkLayerProperties) -> VkResult;
    device vkGetDeviceQueue(VkDevice, u32, u32, *mut VkQueue);
    device vkQueueSubmit(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
    device vkQueueWaitIdle(VkQueue) -> VkResult;
    device vkDeviceWaitIdle(VkDevice) -> VkResult;
    device vkAllocateMemory(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
    device vkFreeMemory(VkDevice, VkDeviceMemory, *const c_void);
    device vkMapMemory(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult;
    device vkUnmapMemory(VkDevice, VkDeviceMemory);
    device vkFlushMappedMemoryRanges(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
    device vkInvalidateMappedMemoryRanges(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
    device vkGetDeviceMemoryCommitment(VkDevice, VkDeviceMemory, *mut VkDeviceSize);
    device vkBindBufferMemory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
    device vkBindImageMemory(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult;
    device vkGetBufferMemoryRequirements(VkDevice, VkBuffer, *mut VkMemoryRequirements);
    device vkGetImageMemoryRequirements(VkDevice, VkImage, *mut VkMemoryRequirements);
    device vkGetImageSparseMemoryRequirements(VkDevice, VkImage, *mut u32, *mut VkSparseImageMemoryRequirements);
    instance vkGetPhysicalDeviceSparseImageFormatProperties(VkPhysicalDevice, u32, u32, u32, VkFlags, u32, *mut u32, *mut VkSparseImageFormatProperties);
    device vkQueueBindSparse(VkQueue, u32, *const VkBindSparseInfo, VkFence) -> VkResult;
    device vkCreateFence(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult;
    device vkDestroyFence(VkDevice, VkFence, *const c_void);
    device vkResetFences(VkDevice, u32, *const VkFence) -> VkResult;
    device vkGetFenceStatus(VkDevice, VkFence) -> VkResult;
    device vkWaitForFences(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
    device vkCreateSemaphore(VkDevice, *const VkSemaphoreCreateInfo, *const c_void, *mut VkSemaphore) -> VkResult;
    device vkDestroySemaphore(VkDevice, VkSemaphore, *const c_void);
    device vkCreateEvent(VkDevice, *const VkEventCreateInfo, *const c_void, *mut VkEvent) -> VkResult;
    device vkDestroyEvent(VkDevice, VkEvent, *const c_void);
    device vkGetEventStatus(VkDevice, VkEvent) -> VkResult;
    device vkSetEvent(VkDevice, VkEvent) -> VkResult;
    device vkResetEvent(VkDevice, VkEvent) -> VkResult;
    device vkCreateQueryPool(VkDevice, *const VkQueryPoolCreateInfo, *const c_void, *mut VkQueryPool) -> VkResult;
    device vkDestroyQueryPool(VkDevice, VkQueryPool, *const c_void);
    device vkGetQueryPoolResults(VkDevice, VkQueryPool, u32, u32, usize, *mut c_void, VkDeviceSize, VkFlags) -> VkResult;
    device vkCreateBuffer(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
    device vkDestroyBuffer(VkDevice, VkBuffer, *const c_void);
    device vkCreateBufferView(VkDevice, *const VkBufferViewCreateInfo, *const c_void, *mut VkBufferView) -> VkResult;
    device vkDestroyBufferView(VkDevice, VkBufferView, *const c_void);
    device vkCreateImage(VkDevice, *const VkImageCreateInfo, *const c_void, *mut VkImage) -> VkResult;
    device vkDestroyImage(VkDevice, VkImage, *const c_void);
    device vkGetImageSubresourceLayout(VkDevice, VkImage, *const VkImageSubresource, *mut VkSubresourceLayout);
    device vkCreateImageView(VkDevice, *const VkImageViewCreateInfo, *const c_void, *mut VkImageView) -> VkResult;
    device vkDestroyImageView(VkDevice, VkImageView, *const c_void);
    device vkCreateShaderModule(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
    device vkDestroyShaderModule(VkDevice, VkShaderModule, *const c_void);
    device vkCreatePipelineCache(VkDevice, *const VkPipelineCacheCreateInfo, *const c_void, *mut VkPipelineCache) -> VkResult;
    device vkDestroyPipelineCache(VkDevice, VkPipelineCache, *const c_void);
    device vkGetPipelineCacheData(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult;
    device vkMergePipelineCaches(VkDevice, VkPipelineCache, u32, *const VkPipelineCache) -> VkResult;
    device vkCreateGraphicsPipelines(VkDevice, VkPipelineCache, u32, *const VkGraphicsPipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
    device vkCreateComputePipelines(VkDevice, VkPipelineCache, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
    device vkDestroyPipeline(VkDevice, VkPipeline, *const c_void);
    device vkCreatePipelineLayout(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
    device vkDestroyPipelineLayout(VkDevice, VkPipelineLayout, *const c_void);
    device vkCreateSampler(VkDevice, *const VkSamplerCreateInfo, *const c_void, *mut VkSampler) -> VkResult;
    device vkDestroySampler(VkDevice, VkSampler, *const c_void);
    device vkCreateDescriptorSetLayout(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
    device vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout, *const c_void);
    device vkCreateDescriptorPool(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
    device vkDestroyDescriptorPool(VkDevice, VkDescriptorPool, *const c_void);
    device vkResetDescriptorPool(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
    device vkAllocateDescriptorSets(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
    device vkFreeDescriptorSets(VkDevice, VkDescriptorPool, u32, *const VkDescriptorSet) -> VkResult;
    device vkUpdateDescriptorSets(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const VkCopyDescriptorSet);
    device vkCreateFramebuffer(VkDevice, *const VkFramebufferCreateInfo, *const c_void, *mut VkFramebuffer) -> VkResult;
    device vkDestroyFramebuffer(VkDevice, VkFramebuffer, *const c_void);
    device vkCreateRenderPass(VkDevice, *const VkRenderPassCreateInfo, *const c_void, *mut VkRenderPass) -> VkResult;
    device vkDestroyRenderPass(VkDevice, VkRenderPass, *const c_void);
    device vkGetRenderAreaGranularity(VkDevice, VkRenderPass, *mut VkExtent2D);
    device vkCreateCommandPool(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
    device vkDestroyCommandPool(VkDevice, VkCommandPool, *const c_void);
    device vkResetCommandPool(VkDevice, VkCommandPool, VkFlags) -> VkResult;
    device vkAllocateCommandBuffers(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
    device vkFreeCommandBuffers(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
    device vkBeginCommandBuffer(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
    device vkEndCommandBuffer(VkCommandBuffer) -> VkResult;
    device vkResetCommandBuffer(VkCommandBuffer, VkFlags) -> VkResult;
    device vkCmdBindPipeline(VkCommandBuffer, u32, VkPipeline);
    device vkCmdSetViewport(VkCommandBuffer, u32, u32, *const VkViewport);
    device vkCmdSetScissor(VkCommandBuffer, u32, u32, *const VkRect2D);
    device vkCmdSetLineWidth(VkCommandBuffer, f32);
    device vkCmdSetDepthBias(VkCommandBuffer, f32, f32, f32);
    device vkCmdSetBlendConstants(VkCommandBuffer, *const [f32; 4]);
    device vkCmdSetDepthBounds(VkCommandBuffer, f32, f32);
    device vkCmdSetStencilCompareMask(VkCommandBuffer, VkFlags, u32);
    device vkCmdSetStencilWriteMask(VkCommandBuffer, VkFlags, u32);
    device vkCmdSetStencilReference(VkCommandBuffer, VkFlags, u32);
    device vkCmdBindDescriptorSets(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
    device vkCmdBindIndexBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, u32);
    device vkCmdBindVertexBuffers(VkCommandBuffer, u32, u32, *const VkBuffer, *const VkDeviceSize);
    device vkCmdDraw(VkCommandBuffer, u32, u32, u32, u32);
    device vkCmdDrawIndexed(VkCommandBuffer, u32, u32, u32, i32, u32);
    device vkCmdDrawIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);
    device vkCmdDrawIndexedIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);
    device vkCmdDispatch(VkCommandBuffer, u32, u32, u32);
    device vkCmdDispatchIndirect(VkCommandBuffer, VkBuffer, VkDeviceSize);
    device vkCmdCopyBuffer(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
    device vkCmdCopyImage(VkCommandBuffer, VkImage, u32, VkImage, u32, u32, *const VkImageCopy);
    device vkCmdBlitImage(VkCommandBuffer, VkImage, u32, VkImage, u32, u32, *const VkImageBlit, u32);
    device vkCmdCopyBufferToImage(VkCommandBuffer, VkBuffer, VkImage, u32, u32, *const VkBufferImageCopy);
    device vkCmdCopyImageToBuffer(VkCommandBuffer, VkImage, u32, VkBuffer, u32, *const VkBufferImageCopy);
    device vkCmdUpdateBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, *const c_void);
    device vkCmdFillBuffer(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
    device vkCmdClearColorImage(VkCommandBuffer, VkImage, u32, *const [f32; 4], u32, *const VkImageSubresourceRange);
    device vkCmdClearDepthStencilImage(VkCommandBuffer, VkImage, u32, *const VkClearDepthStencilValue, u32, *const VkImageSubresourceRange);
    device vkCmdClearAttachments(VkCommandBuffer, u32, *const VkClearAttachment, u32, *const VkClearRect);
    device vkCmdResolveImage(VkCommandBuffer, VkImage, u32, VkImage, u32, u32, *const VkImageResolve);
    device vkCmdSetEvent(VkCommandBuffer, VkEvent, VkFlags);
    device vkCmdResetEvent(VkCommandBuffer, VkEvent, VkFlags);
    device vkCmdWaitEvents(VkCommandBuffer, u32, *const VkEvent, VkFlags, VkFlags, u32, *const VkMemoryBarrier, u32, *const VkBufferMemoryBarrier, u32, *const VkImageMemoryBarrier);
    device vkCmdPipelineBarrier(VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, *const VkMemoryBarrier, u32, *const VkBufferMemoryBarrier, u32, *const VkImageMemoryBarrier);
    device vkCmdBeginQuery(VkCommandBuffer, VkQueryPool, u32, VkFlags);
    device vkCmdEndQuery(VkCommandBuffer, VkQueryPool, u32);
    device vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool, u32, u32);
    device vkCmdWriteTimestamp(VkCommandBuffer, u32, VkQueryPool, u32);
    device vkCmdCopyQueryPoolResults(VkCommandBuffer, VkQueryPool, u32, u32, VkBuffer, VkDeviceSize, VkDeviceSize, VkFlags);
    device vkCmdPushConstants(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
    device vkCmdBeginRenderPass(VkCommandBuffer, *const VkRenderPassBeginInfo, u32);
    device vkCmdNextSubpass(VkCommandBuffer, u32);
    device vkCmdEndRenderPass(VkCommandBuffer);
    device vkCmdExecuteCommands(VkCommandBuffer, u32, *const VkCommandBuffer);
}
