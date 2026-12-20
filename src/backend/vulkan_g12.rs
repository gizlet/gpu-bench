//! G12 Vulkan workloads (child module of `vulkan_work`).

use super::*;

pub(super) fn create(_ctx: &VkContext, _eng: &mut VkEngine, id: FullTestId) -> Result<Box<dyn VkWorkload>, String> {
    Err(format!("{} Vulkan workload not built yet", id.key()))
}
