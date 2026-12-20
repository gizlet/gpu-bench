//! G11.4 `fbo_feedback_atlas` on Vulkan 1.0 (child module of `vulkan_work`).

use super::*;

pub(super) struct VkFeedbackAtlas;

impl VkFeedbackAtlas {
    pub(super) fn new(_ctx: &VkContext, _eng: &mut VkEngine) -> Result<Self, String> {
        Err("fbo_feedback_atlas Vulkan workload not built yet".into())
    }
}

impl VkWorkload for VkFeedbackAtlas {
    fn per_pass(&self) -> f64 {
        crate::cpu_ref_atlas::mpix_per_pass()
    }
    fn record_pass(&mut self, _ctx: &VkContext, _eng: &mut VkEngine, _slot: usize, _seq: u64, _probe: bool) {}
    fn probes(&self) -> Vec<Probe> {
        Vec::new()
    }
    fn destroy(&mut self, _ctx: &VkContext) {}
}
