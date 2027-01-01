//! Isolated off-screen graphics backends (GLES 2.0, GLES 3.0, Vulkan 1.0) and
//! shared 4-FBO anti-cheat execution loop.

#[cfg(not(target_os = "emscripten"))]
mod blocks;
#[cfg(target_os = "linux")]
mod dma_buf;
#[cfg(not(target_os = "emscripten"))]
pub mod driver_features;
#[cfg(not(target_os = "emscripten"))]
pub mod extensions;
#[cfg(target_os = "linux")]
pub mod gles_extensions;
pub mod gles_ffi;
pub mod gles_shaders;
#[cfg(not(target_os = "emscripten"))]
pub mod gles_sweep;
#[cfg(not(target_os = "emscripten"))]
pub mod gles_table;
pub mod gles_work;
#[cfg(not(target_os = "emscripten"))]
pub mod sweep;
#[cfg(not(target_os = "emscripten"))]
pub mod vulkan_extensions;
#[cfg(not(target_os = "emscripten"))]
pub mod vulkan_ffi;
#[cfg(not(target_os = "emscripten"))]
pub mod vulkan_table;
#[cfg(not(target_os = "emscripten"))]
pub mod vulkan_work;

#[cfg(not(target_os = "emscripten"))]
#[allow(dead_code)]
pub mod spv {
    include!(concat!(env!("OUT_DIR"), "/vulkan_spv.rs"));
}

use crate::api::{ApiAvailability, ApiInfo, GraphicsApi, TestMode, TestStatus};
use crate::cpu_ref_g13::verify as g13;
use crate::cpu_ref_g14::verify as g14;
use crate::result::{CheckSummary, Diagnostic, TestResult};
use crate::score::{self, BenchTest, FullTestId};

pub const PREVIEW_W: usize = 320;
pub const PREVIEW_H: usize = 240;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerStage {
    Load,
    Warmup,
    Measure,
    Probe,
    Done,
}

impl WorkerStage {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkerStage::Load => "Load",
            WorkerStage::Warmup => "Warmup",
            WorkerStage::Measure => "Measure",
            WorkerStage::Probe => "Probe",
            WorkerStage::Done => "Done",
        }
    }
}

pub struct RunCallbacks<'a> {
    pub on_stage: &'a mut dyn FnMut(WorkerStage),
    pub on_progress: &'a mut dyn FnMut(f32, Option<f64>, u32, u64),
    pub on_preview: &'a mut dyn FnMut(&[u8]),
}

/// Tests whose clean probe frame is checked pixel-by-pixel against a full CPU frame.
pub type FrameVerifier = fn(&[u8], bool, GraphicsApi) -> CheckSummary;

pub fn full_frame_verifier(test: BenchTest) -> Option<FrameVerifier> {
    /// Tests of G14 to G16, which share one verifier.
    macro_rules! g14_tests {
        ($($id:ident)*) => {
            match test {
                $(BenchTest::Full(FullTestId::$id) => return Some(|r, c, api| g14(FullTestId::$id, r, c, api)),)*
                _ => {}
            }
        };
    }
    g14_tests!(
        TexLoadFormats TexLoadMipmaps TexStreamFrame FboReadback GpuRoundtrip ShaderCompile
        TexMinify StateChurn ClientArrays GeomPointsLines FboCopyGrab FboShadowMap FboHdrBlend UboStream
        ComputeImage ComputeDispatches TransformFeedback
    );
    match test {
        BenchTest::Full(score::FullTestId::ShaderRegPressure) => Some(crate::cpu_ref_g12::verify_regp_frame),
        BenchTest::Full(score::FullTestId::FboMsaaResolve) => {
            Some(|rgba, chain, _| crate::cpu_ref_g12::verify_msaa_frame(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::TexCompressed) => Some(crate::cpu_ref_g12::verify_texc_frame),
        BenchTest::Full(score::FullTestId::ComputeSsbo) => {
            Some(|rgba, chain, _| crate::cpu_ref_g12::verify_cs_frame(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::Tex3dArrayCube) => {
            Some(|rgba, chain, _| crate::cpu_ref_g12::verify_t3d_frame(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::FboMultipassChain) => {
            Some(|rgba, chain, _| crate::cpu_ref::verify_multipass_frame(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::StreamDynamicDraw) => {
            Some(|rgba, chain, _| crate::cpu_ref::verify_stream_frame(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::StreamSplitIndexed) => {
            Some(|rgba, chain, _| crate::split_indexed::verify(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::Packed16FboEs2) => Some(crate::packed16_fbo::verify),
        BenchTest::Full(score::FullTestId::MultisamplerDynamicRop) => {
            Some(|rgba, chain, _| crate::multisampler_rop::verify(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::VoxelCompactInstanced) => Some(crate::voxel_compact::verify),
        BenchTest::Full(score::FullTestId::U32IndexMultivboFmt) => Some(crate::u32_multivbo::verify),
        BenchTest::Full(score::FullTestId::CompactTexFboMip) => Some(crate::compact_tex_mip::verify),
        BenchTest::Full(score::FullTestId::FboFeedbackAtlas) => {
            Some(|rgba, chain, _| crate::cpu_ref_atlas::verify_atlas_frame(rgba, chain))
        }
        BenchTest::Full(score::FullTestId::ApiCommands) => Some(|r, c, _| g13(FullTestId::ApiCommands, r, c)),
        BenchTest::Full(score::FullTestId::ProgramPipeline) => Some(|r, c, _| g13(FullTestId::ProgramPipeline, r, c)),
        BenchTest::Full(score::FullTestId::TexLayerUpdate) => Some(|r, c, _| g13(FullTestId::TexLayerUpdate, r, c)),
        BenchTest::Full(score::FullTestId::FboMsTexture) => Some(|r, c, _| g13(FullTestId::FboMsTexture, r, c)),
        BenchTest::Full(score::FullTestId::DrawIndirect) => Some(|r, c, _| g13(FullTestId::DrawIndirect, r, c)),
        BenchTest::Full(score::FullTestId::QueryFence) => Some(|r, c, _| g13(FullTestId::QueryFence, r, c)),
        BenchTest::Full(score::FullTestId::TexelBuffer) => Some(|r, c, _| g13(FullTestId::TexelBuffer, r, c)),
        _ => None,
    }
}

/// Optional fault-injection mode controlled by `GPU_BENCH_TEST_FAULT` for automated
/// isolation and anti-cheat verification tests.
pub fn injected_fault() -> Option<String> {
    std::env::var("GPU_BENCH_TEST_FAULT").ok().filter(|v| !v.is_empty())
}

/// Box-filters a bottom-up `640×480` RGBA framebuffer into a top-down `320×240` RGB24 preview.
pub fn downsample_rgba_to_rgb24_topdown(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
    let pw = w / 2;
    let ph = h / 2;
    let mut out = vec![0u8; pw * ph * 3];
    if rgba.len() < w * h * 4 {
        return out;
    }
    for py in 0..ph {
        // Bottom-up source row index for top-down preview row `py`
        let sy0 = h - 1 - py * 2;
        let sy1 = sy0.saturating_sub(1);
        for px in 0..pw {
            let sx0 = px * 2;
            let sx1 = (sx0 + 1).min(w - 1);
            let idx = [(sy0 * w + sx0) * 4, (sy0 * w + sx1) * 4, (sy1 * w + sx0) * 4, (sy1 * w + sx1) * 4];
            let dst = (py * pw + px) * 3;
            for c in 0..3 {
                let sum: u32 = idx.iter().map(|&i| rgba[i + c] as u32).sum();
                out[dst + c] = (sum / 4) as u8;
            }
        }
    }
    out
}

/// Probes availability of `api` inside the current process (called by `--probe-apis`).
pub fn probe_api(api: GraphicsApi, allow_software: bool) -> ApiAvailability {
    match api {
        GraphicsApi::Gles2 | GraphicsApi::Gles3 => gles_ffi::probe(api, allow_software),
        GraphicsApi::Vulkan => {
            #[cfg(target_os = "emscripten")]
            {
                let _ = allow_software;
                ApiAvailability::unavailable(
                    GraphicsApi::Vulkan,
                    "Vulkan 1.0 is not supported in WebAssembly browsers",
                    "Web 浏览器不支持 Vulkan 1.0 接口",
                )
            }
            #[cfg(not(target_os = "emscripten"))]
            {
                vulkan_ffi::probe(allow_software)
            }
        }
    }
}

/// Tries the extensions that the driver offers, except the first `skip` of
/// them, and tells what became of each one.
#[cfg(not(target_os = "emscripten"))]
pub fn try_extensions(
    api: GraphicsApi,
    allow_software: bool,
    skip: usize,
    tell: &mut dyn FnMut(extensions::Event),
) -> Result<(), String> {
    match api {
        GraphicsApi::Vulkan => vulkan_extensions::run(allow_software, skip, tell),
        #[cfg(target_os = "linux")]
        _ => gles_extensions::run(api, allow_software, skip, tell),
        #[cfg(not(target_os = "linux"))]
        _ => Err("what stands in for OpenGL ES here has other extensions".into()),
    }
}

/// Executes one benchmark test (Basic or Full) inside the current process using `api`.
pub fn run_test(
    api: GraphicsApi,
    test: BenchTest,
    seconds: f64,
    warmup: f64,
    allow_software: bool,
    cb: &mut RunCallbacks<'_>,
) -> (Option<ApiInfo>, TestResult) {
    let mode = test.mode_for(api);
    if !mode.is_applicable() {
        return (
            None,
            TestResult {
                group: test.group_id().into(),
                status: TestStatus::Unsupported,
                mode: TestMode::Na,
                unit: test.unit().into(),
                verified: false,
                diagnostic: Some(Diagnostic {
                    kind: "unsupported".into(),
                    signal: None,
                    stage: Some("Load".into()),
                    message: format!("{} is not applicable on {}: {}", test.key(), api.label(), test.na_note(api).1),
                    stderr_tail: Vec::new(),
                }),
                ..TestResult::default()
            },
        );
    }

    // The commands get a context of their own, which is gone before the one for
    // the measurement comes: closing it ends the connection to the display.
    #[cfg(not(target_os = "emscripten"))]
    if test == BenchTest::Full(FullTestId::ApiCommands) {
        (cb.on_stage)(WorkerStage::Load);
        let tried = match api {
            GraphicsApi::Vulkan => vulkan_work::try_commands(allow_software),
            _ => gles_sweep::run(api, allow_software),
        };
        let (info, commands, features) = match tried {
            Ok(tried) => tried,
            Err(e) => return (None, fail_result(test, mode, "api_error", "Load", e, None)),
        };
        let (info, mut result) = if commands.complete() {
            run_workload(api, test, seconds, warmup, allow_software, cb)
        } else {
            (Some(info), fail_result(test, mode, "commands_missing", "Load", commands.summary(), None))
        };
        result.commands = Some(commands);
        result.features = Some(Box::new(features));
        return (info, result);
    }
    run_workload(api, test, seconds, warmup, allow_software, cb)
}

fn run_workload(
    api: GraphicsApi,
    test: BenchTest,
    seconds: f64,
    warmup: f64,
    allow_software: bool,
    cb: &mut RunCallbacks<'_>,
) -> (Option<ApiInfo>, TestResult) {
    match api {
        GraphicsApi::Gles2 | GraphicsApi::Gles3 => {
            gles_work::run_single(api, test, seconds, warmup, allow_software, cb)
        }
        GraphicsApi::Vulkan => {
            #[cfg(target_os = "emscripten")]
            {
                let _ = (seconds, warmup, allow_software, cb);
                (
                    None,
                    fail_result(
                        test,
                        test.mode_for(api),
                        "unsupported",
                        "Load",
                        "Vulkan 1.0 is unavailable in browsers".into(),
                        None,
                    ),
                )
            }
            #[cfg(not(target_os = "emscripten"))]
            {
                vulkan_work::run_single(test, seconds, warmup, allow_software, cb)
            }
        }
    }
}

/// Executes thermal stress (Combined Scene continuous timed windows) inside the current process.
pub fn run_stress(
    api: GraphicsApi,
    seconds: f64,
    allow_software: bool,
    on_sample: &mut dyn FnMut(f64, f64),
    on_preview: &mut dyn FnMut(&[u8]),
) -> Result<(ApiInfo, f64, u64), String> {
    match api {
        GraphicsApi::Gles2 | GraphicsApi::Gles3 => {
            gles_work::run_stress(api, seconds, allow_software, on_sample, on_preview)
        }
        GraphicsApi::Vulkan => {
            #[cfg(target_os = "emscripten")]
            {
                let _ = (seconds, allow_software, on_sample, on_preview);
                Err("Vulkan 1.0 is unavailable in browsers".into())
            }
            #[cfg(not(target_os = "emscripten"))]
            {
                vulkan_work::run_stress(seconds, allow_software, on_sample, on_preview)
            }
        }
    }
}

pub fn fail_result(
    test: BenchTest,
    mode: TestMode,
    kind: &str,
    stage: &str,
    message: String,
    check: Option<CheckSummary>,
) -> TestResult {
    TestResult {
        group: test.group_id().into(),
        status: TestStatus::Fail,
        mode,
        unit: test.unit().into(),
        verified: false,
        check,
        diagnostic: Some(Diagnostic {
            kind: kind.into(),
            signal: None,
            stage: Some(stage.into()),
            message,
            stderr_tail: Vec::new(),
        }),
        ..TestResult::default()
    }
}

pub fn build_pass_or_fail_result(
    test: BenchTest,
    mode: TestMode,
    per_pass: f64,
    passes: u64,
    timed: f64,
    batch_ms: &[f64],
    check: CheckSummary,
) -> TestResult {
    let timed_safe = timed.max(1e-9);
    let mut ms = batch_ms.to_vec();
    ms.sort_by(f64::total_cmp);
    let pick = |q: f64| ms.get(((ms.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
    let probes_ok = check.probes_total > 0 && check.probes_passed == check.probes_total;
    let passed = probes_ok && check.chain_ok;
    let raw_val = per_pass * passes as f64 / timed_safe;
    let diagnostic = if passed {
        None
    } else if !check.chain_ok {
        Some(Diagnostic {
            kind: "chain_stall".into(),
            signal: None,
            stage: Some("Measure".into()),
            message: "4-FBO anti-cheat feedback chain did not evolve or failed link check".into(),
            stderr_tail: Vec::new(),
        })
    } else if let Some(mm) = &check.first_mismatch {
        Some(Diagnostic {
            kind: "pixel_mismatch".into(),
            signal: None,
            stage: Some("Probe".into()),
            message: format!(
                "pixel ({},{}) mismatch: expected {:?}, got {:?} (Δ={} > tol {})",
                mm.x, mm.y, mm.expected, mm.actual, check.max_delta, check.tolerance
            ),
            stderr_tail: Vec::new(),
        })
    } else {
        Some(Diagnostic {
            kind: "pixel_mismatch".into(),
            signal: None,
            stage: Some("Probe".into()),
            message: "verification probes empty or failed".into(),
            stderr_tail: Vec::new(),
        })
    };

    TestResult {
        group: test.group_id().into(),
        status: if passed { TestStatus::Pass } else { TestStatus::Fail },
        mode,
        value: if passed { raw_val } else { 0.0 },
        unit: test.unit().into(),
        score: if passed { score::score_test(test, raw_val) } else { 0.0 },
        fps: if passed { passes as f64 / timed_safe } else { 0.0 },
        passes,
        seconds: timed,
        batch_ms: [pick(0.0), pick(0.5), pick(1.0)],
        verified: passed,
        check: Some(check),
        diagnostic,
        native: None,
        render_path: None,
        hw_route: None,
        commands: None,
        features: None,
        extensions: None,
    }
}

#[cfg(all(test, not(target_os = "emscripten")))]
mod tests {
    use super::spv;

    #[test]
    fn vulkan_subpass_and_dual_src_spirv_modules_are_valid_1_0() {
        // 1. G10_FBFETCH_SUBPASS_FRAG: SPIR-V 1.0, InputAttachment cap, DimSubpassData, InputAttachmentIndex=0, OpImageRead
        let w = spv::G10_FBFETCH_SUBPASS_FRAG;
        assert!(w.len() >= 5 && w[0] == 0x0723_0203 && w[1] == 0x0001_0000);
        let (mut caps, mut has_subpass_img, mut has_att_idx, mut has_img_read) = (Vec::new(), false, false, false);
        let mut i = 5;
        while i < w.len() {
            let wc = (w[i] >> 16) as usize;
            let op = w[i] & 0xFFFF;
            assert!(wc > 0 && i + wc <= w.len());
            match op {
                17 => caps.push(w[i + 1]),
                25 if wc >= 9 && w[i + 3] == 6 && w[i + 7] == 2 && w[i + 8] == 0 => has_subpass_img = true,
                71 if wc >= 4 && w[i + 2] == 43 && w[i + 3] == 0 => has_att_idx = true,
                98 => has_img_read = true,
                _ => {}
            }
            i += wc;
        }
        assert_eq!(caps, vec![1, 40], "only Shader + InputAttachment capabilities allowed");
        assert!(has_subpass_img, "missing DimSubpassData OpTypeImage");
        assert!(has_att_idx, "missing InputAttachmentIndex 0 decoration");
        assert!(has_img_read, "missing OpImageRead");

        // 2. G10_BLEND_EXT_DUAL_FRAG: SPIR-V 1.0 with dual-source Index 0 and Index 1 decorations
        let d = spv::G10_BLEND_EXT_DUAL_FRAG;
        assert!(d.len() >= 5 && d[0] == 0x0723_0203 && d[1] == 0x0001_0000);
        let (mut has_idx0, mut has_idx1) = (false, false);
        let mut j = 5;
        while j < d.len() {
            let wc = (d[j] >> 16) as usize;
            let op = d[j] & 0xFFFF;
            assert!(wc > 0 && j + wc <= d.len());
            if op == 71 && wc >= 4 && d[j + 2] == 32 {
                if d[j + 3] == 0 {
                    has_idx0 = true;
                } else if d[j + 3] == 1 {
                    has_idx1 = true;
                }
            }
            j += wc;
        }
        assert!(has_idx0 && has_idx1, "dual-source shader must decorate outputs with Index 0 and Index 1");
    }

    #[test]
    fn vulkan_combined_sampler_spirv_modules_use_sampled_image_globals() {
        use std::collections::HashMap;
        for (name, w) in
            [("G11_MROP_PASS1_FRAG", spv::G11_MROP_PASS1_FRAG), ("G11_MROP_COMP_FRAG", spv::G11_MROP_COMP_FRAG)]
        {
            assert!(w.len() >= 5 && w[0] == 0x0723_0203 && w[1] == 0x0001_0000, "{name}: bad SPIR-V 1.0 header");
            let bound = w[3];
            let mut img_arrayed: HashMap<u32, u32> = HashMap::new(); // img_ty -> arrayed
            let mut si_to_img: HashMap<u32, u32> = HashMap::new(); // si_ty -> img_ty
            let mut ptr_to_si: HashMap<u32, u32> = HashMap::new(); // ptr_ty -> si_ty
            let mut bindings: HashMap<u32, u32> = HashMap::new(); // var_id -> binding
            let mut sets: HashMap<u32, u32> = HashMap::new(); // var_id -> set
            let mut si_vars: HashMap<u32, u32> = HashMap::new(); // var_id -> si_ty
            let mut si_loads: HashMap<u32, u32> = HashMap::new(); // load_id -> si_ty
            let mut sample_ops = 0usize;

            let mut i = 5usize;
            while i < w.len() {
                let wc = (w[i] >> 16) as usize;
                let op = w[i] & 0xFFFF;
                assert!(wc > 0 && i + wc <= w.len(), "{name}: truncated instruction at {i}");
                let inst = &w[i..i + wc];
                match op {
                    25 if wc >= 9 => {
                        assert!(inst[1] < bound);
                        img_arrayed.insert(inst[1], inst[5]);
                    }
                    26 => panic!("{name}: unexpected OpTypeSampler left in combined-sampler shader"),
                    27 if wc == 3 => {
                        assert!(inst[1] < bound && img_arrayed.contains_key(&inst[2]));
                        si_to_img.insert(inst[1], inst[2]);
                    }
                    32 if wc == 4 && inst[2] == 0 => {
                        if si_to_img.contains_key(&inst[3]) {
                            ptr_to_si.insert(inst[1], inst[3]);
                        }
                    }
                    59 if wc >= 4 && inst[3] == 0 => {
                        if let Some(&si_ty) = ptr_to_si.get(&inst[1]) {
                            si_vars.insert(inst[2], si_ty);
                        }
                    }
                    61 if wc >= 4 => {
                        if let Some(&si_ty) = si_vars.get(&inst[3]) {
                            assert_eq!(inst[1], si_ty, "{name}: OpLoad result type mismatch");
                            si_loads.insert(inst[2], si_ty);
                        }
                    }
                    71 if wc >= 4 => {
                        if inst[2] == 33 {
                            bindings.insert(inst[1], inst[3]);
                        } else if inst[2] == 34 {
                            sets.insert(inst[1], inst[3]);
                        }
                    }
                    86 => panic!("{name}: unexpected OpSampledImage left in combined-sampler shader"),
                    87..=94 if wc >= 4 => {
                        assert!(
                            si_loads.contains_key(&inst[3]),
                            "{name}: image sample operand %{} is not loaded from a combined sampler global",
                            inst[3]
                        );
                        sample_ops += 1;
                    }
                    _ => {}
                }
                i += wc;
            }

            assert_eq!(si_vars.len(), 3, "{name}: expected 3 OpTypeSampledImage UniformConstant globals");
            assert!(sample_ops >= 4, "{name}: expected >= 4 image sample ops, got {sample_ops}");
            let mut found_bindings: Vec<(u32, u32)> = si_vars
                .iter()
                .map(|(&var_id, &si_ty)| {
                    assert_eq!(sets.get(&var_id), Some(&0), "{name}: var %{var_id} not in set 0");
                    let b = *bindings.get(&var_id).expect("missing Binding decoration");
                    let arrayed = img_arrayed[&si_to_img[&si_ty]];
                    (b, arrayed)
                })
                .collect();
            found_bindings.sort();
            assert_eq!(
                found_bindings,
                vec![(1, 0), (2, 0), (3, 1)],
                "{name}: expected bindings 1 (2D), 2 (2D), 3 (2D_ARRAY)"
            );
        }
    }
}
