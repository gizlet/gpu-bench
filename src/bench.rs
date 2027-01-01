//! Benchmark plans and the UI-shell non-blocking `Runner`.
//!
//! - On native platforms (Gizlet OS, Linux, macOS, Windows), each test runs in
//!   an isolated `--worker` subprocess with watchdog timeout & RGB24 preview
//!   pipe, keeping the UI Shell responsive at 60 FPS and crash-proof.
//! - On WebAssembly (`target_os = "emscripten"`), tests step one batch per
//!   browser animation frame inside the in-page WebGL 1 context (4-FBO ring).

use crate::api::{ApiInfo, GraphicsApi, Suite, TestMode, TestStatus};
use crate::device::Thermo;
use crate::result::{BenchResult, DeviceInfo, Diagnostic, NativeStats, StressStats, TestResult};
use crate::score::{BenchTest, FullTestId, TestId};
use crate::{store, work};
use raylib_sys as ffi;

#[cfg(not(target_os = "emscripten"))]
use crate::backend::{PREVIEW_H, PREVIEW_W};
#[cfg(not(target_os = "emscripten"))]
use crate::worker::{self, WorkerHandle, WorkerOutcome};

#[cfg(target_os = "emscripten")]
use crate::backend::gles_work::WebGlesStepper;
#[cfg(target_os = "emscripten")]
use crate::backend::WorkerStage;
#[cfg(target_os = "emscripten")]
use crate::gl;
#[cfg(target_os = "emscripten")]
use crate::score::OFFSCREEN;
#[cfg(target_os = "emscripten")]
use std::time::Instant;

/// Default warm-up seconds for Basic tests.
pub const BASIC_WARMUP: f64 = 0.8;
/// Default warm-up seconds for Full tests.
pub const FULL_WARMUP: f64 = 0.3;
/// The test that tries extensions one by one. It has no frames and no time to
/// fill, and takes as long as a handheld needs for some 150 of them.
pub const EXTENSIONS: BenchTest = BenchTest::Full(FullTestId::ApiExtensions);
const EXTENSIONS_TAKE: f64 = 12.0;
/// Frames skipped before timing the native-resolution run.
const NATIVE_SKIP: u64 = 20;
/// Seconds per point of the thermal stress chart.
#[cfg(target_os = "emscripten")]
const STRESS_WINDOW: f64 = 5.0;

#[derive(Clone, Debug)]
pub struct Plan {
    pub api: GraphicsApi,
    pub suite: Suite,
    pub tests: Vec<BenchTest>,
    /// Timed seconds per test.
    pub seconds: f64,
    /// Warm-up seconds per test.
    pub warmup: f64,
    /// Optional watchdog timeout override in seconds.
    pub timeout: Option<f64>,
    /// Seconds of the combined scene at the screen's own resolution; 0 skips it.
    pub native_seconds: f64,
    pub stress: bool,
    pub allow_software: bool,
}

impl Plan {
    pub fn basic(api: GraphicsApi, seconds: f64, native: bool, allow_software: bool) -> Plan {
        Plan {
            api,
            suite: Suite::Basic,
            tests: BenchTest::for_suite(Suite::Basic),
            seconds,
            warmup: BASIC_WARMUP,
            timeout: None,
            native_seconds: if native { 4.0 } else { 0.0 },
            stress: false,
            allow_software,
        }
    }

    pub fn full(api: GraphicsApi, seconds: f64, allow_software: bool) -> Plan {
        Plan {
            api,
            suite: Suite::Full,
            tests: BenchTest::for_suite(Suite::Full),
            seconds,
            warmup: FULL_WARMUP,
            timeout: None,
            native_seconds: 0.0,
            stress: false,
            allow_software,
        }
    }

    pub fn single(api: GraphicsApi, test: BenchTest, seconds: f64, native: bool, allow_software: bool) -> Plan {
        let suite = test.suite();
        let warmup = if suite == Suite::Full { FULL_WARMUP } else { BASIC_WARMUP };
        Plan {
            api,
            suite,
            tests: vec![test],
            seconds,
            warmup,
            timeout: None,
            native_seconds: if native && test == BenchTest::Basic(TestId::Scene) { 4.0 } else { 0.0 },
            stress: false,
            allow_software,
        }
    }

    pub fn stress(api: GraphicsApi, seconds: f64, allow_software: bool) -> Plan {
        Plan {
            api,
            suite: Suite::Basic,
            tests: vec![BenchTest::Basic(TestId::Scene)],
            seconds,
            warmup: BASIC_WARMUP,
            timeout: None,
            native_seconds: 0.0,
            stress: true,
            allow_software,
        }
    }

    /// Approximate wall-clock duration in seconds, for menu descriptions.
    pub fn estimate(&self) -> f64 {
        if self.stress {
            return self.seconds;
        }
        let measured = self.seconds * 1.1 + self.warmup + 0.35;
        let applicable = self.tests.iter().filter(|t| t.mode_here(self.api).is_applicable());
        let tests: f64 = applicable.map(|&t| if t == EXTENSIONS { EXTENSIONS_TAKE } else { measured }).sum();
        tests + self.native_seconds + 0.5
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Load,
    Warmup,
    Measure,
    Probe,
    Native,
    Done,
}

impl Stage {
    #[cfg(not(target_os = "emscripten"))]
    fn from_worker(s: &str) -> Stage {
        match s {
            "Load" => Stage::Load,
            "Warmup" => Stage::Warmup,
            "Measure" => Stage::Measure,
            // WorkerStage::Done only means this single worker finished probing;
            // only Runner::finish() may transition the Runner itself to Stage::Done.
            "Probe" | "Done" => Stage::Probe,
            _ => Stage::Load,
        }
    }
}

pub fn unsupported_result(api: GraphicsApi, test: BenchTest) -> TestResult {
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
    }
}

pub struct Runner {
    pub plan: Plan,
    pub at: usize,
    pub stage: Stage,
    pub batch: u32,
    pub passes: u64,
    pub progress: f32,
    pub live: Option<f64>,
    pub worker_pid: Option<u32>,
    pub chart: Vec<(f64, f64, Option<f32>)>,
    pub result: BenchResult,
    thermo: Thermo,
    pub started: f64,
    pub saved: Option<Result<String, String>>,

    // Native resolution stage (runs on UI window after Basic Combined Scene)
    native_work: Option<Box<dyn work::Workload>>,
    native: Vec<f64>,
    native_prev: Option<f64>,
    native_seq: u64,

    // Native isolated worker
    #[cfg(not(target_os = "emscripten"))]
    worker: Option<WorkerHandle>,
    #[cfg(not(target_os = "emscripten"))]
    preview_tex: Option<ffi::Texture2D>,
    #[cfg(not(target_os = "emscripten"))]
    preview_ready: bool,

    // Emscripten in-page WebGL 1 stepper
    #[cfg(target_os = "emscripten")]
    stepper: Option<WebGlesStepper>,
    #[cfg(target_os = "emscripten")]
    stress_work: Option<Box<dyn work::Workload>>,
    #[cfg(target_os = "emscripten")]
    stress_targets: Option<[ffi::RenderTexture2D; 2]>,
    #[cfg(target_os = "emscripten")]
    stress_last: usize,
    #[cfg(target_os = "emscripten")]
    stress_timed: f64,
    #[cfg(target_os = "emscripten")]
    stress_window: (f64, u64),
    #[cfg(target_os = "emscripten")]
    stress_seq: u64,
}

impl Runner {
    pub fn new(plan: Plan, device: DeviceInfo, api_info: ApiInfo, thermo: Thermo, now: f64) -> Runner {
        let mut result = BenchResult::new(device, plan.api, plan.suite, api_info);
        result.thermals.start_c = thermo.celsius();
        Runner {
            plan,
            at: 0,
            stage: Stage::Load,
            batch: 1,
            passes: 0,
            progress: 0.0,
            live: None,
            worker_pid: None,
            chart: Vec::new(),
            result,
            thermo,
            started: now,
            saved: None,
            native_work: None,
            native: Vec::new(),
            native_prev: None,
            native_seq: 0,
            #[cfg(not(target_os = "emscripten"))]
            worker: None,
            #[cfg(not(target_os = "emscripten"))]
            preview_tex: None,
            #[cfg(not(target_os = "emscripten"))]
            preview_ready: false,
            #[cfg(target_os = "emscripten")]
            stepper: None,
            #[cfg(target_os = "emscripten")]
            stress_work: None,
            #[cfg(target_os = "emscripten")]
            stress_targets: None,
            #[cfg(target_os = "emscripten")]
            stress_last: 0,
            #[cfg(target_os = "emscripten")]
            stress_timed: 0.0,
            #[cfg(target_os = "emscripten")]
            stress_window: (0.0, 0),
            #[cfg(target_os = "emscripten")]
            stress_seq: 0,
        }
    }

    pub fn current(&self) -> Option<BenchTest> {
        self.plan.tests.get(self.at).copied()
    }

    /// `(texture, flipped_y)`: `flipped_y = false` for top-down RGB24 worker frames,
    /// `true` for bottom-up OpenGL FBO textures on Web.
    pub fn preview(&self) -> Option<(ffi::Texture2D, bool)> {
        #[cfg(not(target_os = "emscripten"))]
        {
            if self.preview_ready {
                self.preview_tex.map(|t| (t, false))
            } else {
                None
            }
        }
        #[cfg(target_os = "emscripten")]
        {
            if let Some(st) = &self.stepper {
                return st.preview_texture().map(|t| (t, true));
            }
            if let Some(t) = &self.stress_targets {
                if self.stress_seq > 0 {
                    return Some((t[self.stress_last].texture, true));
                }
            }
            None
        }
    }

    pub fn passes_drawn(&self) -> u64 {
        self.passes
    }

    pub fn done(&self) -> bool {
        self.stage == Stage::Done
    }

    pub fn temperature(&self) -> Option<f32> {
        self.thermo.celsius()
    }

    pub fn live_value(&self) -> Option<f64> {
        self.live
    }

    pub fn worker_watchdog(&self) -> Option<(f64, f64)> {
        #[cfg(not(target_os = "emscripten"))]
        {
            self.worker.as_ref().map(|w| (w.elapsed_secs(), w.timeout_secs()))
        }
        #[cfg(target_os = "emscripten")]
        {
            None
        }
    }

    /// Live `(passed, failed, crashed, timed_out)` counts so far.
    pub fn live_counts(&self) -> (u32, u32, u32, u32) {
        let (mut p, mut f, mut c, mut to) = (0, 0, 0, 0);
        for t in self.result.tests.values() {
            match t.status {
                TestStatus::Pass => p += 1,
                TestStatus::Fail => f += 1,
                TestStatus::Crash => c += 1,
                TestStatus::Timeout => to += 1,
                TestStatus::Unsupported => {}
            }
        }
        (p, f, c, to)
    }

    /// 0..1 progress through the current test.
    pub fn test_progress(&self) -> f32 {
        let is_scene_native = self.plan.native_seconds > 0.0
            && self.current() == Some(BenchTest::Basic(TestId::Scene))
            && !self.plan.stress;
        let share = if is_scene_native {
            let total = self.plan.seconds + self.plan.native_seconds;
            ((self.plan.seconds / total) as f32, (self.plan.native_seconds / total) as f32)
        } else {
            (1.0, 0.0)
        };
        match self.stage {
            Stage::Load | Stage::Warmup => 0.0,
            Stage::Measure => self.progress * share.0,
            Stage::Probe => share.0,
            Stage::Native => share.0 + self.native_progress() * share.1,
            Stage::Done => 1.0,
        }
    }

    pub fn native_progress(&self) -> f32 {
        (self.native.iter().sum::<f64>() / self.plan.native_seconds.max(1e-6)).min(1.0) as f32
    }

    /// Advances the runner once per UI frame, before `BeginDrawing`.
    pub fn step(&mut self, now: f64) {
        self.track_temperature();
        #[cfg(not(target_os = "emscripten"))]
        self.step_native(now);
        #[cfg(target_os = "emscripten")]
        self.step_web(now);
    }

    #[cfg(not(target_os = "emscripten"))]
    fn step_native(&mut self, _now: f64) {
        if matches!(self.stage, Stage::Native | Stage::Done) {
            return;
        }
        // Spawn next worker if none active
        if self.worker.is_none() {
            if self.plan.stress {
                let timeout = self.plan.timeout.unwrap_or(self.plan.seconds + 30.0);
                match WorkerHandle::spawn_stress(
                    self.plan.api,
                    self.plan.seconds,
                    timeout,
                    self.plan.allow_software,
                    true,
                ) {
                    Ok(w) => {
                        self.worker_pid = Some(w.snapshot().pid);
                        self.worker = Some(w);
                        self.stage = Stage::Measure;
                    }
                    Err(e) => {
                        self.result.stress = Some(StressStats::default());
                        self.result.tests.insert(
                            TestId::Scene.key().into(),
                            TestResult {
                                group: "basic".into(),
                                status: TestStatus::Crash,
                                mode: TestMode::Core,
                                unit: TestId::Scene.spec().unit.into(),
                                diagnostic: Some(Diagnostic {
                                    kind: "signal".into(),
                                    signal: None,
                                    stage: Some("Load".into()),
                                    message: e,
                                    stderr_tail: Vec::new(),
                                }),
                                ..TestResult::default()
                            },
                        );
                        self.finish();
                    }
                }
                return;
            }

            // Skip N/A tests immediately without spawning a worker
            while let Some(test) = self.current() {
                if !test.mode_here(self.plan.api).is_applicable() {
                    self.result.tests.insert(test.key().into(), unsupported_result(self.plan.api, test));
                    self.at += 1;
                } else {
                    break;
                }
            }
            let Some(test) = self.current() else {
                self.finish();
                return;
            };
            let timeout = self.plan.timeout.unwrap_or_else(|| worker::default_timeout(test, self.plan.seconds));
            match WorkerHandle::spawn_test(
                self.plan.api,
                test,
                self.plan.seconds,
                self.plan.warmup,
                timeout,
                self.plan.allow_software,
                true,
            ) {
                Ok(w) => {
                    self.worker_pid = Some(w.snapshot().pid);
                    self.worker = Some(w);
                    self.stage = Stage::Load;
                    self.progress = 0.0;
                    self.live = None;
                    self.batch = 1;
                    self.passes = 0;
                }
                Err(e) => {
                    self.result.tests.insert(
                        test.key().into(),
                        TestResult {
                            group: test.group_id().into(),
                            status: TestStatus::Crash,
                            mode: test.mode_here(self.plan.api),
                            unit: test.unit().into(),
                            diagnostic: Some(Diagnostic {
                                kind: "signal".into(),
                                signal: None,
                                stage: Some("Load".into()),
                                message: e,
                                stderr_tail: Vec::new(),
                            }),
                            ..TestResult::default()
                        },
                    );
                    self.advance_test();
                }
            }
            return;
        }

        // Poll active worker
        if self.worker.is_some() {
            let (snap, samples, prev, outcome, tail_samples, tail_prev) = {
                let w = self.worker.as_mut().unwrap();
                let snap = w.snapshot();
                let samples = w.take_stress_samples();
                let prev = w.take_preview();
                let outcome = w.poll();
                let (tail_samples, tail_prev) =
                    if outcome.is_some() { (w.take_stress_samples(), w.take_preview()) } else { (Vec::new(), None) };
                (snap, samples, prev, outcome, tail_samples, tail_prev)
            };
            self.worker_pid = Some(snap.pid);
            self.stage = Stage::from_worker(&snap.stage);
            self.progress = snap.progress;
            self.live = snap.live_value;
            self.batch = snap.batch.max(1);
            self.passes = snap.passes;
            if let Some(info) = snap.api_info {
                self.apply_api_info(info);
            }
            for (sec, fps) in samples {
                self.chart.push((sec, fps, self.thermo.celsius()));
                self.live = Some(fps);
                self.progress = (sec / self.plan.seconds.max(1e-6)).min(1.0) as f32;
            }
            if let Some(rgb) = prev {
                self.upload_preview(&rgb);
            }
            if let Some(outcome) = outcome {
                for (sec, fps) in tail_samples {
                    self.chart.push((sec, fps, self.thermo.celsius()));
                }
                if let Some(rgb) = tail_prev {
                    self.upload_preview(&rgb);
                }
                self.worker = None;
                self.worker_pid = None;
                match outcome {
                    WorkerOutcome::TestDone { api_info, result } => {
                        if let Some(info) = api_info {
                            self.apply_api_info(info);
                        }
                        if let Some(test) = self.current() {
                            self.result.tests.insert(test.key().into(), result);
                            let do_native = test == BenchTest::Basic(TestId::Scene)
                                && self.plan.native_seconds > 0.0
                                && !self.plan.stress;
                            if do_native {
                                if let Ok(nw) = work::create(TestId::Scene) {
                                    self.native_work = Some(nw);
                                    self.stage = Stage::Native;
                                    self.native.clear();
                                    self.native_prev = None;
                                    self.native_seq = 0;
                                    return;
                                }
                            }
                        }
                        self.advance_test();
                    }
                    WorkerOutcome::StressDone { api_info, seconds, .. } => {
                        if let Some(info) = api_info {
                            self.apply_api_info(info);
                        }
                        self.record_stress(seconds);
                        self.finish();
                    }
                }
            }
        }
    }

    #[cfg(not(target_os = "emscripten"))]
    fn upload_preview(&mut self, rgb: &[u8]) {
        if rgb.len() != PREVIEW_W * PREVIEW_H * 3 {
            return;
        }
        unsafe {
            if self.preview_tex.is_none() {
                let img = ffi::Image {
                    data: rgb.as_ptr() as *mut std::ffi::c_void,
                    width: PREVIEW_W as i32,
                    height: PREVIEW_H as i32,
                    mipmaps: 1,
                    format: ffi::PixelFormat::PIXELFORMAT_UNCOMPRESSED_R8G8B8 as i32,
                };
                let tex = ffi::LoadTextureFromImage(img);
                ffi::SetTextureFilter(tex, ffi::TextureFilter::TEXTURE_FILTER_BILINEAR as i32);
                self.preview_tex = Some(tex);
                self.preview_ready = true;
            } else if let Some(tex) = self.preview_tex {
                ffi::UpdateTexture(tex, rgb.as_ptr().cast());
                self.preview_ready = true;
            }
        }
    }

    #[cfg(target_os = "emscripten")]
    fn step_web(&mut self, _now: f64) {
        if matches!(self.stage, Stage::Native | Stage::Done) {
            return;
        }
        if self.plan.stress {
            self.step_web_stress();
            return;
        }
        if self.stepper.is_none() {
            while let Some(test) = self.current() {
                if !test.mode_here(self.plan.api).is_applicable() {
                    self.result.tests.insert(test.key().into(), unsupported_result(self.plan.api, test));
                    self.at += 1;
                } else {
                    break;
                }
            }
            let Some(test) = self.current() else {
                self.finish();
                return;
            };
            match WebGlesStepper::start(test, self.plan.seconds, self.plan.warmup) {
                Ok((info, st)) => {
                    self.apply_api_info(info);
                    self.stepper = Some(st);
                    self.stage = Stage::Warmup;
                    self.progress = 0.0;
                    self.live = None;
                }
                Err(fail_res) => {
                    self.result.tests.insert(test.key().into(), fail_res);
                    self.advance_test();
                }
            }
            return;
        }

        if let Some(st) = self.stepper.as_mut() {
            let done_res = st.step_frame();
            self.stage = match st.stage() {
                WorkerStage::Load => Stage::Load,
                WorkerStage::Warmup => Stage::Warmup,
                WorkerStage::Measure => Stage::Measure,
                WorkerStage::Probe => Stage::Probe,
                WorkerStage::Done => Stage::Probe,
            };
            self.batch = st.batch;
            self.passes = st.seq;
            self.progress = st.progress();
            self.live = st.live_value();

            if let Some(res) = done_res {
                self.stepper = None;
                if let Some(test) = self.current() {
                    self.result.tests.insert(test.key().into(), res);
                    if test == BenchTest::Basic(TestId::Scene) && self.plan.native_seconds > 0.0 {
                        if let Ok(nw) = work::create(TestId::Scene) {
                            self.native_work = Some(nw);
                            self.stage = Stage::Native;
                            self.native.clear();
                            self.native_prev = None;
                            self.native_seq = 0;
                            return;
                        }
                    }
                }
                self.advance_test();
            }
        }
    }

    #[cfg(target_os = "emscripten")]
    fn step_web_stress(&mut self) {
        if self.stress_work.is_none() {
            let targets = [0, 1].map(|_| unsafe {
                let t = ffi::LoadRenderTexture(OFFSCREEN.0, OFFSCREEN.1);
                ffi::SetTextureFilter(t.texture, ffi::TextureFilter::TEXTURE_FILTER_BILINEAR as i32);
                t
            });
            self.stress_targets = Some(targets);
            match work::create(TestId::Scene) {
                Ok(w) => {
                    self.stress_work = Some(w);
                    self.stage = Stage::Measure;
                    self.batch = 2;
                }
                Err(_) => {
                    self.finish();
                }
            }
            return;
        }
        let (Some(w), Some(targets)) = (self.stress_work.as_mut(), self.stress_targets.as_ref()) else {
            return;
        };
        let n = self.batch.max(1);
        let start = Instant::now();
        for _ in 0..n {
            self.stress_last ^= 1;
            unsafe { ffi::BeginTextureMode(targets[self.stress_last]) };
            w.pass(self.stress_seq);
            self.stress_seq += 1;
            unsafe { ffi::EndTextureMode() };
        }
        unsafe { ffi::rlEnableFramebuffer(targets[self.stress_last].id) };
        let _ = gl::read_rgba(0, 0, 1, 1);
        unsafe { ffi::rlDisableFramebuffer() };
        gl::finish();
        let t = start.elapsed().as_secs_f64();
        self.stress_timed += t;
        self.passes = self.stress_seq;
        self.stress_window.0 += t;
        self.stress_window.1 += n as u64;
        self.progress = (self.stress_timed / self.plan.seconds.max(1e-6)).min(1.0) as f32;
        if self.stress_window.0 >= STRESS_WINDOW || self.stress_timed >= self.plan.seconds {
            let fps = self.stress_window.1 as f64 / self.stress_window.0.max(1e-9);
            self.chart.push((self.stress_timed, fps, self.thermo.celsius()));
            self.live = Some(fps);
            self.stress_window = (0.0, 0);
        }
        if self.stress_timed >= self.plan.seconds {
            self.record_stress(self.stress_timed);
            self.finish();
        }
    }

    fn apply_api_info(&mut self, info: ApiInfo) {
        if !info.driver_renderer.is_empty() {
            self.result.device.gl_vendor = info.driver_vendor.clone();
            self.result.device.gl_renderer = info.driver_renderer.clone();
            self.result.device.gl_version = info.driver_version.clone();
            self.result.device.glsl_version = info.shader_version.clone();
            self.result.device.software_renderer = info.software_renderer;
            self.result.api_info = info;
        }
    }

    fn record_stress(&mut self, seconds: f64) {
        let fps: Vec<f64> = self.chart.iter().map(|c| c.1).collect();
        let first = fps.first().copied().unwrap_or(0.0);
        let last = fps.last().copied().unwrap_or(0.0);
        self.result.stress = Some(StressStats {
            seconds,
            first_fps: first,
            last_fps: last,
            min_fps: fps.iter().copied().fold(f64::INFINITY, f64::min).min(last),
            retained: if first > 0.0 { last / first } else { 0.0 },
            samples: self.chart.clone(),
        });
    }

    fn advance_test(&mut self) {
        self.native_work = None;
        self.at += 1;
        if self.at >= self.plan.tests.len() {
            self.finish();
        } else {
            self.stage = Stage::Load;
            self.progress = 0.0;
            self.live = None;
        }
    }

    fn finish(&mut self) {
        self.native_work = None;
        self.track_temperature();
        self.result.finish();
        self.saved = Some(store::save(&self.result));
        self.stage = Stage::Done;
    }

    fn track_temperature(&mut self) {
        if let Some(t) = self.thermo.celsius() {
            let peak = self.result.thermals.peak_c.get_or_insert(t);
            *peak = peak.max(t);
        }
    }

    /// Draws the combined scene to the screen, inside `BeginDrawing`.
    pub fn draw_native(&mut self) {
        if self.stage != Stage::Native {
            return;
        }
        if let Some(work) = self.native_work.as_mut() {
            work.native(self.native_seq);
        }
        self.native_seq += 1;
    }

    /// Times native frames, after `EndDrawing`.
    pub fn after_frame(&mut self, now: f64) {
        if self.stage != Stage::Native {
            return;
        }
        if let Some(prev) = self.native_prev {
            if self.native_seq > NATIVE_SKIP {
                self.native.push(now - prev);
            }
        }
        self.native_prev = Some(now);
        if self.native.iter().sum::<f64>() >= self.plan.native_seconds {
            let resolution = unsafe { [ffi::GetRenderWidth(), ffi::GetRenderHeight()] };
            let stats = native_stats(&self.native, resolution);
            if let Some(t) = self.result.tests.get_mut(TestId::Scene.key()) {
                t.native = Some(stats);
            }
            self.advance_test();
        }
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.native_work = None;
        #[cfg(not(target_os = "emscripten"))]
        {
            if let Some(mut w) = self.worker.take() {
                w.kill();
            }
            if let Some(tex) = self.preview_tex.take() {
                unsafe { ffi::UnloadTexture(tex) };
            }
        }
        #[cfg(target_os = "emscripten")]
        {
            self.stepper = None;
            self.stress_work = None;
            if let Some(ts) = self.stress_targets.take() {
                for t in ts {
                    unsafe { ffi::UnloadRenderTexture(t) };
                }
            }
        }
    }
}

/// Average and 1% low frame rates and the 99th percentile frame time.
pub fn native_stats(frames: &[f64], resolution: [i32; 2]) -> NativeStats {
    let total: f64 = frames.iter().sum();
    let mut sorted = frames.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let worst = (sorted.len() / 100).max(1).min(sorted.len());
    let worst_avg = sorted[..worst].iter().sum::<f64>() / worst.max(1) as f64;
    let p99 = sorted.get(sorted.len() / 100).copied().unwrap_or(0.0);
    NativeStats {
        resolution,
        avg_fps: if total > 0.0 { frames.len() as f64 / total } else { 0.0 },
        low1_fps: if worst_avg > 0.0 { 1.0 / worst_avg } else { 0.0 },
        p99_ms: p99 * 1000.0,
        frames: frames.len() as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_stats_find_the_slow_frames() {
        let mut frames = vec![1.0 / 60.0; 198];
        frames.push(0.05);
        frames.push(0.1);
        let s = native_stats(&frames, [640, 480]);
        assert!((s.avg_fps - 200.0 / (198.0 / 60.0 + 0.15)).abs() < 1e-9);
        assert!((s.low1_fps - 1.0 / 0.075).abs() < 1e-9);
        assert!((s.p99_ms - 1000.0 / 60.0).abs() < 1e-9);
        assert_eq!(s.frames, 200);
    }

    #[test]
    fn plans_estimate_their_length() {
        let basic = Plan::basic(GraphicsApi::Gles3, 5.0, true, false);
        assert_eq!(basic.tests.len(), 6);
        assert!((40.0..70.0).contains(&basic.estimate()), "{}", basic.estimate());

        let full_es3 = Plan::full(GraphicsApi::Gles3, 2.0, false);
        assert_eq!(full_es3.tests.len(), crate::score::FullTestId::ALL.len());
        // At two measured seconds, include warmup, the 10% measurement
        // allowance, per-worker overhead and a half-second startup cost.
        for (api, measured) in [(GraphicsApi::Gles3, 62), (GraphicsApi::Gles2, 41), (GraphicsApi::Vulkan, 59)] {
            let plan = Plan::full(api, 2.0, false);
            let extensions = if EXTENSIONS.mode_here(api).is_applicable() { EXTENSIONS_TAKE } else { 0.0 };
            let seconds = 0.5 + f64::from(measured) * 2.85 + extensions;
            assert!((plan.estimate() - seconds).abs() < 1e-6, "{api:?}: {}", plan.estimate());
        }

        assert!(Plan::stress(GraphicsApi::Gles3, 180.0, false).stress);
        assert_eq!(
            Plan::single(GraphicsApi::Gles3, BenchTest::Basic(TestId::Geom), 5.0, true, false).native_seconds,
            0.0
        );
    }
}
