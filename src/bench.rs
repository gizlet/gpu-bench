//! Runs the tests: warm-up, timed batches of off-screen passes, verification
//! and the native-resolution run, one step per frame.
//!
//! The display limits frames to its refresh rate, so the timed work never
//! presents: each batch draws `n` passes into two alternating 640×480
//! targets and waits for the GPU before and after. A preview frame is shown
//! between batches and is not timed.

use crate::device::Thermo;
use crate::result::{BenchResult, DeviceInfo, NativeStats, StressStats, TestResult};
use crate::score::{TestId, OFFSCREEN};
use crate::work::{self, Workload};
use crate::{gl, store};
use raylib_sys as ffi;
use std::time::Instant;

/// Seconds of untimed passes before measuring, so clocks can rise.
const WARMUP: f64 = 0.8;
/// Batches aim for about this many seconds.
const BATCH_TARGET: f64 = 0.1;
const MAX_BATCH: u32 = 20_000;
/// Frames skipped before timing the native-resolution run.
const NATIVE_SKIP: u64 = 20;
/// Seconds per point of the thermal stress chart.
const STRESS_WINDOW: f64 = 5.0;

#[derive(Clone, Debug)]
pub struct Plan {
    pub tests: Vec<TestId>,
    /// Timed seconds per test.
    pub seconds: f64,
    /// Seconds of the combined scene at the screen's own resolution; 0 skips it.
    pub native_seconds: f64,
    pub stress: bool,
}

impl Plan {
    pub fn all(seconds: f64, native: bool) -> Plan {
        Plan { tests: TestId::ALL.to_vec(), seconds, native_seconds: if native { 4.0 } else { 0.0 }, stress: false }
    }

    pub fn single(id: TestId, seconds: f64, native: bool) -> Plan {
        Plan {
            tests: vec![id],
            seconds,
            native_seconds: if native && id == TestId::Scene { 4.0 } else { 0.0 },
            stress: false,
        }
    }

    pub fn stress(seconds: f64) -> Plan {
        Plan { tests: vec![TestId::Scene], seconds, native_seconds: 0.0, stress: true }
    }

    /// About how long the plan takes, for the menu.
    pub fn estimate(&self) -> f64 {
        self.tests.len() as f64 * (self.seconds * 1.15 + WARMUP + 0.3) + self.native_seconds + 0.5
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

pub struct Runner {
    pub plan: Plan,
    pub at: usize,
    pub stage: Stage,
    work: Option<Box<dyn Workload>>,
    targets: [ffi::RenderTexture2D; 2],
    last: usize,
    pub batch: u32,
    seq: u64,
    stage_at: f64,
    timed: f64,
    passes: u64,
    batch_ms: Vec<f64>,
    native: Vec<f64>,
    native_prev: Option<f64>,
    native_seq: u64,
    window: (f64, u64),
    pub chart: Vec<(f64, f64, Option<f32>)>,
    pub result: BenchResult,
    thermo: Thermo,
    pub started: f64,
    pub saved: Option<Result<String, String>>,
    /// Tests whose workload could not be created.
    pub errors: Vec<(TestId, String)>,
}

impl Runner {
    pub fn new(plan: Plan, device: DeviceInfo, thermo: Thermo, now: f64) -> Runner {
        let targets = [0, 1].map(|_| unsafe {
            let t = ffi::LoadRenderTexture(OFFSCREEN.0, OFFSCREEN.1);
            ffi::SetTextureFilter(t.texture, ffi::TextureFilter::TEXTURE_FILTER_BILINEAR as i32);
            t
        });
        let mut result = BenchResult::new(device);
        result.thermals.start_c = thermo.celsius();
        Runner {
            plan,
            at: 0,
            stage: Stage::Load,
            work: None,
            targets,
            last: 0,
            batch: 1,
            seq: 0,
            stage_at: now,
            timed: 0.0,
            passes: 0,
            batch_ms: Vec::new(),
            native: Vec::new(),
            native_prev: None,
            native_seq: 0,
            window: (0.0, 0),
            chart: Vec::new(),
            result,
            thermo,
            started: now,
            saved: None,
            errors: Vec::new(),
        }
    }

    pub fn current(&self) -> Option<TestId> {
        self.plan.tests.get(self.at).copied()
    }

    /// The last picture drawn off-screen, upside down as OpenGL stores it.
    pub fn preview(&self) -> Option<ffi::Texture2D> {
        (self.seq > 0).then(|| self.targets[self.last].texture)
    }

    pub fn passes_drawn(&self) -> u64 {
        self.seq
    }

    pub fn done(&self) -> bool {
        self.stage == Stage::Done
    }

    pub fn temperature(&self) -> Option<f32> {
        self.thermo.celsius()
    }

    /// The current test's measure so far.
    pub fn live_value(&self) -> Option<f64> {
        let work = self.work.as_ref()?;
        (self.stage == Stage::Measure && self.timed > 0.0).then(|| work.per_pass() * self.passes as f64 / self.timed)
    }

    /// 0..1 through the current test.
    pub fn test_progress(&self) -> f32 {
        let measure = (self.timed / self.plan.seconds.max(1e-6)).min(1.0) as f32;
        let native = if self.plan.native_seconds > 0.0 && self.current() == Some(TestId::Scene) {
            (self.native.iter().sum::<f64>() / self.plan.native_seconds).min(1.0) as f32
        } else {
            0.0
        };
        let share = if self.plan.native_seconds > 0.0 && self.current() == Some(TestId::Scene) {
            let total = self.plan.seconds + self.plan.native_seconds;
            ((self.plan.seconds / total) as f32, (self.plan.native_seconds / total) as f32)
        } else {
            (1.0, 0.0)
        };
        match self.stage {
            Stage::Load | Stage::Warmup => 0.0,
            Stage::Measure => measure * share.0,
            Stage::Probe => share.0,
            Stage::Native => share.0 + native * share.1,
            Stage::Done => 1.0,
        }
    }

    /// Does this frame's work, before `BeginDrawing`.
    pub fn step(&mut self, now: f64) {
        self.track_temperature();
        match self.stage {
            Stage::Load => self.load(now),
            Stage::Warmup => {
                let t = self.run_batch(self.batch);
                if t < BATCH_TARGET * 0.5 && self.batch < MAX_BATCH {
                    self.batch = (self.batch * 2).min(MAX_BATCH);
                } else if now - self.stage_at >= WARMUP {
                    let n = (self.batch as f64 * BATCH_TARGET / t.max(1e-6)).round();
                    self.batch = n.clamp(1.0, MAX_BATCH as f64) as u32;
                    self.stage = Stage::Measure;
                    self.stage_at = now;
                }
            }
            Stage::Measure => {
                let n = self.batch;
                let t = self.run_batch(n);
                self.timed += t;
                self.passes += n as u64;
                self.batch_ms.push(t * 1000.0 / n as f64);
                if self.plan.stress {
                    self.window.0 += t;
                    self.window.1 += n as u64;
                    if self.window.0 >= STRESS_WINDOW || self.timed >= self.plan.seconds {
                        let fps = self.window.1 as f64 / self.window.0.max(1e-9);
                        self.chart.push((self.timed, fps, self.thermo.celsius()));
                        self.window = (0.0, 0);
                    }
                }
                if self.timed >= self.plan.seconds {
                    self.stage = Stage::Probe;
                }
            }
            Stage::Probe => {
                let verified = self.probe();
                self.record(verified);
                let scene = self.current() == Some(TestId::Scene);
                if scene && self.plan.native_seconds > 0.0 && !self.plan.stress {
                    self.stage = Stage::Native;
                    self.native.clear();
                    self.native_prev = None;
                    self.native_seq = 0;
                } else {
                    self.next(now);
                }
            }
            Stage::Native | Stage::Done => {}
        }
    }

    fn load(&mut self, now: f64) {
        let Some(id) = self.current() else {
            self.finish();
            return;
        };
        match work::create(id) {
            Ok(w) => {
                self.work = Some(w);
                self.batch = 1;
                self.timed = 0.0;
                self.passes = 0;
                self.batch_ms.clear();
                self.stage = Stage::Warmup;
                self.stage_at = now;
            }
            Err(e) => {
                self.errors.push((id, e));
                self.result.tests.insert(
                    id.key().into(),
                    TestResult { unit: id.spec().unit.into(), verified: false, ..TestResult::default() },
                );
                self.next(now);
            }
        }
    }

    /// Draws `n` passes and returns the seconds the GPU took, waiting for
    /// the GPU before and after.
    fn run_batch(&mut self, n: u32) -> f64 {
        let Some(work) = self.work.as_mut() else { return 0.0 };
        sync(&self.targets[self.last]);
        let start = Instant::now();
        for _ in 0..n {
            self.last ^= 1;
            unsafe { ffi::BeginTextureMode(self.targets[self.last]) };
            work.pass(self.seq);
            self.seq += 1;
            unsafe { ffi::EndTextureMode() };
        }
        sync(&self.targets[self.last]);
        start.elapsed().as_secs_f64()
    }

    fn probe(&mut self) -> bool {
        let Some(work) = self.work.as_mut() else { return false };
        self.last ^= 1;
        let target = self.targets[self.last];
        unsafe { ffi::BeginTextureMode(target) };
        let checks = work.probe();
        unsafe { ffi::rlDrawRenderBatchActive() };
        let ok = !checks.is_empty()
            && checks.iter().all(|c| {
                let px = gl::read_rgba(c.x, c.y, 1, 1);
                let pass = px.len() == 4 && c.passes([px[0], px[1], px[2]]);
                if !pass && std::env::var_os("GPU_BENCH_DEBUG").is_some() {
                    eprintln!("gpu-bench: check failed at {},{}: got {:?}, expected {:?}", c.x, c.y, px, c.expect);
                }
                pass
            });
        unsafe { ffi::EndTextureMode() };
        self.seq += 1;
        ok
    }

    fn record(&mut self, verified: bool) {
        let (Some(id), Some(work)) = (self.current(), self.work.as_ref()) else { return };
        let timed = self.timed.max(1e-9);
        let mut ms = self.batch_ms.clone();
        ms.sort_by(f64::total_cmp);
        let pick = |q: f64| ms.get(((ms.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
        self.result.tests.insert(
            id.key().into(),
            TestResult {
                value: work.per_pass() * self.passes as f64 / timed,
                unit: id.spec().unit.into(),
                score: 0.0,
                fps: self.passes as f64 / timed,
                passes: self.passes,
                seconds: self.timed,
                batch_ms: [pick(0.0), pick(0.5), pick(1.0)],
                verified,
                native: None,
            },
        );
    }

    fn next(&mut self, now: f64) {
        self.work = None;
        self.at += 1;
        if self.at >= self.plan.tests.len() {
            self.finish();
        } else {
            self.stage = Stage::Load;
            self.stage_at = now;
        }
    }

    fn finish(&mut self) {
        self.work = None;
        self.track_temperature();
        if self.plan.stress {
            let fps: Vec<f64> = self.chart.iter().map(|c| c.1).collect();
            let first = fps.first().copied().unwrap_or(0.0);
            let last = fps.last().copied().unwrap_or(0.0);
            self.result.stress = Some(StressStats {
                seconds: self.timed,
                first_fps: first,
                last_fps: last,
                min_fps: fps.iter().copied().fold(f64::INFINITY, f64::min).min(last),
                retained: if first > 0.0 { last / first } else { 0.0 },
                samples: self.chart.clone(),
            });
        }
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
        if let Some(work) = self.work.as_mut() {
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
            self.next(now);
        }
    }

    pub fn native_progress(&self) -> f32 {
        (self.native.iter().sum::<f64>() / self.plan.native_seconds.max(1e-6)).min(1.0) as f32
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.work = None;
        for t in self.targets {
            unsafe { ffi::UnloadRenderTexture(t) };
        }
    }
}

/// Waits until the GPU has drawn everything so far. Browsers ignore
/// `glFinish`, so there a one-pixel read from the last target waits instead.
fn sync(target: &ffi::RenderTexture2D) {
    if cfg!(target_os = "emscripten") {
        unsafe { ffi::rlEnableFramebuffer(target.id) };
        let _ = gl::read_rgba(0, 0, 1, 1);
        unsafe { ffi::rlDisableFramebuffer() };
    }
    gl::finish();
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
        let all = Plan::all(5.0, true);
        assert_eq!(all.tests.len(), 6);
        assert!((40.0..70.0).contains(&all.estimate()), "{}", all.estimate());
        assert!(Plan::stress(180.0).stress);
        assert_eq!(Plan::single(TestId::Geom, 5.0, true).native_seconds, 0.0);
    }
}
