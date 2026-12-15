//! The result file: what ran, on which device, and the raw values.
//!
//! Scores are stored for readers of the file, but the app always recomputes
//! them from the raw values with its own reference values (see `score`).

use crate::score::{self, TestId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const APP_ID: &str = "io.gizlet.gpu-bench";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// `gizlet-os`, `macos`, `windows`, `web` or `linux`.
    pub platform: String,
    pub model: String,
    pub os: String,
    #[serde(default)]
    pub kernel: String,
    pub cpu: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_max_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_max_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mib: Option<u32>,
    pub gl_vendor: String,
    pub gl_renderer: String,
    pub gl_version: String,
    #[serde(default)]
    pub glsl_version: String,
    pub software_renderer: bool,
    pub native_resolution: [i32; 2],
    #[serde(default)]
    pub refresh_hz: i32,
}

impl DeviceInfo {
    /// A short name for lists: the model, or the renderer when the model is generic.
    pub fn short(&self) -> String {
        let model = self.model.trim();
        let model = model.strip_prefix("Game Console ").unwrap_or(model);
        if model.is_empty() {
            short_renderer(&self.gl_renderer)
        } else {
            model.to_string()
        }
    }

    pub fn platform_label(&self) -> &str {
        match self.platform.as_str() {
            "gizlet-os" => "Gizlet OS",
            "macos" => "macOS",
            "windows" => "Windows",
            "web" => "Web",
            "linux" => "Linux",
            other => other,
        }
    }
}

/// `Mali-G31 (Panfrost)` from `Mali-G31 (Panfrost)`, `Apple M2` from
/// `ANGLE (Apple, ANGLE Metal Renderer: Apple M2, Unspecified Version)`.
pub fn short_renderer(renderer: &str) -> String {
    let r = renderer.trim();
    if let Some(inner) = r.strip_prefix("ANGLE (").and_then(|s| s.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split(", ").collect();
        if let Some(device) = parts.get(1) {
            let device = device.rsplit(": ").next().unwrap_or(device);
            let device = device.split(" (0x").next().unwrap_or(device);
            let device = device.split(" Direct3D").next().unwrap_or(device);
            return device.trim().to_string();
        }
    }
    r.chars().take(40).collect()
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NativeStats {
    pub resolution: [i32; 2],
    pub avg_fps: f64,
    pub low1_fps: f64,
    pub p99_ms: f64,
    pub frames: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TestResult {
    pub value: f64,
    pub unit: String,
    pub score: f64,
    /// Off-screen frames (passes) per second.
    pub fps: f64,
    pub passes: u64,
    pub seconds: f64,
    #[serde(default)]
    pub batch_ms: [f64; 3],
    pub verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<NativeStats>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Thermals {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_c: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_c: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StressStats {
    pub seconds: f64,
    pub first_fps: f64,
    pub last_fps: f64,
    pub min_fps: f64,
    /// `last_fps / first_fps`.
    pub retained: f64,
    /// `[seconds, fps, °C or null]` every few seconds.
    pub samples: Vec<(f64, f64, Option<f32>)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    pub schema: u32,
    pub app: String,
    pub app_version: String,
    pub bench_version: u32,
    #[serde(default)]
    pub reference: String,
    pub ran_at: String,
    pub device: DeviceInfo,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composite: Option<f64>,
    pub verified: bool,
    pub tests: BTreeMap<String, TestResult>,
    #[serde(default)]
    pub thermals: Thermals,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress: Option<StressStats>,
}

impl BenchResult {
    pub fn new(device: DeviceInfo) -> BenchResult {
        BenchResult {
            schema: 1,
            app: APP_ID.into(),
            app_version: crate::VERSION.into(),
            bench_version: score::BENCH_VERSION,
            reference: score::REFERENCE.into(),
            ran_at: utc_now(),
            device,
            ..BenchResult::default()
        }
    }

    pub fn test(&self, id: TestId) -> Option<&TestResult> {
        self.tests.get(id.key())
    }

    /// Each test's score from its raw value with this version's reference values.
    pub fn scores(&self) -> Vec<(TestId, f64)> {
        TestId::ALL
            .into_iter()
            .filter_map(|id| self.test(id).map(|t| (id, if t.verified { score::score(id, t.value) } else { 0.0 })))
            .collect()
    }

    /// The composite from this version's reference values, when all six tests
    /// ran, passed their checks and use this version's workloads.
    pub fn composite_now(&self) -> Option<f64> {
        if self.bench_version != score::BENCH_VERSION {
            return None;
        }
        score::composite(&self.scores())
    }

    /// Fills in the stored scores and the overall verdict.
    pub fn finish(&mut self) {
        for id in TestId::ALL {
            if let Some(t) = self.tests.get_mut(id.key()) {
                t.score = if t.verified { score::score(id, t.value) } else { 0.0 };
            }
        }
        self.verified = !self.tests.is_empty() && self.tests.values().all(|t| t.verified);
        self.composite = self.composite_now();
    }

    /// `bench-r36s-v30-20261215-071842.json`.
    #[cfg_attr(target_os = "emscripten", allow(dead_code))]
    pub fn file_name(&self) -> String {
        let slug: String = self
            .device
            .short()
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect::<String>()
            .split('-')
            .filter(|s| !s.is_empty())
            .take(5)
            .collect::<Vec<_>>()
            .join("-");
        let stamp: String = self.ran_at.chars().filter(|c| c.is_ascii_digit()).take(14).collect();
        let (date, time) = stamp.split_at(stamp.len().min(8));
        let kind = if self.stress.is_some() { "stress" } else { "bench" };
        format!("{kind}-{}-{date}-{time}.json", if slug.is_empty() { "device" } else { &slug })
    }

    /// Software, driver or version differences that make two results differ
    /// for reasons other than the hardware.
    pub fn caveats(&self, other: &BenchResult) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.bench_version != other.bench_version {
            out.push("bench");
        }
        if self.device.platform != other.device.platform {
            out.push("platform");
        } else if self.device.os != other.device.os
            || self.device.kernel != other.device.kernel
            || self.device.gl_version != other.device.gl_version
        {
            out.push("system");
        }
        if self.device.software_renderer || other.device.software_renderer {
            out.push("software");
        }
        out
    }
}

/// The current time as `2026-12-15T07:18:42Z`.
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    utc(secs)
}

pub fn utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// `2026-12-15 07:18` from `2026-12-15T07:18:42Z`.
pub fn short_time(ran_at: &str) -> String {
    ran_at.get(..16).map(|s| s.replace('T', " ")).unwrap_or_else(|| ran_at.to_string())
}

/// The table `gpu-bench --compare A B` prints.
pub fn compare_table(a: &BenchResult, b: &BenchResult) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let name = |r: &BenchResult| format!("{} · {}", r.device.short(), r.device.platform_label());
    let _ = writeln!(out, "A  {}  {}  {}", name(a), short_renderer(&a.device.gl_renderer), a.ran_at);
    let _ = writeln!(out, "B  {}  {}  {}", name(b), short_renderer(&b.device.gl_renderer), b.ran_at);
    let _ = writeln!(out);
    let _ = writeln!(out, "{:<18} {:>14} {:>14} {:>8}", "test", "A", "B", "A vs B");
    let fmt = |v: Option<f64>| v.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into());
    let (ca, cb) = (a.composite_now(), b.composite_now());
    let diff = match (ca, cb) {
        (Some(x), Some(y)) => score::percent(x, y),
        _ => "—".into(),
    };
    let _ = writeln!(out, "{:<18} {:>14} {:>14} {:>8}", "composite", fmt(ca), fmt(cb), diff);
    for id in TestId::ALL {
        let (ta, tb) = (a.test(id), b.test(id));
        let cell = |t: Option<&TestResult>| {
            t.map(|t| format!("{} {}", score::format_value(t.value), id.spec().unit)).unwrap_or_else(|| "—".into())
        };
        let diff = match (ta, tb) {
            (Some(x), Some(y)) => score::percent(x.value, y.value),
            _ => "—".into(),
        };
        let _ = writeln!(out, "{:<18} {:>14} {:>14} {:>8}", id.key(), cell(ta), cell(tb), diff);
        if id == TestId::Scene {
            if let (Some(na), Some(nb)) = (ta.and_then(|t| t.native.as_ref()), tb.and_then(|t| t.native.as_ref())) {
                let _ = writeln!(
                    out,
                    "{:<18} {:>14} {:>14} {:>8}",
                    "  native avg FPS",
                    format!("{:.1} @{}x{}", na.avg_fps, na.resolution[0], na.resolution[1]),
                    format!("{:.1} @{}x{}", nb.avg_fps, nb.resolution[0], nb.resolution[1]),
                    score::percent(na.avg_fps, nb.avg_fps)
                );
            }
        }
    }
    for caveat in a.caveats(b) {
        let _ = writeln!(
            out,
            "note: {}",
            match caveat {
                "bench" => "different benchmark versions; scores are not comparable",
                "platform" => "different platforms; the difference includes the OS and graphics API",
                "system" => "different OS, kernel or driver versions; the difference includes software",
                _ => "a software renderer ran on the CPU",
            }
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(value: f64) -> BenchResult {
        let mut r = BenchResult::new(DeviceInfo {
            platform: "gizlet-os".into(),
            model: "Game Console R36S V30".into(),
            os: "Debian GNU/Linux 13".into(),
            gl_renderer: "Mali-G31 (Panfrost)".into(),
            gl_version: "OpenGL ES 3.2 Mesa 26.3.2".into(),
            native_resolution: [640, 480],
            ..DeviceInfo::default()
        });
        r.ran_at = "2026-12-15T07:18:42Z".into();
        for id in TestId::ALL {
            r.tests.insert(
                id.key().into(),
                TestResult {
                    value: value * id.spec().reference,
                    unit: id.spec().unit.into(),
                    verified: true,
                    ..TestResult::default()
                },
            );
        }
        r.finish();
        r
    }

    #[test]
    fn utc_formats_known_dates() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc(1_797_319_122), "2026-12-15T07:18:42Z");
    }

    #[test]
    fn finish_scores_and_round_trips() {
        let r = sample(1.0);
        assert!(r.verified);
        assert!((r.composite.unwrap() - 1000.0).abs() < 1e-6);
        let json = serde_json::to_string_pretty(&r).unwrap();
        let back: BenchResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back, r);
        assert_eq!(r.file_name(), "bench-r36s-v30-20261215-071842.json");
    }

    #[test]
    fn unverified_tests_void_the_composite() {
        let mut r = sample(1.0);
        r.tests.get_mut("geom_3d").unwrap().verified = false;
        r.finish();
        assert!(!r.verified);
        assert!(r.composite.is_none());
    }

    #[test]
    fn compare_reports_differences_and_caveats() {
        let a = sample(1.2);
        let mut b = sample(1.0);
        b.device.gl_version = "OpenGL ES 3.2 Mesa 26.2.0".into();
        let table = compare_table(&a, &b);
        assert!(table.contains("+20%"), "{table}");
        assert!(table.contains("driver versions"), "{table}");
        assert_eq!(a.caveats(&a), Vec::<&str>::new());
    }

    #[test]
    fn short_names() {
        assert_eq!(short_renderer("ANGLE (Apple, ANGLE Metal Renderer: Apple M2, Unspecified Version)"), "Apple M2");
        assert_eq!(
            short_renderer("ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 (0x00002504) Direct3D11 vs_5_0 ps_5_0, D3D11)"),
            "NVIDIA GeForce RTX 3060"
        );
        assert_eq!(sample(1.0).device.short(), "R36S V30");
    }
}
