//! Result file Schema v2 (with full v1 backward-compatible loading), coverage
//! summaries, pixel/crash diagnostics, and side-by-side comparison tables.

use crate::api::{
    format_detail_api_label, format_target_dialect, parse_vulkan_version, ApiInfo, GraphicsApi, Suite, TestMode,
    TestStatus,
};
use crate::features::{Beyond, DriverFeatures};
use crate::score::{self, BenchTest, FullTestId, TestId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const APP_ID: &str = "io.gizlet.gpu-bench";
pub const SCHEMA_VERSION: u32 = 2;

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
    /// The memory clock, recorded since the app's version 0.4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_max_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mib: Option<u32>,
    #[serde(default)]
    pub gl_vendor: String,
    #[serde(default)]
    pub gl_renderer: String,
    #[serde(default)]
    pub gl_version: String,
    #[serde(default)]
    pub glsl_version: String,
    #[serde(default)]
    pub software_renderer: bool,
    #[serde(default)]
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

    /// The clock limits of CPU, GPU and memory, as far as they are known.
    pub fn clock_limits(&self) -> impl Iterator<Item = (&'static str, u32)> {
        [("CPU", self.cpu_max_mhz), ("GPU", self.gpu_max_mhz), ("RAM", self.mem_max_mhz)]
            .into_iter()
            .filter_map(|(name, mhz)| Some((name, mhz.filter(|m| *m > 0)?)))
    }

    /// The clock limits for lists, in the order of the system's settings:
    /// `1008/480/328 MHz` for CPU, GPU and memory.
    pub fn clocks(&self) -> Option<String> {
        let known: Vec<_> = self.clock_limits().collect();
        match known[..] {
            [] => None,
            [("CPU", _), ("GPU", _), ..] => {
                Some(format!("{} MHz", known.iter().map(|(_, mhz)| mhz.to_string()).collect::<Vec<_>>().join("/")))
            }
            _ => Some(known.iter().map(|(name, mhz)| format!("{name} {mhz} MHz")).collect::<Vec<_>>().join(" · ")),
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

/// The leading version number of `s`: `26.3.2` from `26.3.2-devel (git-1f2e3d)`.
fn version_number(s: &str) -> Option<&str> {
    let end = s.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(s.len());
    Some(s[..end].trim_end_matches('.')).filter(|v| v.contains('.'))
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

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelMismatch {
    pub x: i32,
    pub y: i32,
    pub expected: [u8; 3],
    pub actual: [u8; 3],
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckSummary {
    pub probes_total: u32,
    pub probes_passed: u32,
    pub max_delta: u32,
    pub tolerance: u32,
    pub chain_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_mismatch: Option<PixelMismatch>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// `pixel_mismatch`, `chain_stall`, `shader_error`, `api_error`, `signal`, `timeout`, `unsupported`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stderr_tail: Vec<String>,
}

/// A command that did not do what the specification says.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandFailure {
    pub name: String,
    pub why: String,
}

/// How many commands of the API do what the specification says.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandCoverage {
    /// The version whose commands were tried, e.g. `OpenGL ES 3.1`.
    pub version: String,
    pub total: u32,
    pub working: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed: Vec<CommandFailure>,
    /// Commands that nobody could judge, because one that they need fails.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unclear: Vec<CommandFailure>,
}

impl CommandCoverage {
    pub fn complete(&self) -> bool {
        self.working == self.total
    }

    pub fn ratio_str(&self) -> String {
        format!("{}/{}", self.working, self.total)
    }

    /// The names of the commands that do not work, and of those that nobody could judge.
    pub fn problems(&self) -> impl Iterator<Item = &CommandFailure> {
        self.failed.iter().chain(&self.unclear)
    }

    /// `297 of 314 commands of OpenGL ES 3.1 work, not glBindProgramPipeline (missing), …`
    pub fn summary(&self) -> String {
        let mut out = format!("{} of {} commands of {} work", self.working, self.total, self.version);
        for (i, p) in self.problems().take(4).enumerate() {
            out += &format!("{}{} ({})", if i == 0 { ", not " } else { ", " }, p.name, p.why);
        }
        if self.problems().count() > 4 {
            out += ", …";
        }
        out
    }
}

/// What became of the extensions and optional features that a driver can offer,
/// each tried on its own.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionCoverage {
    /// They do what their specification says.
    #[serde(default)]
    pub working: Vec<String>,
    /// The driver offers them, but they do something else.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub broken: Vec<CommandFailure>,
    /// The driver offers them, but nothing here can show what they do.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unclear: Vec<CommandFailure>,
    /// The driver does not offer them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub absent: Vec<String>,
}

impl ExtensionCoverage {
    /// How many of them the driver offers.
    pub fn offered(&self) -> usize {
        self.working.len() + self.broken.len() + self.unclear.len()
    }

    /// Those that do not work, and those that nobody could judge.
    pub fn problems(&self) -> impl Iterator<Item = &CommandFailure> {
        self.broken.iter().chain(&self.unclear)
    }

    /// `164 of 171 work, 5 do not, 2 cannot be judged, 7 are not there`
    pub fn summary(&self) -> String {
        let mut out = format!("{} of {} work", self.working.len(), self.offered());
        let rest = [
            (self.broken.len(), "do not"),
            (self.unclear.len(), "cannot be judged"),
            (self.absent.len(), "are not there"),
        ];
        for (n, what) in rest.into_iter().filter(|r| r.0 > 0) {
            out += &format!(", {n} {what}");
        }
        out
    }
}

/// Executed route, chosen after extension lookup and pipeline creation.
/// An equivalent multi-draw result does not prove single-draw support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderPath {
    FramebufferFetch,
    NonCoherentFetch,
    InputAttachment,
    PingPong,
    CopyImage,
    Blit,
    TexturedQuad,
    DualSource,
    TwoDraws,
    /// `glCopyTexSubImage2D` framebuffer → texture copies (native GLES path).
    CopyTexSubImage,
}

impl RenderPath {
    pub fn label(self) -> &'static str {
        match self {
            Self::FramebufferFetch => "FB fetch",
            Self::NonCoherentFetch => "FB fetch + barrier",
            Self::InputAttachment => "Subpass",
            Self::PingPong => "Ping-pong",
            Self::CopyImage => "CopyImage",
            Self::Blit => "Blit",
            Self::TexturedQuad => "Quad",
            Self::DualSource => "Dual source",
            Self::TwoDraws => "Two draws",
            Self::CopyTexSubImage => "CopyTexSubImage",
        }
    }

    pub fn fallback(self) -> bool {
        matches!(self, Self::PingPong | Self::Blit | Self::TexturedQuad | Self::TwoDraws)
    }
}

/// How a multisampled image was resolved (both are native hardware paths).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolveRoute {
    /// `glBlitFramebuffer` from a multisampled FBO.
    Blit,
    /// Vulkan subpass `pResolveAttachments`.
    SubpassResolve,
}

/// Depth storage format actually requested from the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthFormat {
    D16Unorm,
    D24UnormS8Uint,
    D32Sfloat,
    D32SfloatS8Uint,
}

impl DepthFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::D16Unorm => "D16",
            Self::D24UnormS8Uint => "D24S8",
            Self::D32Sfloat => "D32F",
            Self::D32SfloatS8Uint => "D32FS8",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleFilter {
    Linear,
    Nearest,
}

/// How the layers of an array texture are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerFormat {
    Etc2Rgb8,
    Rgba8,
}

/// Block compression that `tex_compressed` took in place of its usual one (ETC1
/// on GLES 2.0). The blocks have the same size and hold as many texels; the
/// picture is another one, with a check of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockFormat {
    S3tcDxt1,
}

/// Hardware route selected at runtime (G12, G13): formats, filter, resolve and
/// submission shape. Every combination is a native path that renders verified
/// pixels, so it never changes the test mode; it is recorded so comparisons can
/// flag runs that took different routes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HwRoute {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolve: Option<ResolveRoute>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_format: Option<DepthFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<SampleFilter>,
    /// Number of separately submitted scissor bands per frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<LayerFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks: Option<BlockFormat>,
}

impl HwRoute {
    pub fn label(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(r) = self.resolve {
            let n = self.samples.map(|n| format!("{n}x ")).unwrap_or_default();
            parts.push(match r {
                ResolveRoute::Blit => format!("{n}blit resolve"),
                ResolveRoute::SubpassResolve => format!("{n}subpass resolve"),
            });
        } else if let Some(n) = self.samples {
            parts.push(format!("{n}x"));
        }
        if let Some(d) = self.depth_format {
            parts.push(d.label().into());
        }
        if let Some(f) = self.filter {
            parts.push(match f {
                SampleFilter::Linear => "linear".into(),
                SampleFilter::Nearest => "nearest".into(),
            });
        }
        if let Some(b) = self.bands {
            parts.push(format!("{b} bands"));
        }
        if let Some(l) = self.layers {
            parts.push(match l {
                LayerFormat::Etc2Rgb8 => "ETC2".into(),
                LayerFormat::Rgba8 => "RGBA8".into(),
            });
        }
        if let Some(b) = self.blocks {
            parts.push(match b {
                BlockFormat::S3tcDxt1 => "S3TC".into(),
            });
        }
        parts.join(" ")
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TestResult {
    #[serde(default)]
    pub group: String,
    #[serde(default)]
    pub status: TestStatus,
    #[serde(default)]
    pub mode: TestMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_path: Option<RenderPath>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hw_route: Option<HwRoute>,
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
    pub check: Option<CheckSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<Diagnostic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<NativeStats>,
    /// Only `api_commands` tries every command of the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commands: Option<CommandCoverage>,
    /// What the driver says that it offers besides. `api_commands` asks for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<Box<DriverFeatures>>,
    /// What became of those that can be tried. Only `api_extensions` does it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Box<ExtensionCoverage>>,
}

impl TestResult {
    pub fn with_path(mut self, path: Option<RenderPath>) -> Self {
        self.render_path = path;
        if path.is_some_and(RenderPath::fallback) {
            self.mode = TestMode::Reduced;
        }
        self
    }

    /// Records the selected hardware route; never changes the mode.
    pub fn with_hw_route(mut self, route: Option<HwRoute>) -> Self {
        self.hw_route = route;
        self
    }

    /// Whether two results took the same render path and hardware route.
    pub fn same_route(&self, other: &TestResult) -> bool {
        self.mode == other.mode && self.render_path == other.render_path && self.hw_route == other.hw_route
    }

    pub fn has_route(&self) -> bool {
        self.render_path.is_some() || self.hw_route.is_some()
    }

    /// Route without the mode, e.g. `"Dual source"` or `"4x blit resolve D24S8"`.
    pub fn route_detail(&self) -> Option<String> {
        let parts: Vec<String> = self
            .render_path
            .map(|p| p.label().to_string())
            .into_iter()
            .chain(self.hw_route.as_ref().map(HwRoute::label).filter(|l| !l.is_empty()))
            .collect();
        (!parts.is_empty()).then(|| parts.join(" · "))
    }

    pub fn route_label(&self) -> String {
        match self.route_detail() {
            Some(detail) => format!("{} · {}", self.mode.label(), detail),
            None => self.mode.label().into(),
        }
    }

    /// Short one-line failure/crash summary for UI detail cards and compare rows.
    pub fn short_diagnostic(&self) -> Option<String> {
        if self.status == TestStatus::Pass {
            return None;
        }
        if self.status == TestStatus::Unsupported {
            return Some(
                self.diagnostic
                    .as_ref()
                    .map(|d| d.message.clone())
                    .unwrap_or_else(|| "Not applicable for this API".into()),
            );
        }
        if let Some(d) = &self.diagnostic {
            if let Some(sig) = &d.signal {
                return Some(format!("{sig} ({}): {}", d.stage.as_deref().unwrap_or("?"), d.message));
            }
            if let Some(chk) = &self.check {
                if let Some(mm) = &chk.first_mismatch {
                    return Some(format!(
                        "px({},{}) exp={:?} got={:?} Δ={}>{}",
                        mm.x, mm.y, mm.expected, mm.actual, chk.max_delta, chk.tolerance
                    ));
                }
            }
            return Some(d.message.clone());
        }
        if let Some(chk) = &self.check {
            if let Some(mm) = &chk.first_mismatch {
                return Some(format!(
                    "px({},{}) exp={:?} got={:?} Δ={}>{}",
                    mm.x, mm.y, mm.expected, mm.actual, chk.max_delta, chk.tolerance
                ));
            }
            if !chk.chain_ok {
                return Some("4-FBO anti-cheat chain stalled".into());
            }
        }
        Some(self.status.as_str().into())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageSummary {
    pub passed: u32,
    pub failed: u32,
    pub crashed: u32,
    pub timed_out: u32,
    pub unsupported: u32,
    pub applicable: u32,
    pub total: u32,
}

impl CoverageSummary {
    pub fn ratio_str(&self) -> String {
        format!("{}/{}", self.passed, self.applicable)
    }

    pub fn all_passed(&self) -> bool {
        self.applicable > 0 && self.passed == self.applicable
    }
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
    #[serde(default)]
    pub api: GraphicsApi,
    #[serde(default)]
    pub suite: Suite,
    pub device: DeviceInfo,
    #[serde(default)]
    pub api_info: ApiInfo,
    #[serde(default)]
    pub coverage: CoverageSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composite: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_composite: Option<f64>,
    pub verified: bool,
    pub tests: BTreeMap<String, TestResult>,
    #[serde(default)]
    pub thermals: Thermals,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress: Option<StressStats>,
}

impl BenchResult {
    pub fn new(device: DeviceInfo, api: GraphicsApi, suite: Suite, api_info: ApiInfo) -> BenchResult {
        let mut device = device;
        if !api_info.driver_renderer.is_empty() {
            device.gl_vendor = api_info.driver_vendor.clone();
            device.gl_renderer = api_info.driver_renderer.clone();
            device.gl_version = api_info.driver_version.clone();
            device.glsl_version = api_info.shader_version.clone();
            device.software_renderer = api_info.software_renderer;
        }
        BenchResult {
            schema: SCHEMA_VERSION,
            app: APP_ID.into(),
            app_version: crate::VERSION.into(),
            bench_version: score::BENCH_VERSION,
            reference: score::REFERENCE.into(),
            ran_at: utc_now(),
            api,
            suite,
            device,
            api_info,
            ..BenchResult::default()
        }
    }

    /// Normalizes a legacy `schema: 1` result in-memory so the v2 UI and CLI
    /// can read and compare older JSON files seamlessly.
    pub fn normalize_legacy(&mut self) {
        if self.schema <= 1 {
            self.api = GraphicsApi::Gles3;
            self.suite = Suite::Basic;
            if self.api_info.driver_renderer.is_empty() {
                self.api_info = ApiInfo {
                    api: GraphicsApi::Gles3,
                    dialect: if self.device.platform == "web" {
                        "es2".into()
                    } else if self.device.platform == "gizlet-os" {
                        "es3".into()
                    } else {
                        "gl33".into()
                    },
                    api_version: None,
                    driver_vendor: self.device.gl_vendor.clone(),
                    driver_renderer: self.device.gl_renderer.clone(),
                    driver_version: self.device.gl_version.clone(),
                    shader_version: self.device.glsl_version.clone(),
                    software_renderer: self.device.software_renderer,
                };
            }
            for t in self.tests.values_mut() {
                if t.group.is_empty() {
                    t.group = "basic".into();
                }
                t.mode = TestMode::Core;
                t.status = if t.verified { TestStatus::Pass } else { TestStatus::Fail };
            }
            self.recompute_coverage();
        } else {
            self.api_info.api = self.api;
            if self.api_info.driver_renderer.is_empty() && !self.device.gl_renderer.is_empty() {
                self.api_info.driver_vendor = self.device.gl_vendor.clone();
                self.api_info.driver_renderer = self.device.gl_renderer.clone();
                self.api_info.driver_version = self.device.gl_version.clone();
                self.api_info.shader_version = self.device.glsl_version.clone();
                self.api_info.software_renderer = self.device.software_renderer;
            }
            if self.api_info.driver_version.is_empty() && !self.device.gl_version.is_empty() {
                self.api_info.driver_version = self.device.gl_version.clone();
            }
            if self.api_info.shader_version.is_empty() && !self.device.glsl_version.is_empty() {
                self.api_info.shader_version = self.device.glsl_version.clone();
            }
            if self.api == GraphicsApi::Vulkan && self.api_info.api_version.is_none() {
                self.api_info.api_version = parse_vulkan_version(&self.api_info.driver_version);
            }
            if self.coverage.total == 0 && !self.tests.is_empty() {
                self.recompute_coverage();
            }
        }
    }

    pub fn driver_renderer(&self) -> &str {
        if !self.api_info.driver_renderer.is_empty() {
            &self.api_info.driver_renderer
        } else {
            &self.device.gl_renderer
        }
    }

    pub fn driver_version(&self) -> &str {
        if !self.api_info.driver_version.is_empty() {
            &self.api_info.driver_version
        } else {
            &self.device.gl_version
        }
    }

    pub fn shader_version(&self) -> &str {
        if !self.api_info.shader_version.is_empty() {
            &self.api_info.shader_version
        } else {
            &self.device.glsl_version
        }
    }

    /// The GPU without the driver that many drivers add to its name:
    /// `Mali-G31 MC1` from `Mali-G31 MC1 (Panfrost)`.
    pub fn gpu_name(&self) -> String {
        let name = short_renderer(self.driver_renderer());
        let name = name.split(" (").next().unwrap_or(&name);
        let name = name.strip_prefix("Mesa ").unwrap_or(name);
        name.split("/PCIe").next().unwrap_or(name).trim().to_string()
    }

    /// The driver in a few words: `Mesa 26.3.2`, `G31`, `NVIDIA 551.23`.
    pub fn driver_name(&self) -> String {
        match self.driver() {
            (name, Some(version)) => format!("{name} {version}"),
            (name, None) => name,
        }
    }

    /// The name of the driver and its version, if it tells one.
    pub fn driver(&self) -> (String, Option<String>) {
        let (renderer, version) = (self.driver_renderer(), self.driver_version());
        let after = |mark: &str| {
            version.split_once(mark).and_then(|(_, rest)| version_number(rest.trim_start())).map(str::to_string)
        };
        let packed = version
            .split_once("(drv 0x")
            .and_then(|(_, rest)| u32::from_str_radix(rest.trim_end_matches(')'), 16).ok())
            .filter(|v| *v != 0);
        let standard = |v: u32| format!("{}.{}.{}", v >> 22, (v >> 12) & 0x3ff, v & 0xfff);

        if [renderer, version].iter().any(|s| s.contains("Gizlet G31")) {
            return ("G31".into(), after("Gizlet G31").or_else(|| packed.map(standard)));
        }
        if let Some(v) = after("Mesa") {
            return ("Mesa".into(), Some(v));
        }
        if self.api == GraphicsApi::Vulkan {
            // Every vendor packs the number of its driver in its own way. Mesa
            // follows the standard one, and names its drivers in the renderer.
            let platform = self.device.platform.as_str();
            let mesa = platform == "gizlet-os"
                || self.is_software()
                || ["RADV", "NVK", "Turnip"].iter().any(|s| renderer.contains(s))
                || (platform == "linux" && self.api_info.driver_vendor == "Intel");
            return match (self.api_info.driver_vendor.as_str(), packed) {
                (_, Some(v)) if mesa => ("Mesa".into(), Some(standard(v))),
                ("NVIDIA", Some(v)) => ("NVIDIA".into(), Some(format!("{}.{:02}", v >> 22, (v >> 14) & 0xff))),
                ("Intel", Some(v)) if platform == "windows" => {
                    ("Intel".into(), Some(format!("{}.{}", v >> 14, v & 0x3fff)))
                }
                ("Apple", Some(v)) if v < 1 << 22 => {
                    ("MoltenVK".into(), Some(format!("{}.{}.{}", v / 10_000, v / 100 % 100, v % 100)))
                }
                (vendor, v) => (vendor.to_string(), v.map(standard)),
            };
        }
        let makers = [("NVIDIA", "NVIDIA"), ("Metal - ", "Metal"), ("- Build", "Intel"), ("Profile Context", "AMD")];
        if let Some((name, v)) = makers.iter().find_map(|(mark, name)| Some((name, after(mark)?))) {
            return (name.to_string(), Some(v));
        }
        if version.starts_with("WebGL") {
            return ("WebGL".into(), None);
        }
        (version.chars().take(28).collect(), None)
    }

    /// Whether `other` is the same run, perhaps read from another file.
    pub fn same_run(&self, other: &Self) -> bool {
        self.ran_at == other.ran_at
            && self.api == other.api
            && self.suite == other.suite
            && self.device.model == other.device.model
            && self.tests.len() == other.tests.len()
    }

    /// Driver-exposed API version (e.g. `"1.0.0"`, `"1.0.354"`, `"1.3.290"` for
    /// Vulkan), falling back to `device.gl_version` when `api_info` was omitted.
    pub fn exposed_api_version(&self) -> Option<String> {
        if self.api == GraphicsApi::Vulkan {
            if self.api_info.api == GraphicsApi::Vulkan {
                if let Some(v) = self.api_info.exposed_api_version() {
                    return Some(v);
                }
            }
            parse_vulkan_version(&self.api_info.driver_version)
                .or_else(|| parse_vulkan_version(&self.device.gl_version))
        } else {
            self.api_info.api_version.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
        }
    }

    /// Concise API label with the exposed Vulkan version when known (e.g.
    /// `"Vulkan 1.0.0"`, `"Vulkan 1.0.354"`, `"Vulkan 1.3.290"`), or the static
    /// target profile label (`"Vulkan 1.0"`, `"GLES 2.0"`, `"GLES 3.0"`).
    pub fn api_display_label(&self) -> String {
        if self.api == GraphicsApi::Vulkan {
            if let Some(ver) = self.exposed_api_version() {
                return format!("Vulkan {ver}");
            }
        }
        self.api.label().to_string()
    }

    /// Human-readable target API / shader dialect (e.g. `"Vulkan 1.0 / SPIR-V 1.0"`).
    pub fn api_target_dialect(&self) -> String {
        format_target_dialect(self.api, &self.api_info.dialect, self.shader_version())
    }

    /// Detailed API label including exposed driver version and target dialect
    /// (e.g. `"Vulkan 1.0.0 (target Vulkan 1.0 / SPIR-V 1.0)"`, `"GLES 3.0 (es3)"`).
    pub fn api_detail_label(&self) -> String {
        format_detail_api_label(
            self.api,
            self.exposed_api_version().as_deref(),
            &self.api_info.dialect,
            self.shader_version(),
        )
    }

    pub fn is_software(&self) -> bool {
        self.api_info.software_renderer || self.device.software_renderer
    }

    pub fn test(&self, id: TestId) -> Option<&TestResult> {
        self.tests.get(id.key())
    }

    pub fn full_test(&self, id: FullTestId) -> Option<&TestResult> {
        self.tests.get(id.key())
    }

    pub fn test_any(&self, t: BenchTest) -> Option<&TestResult> {
        self.tests.get(t.key())
    }

    /// Which commands of the API work, if this run tried them.
    pub fn commands(&self) -> Option<&CommandCoverage> {
        self.full_test(FullTestId::ApiCommands)?.commands.as_ref()
    }

    /// What the driver offers besides the commands, if this run asked for it.
    pub fn features(&self) -> Option<&DriverFeatures> {
        self.full_test(FullTestId::ApiCommands)?.features.as_deref()
    }

    /// What became of the extensions that this run tried one by one.
    pub fn extensions(&self) -> Option<&ExtensionCoverage> {
        self.full_test(FullTestId::ApiExtensions)?.extensions.as_deref()
    }

    /// What only this run's driver has and what only the other one has, if both runs say it.
    pub fn beyond(&self, other: &Self) -> Option<[Beyond; 2]> {
        let (a, b) = self.features().zip(other.features())?;
        let (only_a, only_b) = (a.beyond(b), b.beyond(a));
        Some(match self.extensions().zip(other.extensions()) {
            Some((a, b)) => [only_a.with_trials(a, b), only_b.with_trials(b, a)],
            None => [only_a, only_b],
        })
    }

    /// Whether `test` is for the API of this run, and for the system that it was made on.
    fn applies(&self, test: BenchTest) -> bool {
        test.mode_for(self.api).is_applicable()
            && self.test_any(test).is_none_or(|t| t.status != TestStatus::Unsupported)
    }

    /// Whether this run did `test` the way this version of the benchmark does.
    pub fn is_current(&self, test: BenchTest) -> bool {
        (test.since()..=score::BENCH_VERSION).contains(&self.bench_version)
    }

    /// Whether this run went through a whole suite of a version whose tests
    /// still count, not only through a single test.
    pub fn is_whole_suite(&self) -> bool {
        let mut current = BenchTest::for_suite(self.suite).into_iter().filter(|&t| self.is_current(t)).peekable();
        self.stress.is_none() && current.peek().is_some() && current.all(|t| self.test_any(t).is_some())
    }

    /// How many tests of the suite as it is now this run passed, and out of how many.
    pub fn passed_now(&self) -> (usize, usize) {
        let tests: Vec<_> = BenchTest::for_suite(self.suite).into_iter().filter(|&t| self.applies(t)).collect();
        let passed = tests
            .iter()
            .filter(|&&t| {
                self.is_current(t) && self.test_any(t).is_some_and(|r| r.verified && r.status == TestStatus::Pass)
            })
            .count();
        (passed, tests.len())
    }

    /// Basic scores recomputed from raw values.
    pub fn scores(&self) -> Vec<(TestId, f64)> {
        TestId::ALL
            .into_iter()
            .filter(|&id| self.is_current(BenchTest::Basic(id)))
            .filter_map(|id| {
                self.test(id).map(|t| {
                    let s = if t.verified && t.status == TestStatus::Pass { score::score(id, t.value) } else { 0.0 };
                    (id, s)
                })
            })
            .collect()
    }

    /// Full scores recomputed from raw values.
    pub fn full_scores(&self) -> Vec<(FullTestId, f64)> {
        FullTestId::ALL
            .into_iter()
            .filter(|&id| self.is_current(BenchTest::Full(id)))
            .filter_map(|id| {
                self.full_test(id).map(|t| {
                    let s =
                        if t.verified && t.status == TestStatus::Pass { score::score_full(id, t.value) } else { 0.0 };
                    (id, s)
                })
            })
            .collect()
    }

    /// Official composite score for this result's suite, recomputed from raw values.
    pub fn composite_now(&self) -> Option<f64> {
        match self.suite {
            Suite::Basic => score::composite(&self.scores()),
            Suite::Full => self.full_composites().0,
        }
    }

    /// Partial composite for Full runs when some tests failed/crashed.
    pub fn partial_composite_now(&self) -> Option<f64> {
        match self.suite {
            Suite::Basic => None,
            Suite::Full => self.full_composites().1,
        }
    }

    fn full_composites(&self) -> (Option<f64>, Option<f64>) {
        score::full_composites(&score::full_weights(|t| self.applies(BenchTest::Full(t))), &self.full_scores())
    }

    pub fn recompute_coverage(&mut self) {
        let mut cov = CoverageSummary::default();
        for t in self.tests.values() {
            cov.total += 1;
            match t.status {
                TestStatus::Pass => {
                    cov.passed += 1;
                    cov.applicable += 1;
                }
                TestStatus::Fail => {
                    cov.failed += 1;
                    cov.applicable += 1;
                }
                TestStatus::Crash => {
                    cov.crashed += 1;
                    cov.applicable += 1;
                }
                TestStatus::Timeout => {
                    cov.timed_out += 1;
                    cov.applicable += 1;
                }
                TestStatus::Unsupported => {
                    cov.unsupported += 1;
                }
            }
        }
        self.coverage = cov;
    }

    /// Fills in stored per-test scores, coverage counters, composite and partial composite.
    pub fn finish(&mut self) {
        for (k, t) in self.tests.iter_mut() {
            if let Some(bt) = BenchTest::from_key(k) {
                if t.group.is_empty() {
                    t.group = bt.group_id().into();
                }
                if t.unit.is_empty() {
                    t.unit = bt.unit().into();
                }
                if t.status == TestStatus::Pass && t.verified {
                    t.score = score::score_test(bt, t.value);
                } else {
                    t.score = 0.0;
                    if t.status != TestStatus::Pass {
                        t.verified = false;
                        t.value = 0.0;
                        t.fps = 0.0;
                    }
                }
            }
        }
        self.recompute_coverage();
        self.verified = self.coverage.applicable > 0 && self.coverage.passed == self.coverage.applicable;
        self.composite = self.composite_now();
        self.partial_composite = if self.suite == Suite::Full { self.partial_composite_now() } else { None };
    }

    /// Exit code per §06 CLI spec: 0 = all applicable PASS, 3 = any FAIL, 4 = any CRASH/TIMEOUT.
    pub fn exit_code(&self) -> i32 {
        if self.coverage.crashed > 0 || self.coverage.timed_out > 0 {
            4
        } else if self.coverage.failed > 0 || !self.verified {
            3
        } else {
            0
        }
    }

    /// `<suite>-<api>-<device>-<YYYYMMDD>-<HHMMSS>.json` (or `stress-<api>-...`).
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
        let kind = if self.stress.is_some() { "stress" } else { self.suite.key() };
        format!("{kind}-{}-{}-{date}-{time}.json", self.api.key(), if slug.is_empty() { "device" } else { &slug })
    }

    /// Percentages require the same measured work. Status transitions and
    /// raw values remain visible even when performance cannot be compared.
    pub fn comparison_issue(&self, other: &Self, tests: impl IntoIterator<Item = BenchTest>) -> Option<&'static str> {
        if self.suite != other.suite {
            return Some("SET DIFF");
        }
        for test in tests {
            let passed = |r: &&TestResult| r.status == TestStatus::Pass;
            match (self.test_any(test).filter(passed), other.test_any(test).filter(passed)) {
                (None, None) => continue,
                (Some(a), Some(b)) => {
                    let same_work =
                        self.bench_version == other.bench_version || (self.is_current(test) && other.is_current(test));
                    if !same_work {
                        return Some("VER DIFF");
                    }
                    if !a.same_route(b) {
                        return Some("PATH DIFF");
                    }
                    if a.unit != b.unit || a.unit != test.unit() {
                        return Some("UNIT DIFF");
                    }
                    if [a, b]
                        .iter()
                        .any(|t| !t.verified || !t.mode.is_applicable() || !t.value.is_finite() || t.value <= 0.0)
                    {
                        return Some("UNVERIFIED");
                    }
                }
                _ => return Some("SET DIFF"),
            }
        }
        None
    }

    pub fn summary_issue(&self, other: &Self) -> Option<&'static str> {
        self.comparison_issue(other, BenchTest::for_suite(self.suite))
    }

    pub fn summary_delta(&self, other: &Self, a: Option<f64>, b: Option<f64>) -> String {
        match (self.summary_issue(other), a, b) {
            (Some(reason), _, _) => reason.into(),
            (None, Some(x), Some(y)) => score::percent(x, y),
            _ => "—".into(),
        }
    }

    /// Compares the two runs over the tests that both passed in the same way,
    /// so that a failed test neither hides nor distorts the difference.
    pub fn common(&self, other: &Self) -> Option<Common> {
        if self.suite != other.suite {
            return None;
        }
        let weights: Vec<(BenchTest, f64)> = match self.suite {
            Suite::Basic => TestId::ALL.into_iter().map(|id| (BenchTest::Basic(id), id.spec().weight)).collect(),
            Suite::Full => score::full_weights(|t| [self, other].iter().all(|r| r.applies(BenchTest::Full(t))))
                .into_iter()
                .map(|(id, weight)| (BenchTest::Full(id), weight))
                .collect(),
        };
        let of = weights.len();
        let (mut tests, mut sum, mut a, mut b) = (0, 0.0, 0.0, 0.0);
        for (test, weight) in weights {
            let Some((x, y)) = self.test_any(test).zip(other.test_any(test)) else { continue };
            let passed = [x, y].iter().all(|t| t.status == TestStatus::Pass);
            if passed && self.comparison_issue(other, [test]).is_none() {
                tests += 1;
                sum += weight;
                a += weight * score::score_test(test, x.value).ln();
                b += weight * score::score_test(test, y.value).ln();
            }
        }
        (tests > 0).then(|| Common { tests, of, a: (a / sum).exp(), b: (b / sum).exp() })
    }

    pub fn test_delta(&self, other: &Self, test: BenchTest) -> String {
        let (a, b) = (self.test_any(test), other.test_any(test));
        if a.zip(b).is_some_and(|(x, y)| x.status == TestStatus::Pass && y.status == TestStatus::Pass) {
            if let Some(issue) = self.comparison_issue(other, [test]) {
                return issue.into();
            }
        }
        compare_test_delta(a, b)
    }

    /// Keep a single slow workload visible even if the composite improves.
    fn largest_loss(&self, other: &Self) -> Option<(BenchTest, f64)> {
        if self.api != other.api || self.is_software() || other.is_software() {
            return None;
        }
        BenchTest::for_suite(self.suite)
            .into_iter()
            .filter_map(|test| {
                let (a, b) = self.test_any(test).zip(other.test_any(test))?;
                if a.status != TestStatus::Pass
                    || b.status != TestStatus::Pass
                    || self.comparison_issue(other, [test]).is_some()
                {
                    return None;
                }
                let ratio = a.value / b.value;
                (ratio < 1.).then_some((test, ratio))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Only compare limits that both reports actually recorded. Frequency
    /// limits explain changes in test conditions but do not change the work.
    pub fn clock_differences(&self, other: &Self) -> Vec<String> {
        [
            ("CPU", self.device.cpu_max_mhz, other.device.cpu_max_mhz),
            ("GPU", self.device.gpu_max_mhz, other.device.gpu_max_mhz),
            ("RAM", self.device.mem_max_mhz, other.device.mem_max_mhz),
        ]
        .into_iter()
        .filter_map(|(unit, a, b)| {
            let (a, b) = (a?, b?);
            (a != 0 && b != 0 && a != b).then(|| format!("{unit} {a} vs {b} MHz"))
        })
        .collect()
    }

    /// Software, API, suite, driver or version differences between two results.
    pub fn caveats(&self, other: &BenchResult) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.bench_version != other.bench_version {
            out.push("bench");
        }
        if self.suite != other.suite {
            out.push("suite");
        }
        if self.api != other.api {
            out.push("api");
        } else {
            if self.api == GraphicsApi::Vulkan {
                let va = self.exposed_api_version();
                let vb = other.exposed_api_version();
                if va.is_some() && vb.is_some() && va != vb {
                    out.push("api_version");
                }
            }
            if !self.api_target_dialect().eq_ignore_ascii_case(&other.api_target_dialect()) {
                out.push("dialect");
            }
        }
        if self.device.platform != other.device.platform {
            out.push("platform");
        } else {
            if self.driver_version() != other.driver_version() || self.driver_renderer() != other.driver_renderer() {
                out.push("driver");
            }
            if self.device.os != other.device.os || self.device.kernel != other.device.kernel {
                out.push("system");
            }
        }
        if self.is_software() || other.is_software() {
            out.push("software");
        }
        out
    }
}

/// The mean scores of two runs over the tests that both passed in the same way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Common {
    pub tests: usize,
    /// How many tests the APIs of both runs have.
    pub of: usize,
    pub a: f64,
    pub b: f64,
}

impl Common {
    /// How much faster the first run is: `+17%`, `×12`.
    pub fn delta(&self) -> String {
        score::times(self.a, self.b)
    }
}

/// The current time as `2026-12-18T09:42:10Z`.
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    utc(secs)
}

pub fn utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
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

/// `2026-12-18 09:42` from `2026-12-18T09:42:10Z`.
pub fn short_time(ran_at: &str) -> String {
    ran_at.get(..16).map(|s| s.replace('T', " ")).unwrap_or_else(|| ran_at.to_string())
}

/// `2026-12-18 17:42` on this device's clock, from `2026-12-18T09:42:10Z`.
pub fn local_time(ran_at: &str) -> String {
    match seconds(ran_at) {
        Some(at) => short_time(&utc((at + utc_offset(at)).max(0) as u64)),
        None => short_time(ran_at),
    }
}

/// The seconds since 1970 of `2026-12-18T09:42:10Z`.
fn seconds(ran_at: &str) -> Option<i64> {
    let part = |range: std::ops::Range<usize>| ran_at.get(range)?.parse::<i64>().ok();
    Some(civil_seconds([part(0..4)?, part(5..7)?, part(8..10)?, part(11..13)?, part(14..16)?, part(17..19)?]))
}

/// The seconds since 1970 of a year, month, day, hour, minute and second.
fn civil_seconds([y, m, d, hour, minute, second]: [i64; 6]) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    days * 86_400 + hour * 3600 + minute * 60 + second
}

/// How many seconds this device's clock was ahead of UTC then.
#[cfg(unix)]
fn utc_offset(at: i64) -> i64 {
    unsafe {
        let at = at as libc::time_t;
        let mut local: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&at, &mut local).is_null() {
            0
        } else {
            local.tm_gmtoff as i64
        }
    }
}

#[cfg(windows)]
fn utc_offset(at: i64) -> i64 {
    unsafe extern "C" {
        /// Fills in seconds, minutes, hours, day, month - 1, year - 1900 and three more.
        fn _localtime64_s(local: *mut [i32; 9], at: *const i64) -> i32;
    }
    let mut local = [0i32; 9];
    if unsafe { _localtime64_s(&mut local, &at) } != 0 {
        return 0;
    }
    let [second, minute, hour, day, month, year, ..] = local.map(i64::from);
    civil_seconds([year + 1900, month + 1, day, hour, minute, second]) - at
}

/// Format status transition or perf delta between two tests.
fn compare_test_delta(ta: Option<&TestResult>, tb: Option<&TestResult>) -> String {
    let short = |s: TestStatus| match s {
        TestStatus::Unsupported => "N/A",
        other => other.as_str(),
    };
    match (ta, tb) {
        (Some(a), Some(b)) => match (a.status, b.status) {
            (TestStatus::Pass, TestStatus::Pass) if !a.same_route(b) => "PATH DIFF".into(),
            (TestStatus::Pass, TestStatus::Pass) => score::percent(a.value, b.value),
            (TestStatus::Pass, TestStatus::Fail | TestStatus::Crash | TestStatus::Timeout) => {
                format!("{}→PASS", short(b.status))
            }
            (TestStatus::Fail | TestStatus::Crash | TestStatus::Timeout, TestStatus::Pass) => "REGRESSED".into(),
            (TestStatus::Unsupported, TestStatus::Unsupported) => "N/A".into(),
            (sa, sb) if sa == sb => short(sa).into(),
            (sa, sb) => format!("{}→{}", short(sb), short(sa)),
        },
        _ => "—".into(),
    }
}

/// The table `gpu-bench --compare A B` prints (supports v1/v2, Basic/Full, cross-API & cross-driver).
pub fn compare_table(a: &BenchResult, b: &BenchResult) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let header_line = |tag: &str, r: &BenchResult| {
        format!(
            "{tag}  {} · {}  [{} · {}]  {}  {}",
            r.device.short(),
            r.device.platform_label(),
            r.api_detail_label(),
            r.suite.key().to_uppercase(),
            short_renderer(r.driver_renderer()),
            r.ran_at
        )
    };
    let _ = writeln!(out, "{}", header_line("A", a));
    let _ = writeln!(out, "{}", header_line("B", b));
    let clocks = a.clock_differences(b);
    if !clocks.is_empty() {
        let _ = writeln!(out, "Different clock limits (A vs B)  {}", clocks.join(" · "));
    }
    let _ = writeln!(out);

    let is_full = a.suite == Suite::Full || b.suite == Suite::Full;
    if let Some((test, ratio)) = a.largest_loss(b) {
        let _ = writeln!(out, "Largest slowdown for A vs B   {}  {:+.1}%", test.key(), 100. * (ratio - 1.));
    }
    let width = |r: &BenchResult| {
        r.tests.values().filter_map(TestResult::route_detail).map(|v| v.chars().count()).max().unwrap_or(0).max(18)
    };
    let (wa, wb) = (width(a), width(b));
    let fmt_opt = |v: Option<f64>| v.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into());

    let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$} {:>12}", "summary", "A", "B", "A vs B");
    let api_a = a.api_display_label();
    let api_b = b.api_display_label();
    let api_diff = if a.api == b.api && api_a == api_b { "same" } else { "different" };
    let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$} {:>12}", "api", api_a, api_b, api_diff);
    let cov_diff = if a.coverage.applicable > 0 && b.coverage.applicable > 0 {
        let d = a.coverage.passed as i64 - b.coverage.passed as i64;
        if d > 0 {
            format!("+{d}")
        } else if d < 0 {
            format!("{d}")
        } else {
            "±0".into()
        }
    } else {
        "—".into()
    };
    let _ = writeln!(
        out,
        "{:<22} {:>wa$} {:>wb$} {:>12}",
        "coverage",
        a.coverage.ratio_str(),
        b.coverage.ratio_str(),
        cov_diff
    );
    let (ca, cb) = (a.composite_now(), b.composite_now());
    let cdiff = a.summary_delta(b, ca, cb);
    let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$} {:>12}", "composite", fmt_opt(ca), fmt_opt(cb), cdiff);
    if is_full {
        let (pa, pb) = (a.partial_composite_now().or(ca), b.partial_composite_now().or(cb));
        let pdiff = a.summary_delta(b, pa, pb);
        let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$} {:>12}", "partial_composite", fmt_opt(pa), fmt_opt(pb), pdiff);
    }
    if let Some(c) = a.common(b).filter(|c| c.tests < c.of) {
        let label = format!("same {} of {} tests", c.tests, c.of);
        let _ = writeln!(
            out,
            "{label:<22} {:>wa$} {:>wb$} {:>12}",
            format!("{:.0}", c.a),
            format!("{:.0}", c.b),
            c.delta()
        );
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$} {:>12}", "test", "status A", "status B", "A vs B perf");
    let cell = |t: Option<&TestResult>| match t {
        None => "—".into(),
        Some(t) => match t.status {
            TestStatus::Pass => format!("PASS {} {}", score::format_value(t.value), t.unit),
            TestStatus::Fail => match &t.check {
                Some(chk) if chk.max_delta > chk.tolerance => format!("FAIL Δ={}>{}", chk.max_delta, chk.tolerance),
                Some(chk) if !chk.chain_ok => "FAIL chain".into(),
                _ => "FAIL".into(),
            },
            TestStatus::Crash => {
                let sig = t
                    .diagnostic
                    .as_ref()
                    .and_then(|d| d.signal.as_deref())
                    .and_then(|s| s.split_whitespace().next())
                    .unwrap_or("CRASH");
                format!("CRASH {sig}")
            }
            TestStatus::Timeout => "TIMEOUT".into(),
            TestStatus::Unsupported => "N/A".into(),
        },
    };

    let list = if is_full { BenchTest::for_suite(Suite::Full) } else { BenchTest::for_suite(Suite::Basic) };
    for bt in list {
        let (ta, tb) = (a.test_any(bt), b.test_any(bt));
        if ta.is_none() && tb.is_none() {
            continue;
        }
        let delta = a.test_delta(b, bt);
        let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$} {:>12}", bt.key(), cell(ta), cell(tb), delta);
        if ta.is_some_and(TestResult::has_route) || tb.is_some_and(TestResult::has_route) {
            let route =
                |test: Option<&TestResult>| test.and_then(TestResult::route_detail).unwrap_or_else(|| "—".into());
            let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$}", "  render path", route(ta), route(tb));
        }
        if bt == BenchTest::Full(FullTestId::ApiCommands) {
            let ratio = |r: &BenchResult| r.commands().map_or("—".into(), CommandCoverage::ratio_str);
            let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$}", "  working commands", ratio(a), ratio(b));
            let counts = |r: &BenchResult| {
                let f = r.features();
                let text = |n: Option<usize>| n.map_or("—".into(), |n| n.to_string());
                [
                    text(f.map(|f| f.extensions.len())),
                    text(f.map(|f| f.optional.len())),
                    text(f.map(DriverFeatures::format_uses)),
                ]
            };
            for ((name, na), nb) in
                ["extensions", "optional features", "uses of formats"].iter().zip(counts(a)).zip(counts(b))
            {
                let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$}", format!("  {name}"), na, nb);
            }
        }
        if bt == BenchTest::Full(FullTestId::ApiExtensions) {
            let counts = |r: &BenchResult| {
                let e = r.extensions();
                [
                    e.map_or("—".into(), |e| format!("{}/{}", e.working.len(), e.offered())),
                    e.map_or("—".into(), |e| e.absent.len().to_string()),
                ]
            };
            for ((name, na), nb) in ["at work/offered", "not there"].iter().zip(counts(a)).zip(counts(b)) {
                let _ = writeln!(out, "{:<22} {:>wa$} {:>wb$}", format!("  {name}"), na, nb);
            }
        }
        if let BenchTest::Basic(TestId::Scene) = bt {
            if let (Some(na), Some(nb)) = (ta.and_then(|t| t.native.as_ref()), tb.and_then(|t| t.native.as_ref())) {
                let _ = writeln!(
                    out,
                    "{:<22} {:>wa$} {:>wb$} {:>12}",
                    "  native avg FPS",
                    format!("{:.1} @{}x{}", na.avg_fps, na.resolution[0], na.resolution[1]),
                    format!("{:.1} @{}x{}", nb.avg_fps, nb.resolution[0], nb.resolution[1]),
                    if let Some(reason) = a.comparison_issue(b, [bt]) {
                        reason.into()
                    } else if na.resolution != nb.resolution || na.resolution.iter().any(|&x| x <= 0) {
                        "SIZE DIFF".into()
                    } else if !delta.ends_with('%') || na.avg_fps <= 0. {
                        "—".into()
                    } else {
                        score::percent(na.avg_fps, nb.avg_fps)
                    }
                );
            }
        }
        for (tag, tr) in [("A", ta), ("B", tb)] {
            if let Some(tr) = tr {
                if tr.status != TestStatus::Pass && tr.status != TestStatus::Unsupported {
                    if let Some(diag) = tr.short_diagnostic() {
                        let _ = writeln!(out, "    [{tag}] {diag}");
                    }
                    for p in tr.commands.iter().flat_map(CommandCoverage::problems) {
                        let _ = writeln!(out, "    [{tag}]   {}: {}", p.name, p.why);
                    }
                }
            }
        }
    }

    if let Some(beyond) = a.beyond(b) {
        for (tag, only) in ["A", "B"].into_iter().zip(beyond) {
            let text = only.text();
            if !text.is_empty() {
                let _ = write!(out, "only {tag} offers\n{text}");
            }
        }
    }

    for caveat in a.caveats(b) {
        let msg = match caveat {
            "bench" => "different benchmark versions; only tests that did not change since are compared".into(),
            "suite" => "different test suites (Basic vs Full)".into(),
            "api" => "different graphics APIs; gap includes API & driver pipeline overhead".into(),
            "api_version" => format!(
                "different exposed Vulkan API versions (A: {}, B: {})",
                a.api_display_label(),
                b.api_display_label()
            ),
            "dialect" => format!(
                "different target/shader dialects (A: {}, B: {})",
                a.api_target_dialect(),
                b.api_target_dialect()
            ),
            "driver" => "different GPU drivers or versions; gap includes driver differences".into(),
            "platform" => "different platforms; gap includes the OS and graphics stack".into(),
            "system" => "different OS or kernel versions".into(),
            _ => "a software renderer ran on the CPU".into(),
        };
        let _ = writeln!(out, "note: {msg}");
    }
    if a.coverage.failed + a.coverage.crashed + a.coverage.timed_out > 0 {
        let _ = writeln!(
            out,
            "note: A has {} unverified tests ({} FAIL, {} CRASH, {} TIMEOUT).",
            a.coverage.failed + a.coverage.crashed + a.coverage.timed_out,
            a.coverage.failed,
            a.coverage.crashed,
            a.coverage.timed_out
        );
    }
    if b.coverage.failed + b.coverage.crashed + b.coverage.timed_out > 0 {
        let _ = writeln!(
            out,
            "note: B has {} unverified tests ({} FAIL, {} CRASH, {} TIMEOUT).",
            b.coverage.failed + b.coverage.crashed + b.coverage.timed_out,
            b.coverage.failed,
            b.coverage.crashed,
            b.coverage.timed_out
        );
    }
    out
}

/// Made-up results for the tests of this and other modules.
#[cfg(test)]
pub mod samples {
    use super::*;

    pub fn sample_basic(value: f64, api: GraphicsApi) -> BenchResult {
        let dev = DeviceInfo {
            platform: "gizlet-os".into(),
            model: "Game Console R36S V30".into(),
            os: "Gizlet OS v0.14.0".into(),
            native_resolution: [640, 480],
            ..DeviceInfo::default()
        };
        let info = if api == GraphicsApi::Vulkan {
            ApiInfo {
                api,
                dialect: "spirv-1.0".into(),
                api_version: Some("1.0.0".into()),
                driver_vendor: "ARM".into(),
                driver_renderer: "Mali-G31 (Gizlet G31)".into(),
                driver_version: "Vulkan 1.0.0 (drv 0x0)".into(),
                shader_version: "SPIR-V 1.0".into(),
                software_renderer: false,
            }
        } else {
            ApiInfo {
                api,
                dialect: api.default_dialect().into(),
                api_version: None,
                driver_vendor: "Mesa".into(),
                driver_renderer: "Mali-G31 (Panfrost)".into(),
                driver_version: "OpenGL ES 3.2 Mesa 26.3.2".into(),
                shader_version: "OpenGL ES GLSL ES 3.00".into(),
                software_renderer: false,
            }
        };
        let mut r = BenchResult::new(dev, api, Suite::Basic, info);
        r.ran_at = "2026-12-18T09:30:12Z".into();
        for id in TestId::ALL {
            r.tests.insert(
                id.key().into(),
                TestResult {
                    group: "basic".into(),
                    status: TestStatus::Pass,
                    mode: TestMode::Core,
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

    /// How many tests a sample of this API has passed.
    pub fn applicable(api: GraphicsApi) -> usize {
        FullTestId::ALL.iter().filter(|t| t.mode_for(api).is_applicable()).count()
    }

    pub fn sample_full(value: f64, api: GraphicsApi, driver: &str) -> BenchResult {
        let dev = DeviceInfo {
            platform: "gizlet-os".into(),
            model: "Game Console R36S V30".into(),
            os: "Gizlet OS v0.14.0".into(),
            native_resolution: [640, 480],
            ..DeviceInfo::default()
        };
        let info = ApiInfo {
            api,
            dialect: api.default_dialect().into(),
            api_version: (api == GraphicsApi::Vulkan).then(|| parse_vulkan_version(driver)).flatten(),
            driver_vendor: "Gizlet".into(),
            driver_renderer: driver.into(),
            driver_version: driver.into(),
            shader_version: if api == GraphicsApi::Vulkan {
                "SPIR-V 1.0".into()
            } else {
                "OpenGL ES GLSL ES 3.00".into()
            },
            software_renderer: false,
        };
        let mut r = BenchResult::new(dev, api, Suite::Full, info);
        r.ran_at = "2026-12-18T09:42:10Z".into();
        for id in FullTestId::ALL {
            let mode = id.mode_for(api);
            let status = if mode.is_applicable() { TestStatus::Pass } else { TestStatus::Unsupported };
            r.tests.insert(
                id.key().into(),
                TestResult {
                    group: id.spec().group.spec().id.into(),
                    status,
                    mode,
                    value: if status == TestStatus::Pass { value * id.spec().reference } else { 0.0 },
                    unit: id.spec().unit.into(),
                    verified: status == TestStatus::Pass,
                    ..TestResult::default()
                },
            );
        }
        r.finish();
        r
    }
}

#[cfg(test)]
mod tests {
    use super::samples::*;
    use super::*;

    #[test]
    fn effective_routes_survive_json_and_prevent_misleading_extension_deltas() {
        let mut a = sample_full(1.0, GraphicsApi::Vulkan, "first");
        let mut b = a.clone();
        let key = FullTestId::RopBlendExtended.key();
        let old = a.tests[key].clone();
        let json = serde_json::to_string(&old).unwrap();
        assert!(!json.contains("render_path"));
        let legacy: TestResult = serde_json::from_str(&json).unwrap();
        let native = old.clone().with_path(Some(RenderPath::DualSource));
        assert_eq!(compare_test_delta(Some(&native), Some(&legacy)), "PATH DIFF");
        assert_ne!(compare_test_delta(Some(&native), Some(&native)), "PATH DIFF");
        let fallback = old.clone().with_path(Some(RenderPath::TwoDraws));
        assert_eq!(fallback.value, old.value);
        assert_eq!(fallback.mode, TestMode::Reduced);
        assert_eq!(native.mode, TestMode::Core);
        a.tests.insert(key.into(), native);
        b.tests.insert(key.into(), fallback);
        let b: BenchResult = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
        assert_eq!(a.summary_issue(&b), Some("PATH DIFF"));
        let text = compare_table(&a, &b);
        for label in ["PATH DIFF", "Dual source", "Two draws"] {
            assert!(text.contains(label));
        }
    }

    #[test]
    fn hw_routes_round_trip_stay_core_and_flag_different_routes() {
        let mut a = sample_full(1.0, GraphicsApi::Gles3, "first");
        let mut b = a.clone();
        let key = FullTestId::FboMsaaResolve.key();
        let old = a.tests[key].clone();
        assert!(!serde_json::to_string(&old).unwrap().contains("hw_route"));
        let blit = HwRoute {
            resolve: Some(ResolveRoute::Blit),
            samples: Some(4),
            depth_format: Some(DepthFormat::D24UnormS8Uint),
            ..Default::default()
        };
        let subpass = HwRoute { resolve: Some(ResolveRoute::SubpassResolve), ..blit.clone() };
        let ta = old.clone().with_hw_route(Some(blit.clone()));
        let tb = old.clone().with_hw_route(Some(subpass));
        assert_eq!(ta.mode, old.mode);
        assert_eq!(ta.route_label(), format!("{} · 4x blit resolve D24S8", old.mode.label()));
        let json = serde_json::to_string(&ta).unwrap();
        assert!(
            json.contains("\"resolve\":\"blit\"") && json.contains("\"depth_format\":\"d24_unorm_s8_uint\""),
            "{json}"
        );
        let back: TestResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.hw_route, Some(blit));
        assert_eq!(compare_test_delta(Some(&ta), Some(&tb)), "PATH DIFF");
        assert_ne!(compare_test_delta(Some(&ta), Some(&back)), "PATH DIFF");
        // Same filter, different depth format (D16 vs D24S8 PCF) is also a different route
        let d16 = old.clone().with_hw_route(Some(HwRoute {
            depth_format: Some(DepthFormat::D16Unorm),
            filter: Some(SampleFilter::Linear),
            ..Default::default()
        }));
        let d24 = old.clone().with_hw_route(Some(HwRoute {
            depth_format: Some(DepthFormat::D24UnormS8Uint),
            filter: Some(SampleFilter::Linear),
            ..Default::default()
        }));
        assert!(!d16.same_route(&d24));
        // Compressed textures of another format, too
        let linear = HwRoute { filter: Some(SampleFilter::Linear), ..Default::default() };
        let s3tc = HwRoute { blocks: Some(BlockFormat::S3tcDxt1), ..linear.clone() };
        assert_eq!(serde_json::to_string(&linear).unwrap(), r#"{"filter":"linear"}"#);
        assert_eq!(serde_json::to_string(&s3tc).unwrap(), r#"{"filter":"linear","blocks":"s3tc_dxt1"}"#);
        assert_eq!(s3tc.label(), "linear S3TC");
        assert!(!old.clone().with_hw_route(Some(linear)).same_route(&old.clone().with_hw_route(Some(s3tc))));
        a.tests.insert(key.into(), ta);
        b.tests.insert(key.into(), tb);
        assert_eq!(a.summary_issue(&b), Some("PATH DIFF"));
        let text = compare_table(&a, &b);
        for label in ["PATH DIFF", "4x blit resolve D24S8", "4x subpass resolve D24S8"] {
            assert!(text.contains(label), "{label}\n{text}");
        }
    }

    #[test]
    fn utc_formats_known_dates() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc(1_797_319_122), "2026-12-15T07:18:42Z");
        for at in [0, 951_782_400, 951_868_799, 1_797_319_122, 4_102_444_800] {
            assert_eq!(seconds(&utc(at)), Some(at as i64));
        }
        assert_eq!(seconds("yesterday"), None);
        assert_eq!(local_time("yesterday"), "yesterday");
        // Wherever this runs, the clock differs from UTC by whole quarters of an hour.
        let at = 1_797_319_122;
        assert_eq!(utc_offset(at) % 900, 0);
        assert_eq!(local_time("2026-12-15T07:18:42Z"), short_time(&utc((at + utc_offset(at)) as u64)));
    }

    #[test]
    fn finish_scores_and_round_trips_v2() {
        let r = sample_basic(1.0, GraphicsApi::Vulkan);
        assert!(r.verified);
        assert_eq!(r.schema, 2);
        assert_eq!(r.coverage.passed, 6);
        assert_eq!(r.coverage.applicable, 6);
        assert!((r.composite.unwrap() - 1000.0).abs() < 1e-6);
        let json = serde_json::to_string_pretty(&r).unwrap();
        let back: BenchResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back, r);
        assert_eq!(r.file_name(), "basic-vulkan-r36s-v30-20261218-093012.json");
    }

    #[test]
    fn schema_v1_migrates_cleanly() {
        let v1_json = r#"{
            "schema": 1,
            "app": "io.gizlet.gpu-bench",
            "app_version": "0.1.1",
            "bench_version": 1,
            "reference": "provisional-1",
            "ran_at": "2026-12-15T07:18:42Z",
            "device": {
                "platform": "gizlet-os",
                "model": "Game Console R36S V30",
                "os": "Gizlet OS v0.13.1",
                "cpu": "4x Cortex-A35",
                "gl_vendor": "Mesa",
                "gl_renderer": "Mali-G31 (Panfrost)",
                "gl_version": "OpenGL ES 3.2 Mesa 26.3.2",
                "software_renderer": false,
                "native_resolution": [640, 480]
            },
            "composite": 1000.0,
            "verified": true,
            "tests": {
                "fillrate": { "value": 230.0, "unit": "MPix/s", "score": 1000.0, "fps": 93.6, "passes": 400, "seconds": 4.2, "verified": true }
            }
        }"#;
        let mut r: BenchResult = serde_json::from_str(v1_json).unwrap();
        r.normalize_legacy();
        assert_eq!(r.api, GraphicsApi::Gles3);
        assert_eq!(r.suite, Suite::Basic);
        assert_eq!(r.bench_version, 1);
        assert_eq!(r.api_info.driver_renderer, "Mali-G31 (Panfrost)");
        assert_eq!(r.coverage.passed, 1);
        assert_eq!(r.test(TestId::Fill).unwrap().status, TestStatus::Pass);
        assert!(r.composite_now().is_none()); // the tests have changed since version 1
    }

    #[test]
    fn unverified_tests_void_the_composite_and_keep_partial() {
        let mut r = sample_basic(1.0, GraphicsApi::Gles3);
        let g = r.tests.get_mut("geom_3d").unwrap();
        g.status = TestStatus::Fail;
        g.verified = false;
        r.finish();
        assert!(!r.verified);
        assert!(r.composite.is_none());
        assert_eq!(r.exit_code(), 3);

        let mut f = sample_full(0.9, GraphicsApi::Gles3, "Mali-G31 (g31-dev)");
        let k = f.tests.get_mut("fbo_keep_load").unwrap();
        k.status = TestStatus::Fail;
        k.verified = false;
        let m = f.tests.get_mut("fbo_mrt_blit").unwrap();
        m.status = TestStatus::Crash;
        m.verified = false;
        f.finish();
        assert!(!f.verified);
        assert!(f.composite.is_none());
        assert!((f.partial_composite.unwrap() - 900.0).abs() < 1e-6);
        assert_eq!(f.coverage.passed, samples::applicable(GraphicsApi::Gles3) as u32 - 2);
        assert_eq!(f.coverage.failed, 1);
        assert_eq!(f.coverage.crashed, 1);
        assert_eq!(f.exit_code(), 4);

        let vk = sample_full(1.0, GraphicsApi::Vulkan, "Mali-G31 (PanVK)");
        assert!(vk.verified);
        assert_eq!(vk.coverage.total, FullTestId::ALL.len() as u32);
        assert_eq!(vk.coverage.applicable, samples::applicable(GraphicsApi::Vulkan) as u32);
        assert_eq!(vk.coverage.passed, samples::applicable(GraphicsApi::Vulkan) as u32);
        assert_eq!(vk.coverage.unsupported, 4);
        assert_eq!(vk.tests["cf_preprocessor"].status, TestStatus::Unsupported);
        assert_eq!(vk.tests["program_pipeline"].status, TestStatus::Unsupported);
    }

    #[test]
    fn compare_only_reports_losses_for_matching_verified_work() {
        let b = sample_full(1., GraphicsApi::Gles3, "reference");
        let mut a = sample_full(1.5, GraphicsApi::Gles3, "candidate");
        let atlas = BenchTest::Full(FullTestId::FboFeedbackAtlas);
        let key = atlas.key();
        a.tests.get_mut(key).unwrap().value = b.tests[key].value * 0.5;
        assert!(compare_table(&a, &b).contains("Largest slowdown for A vs B   fbo_feedback_atlas  -50.0%"));
        // Version 11 had other workloads, 12 only lacked the tests of G13.
        a.bench_version = 11;
        assert_eq!(a.test_delta(&b, atlas), "VER DIFF");
        assert!(!compare_table(&a, &b).contains('%'));
        a.bench_version = 12;
        assert_eq!(a.test_delta(&b, atlas), "-50%");
        assert_eq!(a.test_delta(&b, BenchTest::Full(FullTestId::QueryFence)), "VER DIFF");
        a.bench_version = b.bench_version;
        a.tests.get_mut(key).unwrap().verified = false;
        assert_eq!(a.test_delta(&b, atlas), "UNVERIFIED");
        assert!(a.largest_loss(&b).is_none());
        a.tests.get_mut(key).unwrap().verified = true;
        a.tests.get_mut(key).unwrap().mode = TestMode::Reduced;
        assert_eq!(a.test_delta(&b, atlas), "PATH DIFF");
        a.tests.get_mut(key).unwrap().mode = TestMode::Core;
        a.tests.get_mut(key).unwrap().unit = "FPS".into();
        assert_eq!(a.test_delta(&b, atlas), "UNIT DIFF");
        assert!(a.largest_loss(&b).is_none());
    }

    #[test]
    fn clock_limits_preserve_driver_and_system_warnings_without_changing_scores() {
        let mut a = sample_full(1., GraphicsApi::Gles3, "candidate");
        let mut b = sample_full(1., GraphicsApi::Gles3, "reference");
        a.device.cpu_max_mhz = Some(1008);
        b.device.cpu_max_mhz = Some(1296);
        b.device.os = "Gizlet OS vfactory".into();
        a.device.gpu_max_mhz = Some(480);
        b.device.gpu_max_mhz = Some(480);
        let report = compare_table(&a, &b);
        assert!(report.contains("Different clock limits (A vs B)  CPU 1008 vs 1296 MHz"));
        assert!(report.contains("different GPU drivers"));
        assert!(report.contains("different OS or kernel versions"));
        assert_eq!(a.clock_differences(&b), ["CPU 1008 vs 1296 MHz"]);
        b.device.gpu_max_mhz = Some(560);
        assert_eq!(b.clock_differences(&a), ["CPU 1296 vs 1008 MHz", "GPU 560 vs 480 MHz"]);
        assert_eq!((a.device.clocks(), DeviceInfo::default().clocks()), (Some("1008/480 MHz".into()), None));
        (a.device.mem_max_mhz, b.device.mem_max_mhz) = (Some(328), Some(666));
        assert_eq!(b.clock_differences(&a).last().unwrap(), "RAM 666 vs 328 MHz");
        assert_eq!(a.device.clocks().unwrap(), "1008/480/328 MHz");
        let desktop = DeviceInfo { cpu_max_mhz: Some(4500), gpu_max_mhz: Some(0), ..Default::default() };
        assert_eq!(desktop.clocks().unwrap(), "CPU 4500 MHz");
        assert_eq!(a.summary_issue(&b), None);
        assert_eq!(a.composite_now(), b.composite_now());
    }

    #[test]
    fn missing_or_zero_clock_limits_are_unknown() {
        let mut a = sample_basic(1., GraphicsApi::Gles3);
        let mut b = a.clone();
        a.device.cpu_max_mhz = Some(1008);
        b.device.gpu_max_mhz = Some(480);
        assert!(a.clock_differences(&b).is_empty());
        b.device.cpu_max_mhz = Some(0);
        assert!(!compare_table(&a, &b).contains("Different clock limits"));
        a.device.gpu_max_mhz = Some(400);
        assert_eq!(a.clock_differences(&b), ["GPU 400 vs 480 MHz"]);
    }

    #[test]
    fn same_pass_count_can_hide_different_partial_workloads() {
        let mut a = sample_full(1., GraphicsApi::Gles3, "a");
        let mut b = sample_full(2., GraphicsApi::Gles3, "b");
        let left = BenchTest::Full(FullTestId::FboFeedbackAtlas);
        let right = BenchTest::Full(FullTestId::FboMultipassChain);
        a.tests.remove(left.key());
        b.tests.remove(right.key());
        assert_eq!(a.comparison_issue(&b, [left, right]), Some("SET DIFF"));
        assert!(compare_table(&a, &b).lines().any(|l| l.contains("partial_composite") && l.contains("SET DIFF")));
        a.tests.remove(right.key());
        b.tests.remove(left.key());
        assert_eq!(a.summary_issue(&b), None);
    }

    #[test]
    fn native_fps_requires_the_same_resolution() {
        let mut a = sample_basic(1., GraphicsApi::Gles3);
        let key = TestId::Scene.key();
        a.tests.get_mut(key).unwrap().native =
            Some(NativeStats { resolution: [640, 480], avg_fps: 60., frames: 120, ..Default::default() });
        let mut b = a.clone();
        b.tests.get_mut(key).unwrap().native.as_mut().unwrap().resolution = [1024, 768];
        assert!(compare_table(&a, &b).lines().any(|l| l.contains("native avg FPS") && l.contains("SIZE DIFF")));
    }

    #[test]
    fn failed_feedback_chain_with_good_pixels_never_claims_a_tolerance_violation() {
        let b = sample_full(1., GraphicsApi::Gles3, "b");
        let mut a = b.clone();
        let t = a.tests.get_mut("fbo_feedback_atlas").unwrap();
        t.status = TestStatus::Fail;
        t.verified = false;
        t.check = Some(CheckSummary {
            probes_total: 307200,
            probes_passed: 307200,
            max_delta: 1,
            tolerance: 6,
            chain_ok: false,
            first_mismatch: None,
        });
        a.finish();
        let table = compare_table(&a, &b);
        assert!(table.contains("FAIL chain"));
        assert!(!table.contains("Δ=1>6"));
    }

    #[test]
    fn compare_reports_full_coverage_and_pixel_diagnostics() {
        let mut a = sample_full(0.95, GraphicsApi::Gles3, "Mali-G31 (g31-dev 0.4.1)");
        let b = sample_full(1.0, GraphicsApi::Gles3, "Mali-G31 (Panfrost)");
        let kl = a.tests.get_mut("fbo_keep_load").unwrap();
        kl.status = TestStatus::Fail;
        kl.verified = false;
        kl.check = Some(CheckSummary {
            probes_total: 16,
            probes_passed: 8,
            max_delta: 184,
            tolerance: 3,
            chain_ok: true,
            first_mismatch: Some(PixelMismatch { x: 120, y: 96, expected: [196, 140, 62], actual: [12, 16, 22] }),
        });
        a.finish();

        let total = samples::applicable(GraphicsApi::Gles3);
        let table = compare_table(&a, &b);
        assert!(table.contains(&format!("{}/{total}", total - 1)), "{table}");
        assert!(table.contains(&format!("{total}/{total}")), "{table}");
        assert!(table.contains("FAIL Δ=184>3"), "{table}");
        assert!(table.contains("px(120,96)"), "{table}");
        assert!(table.contains("REGRESSED"), "{table}");
        assert!(table.contains("different GPU drivers"), "{table}");
    }

    #[test]
    fn commands_that_do_not_work_are_named() {
        let b = sample_full(1.0, GraphicsApi::Gles3, "Mali-G31 (Panfrost)");
        let mut a = b.clone();
        let key = FullTestId::ApiCommands.key();
        let old = serde_json::to_string(&a.tests[key]).unwrap();
        assert!(!old.contains("\"commands\""), "{old}");
        assert!(a.commands().is_none());

        let failure = |name: &str, why: &str| CommandFailure { name: name.into(), why: why.into() };
        let commands = CommandCoverage {
            version: "OpenGL ES 3.1".into(),
            total: 314,
            working: 308,
            failed: ["glA", "glB", "glC", "glD", "glE"].map(|n| failure(n, "missing")).to_vec(),
            unclear: vec![failure("glF", "needs glA")],
        };
        assert!(!commands.complete());
        let summary = commands.summary();
        assert!(summary.starts_with("308 of 314 commands of OpenGL ES 3.1 work, not glA (missing), glB"), "{summary}");
        assert!(summary.ends_with("glD (missing), …"), "{summary}");
        let t = a.tests.get_mut(key).unwrap();
        t.status = TestStatus::Fail;
        t.diagnostic = Some(Diagnostic { kind: "commands_missing".into(), message: summary, ..Default::default() });
        t.commands = Some(commands);
        a.finish();
        let a: BenchResult = serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(a.commands().unwrap().ratio_str(), "308/314");
        let table = compare_table(&a, &b);
        assert!(table.lines().any(|l| l.contains("working commands") && l.contains("308/314")), "{table}");
        assert!(table.contains("[A]   glE: missing") && table.contains("[A]   glF: needs glA"), "{table}");
    }

    #[test]
    fn legacy_v0_2_0_vulkan_json_parses_and_normalizes() {
        let json = r#"{
            "schema": 2,
            "app": "io.gizlet.gpu-bench",
            "app_version": "0.2.0",
            "bench_version": 2,
            "reference": "r36s-v30-v2",
            "ran_at": "2026-12-18T16:11:34Z",
            "api": "vulkan",
            "suite": "full",
            "device": {
                "platform": "gizlet-os",
                "model": "R36MAX2 (1024x768)",
                "os": "Gizlet OS vfactory",
                "cpu": "4× Cortex-A35",
                "gl_vendor": "ARM",
                "gl_renderer": "Mali-G31 MC1",
                "gl_version": "Vulkan 1.0.354 (drv 0x6802008)",
                "glsl_version": "SPIR-V 1.0"
            },
            "api_info": {
                "api": "vulkan",
                "dialect": "spirv-1.0",
                "driver_vendor": "ARM",
                "driver_renderer": "Mali-G31 MC1",
                "driver_version": "Vulkan 1.0.354 (drv 0x6802008)",
                "shader_version": "SPIR-V 1.0",
                "software_renderer": false
            },
            "composite": 912.0,
            "verified": true,
            "tests": {}
        }"#;
        let mut r: BenchResult = serde_json::from_str(json).unwrap();
        assert_eq!(r.api_info.api_version, None);
        assert_eq!(r.api_display_label(), "Vulkan 1.0.354");
        assert_eq!(r.api_detail_label(), "Vulkan 1.0.354 (target Vulkan 1.0 / SPIR-V 1.0)");
        r.normalize_legacy();
        assert_eq!(r.api_info.api_version.as_deref(), Some("1.0.354"));
        assert_eq!(r.composite, Some(912.0));
        assert_eq!(r.api_info.driver_version, "Vulkan 1.0.354 (drv 0x6802008)");

        let no_api_info = r#"{
            "schema": 2,
            "app": "io.gizlet.gpu-bench",
            "app_version": "0.2.0",
            "bench_version": 2,
            "ran_at": "2026-12-18T17:39:17Z",
            "api": "vulkan",
            "suite": "basic",
            "device": {
                "platform": "gizlet-os",
                "model": "R36MAX2 (1024x768)",
                "os": "Gizlet OS vfactory",
                "cpu": "4× Cortex-A35",
                "gl_renderer": "Mali-G31 (Gizlet G31)",
                "gl_version": "Vulkan 1.0.0 (drv 0x0)",
                "glsl_version": "SPIR-V 1.0"
            },
            "verified": true,
            "tests": {}
        }"#;
        let r2: BenchResult = serde_json::from_str(no_api_info).unwrap();
        assert_eq!(r2.api_display_label(), "Vulkan 1.0.0");
        assert_eq!(r2.api_detail_label(), "Vulkan 1.0.0 (target Vulkan 1.0 / SPIR-V 1.0)");
    }

    #[test]
    fn compare_vulkan_versions_and_dialects() {
        let mut g31 = sample_basic(1.0, GraphicsApi::Vulkan);
        let mut panvk = sample_basic(1.0, GraphicsApi::Vulkan);
        panvk.api_info.api_version = None; // simulate legacy v0.2.0 JSON
        panvk.api_info.driver_renderer = "Mali-G31 MC1".into();
        panvk.api_info.driver_version = "Vulkan 1.0.354 (drv 0x6802008)".into();
        panvk.device.gl_version = panvk.api_info.driver_version.clone();

        let table = compare_table(&g31, &panvk);
        assert!(table.contains("[Vulkan 1.0.0 (target Vulkan 1.0 / SPIR-V 1.0) · BASIC]"), "{table}");
        assert!(table.contains("[Vulkan 1.0.354 (target Vulkan 1.0 / SPIR-V 1.0) · BASIC]"), "{table}");
        assert!(
            table.contains("note: different exposed Vulkan API versions (A: Vulkan 1.0.0, B: Vulkan 1.0.354)"),
            "{table}"
        );
        assert!(!table.contains("different target/shader dialects"), "{table}");

        let mut vk13 = sample_basic(1.0, GraphicsApi::Vulkan);
        vk13.api_info.api_version = Some("1.3.290".into());
        vk13.api_info.driver_version = "Vulkan 1.3.290 (drv 0x100)".into();
        vk13.api_info.dialect = "spirv-1.3".into();
        vk13.api_info.shader_version = "SPIR-V 1.3".into();
        vk13.device.platform = "linux".into();

        let table13 = compare_table(&g31, &vk13);
        assert!(
            table13.contains("note: different exposed Vulkan API versions (A: Vulkan 1.0.0, B: Vulkan 1.3.290)"),
            "{table13}"
        );
        assert!(
            table13.contains(
                "note: different target/shader dialects (A: Vulkan 1.0 / SPIR-V 1.0, B: Vulkan 1.0 / SPIR-V 1.3)"
            ),
            "{table13}"
        );

        g31.ran_at = "2026-12-18T10:00:00Z".into();
        let same = sample_basic(1.0, GraphicsApi::Vulkan);
        let same_table = compare_table(&g31, &same);
        assert!(!same_table.contains("different exposed Vulkan API versions"), "{same_table}");
        assert!(!same_table.contains("different target/shader dialects"), "{same_table}");
        assert!(same_table.contains("same"), "{same_table}");
    }

    #[test]
    fn runs_are_compared_over_the_tests_that_both_passed() {
        let mesa = sample_full(1.0, GraphicsApi::Gles3, "OpenGL ES 3.1 Mesa 26.3.2");
        let mut g31 = sample_full(1.5, GraphicsApi::Gles3, "OpenGL ES 3.1 Gizlet G31");
        let all = samples::applicable(GraphicsApi::Gles3);
        let c = g31.common(&mesa).unwrap();
        assert_eq!((c.tests, c.of, c.delta().as_str()), (all, all, "+50%"));
        assert!((c.a - 1500.0).abs() < 1e-6 && (c.b - 1000.0).abs() < 1e-6);
        assert!(!compare_table(&g31, &mesa).contains("tests  "), "nothing is missing");

        // A test that fails, and one that ran another way, count for neither.
        g31.tests.get_mut("query_fence").unwrap().status = TestStatus::Fail;
        g31.tests.get_mut("tex_layer_update").unwrap().mode = TestMode::Reduced;
        g31.tests.get_mut("tex_layer_update").unwrap().value *= 100.0;
        g31.finish();
        let c = g31.common(&mesa).unwrap();
        assert_eq!((c.tests, c.of, c.delta().as_str()), (all - 2, all, "+50%"));
        let back = mesa.common(&g31).unwrap();
        assert_eq!((back.tests, back.delta().as_str()), (all - 2, "-33%"));
        let line = format!("same {} of {all} tests", all - 2);
        let table = compare_table(&g31, &mesa);
        assert!(table.lines().any(|l| l.starts_with(&line) && l.ends_with("+50%")), "{table}");

        // Different APIs share the tests that both have.
        let es2 = sample_full(0.5, GraphicsApi::Gles2, "OpenGL ES 3.1 Mesa 26.3.2");
        let c = es2.common(&mesa).unwrap();
        let both = FullTestId::ALL.iter().filter(|t| {
            t.mode_for(GraphicsApi::Gles2) == TestMode::Core && t.mode_for(GraphicsApi::Gles3).is_applicable()
        });
        assert_eq!((c.tests, c.delta().as_str()), (both.count(), "-50%"));
        assert_eq!(sample_basic(1.0, GraphicsApi::Gles3).common(&mesa), None);
        assert_eq!(
            sample_basic(9.0, GraphicsApi::Gles3).common(&sample_basic(2.0, GraphicsApi::Gles2)).unwrap().delta(),
            "×4.5"
        );
    }

    #[test]
    fn runs_of_older_versions_still_count_for_the_tests_that_did_not_change() {
        let now = sample_full(1.0, GraphicsApi::Gles3, "now");
        let mut old = sample_full(1.2, GraphicsApi::Gles3, "old");
        old.bench_version = 12;
        old.tests.retain(|k, _| BenchTest::from_key(k).unwrap().since() <= 12);
        old.finish();
        assert_eq!(old.composite, None);
        assert!((old.partial_composite.unwrap() - 1200.0).abs() < 1e-6);
        assert!(old.is_whole_suite());
        assert_eq!((old.passed_now(), now.passed_now()), ((39, 63), (63, 63)));
        let c = old.common(&now).unwrap();
        assert_eq!((c.tests, c.of, c.delta().as_str()), (39, 63, "+20%"));

        // Version 2 had other tests in Full, but the same ones in Basic.
        old.bench_version = 2;
        assert!(old.composite_now().is_none() && old.partial_composite_now().is_none() && !old.is_whole_suite());
        let mut basic = sample_basic(1.0, GraphicsApi::Gles3);
        for version in [12, 2] {
            basic.bench_version = version;
            assert!(basic.composite_now().is_some() && basic.is_whole_suite());
            assert_eq!(basic.summary_issue(&sample_basic(1.0, GraphicsApi::Gles3)), None);
        }
        basic.bench_version = 1;
        assert!(basic.composite_now().is_none() && !basic.is_whole_suite());
        assert_eq!(basic.passed_now(), (0, 6));
        assert_eq!(basic.summary_issue(&sample_basic(1.0, GraphicsApi::Gles3)), Some("VER DIFF"));
        // Nobody knows yet what a later version changes.
        basic.bench_version = score::BENCH_VERSION + 1;
        assert!(basic.composite_now().is_none());
        assert_eq!(basic.common(&sample_basic(1.0, GraphicsApi::Gles3)), None);
    }

    #[test]
    fn gpus_and_drivers_have_short_names() {
        use GraphicsApi::{Gles2, Gles3, Vulkan};
        let cases = [
            (
                Gles3,
                "gizlet-os",
                "Mesa",
                "Mali-G31 MC1 (Panfrost)",
                "OpenGL ES 3.1 Mesa 26.3.2",
                "Mali-G31 MC1",
                "Mesa 26.3.2",
            ),
            (
                Vulkan,
                "gizlet-os",
                "ARM",
                "Mali-G31 MC1",
                "Vulkan 1.0.354 (drv 0x6802008)",
                "Mali-G31 MC1",
                "Mesa 26.2.8",
            ),
            (Gles3, "gizlet-os", "Gizlet", "Mali-G31 (Gizlet G31)", "OpenGL ES 3.1 Gizlet G31", "Mali-G31", "G31"),
            (
                Gles3,
                "gizlet-os",
                "Gizlet",
                "Mali-G31 (Gizlet G31)",
                "OpenGL ES 3.1 Gizlet G31 0.4.1",
                "Mali-G31",
                "G31 0.4.1",
            ),
            (Vulkan, "gizlet-os", "ARM", "Mali-G31 (Gizlet G31)", "Vulkan 1.0.0 (drv 0x0)", "Mali-G31", "G31"),
            (Vulkan, "gizlet-os", "ARM", "Mali-G31 (Gizlet G31)", "Vulkan 1.0.0 (drv 0x4001)", "Mali-G31", "G31 0.4.1"),
            (
                Gles3,
                "linux",
                "AMD",
                "AMD Radeon RX 6800 XT (radeonsi, navi21, LLVM 19.1.7)",
                "4.6 (Core Profile) Mesa 25.0.0-devel (git-1f2e)",
                "AMD Radeon RX 6800 XT",
                "Mesa 25.0.0",
            ),
            (
                Vulkan,
                "linux",
                "AMD",
                "AMD Radeon RX 6800 XT (RADV NAVI21)",
                "Vulkan 1.4.305 (drv 0x6400001)",
                "AMD Radeon RX 6800 XT",
                "Mesa 25.0.1",
            ),
            (
                Vulkan,
                "linux",
                "Mesa",
                "llvmpipe (LLVM 20.1.2, 128 bits)",
                "Vulkan 1.4.318 (drv 0x6802004)",
                "llvmpipe",
                "Mesa 26.2.4",
            ),
            (
                Gles3,
                "windows",
                "NVIDIA Corporation",
                "NVIDIA GeForce RTX 3060/PCIe/SSE2",
                "3.3.0 NVIDIA 551.23",
                "NVIDIA GeForce RTX 3060",
                "NVIDIA 551.23",
            ),
            (
                Vulkan,
                "windows",
                "NVIDIA",
                "NVIDIA GeForce RTX 3060",
                "Vulkan 1.3.277 (drv 0x89c5c000)",
                "NVIDIA GeForce RTX 3060",
                "NVIDIA 551.23",
            ),
            (
                Gles3,
                "windows",
                "Intel",
                "Intel(R) UHD Graphics 620",
                "3.3.0 - Build 31.0.101.2125",
                "Intel(R) UHD Graphics 620",
                "Intel 31.0.101.2125",
            ),
            (
                Gles3,
                "windows",
                "ATI Technologies Inc.",
                "AMD Radeon RX 6800 XT",
                "3.3.14800 Core Profile Context 23.9.1.230825",
                "AMD Radeon RX 6800 XT",
                "AMD 23.9.1.230825",
            ),
            (Gles3, "macos", "Apple", "Apple M2 Max", "4.1 Metal - 89.3", "Apple M2 Max", "Metal 89.3"),
            (Vulkan, "macos", "Apple", "Apple M2 Max", "Vulkan 1.2.283 (drv 0x27e1)", "Apple M2 Max", "MoltenVK 1.2.9"),
            (
                Gles2,
                "web",
                "Google Inc. (Apple)",
                "ANGLE (Apple, ANGLE Metal Renderer: Apple M2 Max, Unspecified Version)",
                "WebGL 1.0 (OpenGL ES 2.0 Chromium)",
                "Apple M2 Max",
                "WebGL",
            ),
        ];
        for (api, platform, vendor, renderer, version, gpu, driver) in cases {
            let mut r = sample_basic(1.0, api);
            r.device.platform = platform.into();
            r.api_info.driver_vendor = vendor.into();
            r.api_info.driver_renderer = renderer.into();
            r.api_info.driver_version = version.into();
            r.api_info.software_renderer = crate::api::is_software_renderer(renderer);
            assert_eq!((r.gpu_name().as_str(), r.driver_name().as_str()), (gpu, driver), "{renderer} {version}");
        }
    }

    #[test]
    fn short_names() {
        assert_eq!(short_renderer("ANGLE (Apple, ANGLE Metal Renderer: Apple M2, Unspecified Version)"), "Apple M2");
        assert_eq!(
            short_renderer("ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 (0x00002504) Direct3D11 vs_5_0 ps_5_0, D3D11)"),
            "NVIDIA GeForce RTX 3060"
        );
        assert_eq!(sample_basic(1.0, GraphicsApi::Gles3).device.short(), "R36S V30");
    }
}
