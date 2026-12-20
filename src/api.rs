//! Graphics APIs, test suites, statuses, modes and hardware-only rasterizer checks.

use serde::{Deserialize, Serialize};

/// Target graphics API profile selectable via L1 / R1 or `--api`.
///
/// `Vulkan` currently targets Vulkan 1.0 core + SPIR-V 1.0 (minimum driver probe
/// gate: Vulkan 1.0.0). If a Vulkan 1.3-only suite is added in the future, add
/// a dedicated variant (e.g. `Vulkan13`) with its own target version, SPIR-V
/// dialect (e.g. SPIR-V 1.6), and `1.3.0` probe gate so results are never
/// conflated with Vulkan 1.0 runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphicsApi {
    Gles2,
    #[default]
    Gles3,
    Vulkan,
}

/// Minimum Vulkan API version required by the current `GraphicsApi::Vulkan` probe gate.
pub const VULKAN_MIN_API_MAJOR: u32 = 1;
pub const VULKAN_MIN_API_MINOR: u32 = 0;

/// Target Vulkan API version, machine dialect key, and SPIR-V shader dialect
/// compiled by `build.rs` for the current `GraphicsApi::Vulkan` suite.
pub const VULKAN_TARGET_VERSION: &str = "1.0";
pub const VULKAN_TARGET_SPIRV: &str = "1.0";
pub const VULKAN_TARGET_DIALECT: &str = "spirv-1.0";
pub const VULKAN_TARGET_SHADER_VERSION: &str = "SPIR-V 1.0";
pub const VULKAN_TARGET_SPEC: &str = "Vulkan 1.0 / SPIR-V 1.0";

impl GraphicsApi {
    pub const ALL: [GraphicsApi; 3] = [GraphicsApi::Gles2, GraphicsApi::Gles3, GraphicsApi::Vulkan];

    pub fn key(self) -> &'static str {
        match self {
            GraphicsApi::Gles2 => "gles2",
            GraphicsApi::Gles3 => "gles3",
            GraphicsApi::Vulkan => "vulkan",
        }
    }

    /// Static target API profile label (never a bare `"Vulkan"`).
    pub fn label(self) -> &'static str {
        match self {
            GraphicsApi::Gles2 => "GLES 2.0",
            GraphicsApi::Gles3 => "GLES 3.0",
            GraphicsApi::Vulkan => "Vulkan 1.0",
        }
    }

    /// Compact column header label (e.g. `ES2`, `ES3`, `VK1.0`).
    pub fn short_label(self) -> &'static str {
        match self {
            GraphicsApi::Gles2 => "ES2",
            GraphicsApi::Gles3 => "ES3",
            GraphicsApi::Vulkan => "VK1.0",
        }
    }

    /// Default machine dialect string when a backend or legacy JSON omits one.
    pub fn default_dialect(self) -> &'static str {
        match self {
            GraphicsApi::Gles2 => "es2",
            GraphicsApi::Gles3 => "es3",
            GraphicsApi::Vulkan => VULKAN_TARGET_DIALECT,
        }
    }

    /// Target profile label including SPIR-V dialect for Vulkan.
    pub fn target_spec(self) -> &'static str {
        match self {
            GraphicsApi::Gles2 => "GLES 2.0",
            GraphicsApi::Gles3 => "GLES 3.0",
            GraphicsApi::Vulkan => VULKAN_TARGET_SPEC,
        }
    }

    pub fn from_key(s: &str) -> Option<GraphicsApi> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gles2" | "es2" | "gles20" | "gles2.0" => Some(GraphicsApi::Gles2),
            "gles3" | "es3" | "gles30" | "gles3.0" => Some(GraphicsApi::Gles3),
            "vulkan" | "vk" | "vulkan1" | "vulkan10" | "vulkan1.0" | "vk1" | "vk10" | "vk1.0" => {
                Some(GraphicsApi::Vulkan)
            }
            _ => None,
        }
    }

    pub fn prev(self) -> GraphicsApi {
        match self {
            GraphicsApi::Gles2 => GraphicsApi::Vulkan,
            GraphicsApi::Gles3 => GraphicsApi::Gles2,
            GraphicsApi::Vulkan => GraphicsApi::Gles3,
        }
    }

    pub fn next(self) -> GraphicsApi {
        match self {
            GraphicsApi::Gles2 => GraphicsApi::Gles3,
            GraphicsApi::Gles3 => GraphicsApi::Vulkan,
            GraphicsApi::Vulkan => GraphicsApi::Gles2,
        }
    }
}

/// Test suite: Basic (6 core throughput tests) or Full (12 groups, 34 coverage + throughput tests).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Suite {
    #[default]
    Basic,
    Full,
}

impl Suite {
    pub fn key(self) -> &'static str {
        match self {
            Suite::Basic => "basic",
            Suite::Full => "full",
        }
    }

    pub fn from_key(s: &str) -> Option<Suite> {
        match s.trim().to_ascii_lowercase().as_str() {
            "basic" => Some(Suite::Basic),
            "full" => Some(Suite::Full),
            _ => None,
        }
    }
}

/// Outcome classification of one test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum TestStatus {
    Pass,
    #[default]
    Fail,
    Crash,
    Timeout,
    Unsupported,
}

impl TestStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            TestStatus::Pass => "PASS",
            TestStatus::Fail => "FAIL",
            TestStatus::Crash => "CRASH",
            TestStatus::Timeout => "TIMEOUT",
            TestStatus::Unsupported => "UNSUPPORTED",
        }
    }

    #[allow(dead_code)]
    pub fn is_fault(self) -> bool {
        matches!(self, TestStatus::Crash | TestStatus::Timeout)
    }
}

/// Applicability mode of a test on a given API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TestMode {
    #[default]
    Core,
    Reduced,
    Na,
}

impl TestMode {
    pub fn label(self) -> &'static str {
        match self {
            TestMode::Core => "CORE",
            TestMode::Reduced => "REDUCED",
            TestMode::Na => "N/A",
        }
    }

    pub fn is_applicable(self) -> bool {
        !matches!(self, TestMode::Na)
    }
}

/// Graphics API & driver metadata captured inside the isolated backend context.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiInfo {
    pub api: GraphicsApi,
    #[serde(default)]
    pub dialect: String,
    /// Driver-exposed API version (e.g. `"1.0.0"`, `"1.0.354"`, `"1.3.290"` for Vulkan).
    /// Omitted when unset for backward compatibility with v0.2.0 result JSON files;
    /// legacy Vulkan JSONs fall back to parsing `Vulkan X.Y.Z` from `driver_version`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_version: Option<String>,
    #[serde(default)]
    pub driver_vendor: String,
    #[serde(default)]
    pub driver_renderer: String,
    #[serde(default)]
    pub driver_version: String,
    #[serde(default)]
    pub shader_version: String,
    #[serde(default)]
    pub software_renderer: bool,
}

impl ApiInfo {
    /// Returns the driver-exposed Vulkan API version (e.g. `"1.0.0"`, `"1.0.354"`,
    /// `"1.3.290"`), preferring `api_version` and falling back to parsing
    /// `Vulkan X.Y[.Z]` from `driver_version` for legacy v0.2.0 JSON files.
    pub fn exposed_api_version(&self) -> Option<String> {
        match self.api {
            GraphicsApi::Vulkan => self
                .api_version
                .as_deref()
                .and_then(parse_api_version_field)
                .or_else(|| parse_vulkan_version(&self.driver_version)),
            GraphicsApi::Gles2 | GraphicsApi::Gles3 => {
                self.api_version.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
            }
        }
    }

    /// Concise API label showing the driver-exposed Vulkan version when known
    /// (e.g. `"Vulkan 1.0.0"`, `"Vulkan 1.0.354"`, `"Vulkan 1.3.290"`), falling
    /// back to the target profile label (`"Vulkan 1.0"`).
    pub fn display_api_label(&self) -> String {
        if self.api == GraphicsApi::Vulkan {
            if let Some(ver) = self.exposed_api_version() {
                return format!("Vulkan {ver}");
            }
        }
        self.api.label().to_string()
    }

    /// Human-readable target API / shader dialect (e.g. `"Vulkan 1.0 / SPIR-V 1.0"`,
    /// `"es3"`, `"gl33-compat"`).
    pub fn target_dialect_label(&self) -> String {
        format_target_dialect(self.api, &self.dialect, &self.shader_version)
    }

    /// Full API label including both exposed driver version and target dialect
    /// (e.g. `"Vulkan 1.0.0 (target Vulkan 1.0 / SPIR-V 1.0)"`, `"GLES 3.0 (es3)"`).
    pub fn detail_api_label(&self) -> String {
        format_detail_api_label(self.api, self.exposed_api_version().as_deref(), &self.dialect, &self.shader_version)
    }
}

/// Formats the target API / shader dialect for `api`, checking `dialect` before
/// `shader_version` for Vulkan SPIR-V versions.
pub fn format_target_dialect(api: GraphicsApi, dialect: &str, shader_version: &str) -> String {
    match api {
        GraphicsApi::Vulkan => {
            let spv = parse_spirv_version(dialect, shader_version).unwrap_or_else(|| VULKAN_TARGET_SPIRV.to_string());
            format!("Vulkan {VULKAN_TARGET_VERSION} / SPIR-V {spv}")
        }
        GraphicsApi::Gles2 | GraphicsApi::Gles3 => {
            let d = dialect.trim();
            if d.is_empty() {
                api.default_dialect().to_string()
            } else {
                d.to_string()
            }
        }
    }
}

/// Formats a detailed API label combining an optional exposed version with the
/// target dialect.
pub fn format_detail_api_label(api: GraphicsApi, exposed: Option<&str>, dialect: &str, shader_version: &str) -> String {
    let target = format_target_dialect(api, dialect, shader_version);
    match api {
        GraphicsApi::Vulkan => match exposed {
            Some(ver) => format!("Vulkan {ver} (target {target})"),
            None => target,
        },
        GraphicsApi::Gles2 | GraphicsApi::Gles3 => {
            if target.is_empty() {
                api.label().to_string()
            } else {
                format!("{} ({target})", api.label())
            }
        }
    }
}

fn parse_numeric_version_prefix(s: &str) -> Option<String> {
    let token: String = s.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    let token = token.trim_end_matches('.');
    let mut parts = token.split('.');
    let maj = parts.next()?;
    let min = parts.next()?;
    let patch = parts.next();
    if parts.next().is_some() || maj.is_empty() || min.is_empty() || patch.is_some_and(str::is_empty) {
        return None;
    }
    Some(token.to_string())
}

fn parse_api_version_field(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    parse_numeric_version_prefix(trimmed).filter(|v| v.len() == trimmed.len()).or_else(|| parse_vulkan_version(trimmed))
}

/// Extracts a Vulkan API version (e.g. `"1.0.0"`, `"1.0.354"`, `"1.3.290"`,
/// `"1.3"`) from strings like `"Vulkan 1.0.0 (drv 0x0)"`.
pub fn parse_vulkan_version(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    let mut offset = 0;
    while let Some(pos) = lower[offset..].find("vulkan") {
        let start = offset + pos;
        let before_ok = start == 0 || !lower.as_bytes()[start - 1].is_ascii_alphanumeric();
        let after = start + "vulkan".len();
        if before_ok {
            let rest = &s[after..];
            if rest.chars().next().is_some_and(|c| c.is_ascii_whitespace() || c == '/' || c == ':') {
                let ver_part = rest.trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '/' || c == ':');
                if let Some(ver) = parse_numeric_version_prefix(ver_part) {
                    return Some(ver);
                }
            }
        }
        offset = after;
    }
    None
}

fn parse_spirv_version(dialect: &str, shader_version: &str) -> Option<String> {
    for raw in [dialect, shader_version] {
        let lower = raw.to_ascii_lowercase();
        for prefix in ["spir-v", "spirv"] {
            if let Some(pos) = lower.find(prefix) {
                let after = pos + prefix.len();
                let rest = raw[after..].trim_start_matches(|c: char| {
                    c.is_ascii_whitespace() || c == '-' || c == '_' || c == '/' || c == ':'
                });
                if let Some(ver) = parse_numeric_version_prefix(rest) {
                    return Some(ver);
                }
            }
        }
    }
    None
}

/// Result of probing one graphics API on this device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiAvailability {
    pub api: GraphicsApi,
    pub available: bool,
    /// `"AVAILABLE"` or `"UNAVAILABLE"`.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub info: Option<ApiInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason_zh: Option<String>,
}

impl ApiAvailability {
    pub fn ok(info: ApiInfo) -> Self {
        let api = info.api;
        Self { api, available: true, status: "AVAILABLE".into(), info: Some(info), reason: None, reason_zh: None }
    }

    pub fn unavailable(api: GraphicsApi, reason_en: impl Into<String>, reason_zh: impl Into<String>) -> Self {
        Self {
            api,
            available: false,
            status: "UNAVAILABLE".into(),
            info: None,
            reason: Some(reason_en.into()),
            reason_zh: Some(reason_zh.into()),
        }
    }

    pub fn display_api_label(&self) -> String {
        self.info.as_ref().map(ApiInfo::display_api_label).unwrap_or_else(|| self.api.label().to_string())
    }

    pub fn detail_api_label(&self) -> String {
        self.info.as_ref().map(ApiInfo::detail_api_label).unwrap_or_else(|| self.api.target_spec().to_string())
    }

    pub fn reason_for(&self, zh: bool) -> &str {
        if zh {
            self.reason_zh.as_deref().or(self.reason.as_deref()).unwrap_or("当前图形接口不可用")
        } else {
            self.reason.as_deref().unwrap_or("Graphics API unavailable")
        }
    }
}

/// Software rasterizers that execute on the CPU rather than a hardware GPU.
pub fn is_software_renderer(renderer: &str) -> bool {
    let r = renderer.to_ascii_lowercase();
    [
        "llvmpipe",
        "softpipe",
        "swiftshader",
        "lavapipe",
        "swrast",
        "software",
        "microsoft basic render driver",
        "apple software renderer",
        "gdi generic",
    ]
    .iter()
    .any(|s| r.contains(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_round_trip_and_cycle() {
        for api in GraphicsApi::ALL {
            assert_eq!(GraphicsApi::from_key(api.key()), Some(api));
            assert_eq!(api.next().prev(), api);
            assert_eq!(api.prev().next(), api);
            assert_ne!(api.label(), "Vulkan", "Vulkan label must include an explicit version");
        }
        assert_eq!(GraphicsApi::Gles2.label(), "GLES 2.0");
        assert_eq!(GraphicsApi::Gles3.label(), "GLES 3.0");
        assert_eq!(GraphicsApi::Vulkan.label(), "Vulkan 1.0");
        assert_eq!(GraphicsApi::Vulkan.short_label(), "VK1.0");
        assert_eq!(GraphicsApi::from_key("VK"), Some(GraphicsApi::Vulkan));
        assert_eq!(GraphicsApi::from_key("vulkan1.0"), Some(GraphicsApi::Vulkan));
        assert_eq!(GraphicsApi::from_key("vk1.0"), Some(GraphicsApi::Vulkan));
        assert_eq!(GraphicsApi::from_key("vk10"), Some(GraphicsApi::Vulkan));
        assert_eq!(GraphicsApi::from_key("es2"), Some(GraphicsApi::Gles2));
        assert_eq!(GraphicsApi::from_key("es3"), Some(GraphicsApi::Gles3));
        assert_eq!(GraphicsApi::from_key("metal"), None);
    }

    #[test]
    fn parse_vulkan_version_variants() {
        assert_eq!(parse_vulkan_version("Vulkan 1.0.0 (drv 0x0)").as_deref(), Some("1.0.0"));
        assert_eq!(parse_vulkan_version("Vulkan 1.0.354 (drv 0x6802008)").as_deref(), Some("1.0.354"));
        assert_eq!(parse_vulkan_version("Vulkan 1.3.290").as_deref(), Some("1.3.290"));
        assert_eq!(parse_vulkan_version("Vulkan 1.3 (MoltenVK 1.2.9)").as_deref(), Some("1.3"));
        assert_eq!(parse_vulkan_version("Mali-G31 (PanVK) vulkan 1.2.256").as_deref(), Some("1.2.256"));
        assert_eq!(parse_vulkan_version("Vulkan/1.4.303").as_deref(), Some("1.4.303"));
        assert_eq!(parse_vulkan_version("Vulkan 1.0.0-dev").as_deref(), Some("1.0.0"));
        assert_eq!(parse_vulkan_version("驱动 Vulkan 1.3.275").as_deref(), Some("1.3.275"));
        assert_eq!(parse_vulkan_version("OpenGL ES 3.2 Mesa 26.3.2"), None);
        assert_eq!(parse_vulkan_version("Vulkan"), None);
        assert_eq!(parse_vulkan_version("Vulkan (drv 0x0)"), None);
        assert_eq!(parse_vulkan_version("Vulkan 1.abc"), None);
        assert_eq!(parse_vulkan_version("Vulkan 1.2.3.4"), None);
        assert_eq!(parse_vulkan_version("notvulkan 1.0.0"), None);
    }

    #[test]
    fn api_info_display_and_detail_labels() {
        let g31 = ApiInfo {
            api: GraphicsApi::Vulkan,
            dialect: "spirv-1.0".into(),
            api_version: Some("1.0.0".into()),
            driver_version: "Vulkan 1.0.0 (drv 0x0)".into(),
            shader_version: "SPIR-V 1.0".into(),
            ..ApiInfo::default()
        };
        assert_eq!(g31.display_api_label(), "Vulkan 1.0.0");
        assert_eq!(g31.detail_api_label(), "Vulkan 1.0.0 (target Vulkan 1.0 / SPIR-V 1.0)");

        let legacy_panvk: ApiInfo = serde_json::from_str(
            r#"{
                "api": "vulkan",
                "dialect": "spirv-1.0",
                "driver_vendor": "ARM",
                "driver_renderer": "Mali-G31 MC1",
                "driver_version": "Vulkan 1.0.354 (drv 0x6802008)",
                "shader_version": "SPIR-V 1.0",
                "software_renderer": false
            }"#,
        )
        .unwrap();
        assert_eq!(legacy_panvk.api_version, None);
        assert_eq!(legacy_panvk.display_api_label(), "Vulkan 1.0.354");
        assert_eq!(legacy_panvk.detail_api_label(), "Vulkan 1.0.354 (target Vulkan 1.0 / SPIR-V 1.0)");

        let vk13 = ApiInfo {
            api: GraphicsApi::Vulkan,
            dialect: "spirv-1.3".into(),
            api_version: Some("Vulkan 1.3.290".into()),
            driver_version: "Vulkan 1.3.290 (drv 0x100)".into(),
            shader_version: "SPIR-V 1.3".into(),
            ..ApiInfo::default()
        };
        assert_eq!(vk13.display_api_label(), "Vulkan 1.3.290");
        assert_eq!(vk13.detail_api_label(), "Vulkan 1.3.290 (target Vulkan 1.0 / SPIR-V 1.3)");

        let unknown_vk = ApiInfo { api: GraphicsApi::Vulkan, ..ApiInfo::default() };
        assert_eq!(unknown_vk.display_api_label(), "Vulkan 1.0");
        assert_eq!(unknown_vk.detail_api_label(), "Vulkan 1.0 / SPIR-V 1.0");

        let gles3 = ApiInfo {
            api: GraphicsApi::Gles3,
            dialect: "es3".into(),
            driver_version: "OpenGL ES 3.2 Mesa 26.3.2".into(),
            ..ApiInfo::default()
        };
        assert_eq!(gles3.display_api_label(), "GLES 3.0");
        assert_eq!(gles3.detail_api_label(), "GLES 3.0 (es3)");
        let gles_json = serde_json::to_string(&gles3).unwrap();
        assert!(!gles_json.contains("api_version"), "None api_version should be omitted: {gles_json}");

        let unavail = ApiAvailability::unavailable(GraphicsApi::Vulkan, "missing", "缺失");
        assert_eq!(unavail.display_api_label(), "Vulkan 1.0");
        assert_eq!(unavail.detail_api_label(), "Vulkan 1.0 / SPIR-V 1.0");
    }

    #[test]
    fn software_rasterizer_detection() {
        assert!(is_software_renderer("llvmpipe (LLVM 19.1.7, 128 bits)"));
        assert!(is_software_renderer("Lavapipe"));
        assert!(is_software_renderer("Google SwiftShader"));
        assert!(is_software_renderer("softpipe"));
        assert!(is_software_renderer("swrast"));
        assert!(is_software_renderer("Microsoft Basic Render Driver"));
        assert!(!is_software_renderer("Mali-G31 (Panfrost)"));
        assert!(!is_software_renderer("Mali-G31 (PanVK)"));
        assert!(!is_software_renderer("Mali-G31 (g31-dev 0.4.1)"));
        assert!(!is_software_renderer("Apple M2 Max"));
    }
}
