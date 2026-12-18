//! Graphics APIs, test suites, statuses, modes and hardware-only rasterizer checks.

use serde::{Deserialize, Serialize};

/// Target graphics API selectable via L1 / R1 or `--api`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphicsApi {
    Gles2,
    #[default]
    Gles3,
    Vulkan,
}

impl GraphicsApi {
    pub const ALL: [GraphicsApi; 3] = [GraphicsApi::Gles2, GraphicsApi::Gles3, GraphicsApi::Vulkan];

    pub fn key(self) -> &'static str {
        match self {
            GraphicsApi::Gles2 => "gles2",
            GraphicsApi::Gles3 => "gles3",
            GraphicsApi::Vulkan => "vulkan",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            GraphicsApi::Gles2 => "GLES 2.0",
            GraphicsApi::Gles3 => "GLES 3.0",
            GraphicsApi::Vulkan => "Vulkan",
        }
    }

    pub fn from_key(s: &str) -> Option<GraphicsApi> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gles2" | "es2" | "gles20" | "gles2.0" => Some(GraphicsApi::Gles2),
            "gles3" | "es3" | "gles30" | "gles3.0" => Some(GraphicsApi::Gles3),
            "vulkan" | "vk" | "vulkan1" => Some(GraphicsApi::Vulkan),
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

/// Test suite: Basic (6 core throughput tests) or Full (9 groups, 21 coverage + throughput tests).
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
        }
        assert_eq!(GraphicsApi::from_key("VK"), Some(GraphicsApi::Vulkan));
        assert_eq!(GraphicsApi::from_key("es2"), Some(GraphicsApi::Gles2));
        assert_eq!(GraphicsApi::from_key("es3"), Some(GraphicsApi::Gles3));
        assert_eq!(GraphicsApi::from_key("metal"), None);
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
