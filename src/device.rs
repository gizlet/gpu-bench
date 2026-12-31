//! What the benchmark runs on, and how hot it is.
//!
//! Only names, versions, clocks and sizes are read: never serial numbers,
//! network addresses or anything that identifies the owner.

use crate::gl;
use crate::result::DeviceInfo;
use raylib_sys as ffi;
#[cfg(any(target_os = "linux", test))]
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

pub fn platform() -> &'static str {
    if cfg!(feature = "gizlet-os") {
        "gizlet-os"
    } else if cfg!(target_os = "emscripten") {
        "web"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(windows) {
        "windows"
    } else {
        "linux"
    }
}

/// Hardware/OS info readable without opening any display window (used by headless CLI).
pub fn collect_headless() -> DeviceInfo {
    let mut d = DeviceInfo { platform: platform().into(), ..DeviceInfo::default() };
    #[cfg(target_os = "linux")]
    linux(&mut d, Path::new("/"));
    #[cfg(target_os = "macos")]
    macos(&mut d);
    #[cfg(windows)]
    windows(&mut d);
    d
}

/// Everything about this device; call once the window is open.
pub fn collect() -> DeviceInfo {
    let mut d = collect_headless();
    d.gl_vendor = gl::string(gl::VENDOR);
    d.gl_renderer = gl::string(gl::RENDERER);
    d.gl_version = gl::string(gl::VERSION);
    d.glsl_version = gl::string(gl::SHADING_LANGUAGE_VERSION);
    unsafe {
        d.native_resolution = [ffi::GetRenderWidth(), ffi::GetRenderHeight()];
        d.refresh_hz = ffi::GetMonitorRefreshRate(ffi::GetCurrentMonitor());
    }
    #[cfg(target_os = "emscripten")]
    web(&mut d);
    d.software_renderer = crate::api::is_software_renderer(&d.gl_renderer);
    d
}

#[cfg(any(target_os = "linux", test))]
fn read(root: &Path, path: &str) -> Option<String> {
    std::fs::read_to_string(root.join(path)).ok()
}

#[cfg(any(target_os = "linux", test))]
fn number(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(any(target_os = "linux", test))]
fn entries(root: &Path, dir: &str) -> Vec<std::path::PathBuf> {
    let mut out: Vec<_> =
        std::fs::read_dir(root.join(dir)).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    out.sort();
    out
}

/// Fills in what Linux tells about the board, from `root` (`/` or a test copy).
#[cfg(any(target_os = "linux", test))]
pub fn linux(d: &mut DeviceInfo, root: &Path) {
    if let Some(model) = read(root, "proc/device-tree/model") {
        d.model = model.trim_end_matches('\0').trim().to_string();
    }
    // The launcher writes `factory` when the active version comes from the
    // factory manifest. An explicit OTA release takes precedence over it.
    let gizlet = ["run/gizlet-launcher-release", "run/gizlet-factory-version"]
        .iter()
        .filter_map(|p| read(root, p))
        .map(|s| s.trim().to_owned())
        .find(|v| !v.is_empty() && v != "factory");
    let pretty = read(root, "etc/os-release").and_then(|t| {
        t.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=")).map(|v| v.trim().trim_matches('"').to_string())
    });
    d.os = match (gizlet, pretty) {
        (Some(v), _) => format!("Gizlet OS v{}", v.trim_start_matches('v')),
        (None, Some(p)) => p,
        (None, None) => "Linux".into(),
    };
    d.kernel = read(root, "proc/sys/kernel/osrelease").map(|v| v.trim().to_string()).unwrap_or_default();
    if let Some(info) = read(root, "proc/cpuinfo") {
        d.cpu = cpu_name(&info);
    }
    d.cpu_max_mhz = entries(root, "sys/devices/system/cpu/cpufreq")
        .iter()
        .filter_map(|p| number(&p.join("scaling_max_freq")).or_else(|| number(&p.join("cpuinfo_max_freq"))))
        .max()
        .map(|khz| (khz / 1000) as u32);
    d.gpu_max_mhz = devfreq_max_mhz(root, "gpu");
    // Gizlet OS says which memory clock its settings put in force, also where
    // the kernel leaves the clock alone.
    d.mem_max_mhz = std::fs::read(root.join("proc/device-tree/gizlet-freq/ram-active-max-mhz"))
        .ok()
        .and_then(|b| Some(u32::from_be_bytes(b.try_into().ok()?)))
        .or_else(|| devfreq_max_mhz(root, "dmc"));
    d.memory_mib = read(root, "proc/meminfo").and_then(|t| {
        let kb: u64 =
            t.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
        Some((kb / 1024) as u32)
    });
}

/// The highest clock that the devices with `name` in their name may run at.
#[cfg(any(target_os = "linux", test))]
fn devfreq_max_mhz(root: &Path, name: &str) -> Option<u32> {
    entries(root, "sys/class/devfreq")
        .iter()
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains(name)))
        .filter_map(|p| number(&p.join("max_freq")))
        .max()
        .map(|hz| (hz / 1_000_000) as u32)
}

/// `4× Cortex-A35`, or `4× Cortex-A55 + 2× Cortex-A76` on mixed clusters.
#[cfg(any(target_os = "linux", test))]
pub fn cpu_name(cpuinfo: &str) -> String {
    let mut groups: Vec<(String, usize)> = Vec::new();
    for block in cpuinfo.split("\n\n").filter(|b| b.lines().any(|l| l.starts_with("processor"))) {
        let field = |key: &str| {
            block.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                (k.trim() == key).then(|| v.trim().to_string())
            })
        };
        let name = field("CPU part")
            .and_then(|p| arm_core(&p.to_lowercase()).map(str::to_string))
            .or_else(|| field("model name"))
            .unwrap_or_else(|| "CPU".into());
        match groups.iter_mut().find(|(n, _)| *n == name) {
            Some(g) => g.1 += 1,
            None => groups.push((name, 1)),
        }
    }
    if groups.is_empty() {
        return "CPU".into();
    }
    groups.iter().map(|(n, c)| format!("{c}× {n}")).collect::<Vec<_>>().join(" + ")
}

#[cfg(any(target_os = "linux", test))]
fn arm_core(part: &str) -> Option<&'static str> {
    Some(match part {
        "0xd03" => "Cortex-A53",
        "0xd04" => "Cortex-A35",
        "0xd05" => "Cortex-A55",
        "0xd07" => "Cortex-A57",
        "0xd08" => "Cortex-A72",
        "0xd09" => "Cortex-A73",
        "0xd0a" => "Cortex-A75",
        "0xd0b" => "Cortex-A76",
        "0xd0d" => "Cortex-A77",
        "0xd41" => "Cortex-A78",
        "0xd44" => "Cortex-X1",
        "0xd46" => "Cortex-A510",
        "0xd47" => "Cortex-A710",
        "0xd48" => "Cortex-X2",
        "0xd4d" => "Cortex-A715",
        "0xd80" => "Cortex-A520",
        "0xd81" => "Cortex-A720",
        _ => return None,
    })
}

#[cfg(target_os = "macos")]
fn macos(d: &mut DeviceInfo) {
    use std::ffi::CStr;
    fn sysctl_bytes(name: &CStr) -> Option<Vec<u8>> {
        let mut len = 0usize;
        unsafe {
            if libc::sysctlbyname(name.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) != 0
                || len == 0
            {
                return None;
            }
            let mut buf = vec![0u8; len];
            if libc::sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) != 0 {
                return None;
            }
            buf.truncate(len);
            Some(buf)
        }
    }
    let text =
        |name: &CStr| sysctl_bytes(name).map(|b| String::from_utf8_lossy(&b).trim_end_matches('\0').trim().to_string());
    let int = |name: &CStr| {
        let b = sysctl_bytes(name)?;
        Some(match b.len() {
            8 => u64::from_ne_bytes(b.try_into().ok()?),
            4 => u32::from_ne_bytes(b.try_into().ok()?) as u64,
            _ => return None,
        })
    };
    let brand = text(c"machdep.cpu.brand_string").unwrap_or_else(|| "Mac".into());
    d.model = format!("Mac ({brand})");
    d.cpu = match int(c"hw.ncpu") {
        Some(n) => format!("{brand} ({n} cores)"),
        None => brand,
    };
    d.os = text(c"kern.osproductversion").map(|v| format!("macOS {v}")).unwrap_or_else(|| "macOS".into());
    d.kernel = text(c"kern.osrelease").unwrap_or_default();
    d.memory_mib = int(c"hw.memsize").map(|b| (b / (1024 * 1024)) as u32);
}

#[cfg(windows)]
fn windows(d: &mut DeviceInfo) {
    d.os = "Windows".into();
    let threads = std::env::var("NUMBER_OF_PROCESSORS").ok();
    d.cpu = match (std::env::var("PROCESSOR_IDENTIFIER").ok(), threads) {
        (Some(id), Some(n)) => format!("{} ({n} threads)", id.split(',').next().unwrap_or(&id).trim()),
        (Some(id), None) => id,
        (None, Some(n)) => format!("{n} threads"),
        (None, None) => "CPU".into(),
    };
}

#[cfg(target_os = "emscripten")]
fn web(d: &mut DeviceInfo) {
    use std::ffi::{c_char, CStr};
    unsafe extern "C" {
        fn gb_web_info(which: i32) -> *mut c_char;
        fn free(ptr: *mut std::ffi::c_void);
    }
    let get = |which: i32| unsafe {
        let p = gb_web_info(which);
        if p.is_null() {
            return String::new();
        }
        let s = CStr::from_ptr(p).to_string_lossy().trim().to_string();
        free(p.cast());
        s
    };
    let (vendor, renderer) = (get(0), get(1));
    if !renderer.is_empty() {
        d.gl_renderer = renderer;
    }
    if !vendor.is_empty() {
        d.gl_vendor = vendor;
    }
    d.os = get(2);
    let threads = get(3);
    d.cpu = if threads.is_empty() { "CPU".into() } else { format!("{threads} threads") };
}

/// The hottest temperature sensor, read every second on a thread of its own
/// because thermal sensors can block for tens of milliseconds.
#[derive(Clone, Default)]
pub struct Thermo {
    milli: Option<Arc<AtomicI32>>,
}

impl Thermo {
    pub fn start() -> Thermo {
        #[cfg(target_os = "linux")]
        {
            let zones = thermal_zones(Path::new("/"));
            let Some(first) = hottest(&zones) else { return Thermo::default() };
            let shared = Arc::new(AtomicI32::new(first));
            let weak = Arc::downgrade(&shared);
            let spawned = std::thread::Builder::new().name("thermals".into()).spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let Some(cell) = weak.upgrade() else { break };
                if let Some(v) = hottest(&zones) {
                    cell.store(v, Ordering::Relaxed);
                }
            });
            if spawned.is_ok() {
                return Thermo { milli: Some(shared) };
            }
        }
        Thermo::default()
    }

    pub fn celsius(&self) -> Option<f32> {
        let v = self.milli.as_ref()?.load(Ordering::Relaxed);
        (v > -50_000).then(|| v as f32 / 1000.0)
    }
}

/// Temperature files of the sensors that measure the chip, not the battery.
#[cfg(any(target_os = "linux", test))]
pub fn thermal_zones(root: &Path) -> Vec<std::path::PathBuf> {
    entries(root, "sys/class/thermal")
        .into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("thermal_zone")))
        .filter(|p| {
            let kind = std::fs::read_to_string(p.join("type")).unwrap_or_default().to_lowercase();
            !["battery", "charger", "bms", "usb"].iter().any(|k| kind.contains(k))
        })
        .map(|p| p.join("temp"))
        .collect()
}

/// The highest reading in millidegrees.
#[cfg(any(target_os = "linux", test))]
pub fn hottest(zones: &[std::path::PathBuf]) -> Option<i32> {
    zones
        .iter()
        .filter_map(|p| std::fs::read_to_string(p).ok()?.trim().parse::<i32>().ok())
        .filter(|v| *v > -40_000 && *v < 150_000)
        .max()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("gpu-bench-device-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let file = |p: &str, text: &str| {
            let path = root.join(p);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        file("proc/device-tree/model", "Game Console R36S V30\0");
        file("run/gizlet-launcher-release", "0.13.1\n");
        file("etc/os-release", "PRETTY_NAME=\"Debian GNU/Linux forky/sid\"\n");
        file("proc/sys/kernel/osrelease", "7.1.2-gizlet\n");
        let block = |n: usize| format!("processor\t: {n}\nBogoMIPS\t: 48.00\nCPU part\t: 0xd04\n");
        file("proc/cpuinfo", &(0..4).map(block).collect::<Vec<_>>().join("\n"));
        file("sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq", "1416000\n");
        file("sys/class/devfreq/ff400000.gpu/max_freq", "560000000\n");
        file("sys/class/devfreq/dmc/max_freq", "786000000\n");
        file("proc/meminfo", "MemTotal:        1005532 kB\nMemFree: 1 kB\n");
        file("sys/class/thermal/thermal_zone0/type", "soc-thermal\n");
        file("sys/class/thermal/thermal_zone0/temp", "46250\n");
        file("sys/class/thermal/thermal_zone1/type", "gpu-thermal\n");
        file("sys/class/thermal/thermal_zone1/temp", "47900\n");
        file("sys/class/thermal/thermal_zone2/type", "battery\n");
        file("sys/class/thermal/thermal_zone2/temp", "99000\n");
        root
    }

    #[test]
    fn reads_a_handheld() {
        let root = fixture();
        let mut d = DeviceInfo::default();
        linux(&mut d, &root);
        assert_eq!(d.model, "Game Console R36S V30");
        assert_eq!(d.os, "Gizlet OS v0.13.1");
        assert_eq!(d.kernel, "7.1.2-gizlet");
        assert_eq!(d.cpu, "4× Cortex-A35");
        assert_eq!(d.cpu_max_mhz, Some(1416));
        assert_eq!(d.gpu_max_mhz, Some(560));
        assert_eq!(d.mem_max_mhz, Some(786));
        assert_eq!(d.memory_mib, Some(981));
        let tree = root.join("proc/device-tree/gizlet-freq");
        std::fs::create_dir_all(&tree).unwrap();
        std::fs::write(tree.join("ram-active-max-mhz"), 328u32.to_be_bytes()).unwrap();
        linux(&mut d, &root);
        assert_eq!(d.mem_max_mhz, Some(328));
        assert_eq!(hottest(&thermal_zones(&root)), Some(47900));
        let active = root.join("run/gizlet-launcher-release");
        let factory = root.join("run/gizlet-factory-version");
        std::fs::write(&active, "factory\n").unwrap();
        linux(&mut d, &root);
        assert_eq!(d.os, "Debian GNU/Linux forky/sid");
        std::fs::write(&factory, "0.28.1\n").unwrap();
        linux(&mut d, &root);
        assert_eq!(d.os, "Gizlet OS v0.28.1");
        std::fs::write(&active, "v0.29.0\n").unwrap();
        linux(&mut d, &root);
        assert_eq!(d.os, "Gizlet OS v0.29.0");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn names_mixed_clusters() {
        let info =
            "processor : 0\nCPU part : 0xd05\n\nprocessor : 1\nCPU part : 0xd05\n\nprocessor : 2\nCPU part : 0xd0b\n";
        assert_eq!(cpu_name(info), "2× Cortex-A55 + 1× Cortex-A76");
        assert_eq!(cpu_name("processor : 0\nmodel name : Intel(R) Core(TM) i5\n"), "1× Intel(R) Core(TM) i5");
    }
}
