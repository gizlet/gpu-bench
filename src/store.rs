//! Where results are kept.
//!
//! Native builds write one JSON file per run to `$GIZLET_SAVE_DIR/results/`
//! (`./save/results/` when run outside a Launcher). On Gizlet OS each file is
//! also copied to `~/Gizlet GPU Bench/` in the profile's home folder, which a
//! computer reaches through the desktop Launchers' TF card and handheld pages,
//! so results from other devices can be copied in there and compared.
//! In a browser the results live in the player's storage.

use crate::result::BenchResult;
use std::path::PathBuf;

/// The folder name in the profile's home folder.
pub const SHARED_FOLDER: &str = "Gizlet GPU Bench";

#[derive(Clone, Debug)]
pub struct Saved {
    /// Where it came from: a file path or `browser storage`.
    pub source: String,
    pub result: BenchResult,
}

pub fn save_dir() -> PathBuf {
    match std::env::var_os("GIZLET_SAVE_DIR").filter(|v| !v.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None if cfg!(target_os = "emscripten") => PathBuf::from("/save"),
        None => PathBuf::from("save"),
    }
}

pub fn results_dir() -> PathBuf {
    save_dir().join("results")
}

/// `~/Gizlet GPU Bench` on Gizlet OS, where the home folder is shared.
#[cfg_attr(target_os = "emscripten", allow(dead_code))]
pub fn shared_dir() -> Option<PathBuf> {
    if !cfg!(feature = "gizlet-os") {
        return None;
    }
    let home = PathBuf::from(std::env::var_os("HOME")?);
    home.is_dir().then(|| home.join(SHARED_FOLDER))
}

/// Writes `result` and returns where it went.
pub fn save(result: &BenchResult) -> Result<String, String> {
    let json = serde_json::to_string_pretty(result).map_err(|e| e.to_string())? + "\n";
    #[cfg(target_os = "emscripten")]
    {
        let mut all: Vec<BenchResult> = web::load();
        all.retain(|r| r.ran_at != result.ran_at);
        all.insert(0, result.clone());
        all.truncate(40);
        web::store(&all)?;
        let _ = json;
        Ok("browser storage".into())
    }
    #[cfg(not(target_os = "emscripten"))]
    {
        let dir = results_dir();
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join(result.file_name());
        std::fs::write(&path, &json).map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(shared) = shared_dir() {
            if std::fs::create_dir_all(&shared).is_ok() {
                let copy = shared.join(result.file_name());
                if std::fs::write(&copy, &json).is_ok() {
                    return Ok(copy.display().to_string());
                }
            }
        }
        Ok(path.display().to_string())
    }
}

/// Every result this device can see, newest first. Files that are not results
/// of this app are skipped.
pub fn list() -> Vec<Saved> {
    let mut out: Vec<Saved> = Vec::new();
    #[cfg(target_os = "emscripten")]
    {
        out.extend(web::load().into_iter().map(|result| Saved { source: "browser storage".into(), result }));
    }
    #[cfg(not(target_os = "emscripten"))]
    {
        let mut dirs = vec![results_dir()];
        dirs.extend(shared_dir());
        for dir in dirs {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_none_or(|e| e != "json") {
                    continue;
                }
                let Some(result) = read(&path) else { continue };
                if out.iter().any(|s| s.result == result) {
                    continue;
                }
                out.push(Saved { source: path.display().to_string(), result });
            }
        }
    }
    out.sort_by(|a, b| b.result.ran_at.cmp(&a.result.ran_at));
    out
}

/// `path` with the home folder written as `~`.
pub fn tilde(path: &str) -> String {
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() && path.starts_with(&home) => format!("~{}", &path[home.len()..]),
        _ => path.to_string(),
    }
}

pub fn read(path: &std::path::Path) -> Option<BenchResult> {
    let text = std::fs::read_to_string(path).ok()?;
    let result: BenchResult = serde_json::from_str(&text).ok()?;
    (result.app == crate::result::APP_ID).then_some(result)
}

#[cfg(target_os = "emscripten")]
mod web {
    use crate::result::BenchResult;
    use std::ffi::{c_char, CStr, CString};

    unsafe extern "C" {
        fn gb_store_load() -> *mut c_char;
        fn gb_store_save(json: *const c_char) -> i32;
        fn free(ptr: *mut std::ffi::c_void);
    }

    pub fn load() -> Vec<BenchResult> {
        unsafe {
            let ptr = gb_store_load();
            if ptr.is_null() {
                return Vec::new();
            }
            let text = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            free(ptr.cast());
            serde_json::from_str(&text).unwrap_or_default()
        }
    }

    pub fn store(all: &[BenchResult]) -> Result<(), String> {
        let json = serde_json::to_string(all).map_err(|e| e.to_string())?;
        let c = CString::new(json).map_err(|e| e.to_string())?;
        if unsafe { gb_store_save(c.as_ptr()) } == 1 {
            Ok(())
        } else {
            Err("the browser refused to store the result".into())
        }
    }
}
