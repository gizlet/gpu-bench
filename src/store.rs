//! Where results are kept (Schema v2 + backward-compatible v1 loading).

use crate::result::BenchResult;
use std::path::PathBuf;

/// The folder name in the profile's home folder.
pub const SHARED_FOLDER: &str = "Gizlet GPU Bench";

#[derive(Clone, Debug)]
pub struct Saved {
    /// Where it came from: a file path or `browser storage`.
    pub source: String,
    /// Measured for this app and packed with it, not run by its user.
    pub reference: bool,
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
        all.retain(|r| r.ran_at != result.ran_at || r.api != result.api || r.suite != result.suite);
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
        out.extend(web::load().into_iter().map(|mut result| {
            result.normalize_legacy();
            Saved { source: "browser storage".into(), reference: false, result }
        }));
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
                out.push(Saved { source: path.display().to_string(), reference: false, result });
            }
        }
    }
    out.sort_by(|a, b| b.result.ran_at.cmp(&a.result.ran_at));
    out
}

/// Results of known devices, packed with the app so that a first run has
/// something to be compared with. `scripts/references.py` writes the file.
pub fn references() -> Vec<Saved> {
    let all: Vec<BenchResult> = serde_json::from_str(include_str!("references.json")).unwrap_or_default();
    let saved = |mut result: BenchResult| {
        result.normalize_legacy();
        Saved { source: "built in".into(), reference: true, result }
    };
    all.into_iter().map(saved).collect()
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
    let mut result: BenchResult = serde_json::from_str(&text).ok()?;
    if result.app != crate::result::APP_ID {
        return None;
    }
    result.normalize_legacy();
    Some(result)
}

/// The results in a file, or in the `.json` files of a folder, newest first.
/// `--json` with several APIs writes a list into one file.
pub fn read_all(path: &std::path::Path) -> Result<Vec<Saved>, String> {
    let mut files = vec![path.to_path_buf()];
    if path.is_dir() {
        let entries = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
        files = entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    }
    let mut out: Vec<Saved> = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let found: Vec<BenchResult> = serde_json::from_str(&text)
            .or_else(|_| serde_json::from_str::<BenchResult>(&text).map(|r| vec![r]))
            .unwrap_or_default();
        let found = found.into_iter().filter(|r| r.app == crate::result::APP_ID).map(|mut result| {
            result.normalize_legacy();
            Saved { source: file.display().to_string(), reference: false, result }
        });
        out.extend(found);
    }
    if out.is_empty() {
        return Err(format!("{}: no gpu-bench results", path.display()));
    }
    out.sort_by(|a, b| b.result.ran_at.cmp(&a.result.ran_at));
    Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{GraphicsApi, Suite};
    use crate::rank::rank;
    use crate::score::BenchTest;

    #[test]
    fn the_packed_references_cover_every_api_and_suite() {
        let all = references();
        for api in GraphicsApi::ALL {
            for suite in [Suite::Basic, Suite::Full] {
                let ranking = rank(&all, api, suite, &[]);
                assert!(!ranking.places.is_empty(), "{api:?} {suite:?}");
                assert_eq!(ranking.outdated, 0);
            }
        }
        for s in &all {
            let r = &s.result;
            assert!(s.reference && !r.is_software() && r.is_whole_suite(), "{}", r.file_name());
            // A reference has to be renewed when a test changes.
            assert!(BenchTest::for_suite(r.suite).into_iter().all(|t| r.is_current(t)), "{}", r.file_name());
            assert!(r.coverage.passed > 0 && !r.driver_name().is_empty() && !r.device.model.is_empty());
        }
    }
}
