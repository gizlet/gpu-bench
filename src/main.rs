//! Gizlet GPU Bench · 显卡跑分: a deterministic multi-API (`GLES 2.0`,
//! `GLES 3.0`, `Vulkan 1.0`) GPU benchmark and instruction-coverage suite
//! (`Basic` 6 tests + `Full` 16 groups / 64 tests) for Gizlet OS handhelds,
//! Linux, macOS, Windows and the web.
//!
//! ```text
//! gpu-bench                                          interactive UI (L1/R1 API switch)
//! gpu-bench --probe-apis [--json] [--allow-software] probe GLES 2.0 / GLES 3.0 / Vulkan 1.0+
//! gpu-bench --list-tests [--api API] [--suite S]     list Basic (6) / Full (64) tests
//! gpu-bench --run-all [--api gles2|gles3|vulkan|all] [--suite basic|full]
//!                     [--seconds S] [--timeout T] [--no-native]
//!                     [--json PATH | --json-dir DIR] [--allow-software]
//! gpu-bench --test KEY [--api API] [--seconds S] [--timeout T] [--json PATH] [--allow-software]
//! gpu-bench --stress [SECONDS] [--api API] [--json PATH] [--allow-software]
//! gpu-bench --compare A.json B.json                  compare two saved results
//! gpu-bench --rank [PATH...] [--api API] [--suite S]  rank the saved results, or those in files and folders
//! gpu-bench --list                                   list saved results
//! gpu-bench --version
//! ```

mod api;
mod app;
mod backend;
mod bench;
mod compact_tex_mip;
mod cpu_ref;
mod cpu_ref_atlas;
mod cpu_ref_g12;
mod cpu_ref_g13;
mod cpu_ref_g14;
mod device;
mod features;
mod gl;
mod input;
mod mesh;
mod multisampler_rop;
mod packed16_fbo;
mod rank;
mod result;
mod score;
mod split_indexed;
mod store;
mod text;
mod u32_multivbo;
mod ui;
mod voxel_compact;
mod work;
mod worker;

use api::{ApiAvailability, ApiInfo, GraphicsApi, Suite, TestStatus};
use app::{App, CmpView, Screen};
use bench::{Plan, Stage};
use raylib_sys::{self as ffi, ConfigFlags as F};
use rayui::paint::Painter;
use rayui::platform::fonts::Fonts;
use rayui::theme::Theme;
use score::{BenchTest, FullTestId, TestId};
use std::path::PathBuf;

pub const VERSION: &str = match option_env!("GIZLET_APP_VERSION") {
    Some(v) => v,
    None => env!("CARGO_PKG_VERSION"),
};
const KMS: bool = cfg!(feature = "gizlet-os");
const WEB: bool = cfg!(target_os = "emscripten");

const USAGE: &str = "\
usage:
  gpu-bench                                             interactive UI (L1/R1 switches API)
  gpu-bench --probe-apis [--json] [--api API] [--allow-software]
  gpu-bench --list-tests [--api API] [--suite basic|full]
  gpu-bench --run-all [--api gles2|gles3|vulkan|all] [--suite basic|full]
                      [--seconds S] [--warmup W] [--timeout T] [--no-native]
                      [--json PATH | --json-dir DIR] [--allow-software]
  gpu-bench --test KEY [--api API] [--seconds S] [--warmup W] [--timeout T]
                       [--json PATH] [--allow-software]
  gpu-bench --stress [SECONDS] [--api API] [--timeout T] [--json PATH] [--allow-software]
  gpu-bench --rank [PATH...] [--api gles2|gles3|vulkan|all] [--suite basic|full]
  gpu-bench --compare A.json B.json | --list | --version

apis:   gles2 (GLES 2.0), gles3 (GLES 3.0), vulkan (Vulkan 1.0 / SPIR-V 1.0), all
suites: basic (6 tests), full (16 groups / 64 tests)
exit:   0 all applicable PASS, 1 fatal I/O error, 2 bad args / API unavailable,
        3 pixel or chain check FAIL, 4 worker CRASH or TIMEOUT";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ApiSel {
    Auto,
    One(GraphicsApi),
    All,
}

#[derive(Debug)]
enum CliAction {
    Ui {
        allow_software: bool,
    },
    #[cfg(not(target_os = "emscripten"))]
    WorkerProbe {
        api: Option<GraphicsApi>,
        allow_software: bool,
    },
    #[cfg(not(target_os = "emscripten"))]
    WorkerTest {
        api: GraphicsApi,
        test: BenchTest,
        seconds: f64,
        warmup: f64,
        allow_software: bool,
        preview_fd: Option<i32>,
    },
    #[cfg(not(target_os = "emscripten"))]
    WorkerExtensions {
        api: GraphicsApi,
        skip: usize,
        allow_software: bool,
    },
    #[cfg(not(target_os = "emscripten"))]
    WorkerStress {
        api: GraphicsApi,
        seconds: f64,
        allow_software: bool,
        preview_fd: Option<i32>,
    },
    ProbeApis {
        api: Option<GraphicsApi>,
        json: bool,
        allow_software: bool,
    },
    ListTests {
        api: Option<GraphicsApi>,
        suite: Option<Suite>,
    },
    RunAll {
        api: ApiSel,
        suite: Suite,
        seconds: Option<f64>,
        warmup: Option<f64>,
        timeout: Option<f64>,
        json: Option<PathBuf>,
        json_dir: Option<PathBuf>,
        allow_software: bool,
    },
    RunSingle {
        api: ApiSel,
        test: BenchTest,
        seconds: Option<f64>,
        warmup: Option<f64>,
        timeout: Option<f64>,
        json: Option<PathBuf>,
        allow_software: bool,
    },
    RunStress {
        api: ApiSel,
        seconds: f64,
        timeout: Option<f64>,
        json: Option<PathBuf>,
        allow_software: bool,
    },
    Rank {
        api: ApiSel,
        suite: Option<Suite>,
        paths: Vec<PathBuf>,
    },
    Exit(i32),
}

fn parse_cli(args: &[String]) -> CliAction {
    let mut i = 0;
    let next = |i: &mut usize| -> Option<String> {
        *i += 1;
        args.get(*i).cloned()
    };

    let mut is_worker = false;
    let mut is_worker_probe = false;
    let mut extensions_from: Option<usize> = None;
    let mut is_probe_apis = false;
    let mut is_list_tests = false;
    let mut is_run_all = false;
    let mut rank_paths: Option<Vec<PathBuf>> = None;
    let mut single_test: Option<BenchTest> = None;
    let mut stress_secs: Option<f64> = None;

    let mut api_sel = ApiSel::Auto;
    let mut suite: Option<Suite> = None;
    let mut seconds: Option<f64> = None;
    let mut warmup: Option<f64> = None;
    let mut timeout: Option<f64> = None;
    let mut json_flag = false;
    let mut json_path: Option<PathBuf> = None;
    let mut json_dir: Option<PathBuf> = None;
    let mut allow_software = false;
    let mut preview_fd: Option<i32> = None;

    while i < args.len() {
        match args[i].as_str() {
            "--version" | "-V" => {
                println!("gpu-bench {VERSION}");
                return CliAction::Exit(0);
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return CliAction::Exit(0);
            }
            "--list" => {
                for s in store::list() {
                    let r = &s.result;
                    let comp = r
                        .composite_now()
                        .or_else(|| r.partial_composite_now())
                        .map(|c| format!("{c:.0}"))
                        .unwrap_or_else(|| "-".into());
                    println!(
                        "{}  {:>6}  {:<14} {:<5} {:>5}  {} · {}  {}",
                        r.ran_at,
                        comp,
                        r.api_display_label(),
                        r.suite.key(),
                        r.coverage.ratio_str(),
                        r.device.short(),
                        r.device.platform_label(),
                        s.source
                    );
                }
                return CliAction::Exit(0);
            }
            "--compare" => {
                let (Some(a), Some(b)) = (next(&mut i), next(&mut i)) else {
                    eprintln!("{USAGE}");
                    return CliAction::Exit(2);
                };
                let read = |p: &str| {
                    store::read(std::path::Path::new(p)).ok_or_else(|| format!("{p}: not a gpu-bench result"))
                };
                return match (read(&a), read(&b)) {
                    (Ok(a), Ok(b)) => {
                        print!("{}", result::compare_table(&a, &b));
                        CliAction::Exit(0)
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        eprintln!("gpu-bench: {e}");
                        CliAction::Exit(1)
                    }
                };
            }
            "--rank" => {
                let paths: Vec<_> =
                    args[i + 1..].iter().take_while(|v| !v.starts_with('-')).map(PathBuf::from).collect();
                i += paths.len();
                rank_paths = Some(paths);
            }
            "--worker" => is_worker = true,
            "--worker-probe" => is_worker_probe = true,
            "--worker-extensions" => extensions_from = Some(next(&mut i).and_then(|v| v.parse().ok()).unwrap_or(0)),
            "--probe-apis" => is_probe_apis = true,
            "--list-tests" => is_list_tests = true,
            "--run-all" => is_run_all = true,
            "--api" => match next(&mut i) {
                Some(v) if v.eq_ignore_ascii_case("all") => api_sel = ApiSel::All,
                Some(v) => match GraphicsApi::from_key(&v) {
                    Some(a) => api_sel = ApiSel::One(a),
                    None => {
                        eprintln!("gpu-bench: unknown --api {v:?} (expected gles2, gles3, vulkan or all)");
                        return CliAction::Exit(2);
                    }
                },
                None => {
                    eprintln!("gpu-bench: --api requires gles2, gles3, vulkan or all");
                    return CliAction::Exit(2);
                }
            },
            "--suite" => match next(&mut i).as_deref().and_then(Suite::from_key) {
                Some(s) => suite = Some(s),
                None => {
                    eprintln!("gpu-bench: --suite requires basic or full");
                    return CliAction::Exit(2);
                }
            },
            "--test" => match next(&mut i) {
                Some(k) => match BenchTest::from_key(&k) {
                    Some(bt) => single_test = Some(bt),
                    None => {
                        eprintln!("gpu-bench: unknown test key {k:?}; run --list-tests to see all keys");
                        return CliAction::Exit(2);
                    }
                },
                None => {
                    eprintln!("gpu-bench: --test requires a test key");
                    return CliAction::Exit(2);
                }
            },
            "--stress" => {
                let secs = args.get(i + 1).and_then(|v| (!v.starts_with('-')).then(|| v.parse::<f64>().ok()).flatten());
                if secs.is_some() {
                    i += 1;
                }
                stress_secs = Some(secs.unwrap_or(180.0).max(1.0));
            }
            "--seconds" => match next(&mut i).and_then(|v| v.parse::<f64>().ok()) {
                Some(s) if s > 0.0 => seconds = Some(s),
                _ => {
                    eprintln!("gpu-bench: --seconds needs a positive number");
                    return CliAction::Exit(2);
                }
            },
            "--warmup" => match next(&mut i).and_then(|v| v.parse::<f64>().ok()) {
                Some(w) if w >= 0.0 => warmup = Some(w),
                _ => {
                    eprintln!("gpu-bench: --warmup needs a non-negative number");
                    return CliAction::Exit(2);
                }
            },
            "--timeout" => match next(&mut i).and_then(|v| v.parse::<f64>().ok()) {
                Some(t) if t > 0.0 => timeout = Some(t),
                _ => {
                    eprintln!("gpu-bench: --timeout needs a positive number");
                    return CliAction::Exit(2);
                }
            },
            "--no-native" => {}
            "--allow-software" => allow_software = true,
            "--json" => {
                json_flag = true;
                if let Some(nxt) = args.get(i + 1) {
                    if !nxt.starts_with('-') {
                        json_path = Some(PathBuf::from(nxt));
                        i += 1;
                    }
                }
            }
            "--json-dir" => match next(&mut i) {
                Some(p) => json_dir = Some(PathBuf::from(p)),
                None => {
                    eprintln!("gpu-bench: --json-dir requires a directory path");
                    return CliAction::Exit(2);
                }
            },
            "--preview-fd" => match next(&mut i).and_then(|v| v.parse::<i32>().ok()) {
                Some(fd) if fd >= 0 => preview_fd = Some(fd),
                _ => {
                    eprintln!("gpu-bench: invalid --preview-fd");
                    return CliAction::Exit(2);
                }
            },
            other => {
                eprintln!("gpu-bench: unknown argument {other}\n{USAGE}");
                return CliAction::Exit(2);
            }
        }
        i += 1;
    }

    #[cfg(not(target_os = "emscripten"))]
    if is_worker_probe {
        let api = match api_sel {
            ApiSel::One(a) => Some(a),
            _ => None,
        };
        return CliAction::WorkerProbe { api, allow_software };
    }

    #[cfg(not(target_os = "emscripten"))]
    if is_worker || extensions_from.is_some() {
        let api = match api_sel {
            ApiSel::One(a) => a,
            _ => {
                eprintln!("gpu-bench: --worker requires --api gles2|gles3|vulkan");
                return CliAction::Exit(2);
            }
        };
        if let Some(skip) = extensions_from {
            return CliAction::WorkerExtensions { api, skip, allow_software };
        }
        if let Some(secs) = stress_secs {
            return CliAction::WorkerStress { api, seconds: secs, allow_software, preview_fd };
        }
        let Some(test) = single_test else {
            eprintln!("gpu-bench: --worker requires --test KEY or --stress SECONDS");
            return CliAction::Exit(2);
        };
        let def_s = if test.suite() == Suite::Full { 2.0 } else { 5.0 };
        let def_w = if test.suite() == Suite::Full { bench::FULL_WARMUP } else { bench::BASIC_WARMUP };
        return CliAction::WorkerTest {
            api,
            test,
            seconds: seconds.unwrap_or(def_s),
            warmup: warmup.unwrap_or(def_w),
            allow_software,
            preview_fd,
        };
    }
    #[cfg(target_os = "emscripten")]
    let _ = (is_worker, is_worker_probe, extensions_from, preview_fd);

    if let Some(paths) = rank_paths {
        return CliAction::Rank { api: api_sel, suite, paths };
    }
    if is_probe_apis {
        let api = match api_sel {
            ApiSel::One(a) => Some(a),
            _ => None,
        };
        return CliAction::ProbeApis { api, json: json_flag, allow_software };
    }
    if is_list_tests {
        let api = match api_sel {
            ApiSel::One(a) => Some(a),
            _ => None,
        };
        return CliAction::ListTests { api, suite };
    }
    if is_run_all {
        if json_flag && json_path.is_none() {
            eprintln!("gpu-bench: --json requires a file path when used with --run-all");
            return CliAction::Exit(2);
        }
        return CliAction::RunAll {
            api: api_sel,
            suite: suite.unwrap_or(Suite::Basic),
            seconds,
            warmup,
            timeout,
            json: json_path,
            json_dir,
            allow_software,
        };
    }
    if let Some(test) = single_test {
        if json_flag && json_path.is_none() {
            eprintln!("gpu-bench: --json requires a file path when used with --test");
            return CliAction::Exit(2);
        }
        return CliAction::RunSingle { api: api_sel, test, seconds, warmup, timeout, json: json_path, allow_software };
    }
    if let Some(secs) = stress_secs {
        if json_flag && json_path.is_none() {
            eprintln!("gpu-bench: --json requires a file path when used with --stress");
            return CliAction::Exit(2);
        }
        return CliAction::RunStress { api: api_sel, seconds: secs, timeout, json: json_path, allow_software };
    }

    CliAction::Ui { allow_software }
}

fn run_list_tests(api: Option<GraphicsApi>, suite: Option<Suite>) -> i32 {
    let show_basic = suite.is_none() || suite == Some(Suite::Basic);
    let show_full = suite.is_none() || suite == Some(Suite::Full);
    if show_basic {
        println!("BASIC SUITE (6 tests)");
        println!("{:<22} {:<10} {:<14} {:<10} name", "key", "unit", "ES2/ES3/VK1.0", "ref");
        for id in TestId::ALL {
            let s = id.spec();
            println!("{:<22} {:<10} {:<14} {:<10.1} {}", s.key, s.unit, "CORE", s.reference, s.en);
        }
        if show_full {
            println!();
        }
    }
    if show_full {
        println!("FULL SUITE ({} groups, {} tests)", score::FullGroup::ALL.len(), FullTestId::ALL.len());
        if let Some(a) = api {
            println!("{:<22} {:<4} {:<10} {:<10} {:<8} name", "key", "grp", a.label(), "unit", "tol");
            for id in FullTestId::ALL {
                let s = id.spec();
                println!(
                    "{:<22} {:<4} {:<10} {:<10} ±{:<7} {}",
                    s.key,
                    s.group.spec().code,
                    BenchTest::Full(id).mode_here(a).label(),
                    s.unit,
                    id.tolerance_for(a),
                    s.en
                );
            }
        } else {
            println!(
                "{:<22} {:<4} {:<7} {:<7} {:<7} {:<10} name",
                "key",
                "grp",
                GraphicsApi::Gles2.short_label(),
                GraphicsApi::Gles3.short_label(),
                GraphicsApi::Vulkan.short_label(),
                "unit"
            );
            for id in FullTestId::ALL {
                let s = id.spec();
                println!(
                    "{:<22} {:<4} {:<7} {:<7} {:<7} {:<10} {}",
                    s.key,
                    s.group.spec().code,
                    s.es2.label(),
                    s.es3.label(),
                    s.vk.label(),
                    s.unit,
                    s.en
                );
            }
        }
    }
    if api.is_none() || api == Some(GraphicsApi::Vulkan) {
        println!();
        println!(
            "note: {} targets {} (minimum driver API version: Vulkan {}.{}.0).",
            GraphicsApi::Vulkan.short_label(),
            api::VULKAN_TARGET_SPEC,
            api::VULKAN_MIN_API_MAJOR,
            api::VULKAN_MIN_API_MINOR
        );
    }
    0
}

/// Prints the ranking of the saved results, or of those in `paths` alone.
fn run_rank(api: ApiSel, suite: Option<Suite>, paths: &[PathBuf]) -> i32 {
    let mut results = Vec::new();
    for path in paths {
        match store::read_all(path) {
            Ok(found) => results.extend(found),
            Err(e) => {
                eprintln!("gpu-bench: {e}");
                return 1;
            }
        }
    }
    if paths.is_empty() {
        results = store::list();
        results.extend(store::references());
    }
    let mut printed = false;
    for api in
        GraphicsApi::ALL.into_iter().filter(|a| matches!(api, ApiSel::Auto | ApiSel::All) || api == ApiSel::One(*a))
    {
        for suite in [Suite::Basic, Suite::Full].into_iter().filter(|s| suite.is_none_or(|wanted| wanted == *s)) {
            let ranking = rank::rank(&results, api, suite, &[]);
            if !ranking.places.is_empty() {
                print!("{}{}", if printed { "\n" } else { "" }, rank::table(&ranking, &results, api, suite));
                printed = true;
            }
        }
    }
    if !printed {
        println!("no results of whole suites");
    }
    0
}

fn format_probe_line(a: &ApiAvailability) -> String {
    let detail = match &a.info {
        Some(i) => {
            let target = if i.api == GraphicsApi::Vulkan {
                format!("target {}", i.target_dialect_label())
            } else {
                i.target_dialect_label()
            };
            format!(
                "{} ({}) [{}]{}",
                i.driver_renderer,
                i.driver_version,
                target,
                if i.software_renderer { " [SOFTWARE]" } else { "" }
            )
        }
        None => a.reason.clone().unwrap_or_else(|| "unavailable".into()),
    };
    format!("{:<16} {:<12} {}", a.display_api_label(), a.status, detail)
}

fn run_probe_apis_cli(filter: Option<GraphicsApi>, json: bool, allow_software: bool) -> i32 {
    let all = worker::probe_all_apis(allow_software);
    let list: Vec<ApiAvailability> = all.into_iter().filter(|a| filter.is_none_or(|f| a.api == f)).collect();
    if json {
        println!("{}", serde_json::to_string_pretty(&list).unwrap_or_else(|_| "[]".into()));
    } else {
        println!("{:<16} {:<12} DRIVER / REASON", "API", "STATUS");
        for a in &list {
            println!("{}", format_probe_line(a));
        }
    }
    if let Some(f) = filter {
        if list.iter().any(|a| a.api == f && !a.available) {
            return 2;
        }
    }
    0
}

#[cfg(not(target_os = "emscripten"))]
fn resolve_cli_apis(sel: ApiSel, probed: &[ApiAvailability; 3]) -> Result<Vec<ApiAvailability>, i32> {
    match sel {
        ApiSel::One(a) => {
            let p = probed.iter().find(|x| x.api == a).cloned().unwrap();
            if !p.available {
                eprintln!("gpu-bench: {} is UNAVAILABLE: {}", a.label(), p.reason.as_deref().unwrap_or("unavailable"));
                return Err(2);
            }
            Ok(vec![p])
        }
        ApiSel::Auto => {
            for pref in [GraphicsApi::Gles3, GraphicsApi::Gles2, GraphicsApi::Vulkan] {
                if let Some(p) = probed.iter().find(|x| x.api == pref && x.available) {
                    return Ok(vec![p.clone()]);
                }
            }
            eprintln!(
                "gpu-bench: no hardware GPU API is available (pass --allow-software for CI/software rasterizers)"
            );
            for p in probed {
                eprintln!("  {:<12} {} — {}", p.api.label(), p.status, p.reason.as_deref().unwrap_or(""));
            }
            Err(2)
        }
        ApiSel::All => {
            let avail: Vec<ApiAvailability> = probed.iter().filter(|p| p.available).cloned().collect();
            for p in probed {
                if !p.available {
                    eprintln!(
                        "gpu-bench: skipping {} (UNAVAILABLE: {})",
                        p.api.label(),
                        p.reason.as_deref().unwrap_or("unavailable")
                    );
                }
            }
            if avail.is_empty() {
                eprintln!("gpu-bench: no hardware GPU API is available");
                return Err(2);
            }
            Ok(avail)
        }
    }
}

#[cfg(not(target_os = "emscripten"))]
fn run_headless_suite(
    avail: &ApiAvailability,
    suite: Suite,
    tests: &[BenchTest],
    seconds: f64,
    warmup: f64,
    timeout_override: Option<f64>,
    allow_software: bool,
) -> result::BenchResult {
    let device = device::collect_headless();
    let thermo = device::Thermo::start();
    let api = avail.api;
    let info = avail.info.clone().unwrap_or_else(|| ApiInfo { api, ..ApiInfo::default() });
    let mut res = result::BenchResult::new(device, api, suite, info);
    res.thermals.start_c = thermo.celsius();

    for &test in tests {
        if !test.mode_here(api).is_applicable() {
            res.tests.insert(test.key().into(), bench::unsupported_result(api, test));
            continue;
        }
        let to = timeout_override.unwrap_or_else(|| worker::default_timeout(test, seconds));
        let tr = match worker::WorkerHandle::spawn_test(api, test, seconds, warmup, to, allow_software, false) {
            Ok(h) => {
                let (w_info, r) = h.wait_test();
                if let Some(i) = w_info {
                    if !i.driver_renderer.is_empty() {
                        res.device.gl_vendor = i.driver_vendor.clone();
                        res.device.gl_renderer = i.driver_renderer.clone();
                        res.device.gl_version = i.driver_version.clone();
                        res.device.glsl_version = i.shader_version.clone();
                        res.device.software_renderer = i.software_renderer;
                        res.api_info = i;
                    }
                }
                r
            }
            Err(e) => result::TestResult {
                group: test.group_id().into(),
                status: TestStatus::Crash,
                mode: test.mode_here(api),
                unit: test.unit().into(),
                diagnostic: Some(result::Diagnostic {
                    kind: "signal".into(),
                    signal: None,
                    stage: Some("Load".into()),
                    message: e,
                    stderr_tail: Vec::new(),
                }),
                ..result::TestResult::default()
            },
        };
        if let Some(c) = thermo.celsius() {
            let pk = res.thermals.peak_c.get_or_insert(c);
            *pk = pk.max(c);
        }
        res.tests.insert(test.key().into(), tr);
    }

    res.finish();
    res
}

#[cfg(not(target_os = "emscripten"))]
fn run_headless_stress(
    avail: &ApiAvailability,
    seconds: f64,
    timeout_override: Option<f64>,
    allow_software: bool,
) -> result::BenchResult {
    let device = device::collect_headless();
    let thermo = device::Thermo::start();
    let api = avail.api;
    let info = avail.info.clone().unwrap_or_else(|| ApiInfo { api, ..ApiInfo::default() });
    let mut res = result::BenchResult::new(device, api, Suite::Basic, info);
    res.thermals.start_c = thermo.celsius();
    let to = timeout_override.unwrap_or(seconds + 30.0);
    let mut samples = Vec::new();
    match worker::WorkerHandle::spawn_stress(api, seconds, to, allow_software, false) {
        Ok(mut h) => {
            let outcome = loop {
                for (sec, fps) in h.take_stress_samples() {
                    let temp = thermo.celsius();
                    if let Some(c) = temp {
                        let pk = res.thermals.peak_c.get_or_insert(c);
                        *pk = pk.max(c);
                    }
                    samples.push((sec, fps, temp));
                }
                if let Some(out) = h.poll() {
                    for (sec, fps) in h.take_stress_samples() {
                        samples.push((sec, fps, thermo.celsius()));
                    }
                    break out;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            };
            if let worker::WorkerOutcome::StressDone { api_info, seconds: dur, error, .. } = outcome {
                if let Some(i) = api_info {
                    if !i.driver_renderer.is_empty() {
                        res.api_info = i;
                    }
                }
                let fps: Vec<f64> = samples.iter().map(|s| s.1).collect();
                let first = fps.first().copied().unwrap_or(0.0);
                let last = fps.last().copied().unwrap_or(0.0);
                res.stress = Some(result::StressStats {
                    seconds: dur,
                    first_fps: first,
                    last_fps: last,
                    min_fps: fps.iter().copied().fold(f64::INFINITY, f64::min).min(last),
                    retained: if first > 0.0 { last / first } else { 0.0 },
                    samples,
                });
                if let Some(err) = error {
                    res.tests.insert(
                        TestId::Scene.key().into(),
                        result::TestResult {
                            group: "basic".into(),
                            status: TestStatus::Crash,
                            mode: api::TestMode::Core,
                            unit: TestId::Scene.spec().unit.into(),
                            diagnostic: Some(result::Diagnostic {
                                kind: "signal".into(),
                                signal: None,
                                stage: Some("Measure".into()),
                                message: err,
                                stderr_tail: Vec::new(),
                            }),
                            ..result::TestResult::default()
                        },
                    );
                } else {
                    res.tests.insert(
                        TestId::Scene.key().into(),
                        result::TestResult {
                            group: "basic".into(),
                            status: TestStatus::Pass,
                            mode: api::TestMode::Core,
                            value: last,
                            unit: TestId::Scene.spec().unit.into(),
                            verified: true,
                            ..result::TestResult::default()
                        },
                    );
                }
            }
        }
        Err(e) => {
            res.tests.insert(
                TestId::Scene.key().into(),
                result::TestResult {
                    group: "basic".into(),
                    status: TestStatus::Crash,
                    mode: api::TestMode::Core,
                    unit: TestId::Scene.spec().unit.into(),
                    diagnostic: Some(result::Diagnostic {
                        kind: "signal".into(),
                        signal: None,
                        stage: Some("Load".into()),
                        message: e,
                        stderr_tail: Vec::new(),
                    }),
                    ..result::TestResult::default()
                },
            );
        }
    }
    res.finish();
    res
}

fn write_json_file(path: &std::path::Path, value: &impl serde::Serialize) -> Result<(), i32> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let json = serde_json::to_string_pretty(value).unwrap_or_default() + "\n";
    if let Err(e) = std::fs::write(path, json) {
        eprintln!("gpu-bench: {}: {e}", path.display());
        return Err(1);
    }
    Ok(())
}

fn env_size(name: &str) -> Option<(i32, i32)> {
    let v = std::env::var(name).ok()?;
    let (w, h) = v.split_once('x')?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

struct Capture {
    path: String,
    scene: String,
    frames: u32,
    scenery: Option<Box<dyn work::Workload>>,
}

struct Main {
    app: App,
    controls: input::Controls,
    painter: Painter,
    batch: Box<ffi::rlRenderBatch>,
    last: f64,
    capture: Option<Capture>,
    #[cfg_attr(not(target_os = "emscripten"), allow(dead_code))]
    reported: String,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let action = parse_cli(&args);

    let allow_software = match action {
        CliAction::Exit(code) => std::process::exit(code),
        #[cfg(not(target_os = "emscripten"))]
        CliAction::WorkerProbe { api, allow_software } => {
            std::process::exit(worker::run_probe_worker(api, allow_software));
        }
        #[cfg(not(target_os = "emscripten"))]
        CliAction::WorkerTest { api, test, seconds, warmup, allow_software, preview_fd } => {
            #[cfg(target_os = "macos")]
            mac::begin_activity();
            std::process::exit(worker::run_test_worker(api, test, seconds, warmup, allow_software, preview_fd));
        }
        #[cfg(not(target_os = "emscripten"))]
        CliAction::WorkerExtensions { api, skip, allow_software } => {
            std::process::exit(worker::run_extension_worker(api, skip, allow_software));
        }
        #[cfg(not(target_os = "emscripten"))]
        CliAction::WorkerStress { api, seconds, allow_software, preview_fd } => {
            #[cfg(target_os = "macos")]
            mac::begin_activity();
            std::process::exit(worker::run_stress_worker(api, seconds, allow_software, preview_fd));
        }
        CliAction::ProbeApis { api, json, allow_software } => {
            std::process::exit(run_probe_apis_cli(api, json, allow_software));
        }
        CliAction::ListTests { api, suite } => {
            std::process::exit(run_list_tests(api, suite));
        }
        CliAction::Rank { api, suite, paths } => {
            std::process::exit(run_rank(api, suite, &paths));
        }
        #[cfg(not(target_os = "emscripten"))]
        CliAction::RunAll { api, suite, seconds, warmup, timeout, json, json_dir, allow_software } => {
            #[cfg(target_os = "macos")]
            mac::begin_activity();
            let probed = worker::probe_all_apis(allow_software);
            let targets = match resolve_cli_apis(api, &probed) {
                Ok(t) => t,
                Err(code) => std::process::exit(code),
            };
            let tests = BenchTest::for_suite(suite);
            let secs = seconds.unwrap_or(if suite == Suite::Full { 2.0 } else { 5.0 });
            let warm = warmup.unwrap_or(if suite == Suite::Full { bench::FULL_WARMUP } else { bench::BASIC_WARMUP });
            let mut results = Vec::new();
            let mut worst_code = 0i32;
            for avail in &targets {
                let res = run_headless_suite(avail, suite, &tests, secs, warm, timeout, allow_software);
                let _ = store::save(&res);
                print!("{}", summary(&res));
                if let Some(dir) = &json_dir {
                    let path = dir.join(res.file_name());
                    if let Err(c) = write_json_file(&path, &res) {
                        worst_code = worst_code.max(c);
                    }
                }
                worst_code = worst_code.max(res.exit_code());
                results.push(res);
            }
            if let Some(path) = &json {
                let write_res = if results.len() == 1 {
                    write_json_file(path, &results[0])
                } else {
                    write_json_file(path, &results)
                };
                if let Err(c) = write_res {
                    worst_code = worst_code.max(c);
                }
            }
            std::process::exit(worst_code);
        }
        #[cfg(not(target_os = "emscripten"))]
        CliAction::RunSingle { api, test, seconds, warmup, timeout, json, allow_software } => {
            #[cfg(target_os = "macos")]
            mac::begin_activity();
            let probed = worker::probe_all_apis(allow_software);
            let targets = match resolve_cli_apis(api, &probed) {
                Ok(t) => t,
                Err(code) => std::process::exit(code),
            };
            let suite = test.suite();
            let secs = seconds.unwrap_or(if suite == Suite::Full { 2.0 } else { 5.0 });
            let warm = warmup.unwrap_or(if suite == Suite::Full { bench::FULL_WARMUP } else { bench::BASIC_WARMUP });
            let mut results = Vec::new();
            let mut worst_code = 0i32;
            for avail in &targets {
                if !test.mode_here(avail.api).is_applicable() {
                    eprintln!("gpu-bench: {} is N/A (UNSUPPORTED) on {}", test.key(), avail.display_api_label());
                    worst_code = worst_code.max(2);
                    continue;
                }
                let res = run_headless_suite(avail, suite, &[test], secs, warm, timeout, allow_software);
                let _ = store::save(&res);
                print!("{}", summary(&res));
                worst_code = worst_code.max(res.exit_code());
                results.push(res);
            }
            if let Some(path) = &json {
                if results.len() == 1 {
                    if let Err(c) = write_json_file(path, &results[0]) {
                        worst_code = worst_code.max(c);
                    }
                } else if !results.is_empty() {
                    if let Err(c) = write_json_file(path, &results) {
                        worst_code = worst_code.max(c);
                    }
                }
            }
            std::process::exit(worst_code);
        }
        #[cfg(not(target_os = "emscripten"))]
        CliAction::RunStress { api, seconds, timeout, json, allow_software } => {
            #[cfg(target_os = "macos")]
            mac::begin_activity();
            let probed = worker::probe_all_apis(allow_software);
            let targets = match resolve_cli_apis(api, &probed) {
                Ok(t) => t,
                Err(code) => std::process::exit(code),
            };
            let mut worst_code = 0i32;
            let mut results = Vec::new();
            for avail in &targets {
                let res = run_headless_stress(avail, seconds, timeout, allow_software);
                let _ = store::save(&res);
                print!("{}", summary(&res));
                worst_code = worst_code.max(res.exit_code());
                results.push(res);
            }
            if let Some(path) = &json {
                let write_res = if results.len() == 1 {
                    write_json_file(path, &results[0])
                } else {
                    write_json_file(path, &results)
                };
                if let Err(c) = write_res {
                    worst_code = worst_code.max(c);
                }
            }
            std::process::exit(worst_code);
        }
        #[cfg(target_os = "emscripten")]
        CliAction::RunAll { .. } | CliAction::RunSingle { .. } | CliAction::RunStress { .. } => false,
        CliAction::Ui { allow_software } => allow_software,
    };

    // Interactive UI Shell (or screenshot capture)
    let capture = std::env::var("GPU_BENCH_CAPTURE").ok().map(|path| Capture {
        path,
        scene: std::env::var("GPU_BENCH_SCENE").unwrap_or_else(|_| "home".into()),
        frames: 0,
        scenery: None,
    });
    let hidden = capture.is_some() || std::env::var("GPU_BENCH_HIDDEN").is_ok_and(|v| v == "1");
    let asked = env_size("GPU_BENCH_WINDOW");

    let batch = unsafe {
        ffi::SetTraceLogLevel(if KMS { ffi::TraceLogLevel::LOG_INFO } else { ffi::TraceLogLevel::LOG_ERROR } as i32);
        let mut flags = F::FLAG_VSYNC_HINT as u32;
        if !KMS && !WEB {
            flags |= F::FLAG_WINDOW_RESIZABLE as u32 | F::FLAG_WINDOW_HIGHDPI as u32;
            if hidden {
                flags |= F::FLAG_WINDOW_HIDDEN as u32;
                #[cfg(target_os = "macos")]
                {
                    unsafe extern "C" {
                        fn glfwInitHint(hint: i32, value: i32);
                    }
                    glfwInitHint(0x0005_1002, 0);
                }
            }
        }
        ffi::SetConfigFlags(flags);
        #[cfg(target_os = "emscripten")]
        let (w, h) = web::screen_pixels();
        #[cfg(not(target_os = "emscripten"))]
        let (w, h) = if KMS { (0, 0) } else { asked.unwrap_or((960, 720)) };
        ffi::InitWindow(w, h, c"GPU Bench · 显卡跑分".as_ptr());
        if !ffi::IsWindowReady() || ffi::rlGetShaderIdDefault() == 0 {
            eprintln!("gpu-bench: could not open the display");
            std::process::exit(1);
        }
        if KMS {
            ffi::SetTraceLogLevel(ffi::TraceLogLevel::LOG_ERROR as i32);
        }
        if !KMS && !WEB && asked.is_none() && !hidden {
            let m = ffi::GetCurrentMonitor();
            let (mw, mh) = (ffi::GetMonitorWidth(m), ffi::GetMonitorHeight(m));
            let k = ((mw as f32 * 0.8) / 960.0).min((mh as f32 * 0.8) / 720.0).clamp(0.5, 1.6);
            let (ww, wh) = ((960.0 * k) as i32, (720.0 * k) as i32);
            ffi::SetWindowSize(ww, wh);
            ffi::SetWindowPosition((mw - ww) / 2, ((mh - wh) / 2).max(30));
        }
        let mut batch = Box::new(rayui::paint::load_render_batch(24, 4096));
        ffi::rlSetRenderBatchActive(batch.as_mut());
        ffi::SetExitKey(0);
        if !WEB {
            let hz = ffi::GetMonitorRefreshRate(ffi::GetCurrentMonitor());
            ffi::SetTargetFPS(if (30..=360).contains(&hz) { hz } else { 60 });
            if !KMS {
                ffi::SetWindowMinSize(480, 360);
            }
        }
        batch
    };

    #[cfg(target_os = "macos")]
    mac::begin_activity();
    let device = device::collect();
    let apis = worker::probe_all_apis(allow_software || WEB);
    let now = unsafe { ffi::GetTime() };
    #[cfg_attr(not(target_os = "emscripten"), allow(unused_mut))]
    let mut app = App::new(device, apis, device::Thermo::start(), now, allow_software || WEB);
    #[cfg(target_os = "emscripten")]
    web::configure(&mut app);
    let fonts = Fonts::new([text::SEED]);
    let painter = Painter::new(fonts, Theme::default());
    let mut state =
        Main { app, controls: input::Controls::new(), painter, batch, last: now, capture, reported: String::new() };
    state.setup_capture();

    #[cfg(target_os = "emscripten")]
    web::run(state);
    #[cfg(not(target_os = "emscripten"))]
    {
        while state.frame() {}
        state.close();
        std::process::exit(0);
    }
}

impl Main {
    fn setup_capture(&mut self) {
        let Some(cap) = &mut self.capture else { return };
        let app = &mut self.app;
        app.api = std::env::var("GPU_BENCH_API").ok().and_then(|v| GraphicsApi::from_key(&v)).unwrap_or(app.api);
        let suite = std::env::var("GPU_BENCH_SUITE").ok().and_then(|v| Suite::from_key(&v)).unwrap_or(Suite::Full);
        let api = app.api;
        let allow_sw = app.allow_software;
        // What is selected: a menu entry, or a test of the result.
        let focus = std::env::var("GPU_BENCH_FOCUS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        match cap.scene.as_str() {
            "pick" => {
                app.pick = 2;
                app.go(Screen::Pick);
            }
            "run" => app.start(Plan::basic(api, 2.0, false, allow_sw)),
            "stress" => app.start(Plan::stress(api, 40.0, allow_sw)),
            "result" | "details" => {
                if let Some(s) = app.results.first() {
                    app.shown = Some(s.result.clone());
                }
                app.res_idx = focus;
                app.res_expand = cap.scene == "details";
                app.go(Screen::Result);
            }
            scene @ ("rank" | "compare" | "tests" | "features") => {
                app.open_rank(None);
                app.rank_by(suite);
                app.rank_at = focus.min(app.ranking.places.len().saturating_sub(1));
                if let Some((a, b)) = app.rank_pair().filter(|_| scene != "rank") {
                    app.open_compare(a, b, Screen::Rank);
                    app.cmp_view = match scene {
                        "tests" => CmpView::Tests,
                        "features" => CmpView::Features,
                        _ => CmpView::Summary,
                    };
                }
            }
            "cover" | "icon" => cap.scenery = work::create(TestId::Scene).ok(),
            _ => app.menu = focus,
        }
        app.since = -10.0;
    }

    fn capture_ready(&self) -> bool {
        let Some(cap) = &self.capture else { return false };
        if cap.frames < 6 {
            return false;
        }
        match cap.scene.as_str() {
            "run" => self.app.runner.as_ref().is_none_or(|r| {
                let at = std::env::var("GPU_BENCH_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
                r.at >= at && r.stage == Stage::Measure && r.live_value().is_some() && r.preview().is_some()
            }),
            "stress" => self.app.runner.as_ref().is_none_or(|r| r.chart.len() >= 4),
            _ => true,
        }
    }

    fn frame(&mut self) -> bool {
        let now = unsafe { ffi::GetTime() };
        let dt = ((now - self.last) as f32).clamp(0.0, 0.1);
        self.last = now;
        #[cfg(target_os = "emscripten")]
        web::fit_canvas();
        if let Some(cap) = &mut self.capture {
            cap.frames += 1;
        } else {
            self.controls.poll(dt, now);
            self.app.update(&self.controls, now);
        }
        self.app.now = now;
        if let Some(r) = self.app.runner.as_mut() {
            r.step(now);
        }
        self.painter.resize();
        self.painter.begin_frame();
        let native = self.app.runner.as_ref().is_some_and(|r| r.stage == Stage::Native);
        let ready = self.capture_ready();
        unsafe {
            ffi::BeginDrawing();
            if native {
                if let Some(r) = self.app.runner.as_mut() {
                    r.draw_native();
                }
                ui::native_overlay(&self.app, &mut self.painter);
            } else if let Some(cap) = self.capture.as_mut().filter(|c| c.scene == "cover" || c.scene == "icon") {
                ffi::ClearBackground(ui::BG);
                let icon = cap.scene == "icon";
                if let (Some(scenery), false) = (cap.scenery.as_mut(), icon) {
                    scenery.art(150);
                }
                art::draw(&mut self.painter, icon, self.app.lang);
            } else {
                ffi::ClearBackground(ui::BG);
                ui::draw(&self.app, &mut self.painter, &self.controls);
            }
            ffi::rlDrawRenderBatchActive();
            if ready {
                if let Some(cap) = &self.capture {
                    let image = ffi::LoadImageFromScreen();
                    if image.format == ffi::PixelFormat::PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 as i32
                        && !image.data.is_null()
                    {
                        let len = (image.width * image.height * 4) as usize;
                        let px = std::slice::from_raw_parts_mut(image.data as *mut u8, len);
                        px.iter_mut().skip(3).step_by(4).for_each(|a| *a = 255);
                    }
                    if let Ok(path) = std::ffi::CString::new(cap.path.as_str()) {
                        ffi::ExportImage(image, path.as_ptr());
                    }
                    ffi::UnloadImage(image);
                }
            }
            ffi::EndDrawing();
        }
        if ready {
            return false;
        }
        if let Some(r) = self.app.runner.as_mut() {
            r.after_frame(unsafe { ffi::GetTime() });
        }
        self.app.after_frame();
        #[cfg(target_os = "emscripten")]
        self.report();
        !self.app.quit && (WEB || !unsafe { ffi::WindowShouldClose() })
    }

    #[cfg(not(target_os = "emscripten"))]
    fn close(mut self) {
        self.app.runner = None;
        if let Some(cap) = &mut self.capture {
            cap.scenery = None;
        }
        drop(self.painter);
        unsafe {
            ffi::rlSetRenderBatchActive(std::ptr::null_mut());
            ffi::rlUnloadRenderBatch(*self.batch.as_mut());
            ffi::CloseWindow();
        }
    }

    #[cfg(target_os = "emscripten")]
    fn report(&mut self) {
        let shown = self.app.shown.as_ref();
        let state = format!(
            "{:?}|{}|{}|{}|{}",
            self.app.screen,
            self.app.own_results().count(),
            shown.map(|r| r.verified).unwrap_or(false),
            shown.and_then(|r| r.composite_now()).map(|c| format!("{c:.0}")).unwrap_or_default(),
            self.app.lang == text::Lang::Zh,
        );
        if state != self.reported {
            web::report(&state);
            self.reported = state;
        }
    }
}

/// Concise CLI summary printed after a headless run.
#[cfg_attr(target_os = "emscripten", allow(dead_code))]
fn summary(r: &result::BenchResult) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "gpu-bench {VERSION} [{} · {}] on {} · {} ({})",
        r.api_display_label(),
        r.suite.key().to_uppercase(),
        r.device.short(),
        r.device.platform_label(),
        r.driver_renderer()
    );
    let _ = writeln!(out, "  API: {}", r.api_detail_label());
    let tests = BenchTest::for_suite(r.suite);
    for bt in tests {
        let Some(t) = r.test_any(bt) else { continue };
        match t.status {
            TestStatus::Pass => {
                let _ = writeln!(
                    out,
                    "  {:<22} {:>10} {:<11} score {:>7.0}  PASS ({})",
                    bt.key(),
                    score::format_value(t.value),
                    bt.unit(),
                    score::score_test(bt, t.value),
                    t.route_label()
                );
            }
            TestStatus::Unsupported => {
                let _ = writeln!(out, "  {:<22} {:>10} {:<11} {:>13}  N/A", bt.key(), "—", "", "");
            }
            other => {
                let diag = t.short_diagnostic().unwrap_or_default();
                let _ = writeln!(out, "  {:<22} {:<10}  {}", bt.key(), other.as_str(), diag);
            }
        }
        if let Some(c) = &t.commands {
            let _ = writeln!(out, "  {:<22} {} of {}", "  working commands", c.ratio_str(), c.version);
            for p in c.problems() {
                let _ = writeln!(out, "    {:<32} {}", p.name, p.why);
            }
        }
        if let Some(f) = &t.features {
            let _ = writeln!(out, "  {:<22} {}", "  the driver offers", f.summary());
        }
        if let Some(e) = &t.extensions {
            let _ = writeln!(out, "  {:<22} {}", "  extensions in use", e.summary());
            for p in e.problems() {
                let _ = writeln!(out, "    {:<44} {}", p.name, p.why);
            }
            if !e.absent.is_empty() {
                let _ = writeln!(out, "    not there: {}", e.absent.join(", "));
            }
        }
        if let Some(n) = &t.native {
            let _ = writeln!(
                out,
                "  {:<22} {:.1} FPS avg, {:.1} 1% low, {:.1} ms p99 at {}x{}",
                "  native", n.avg_fps, n.low1_fps, n.p99_ms, n.resolution[0], n.resolution[1]
            );
        }
    }
    if let Some(s) = &r.stress {
        let _ = writeln!(
            out,
            "  stress {:.0} s: {:.1} → {:.1} FPS ({:.0}% kept)",
            s.seconds,
            s.first_fps,
            s.last_fps,
            s.retained * 100.0
        );
    }
    let _ = writeln!(
        out,
        "  coverage {} (PASS {} / FAIL {} / CRASH {} / TIMEOUT {} / N/A {})",
        r.coverage.ratio_str(),
        r.coverage.passed,
        r.coverage.failed,
        r.coverage.crashed,
        r.coverage.timed_out,
        r.coverage.unsupported
    );
    match (r.composite_now(), r.partial_composite_now()) {
        (Some(c), _) => {
            let _ = writeln!(out, "  composite {c:.0}");
        }
        (None, Some(pc)) => {
            let _ = writeln!(out, "  composite - (partial avg {pc:.0}, unofficial)");
        }
        (None, None) if r.stress.is_none() => {
            let _ = writeln!(out, "  composite - (requires all applicable tests PASS)");
        }
        _ => {}
    }
    out
}

#[cfg(target_os = "macos")]
mod mac {
    use std::ffi::{c_char, c_void};

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    pub fn begin_activity() {
        type Send0 = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
        type SendStr = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> *mut c_void;
        type SendActivity = unsafe extern "C" fn(*mut c_void, *mut c_void, u64, *mut c_void) -> *mut c_void;
        const OPTIONS: u64 = 0x00FF_FFFF | 0xFF_0000_0000;
        unsafe {
            let raw = objc_msgSend as unsafe extern "C" fn();
            let send0: Send0 = std::mem::transmute(raw);
            let send_str: SendStr = std::mem::transmute(raw);
            let send_activity: SendActivity = std::mem::transmute(raw);
            let info = send0(objc_getClass(c"NSProcessInfo".as_ptr()), sel_registerName(c"processInfo".as_ptr()));
            let reason = send_str(
                objc_getClass(c"NSString".as_ptr()),
                sel_registerName(c"stringWithUTF8String:".as_ptr()),
                c"GPU benchmark".as_ptr(),
            );
            if info.is_null() || reason.is_null() {
                return;
            }
            let activity =
                send_activity(info, sel_registerName(c"beginActivityWithOptions:reason:".as_ptr()), OPTIONS, reason);
            if !activity.is_null() {
                send0(activity, sel_registerName(c"retain".as_ptr()));
            }
        }
    }
}

/// Store art drawn with the app's own scene.
mod art {
    use crate::text::Lang;
    use raylib_sys::Color;
    use rayui::paint::Painter;
    use rayui::platform::fonts::Weight;

    const fn rgb(hex: u32) -> Color {
        Color { r: (hex >> 16) as u8, g: (hex >> 8) as u8, b: hex as u8, a: 255 }
    }

    pub fn draw(p: &mut Painter, icon: bool, lang: Lang) {
        let (w, h) = (p.w, p.h);
        let lime = rgb(0xa3e635);
        if icon {
            p.gradient_v(0.0, 0.0, w, h, rgb(0x1a2533), rgb(0x0b0f14));
            let step = w / 12.0;
            for k in 1..12 {
                let t = k as f32 * step;
                p.rect(t, 0.0, 2.0, h, 0.0, Color { r: 38, g: 52, b: 71, a: 120 });
                p.rect(0.0, t, w, 2.0, 0.0, Color { r: 38, g: 52, b: 71, a: 120 });
            }
            let s = w.min(h);
            let (cx, cy) = (w / 2.0, h / 2.0);
            let chip = s * 0.56;
            for k in 0..5 {
                let t = (k as f32 + 0.5) / 5.0 * chip - chip / 2.0;
                for (dx, dy, pw, ph) in [
                    (t - s * 0.02, -chip / 2.0 - s * 0.09, s * 0.04, s * 0.09),
                    (t - s * 0.02, chip / 2.0, s * 0.04, s * 0.09),
                    (-chip / 2.0 - s * 0.09, t - s * 0.02, s * 0.09, s * 0.04),
                    (chip / 2.0, t - s * 0.02, s * 0.09, s * 0.04),
                ] {
                    p.rect(cx + dx, cy + dy, pw, ph, s * 0.01, rgb(0x93a3b8));
                }
            }
            p.rect(cx - chip / 2.0, cy - chip / 2.0, chip, chip, s * 0.06, rgb(0x141c27));
            p.outline(cx - chip / 2.0, cy - chip / 2.0, chip, chip, s * 0.06, s * 0.018, rgb(0x3a4d66));
            let bw = chip * 0.18;
            for (k, (height, color)) in [(0.34, rgb(0x22d3ee)), (0.56, lime), (0.78, lime)].into_iter().enumerate() {
                let x = cx - chip * 0.33 + k as f32 * (bw + chip * 0.07);
                let bh = chip * height * 0.8;
                p.rect(x, cy + chip * 0.36 - bh, bw, bh, bw * 0.2, color);
            }
            return;
        }
        p.gradient_v(
            0.0,
            h * 0.45,
            w,
            h * 0.55,
            Color { r: 11, g: 15, b: 20, a: 0 },
            Color { r: 11, g: 15, b: 20, a: 240 },
        );
        let x = w * 0.06;
        p.rect(x, h * 0.62, 12.0, 118.0, 4.0, lime);
        let (title, sub) = match lang {
            Lang::Zh => ("显卡跑分", "GPU BENCH"),
            Lang::En => ("GPU Bench", "显卡跑分"),
        };
        let tw = p.text(title, x + 34.0, h * 0.6, 96.0, Weight::Display, rgb(0xe6edf6));
        p.text(sub, x + 52.0 + tw, h * 0.6 + 52.0, 34.0, Weight::Bold, lime);
        p.text(
            &format!("GLES 2.0 · GLES 3.0 · Vulkan 1.0 · Basic 6 + Full {}", crate::score::FullTestId::ALL.len()),
            x + 36.0,
            h * 0.6 + 122.0,
            26.0,
            Weight::Regular,
            rgb(0x93a3b8),
        );
    }
}

#[cfg(target_os = "emscripten")]
mod web {
    use super::{App, Main};
    use raylib_sys as ffi;
    use std::ffi::{c_char, c_int, c_void, CString};

    unsafe extern "C" {
        fn emscripten_set_main_loop_arg(f: extern "C" fn(*mut c_void), arg: *mut c_void, fps: c_int, infinite: c_int);
        fn emscripten_cancel_main_loop();
        fn emscripten_run_script(script: *const c_char);
        fn emscripten_run_script_int(script: *const c_char) -> c_int;
        fn gb_screen_pixels(axis: c_int) -> c_int;
    }

    pub fn screen_pixels() -> (i32, i32) {
        unsafe { (gb_screen_pixels(0).max(1), gb_screen_pixels(1).max(1)) }
    }

    pub fn fit_canvas() {
        let (w, h) = screen_pixels();
        unsafe {
            if (w, h) != (ffi::GetScreenWidth(), ffi::GetScreenHeight()) {
                ffi::SetWindowSize(w, h);
            }
        }
    }

    pub fn configure(app: &mut App) {
        let secs = unsafe { emscripten_run_script_int(c"(globalThis.gbTestSeconds | 0)".as_ptr()) };
        if secs > 0 {
            app.seconds = secs as f64;
            app.full_seconds = secs as f64;
            app.stress_seconds = (secs * 6) as f64;
        }
    }

    pub fn report(state: &str) {
        let script = format!("globalThis.gbScreen?.({state:?})");
        if let Ok(s) = CString::new(script) {
            unsafe { emscripten_run_script(s.as_ptr()) };
        }
    }

    extern "C" fn frame(arg: *mut c_void) {
        let state = unsafe { &mut *(arg as *mut Main) };
        if !state.frame() {
            state.app.quit = false;
            if state.capture.is_some() {
                unsafe { emscripten_cancel_main_loop() };
            }
        }
    }

    pub fn run(state: Main) -> ! {
        let arg = Box::into_raw(Box::new(state));
        unsafe { emscripten_set_main_loop_arg(frame, arg.cast(), 0, 1) };
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::result::{BenchResult, DeviceInfo};

    #[test]
    fn summary_and_probe_line_show_vulkan_versions() {
        let dev = DeviceInfo {
            platform: "gizlet-os".into(),
            model: "R36MAX2 (1024x768)".into(),
            os: "Gizlet OS vfactory".into(),
            ..DeviceInfo::default()
        };
        let g31_info = ApiInfo {
            api: GraphicsApi::Vulkan,
            dialect: "spirv-1.0".into(),
            api_version: Some("1.0.0".into()),
            driver_vendor: "ARM".into(),
            driver_renderer: "Mali-G31 (Gizlet G31)".into(),
            driver_version: "Vulkan 1.0.0 (drv 0x0)".into(),
            shader_version: "SPIR-V 1.0".into(),
            software_renderer: false,
        };
        let g31 = BenchResult::new(dev.clone(), GraphicsApi::Vulkan, Suite::Basic, g31_info);
        let s = summary(&g31);
        assert!(s.contains("[Vulkan 1.0.0 · BASIC]"), "{s}");
        assert!(s.contains("API: Vulkan 1.0.0 (target Vulkan 1.0 / SPIR-V 1.0)"), "{s}");

        let panvk_legacy = ApiInfo {
            api: GraphicsApi::Vulkan,
            dialect: "spirv-1.0".into(),
            api_version: None,
            driver_vendor: "ARM".into(),
            driver_renderer: "Mali-G31 MC1".into(),
            driver_version: "Vulkan 1.0.354 (drv 0x6802008)".into(),
            shader_version: "SPIR-V 1.0".into(),
            software_renderer: false,
        };
        let panvk = BenchResult::new(dev, GraphicsApi::Vulkan, Suite::Basic, panvk_legacy);
        let sp = summary(&panvk);
        assert!(sp.contains("[Vulkan 1.0.354 · BASIC]"), "{sp}");
        assert!(sp.contains("API: Vulkan 1.0.354 (target Vulkan 1.0 / SPIR-V 1.0)"), "{sp}");

        let vk13_probe = ApiAvailability::ok(ApiInfo {
            api: GraphicsApi::Vulkan,
            dialect: "spirv-1.0".into(),
            api_version: Some("1.3.290".into()),
            driver_renderer: "Radeon RX".into(),
            driver_version: "Vulkan 1.3.290 (drv 0x1)".into(),
            shader_version: "SPIR-V 1.0".into(),
            ..ApiInfo::default()
        });
        let pl = format_probe_line(&vk13_probe);
        assert!(pl.starts_with("Vulkan 1.3.290"), "{pl}");
        assert!(pl.contains("[target Vulkan 1.0 / SPIR-V 1.0]"), "{pl}");

        let unavail = ApiAvailability::unavailable(GraphicsApi::Vulkan, "loader missing", "缺失");
        let pu = format_probe_line(&unavail);
        assert!(pu.starts_with("Vulkan 1.0"), "{pu}");
        assert!(pu.contains("UNAVAILABLE"), "{pu}");
    }
}
