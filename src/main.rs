//! Gizlet GPU Bench · 显卡跑分: a deterministic OpenGL ES GPU benchmark for
//! Gizlet OS handhelds, macOS, Windows and the web.
//!
//! Command line (the window still opens: the tests need the GPU):
//!
//! ```text
//! gpu-bench                                    the menu
//! gpu-bench --run-all [--seconds S] [--no-native] [--json PATH]
//! gpu-bench --test KEY [--seconds S] [--json PATH]
//! gpu-bench --stress [SECONDS] [--json PATH]
//! gpu-bench --compare A.json B.json            no window
//! gpu-bench --list                             saved results, no window
//! gpu-bench --version
//! ```
//!
//! Environment: `GIZLET_SAVE_DIR`, `GIZLET_LANG`, `GIZLET_INPUT_CONFIG` and
//! `GIZLET_SWAP_AB` as set by the Launchers; `GPU_BENCH_WINDOW=WxH` for the
//! desktop window; `GPU_BENCH_HIDDEN=1` to keep the desktop window hidden;
//! `GPU_BENCH_CAPTURE=FILE.png` with `GPU_BENCH_SCENE` (`home`, `pick`, `run`,
//! `stress`, `result`, `compare`, `cover`, `icon`) to save a picture of a screen.

mod app;
mod bench;
mod device;
mod gl;
mod input;
mod mesh;
mod result;
mod score;
mod store;
mod text;
mod ui;
mod work;

use app::{App, Screen};
use bench::{Plan, Stage};
use raylib_sys::{self as ffi, ConfigFlags as F};
use rayui::paint::Painter;
use rayui::platform::fonts::Fonts;
use rayui::theme::Theme;
use score::TestId;
use std::path::PathBuf;

pub const VERSION: &str = match option_env!("GIZLET_APP_VERSION") {
    Some(v) => v,
    None => env!("CARGO_PKG_VERSION"),
};
const KMS: bool = cfg!(feature = "gizlet-os");
const WEB: bool = cfg!(target_os = "emscripten");

const USAGE: &str =
    "usage: gpu-bench [--run-all | --test KEY | --stress [SECONDS]] [--seconds S] [--no-native] [--json PATH]
       gpu-bench --compare A.json B.json | --list | --version
tests: fillrate, shader_alu, geom_3d, batch_2d, tex_bw, combined_scene";

struct Cli {
    plan: Plan,
    json: Option<PathBuf>,
}

enum Command {
    Run(Option<Cli>),
    Exit(i32),
}

fn parse(args: &[String]) -> Command {
    let mut seconds = None;
    let mut json = None;
    let mut native = true;
    let mut mode = None;
    let mut i = 0;
    let next = |i: &mut usize| {
        *i += 1;
        args.get(*i).cloned()
    };
    while i < args.len() {
        match args[i].as_str() {
            "--version" | "-V" => {
                println!("gpu-bench {VERSION}");
                return Command::Exit(0);
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return Command::Exit(0);
            }
            "--list" => {
                for s in store::list() {
                    let r = &s.result;
                    let comp = r.composite_now().map(|c| format!("{c:.0}")).unwrap_or_else(|| "-".into());
                    println!(
                        "{}  {:>7}  {} · {}  {}",
                        r.ran_at,
                        comp,
                        r.device.short(),
                        r.device.platform_label(),
                        s.source
                    );
                }
                return Command::Exit(0);
            }
            "--compare" => {
                let (Some(a), Some(b)) = (next(&mut i), next(&mut i)) else {
                    eprintln!("{USAGE}");
                    return Command::Exit(2);
                };
                let read = |p: &str| {
                    store::read(std::path::Path::new(p)).ok_or_else(|| format!("{p}: not a gpu-bench result"))
                };
                return match (read(&a), read(&b)) {
                    (Ok(a), Ok(b)) => {
                        print!("{}", result::compare_table(&a, &b));
                        Command::Exit(0)
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        eprintln!("gpu-bench: {e}");
                        Command::Exit(1)
                    }
                };
            }
            "--run-all" => mode = Some(None),
            "--test" => match next(&mut i).as_deref().and_then(TestId::from_key) {
                Some(id) => mode = Some(Some(Plan::single(id, 5.0, true))),
                None => {
                    eprintln!("gpu-bench: --test needs one of fillrate, shader_alu, geom_3d, batch_2d, tex_bw, combined_scene");
                    return Command::Exit(2);
                }
            },
            "--stress" => {
                let secs = args.get(i + 1).and_then(|v| v.parse::<f64>().ok());
                if secs.is_some() {
                    i += 1;
                }
                mode = Some(Some(Plan::stress(secs.unwrap_or(180.0).max(10.0))));
            }
            "--seconds" => match next(&mut i).and_then(|v| v.parse::<f64>().ok()) {
                Some(s) if s > 0.0 => seconds = Some(s),
                _ => {
                    eprintln!("gpu-bench: --seconds needs a positive number");
                    return Command::Exit(2);
                }
            },
            "--json" => match next(&mut i) {
                Some(p) => json = Some(PathBuf::from(p)),
                None => {
                    eprintln!("{USAGE}");
                    return Command::Exit(2);
                }
            },
            "--no-native" => native = false,
            other => {
                eprintln!("gpu-bench: unknown argument {other}\n{USAGE}");
                return Command::Exit(2);
            }
        }
        i += 1;
    }
    let Some(mode) = mode else {
        return Command::Run(None);
    };
    let mut plan = mode.unwrap_or_else(|| Plan::all(5.0, native));
    if let Some(s) = seconds {
        if !plan.stress {
            plan.seconds = s;
        }
    }
    if !native {
        plan.native_seconds = 0.0;
    }
    Command::Run(Some(Cli { plan, json }))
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
    cli: Option<Cli>,
    capture: Option<Capture>,
    #[cfg_attr(not(target_os = "emscripten"), allow(dead_code))]
    reported: String,
    exit_code: i32,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cli = match parse(&args) {
        Command::Exit(code) => std::process::exit(code),
        Command::Run(cli) => cli,
    };
    let capture = std::env::var("GPU_BENCH_CAPTURE").ok().map(|path| Capture {
        path,
        scene: std::env::var("GPU_BENCH_SCENE").unwrap_or_else(|_| "home".into()),
        frames: 0,
        scenery: None,
    });
    let hidden =
        capture.is_some() || std::env::var("GPU_BENCH_HIDDEN").is_ok_and(|v| v == "1") || (cli.is_some() && !KMS);
    let mut cli = cli;
    if hidden && !KMS && !WEB {
        // A hidden window shows nothing, so frames at its resolution mean nothing.
        if let Some(cli) = &mut cli {
            cli.plan.native_seconds = 0.0;
        }
    }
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
                    // GLFW_COCOA_MENUBAR off: no Dock icon, never frontmost.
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
        // The same multi-buffered 2D batch on every platform, as Gizlet OS
        // uses, so the 2D test measures the same submission pattern.
        let mut batch = Box::new(ffi::rlLoadRenderBatch(24, 4096));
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
    let now = unsafe { ffi::GetTime() };
    let mut app = App::new(device, device::Thermo::start(), now);
    #[cfg(target_os = "emscripten")]
    web::configure(&mut app);
    let fonts = Fonts::new([text::SEED]);
    let painter = Painter::new(fonts, Theme::default());
    if let Some(cli) = &cli {
        app.start(cli.plan.clone());
    }
    let mut state = Main {
        app,
        controls: input::Controls::new(),
        painter,
        batch,
        last: now,
        cli,
        capture,
        reported: String::new(),
        exit_code: 0,
    };
    state.setup_capture();

    #[cfg(target_os = "emscripten")]
    web::run(state);
    #[cfg(not(target_os = "emscripten"))]
    {
        while state.frame() {}
        let code = state.exit_code;
        state.close();
        std::process::exit(code);
    }
}

impl Main {
    fn setup_capture(&mut self) {
        let Some(cap) = &mut self.capture else { return };
        let app = &mut self.app;
        match cap.scene.as_str() {
            "pick" => {
                app.pick = 2;
                app.go(Screen::Pick);
            }
            "run" => app.start(Plan::all(2.0, false)),
            "stress" => app.start(Plan::stress(40.0)),
            "result" => {
                if let Some(s) = app.results.first() {
                    app.shown = Some(s.result.clone());
                }
                app.go(Screen::Result);
            }
            "compare" => app.open_compare(None),
            "cover" | "icon" => cap.scenery = work::create(TestId::Scene).ok(),
            _ => app.menu = std::env::var("GPU_BENCH_FOCUS").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        }
        app.since = -10.0;
    }

    /// Whether the capture is ready to be taken this frame.
    fn capture_ready(&self) -> bool {
        let Some(cap) = &self.capture else { return false };
        if cap.frames < 6 {
            return false;
        }
        match cap.scene.as_str() {
            "run" => self.app.runner.as_ref().is_some_and(|r| {
                let at = std::env::var("GPU_BENCH_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
                r.at >= at && r.stage == Stage::Measure && r.live_value().is_some()
            }),
            "stress" => self.app.runner.as_ref().is_some_and(|r| r.chart.len() >= 4),
            _ => true,
        }
    }

    /// One frame; false once the app should close.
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
                    // Blending leaves partial alpha in the framebuffer; pictures are opaque.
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
        if let (Some(cli), Some(done)) = (&self.cli, self.app.finished.take()) {
            print!("{}", summary(&done));
            if let Some(path) = &cli.json {
                let json = serde_json::to_string_pretty(&done).unwrap_or_default() + "\n";
                if let Err(e) = std::fs::write(path, json) {
                    eprintln!("gpu-bench: {}: {e}", path.display());
                    self.exit_code = 1;
                }
            }
            if !done.verified {
                self.exit_code = self.exit_code.max(3);
            }
            return false;
        }
        // In a browser raylib's WindowShouldClose sleeps, which needs Asyncify; a page never closes itself.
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
            self.app.results.len(),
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

/// The text the command line prints after a run.
fn summary(r: &result::BenchResult) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "gpu-bench {VERSION} on {} · {} ({})",
        r.device.short(),
        r.device.platform_label(),
        r.device.gl_renderer
    );
    for id in TestId::ALL {
        if let Some(t) = r.test(id) {
            let _ = writeln!(
                out,
                "  {:<15} {:>10} {:<10} score {:>7.0}  {}",
                id.key(),
                score::format_value(t.value),
                id.spec().unit,
                if t.verified { score::score(id, t.value) } else { 0.0 },
                if t.verified { "verified" } else { "CHECK FAILED" }
            );
            if let Some(n) = &t.native {
                let _ = writeln!(
                    out,
                    "  {:<15} {:.1} FPS avg, {:.1} 1% low, {:.1} ms p99 at {}x{}",
                    "  native", n.avg_fps, n.low1_fps, n.p99_ms, n.resolution[0], n.resolution[1]
                );
            }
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
    match r.composite_now() {
        Some(c) => {
            let _ = writeln!(out, "  composite {c:.0}");
        }
        None if r.stress.is_none() => {
            let _ = writeln!(out, "  composite - (needs all six tests verified)");
        }
        None => {}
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

    /// Tells macOS that a timed, user-started activity is running, so App
    /// Nap and background scheduling do not slow the benchmark down when its
    /// window is hidden or behind others.
    pub fn begin_activity() {
        type Send0 = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
        type SendStr = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> *mut c_void;
        type SendActivity = unsafe extern "C" fn(*mut c_void, *mut c_void, u64, *mut c_void) -> *mut c_void;
        // NSActivityUserInitiated | NSActivityLatencyCritical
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
            // Kept for the life of the process.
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
            // A chip with three rising bars on a dark gradient with a faint grid, full bleed.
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
        // Cover: the scene with the name on a dark band.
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
            "Fill · ALU · 3D · 2D · Texture · Scene",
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

    /// Follows the page's canvas size.
    pub fn fit_canvas() {
        let (w, h) = screen_pixels();
        unsafe {
            if (w, h) != (ffi::GetScreenWidth(), ffi::GetScreenHeight()) {
                ffi::SetWindowSize(w, h);
            }
        }
    }

    /// Shorter tests when the page asks (`globalThis.gbTestSeconds`), for its own checks.
    pub fn configure(app: &mut App) {
        let secs = unsafe { emscripten_run_script_int(c"(globalThis.gbTestSeconds | 0)".as_ptr()) };
        if secs > 0 {
            app.seconds = secs as f64;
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
