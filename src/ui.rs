//! The screens, drawn with rayui's painter in logical units: the screen's
//! short side is 720 units and its long side at least 960, so one layout
//! fits 640×480, 1024×768 and any desktop window.

use crate::app::{App, Screen, MENU};
use crate::bench::{Runner, Stage};
use crate::input::{Button, Controls};
use crate::result::{short_renderer, short_time, BenchResult, TestResult};
use crate::score::{self, TestId};
use crate::store;
use crate::text::Lang;
use raylib_sys::{self as ffi, Color};
use rayui::paint::Painter;
use rayui::platform::fonts::Weight;

const M: f32 = 40.0;
const TOP: f32 = 112.0;

const fn rgb(hex: u32) -> Color {
    Color { r: (hex >> 16) as u8, g: (hex >> 8) as u8, b: hex as u8, a: 255 }
}

pub const BG: Color = rgb(0x0b0f14);
const BG2: Color = rgb(0x131c27);
const PANEL: Color = rgb(0x141c27);
const PANEL_HI: Color = rgb(0x1c2836);
const LINE: Color = rgb(0x263447);
const LINE_HI: Color = rgb(0x3a4d66);
const TEXT: Color = rgb(0xe6edf6);
const MUTED: Color = rgb(0x93a3b8);
const FAINT: Color = rgb(0x5e6e83);
const LIME: Color = rgb(0xa3e635);
const CYAN: Color = rgb(0x22d3ee);
const AMBER: Color = rgb(0xf59e0b);
const CORAL: Color = rgb(0xfb7185);
const INK: Color = rgb(0x0b1405);

fn alpha(c: Color, a: f32) -> Color {
    Color { a: (c.a as f32 * a.clamp(0.0, 1.0)) as u8, ..c }
}

fn ease(t: f32) -> f32 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

fn tr(lang: Lang, zh: String, en: String) -> String {
    match lang {
        Lang::Zh => zh,
        Lang::En => en,
    }
}

fn name(lang: Lang, id: TestId) -> &'static str {
    lang.pick(id.spec().zh, id.spec().en)
}

pub fn draw(app: &App, p: &mut Painter, c: &Controls) {
    let (w, h) = (p.w, p.h);
    p.gradient_v(0.0, 0.0, w, h, BG2, BG);
    let grid = alpha(LINE, 0.28);
    let mut x = 0.0;
    while x < w {
        p.rect(x, 0.0, 1.0, h, 0.0, grid);
        x += 60.0;
    }
    let mut y = 0.0;
    while y < h {
        p.rect(0.0, y, w, 1.0, 0.0, grid);
        y += 60.0;
    }
    let title = match app.screen {
        Screen::Home => app.lang.pick("显卡跑分", "GPU Bench"),
        Screen::Pick => app.lang.pick("单项测试", "Single test"),
        Screen::Run if app.runner.as_ref().is_some_and(|r| r.plan.stress) => {
            app.lang.pick("热稳定性压测", "Thermal stress")
        }
        Screen::Run => app.lang.pick("正在跑分", "Running"),
        Screen::Result => app.lang.pick("成绩", "Result"),
        Screen::Compare => app.lang.pick("成绩对比", "Compare"),
    };
    header(p, app, title);
    p.opacity = ease(((app.now - app.since) / 0.2) as f32);
    let hints = match app.screen {
        Screen::Home => home(app, p, c),
        Screen::Pick => pick(app, p, c),
        Screen::Run => run(app, p, c),
        Screen::Result => result(app, p, c),
        Screen::Compare => compare(app, p, c),
    };
    p.opacity = 1.0;
    footer(p, &hints);
}

fn header(p: &mut Painter, app: &App, title: &str) {
    let w = p.w;
    p.rect(M, 30.0, 8.0, 36.0, 3.0, LIME);
    let x = M + 22.0;
    let tw = p.text(title, x, 24.0, 36.0, Weight::Display, TEXT);
    if title != app.lang.pick("显卡跑分", "GPU Bench") || app.lang == Lang::Zh {
        p.text("GPU BENCH", x + tw + 16.0, 40.0, 17.0, Weight::Bold, LIME);
    }
    let renderer = short_renderer(&app.device.gl_renderer);
    let short = app.device.short();
    let chip = if short.contains(renderer.as_str()) { short } else { format!("{short} · {renderer}") };
    let chip = p.fit(&chip, (w * 0.42).min(520.0), 18.0, Weight::Regular);
    let cw = p.measure(&chip, 18.0, Weight::Regular) + 30.0;
    p.rect(w - M - cw, 28.0, cw, 38.0, 19.0, PANEL);
    p.outline(w - M - cw, 28.0, cw, 38.0, 19.0, 1.5, LINE);
    p.text_mid(&chip, w - M - cw + 15.0, 47.0, 18.0, Weight::Regular, MUTED);
    p.rect(M, 90.0, w - 2.0 * M, 1.5, 0.0, LINE);
}

type Hints = Vec<(String, String)>;

fn footer(p: &mut Painter, hints: &Hints) {
    let y = p.h - 38.0;
    p.rect(M, p.h - 72.0, p.w - 2.0 * M, 1.5, 0.0, LINE);
    let mut x = M;
    for (key, label) in hints {
        x += keycap(p, x, y, key) + 10.0;
        x += p.text_mid(label, x, y, 19.0, Weight::Regular, MUTED) + 28.0;
    }
}

fn keycap(p: &mut Painter, x: f32, cy: f32, key: &str) -> f32 {
    let w = (p.measure(key, 16.0, Weight::Bold) + 18.0).max(32.0);
    p.rect(x, cy - 15.0, w, 30.0, 7.0, PANEL_HI);
    p.outline(x, cy - 15.0, w, 30.0, 7.0, 1.5, LINE_HI);
    p.text_center(key, x + w / 2.0, cy, 16.0, Weight::Bold, TEXT);
    w
}

fn hint(c: &Controls, b: Button, label: &str) -> (String, String) {
    let key = match b {
        Button::Up | Button::Down => "↑↓",
        Button::Left | Button::Right => "←→",
        other => c.label(other),
    };
    (key.to_string(), label.to_string())
}

fn card(p: &mut Painter, x: f32, y: f32, w: f32, h: f32) {
    p.rect(x, y, w, h, 16.0, PANEL);
    p.outline(x, y, w, h, 16.0, 1.5, LINE);
}

fn focus_card(p: &mut Painter, x: f32, y: f32, w: f32, h: f32, color: Color) {
    p.shadow(x, y, w, h, 16.0, 14.0, 0.5);
    p.rect(x, y, w, h, 16.0, PANEL_HI);
    p.outline(x, y, w, h, 16.0, 2.5, color);
}

fn check_mark(p: &mut Painter, cx: f32, cy: f32, r: f32, color: Color) {
    p.circle(cx, cy, r, color);
    p.line(cx - r * 0.45, cy + r * 0.02, cx - r * 0.1, cy + r * 0.38, r * 0.22, INK);
    p.line(cx - r * 0.1, cy + r * 0.38, cx + r * 0.5, cy - r * 0.35, r * 0.22, INK);
}

fn cross_mark(p: &mut Painter, cx: f32, cy: f32, r: f32) {
    p.circle(cx, cy, r, CORAL);
    p.line(cx - r * 0.38, cy - r * 0.38, cx + r * 0.38, cy + r * 0.38, r * 0.22, INK);
    p.line(cx - r * 0.38, cy + r * 0.38, cx + r * 0.38, cy - r * 0.38, r * 0.22, INK);
}

fn bar(p: &mut Painter, x: f32, y: f32, w: f32, h: f32, t: f32, color: Color) {
    p.rect(x, y, w, h, h / 2.0, alpha(LINE, 0.9));
    if t > 0.0 {
        p.rect(x, y, (w * t.clamp(0.0, 1.0)).max(h), h, h / 2.0, color);
    }
}

fn value_text(id: TestId, value: f64) -> String {
    format!("{} {}", score::format_value(value), id.spec().unit)
}

// ---- Home --------------------------------------------------------------

fn home(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let (w, lang) = (p.w, app.lang);
    let lw = ((w - 3.0 * M) * 0.56).min(640.0);
    let (th, gap) = (106.0, 14.0);
    let est = app.plan_all().estimate().round() as i32;
    let minutes = (app.stress_seconds / 60.0).round() as i32;
    let n = app.results.len();
    let items: [(&str, String); MENU] = [
        (
            lang.pick("运行全部测试", "Run all tests"),
            tr(lang, format!("6 项测试 · 约 {est} 秒"), format!("6 tests · about {est} s")),
        ),
        (lang.pick("单项测试", "Single test"), lang.pick("挑一项单独运行", "Run one test on its own").into()),
        (
            lang.pick("热稳定性压测", "Thermal stress"),
            tr(
                lang,
                format!("满载 {minutes} 分钟，看会不会降频"),
                format!("{minutes} minutes of load: does it throttle?"),
            ),
        ),
        (
            lang.pick("成绩与对比", "Results & compare"),
            tr(lang, format!("{n} 份成绩，两两对比"), format!("{n} saved results side by side")),
        ),
    ];
    for (i, (title, sub)) in items.iter().enumerate() {
        let y = TOP + i as f32 * (th + gap);
        let focus = app.menu == i;
        let shift = if focus { 6.0 * ease(((app.now - app.since) / 0.25) as f32) } else { 0.0 };
        let x = M + shift;
        if focus {
            focus_card(p, x, y, lw, th, LIME);
            p.rect(x + 14.0, y + 22.0, 5.0, th - 44.0, 2.5, LIME);
        } else {
            card(p, x, y, lw, th);
        }
        p.text_mid(
            &format!("{:02}", i + 1),
            x + 34.0,
            y + th / 2.0,
            30.0,
            Weight::Display,
            if focus { LIME } else { FAINT },
        );
        let tx = x + 94.0;
        p.text(title, tx, y + 20.0, 27.0, Weight::Bold, TEXT);
        let sub = p.fit(sub, lw - 110.0, 19.0, Weight::Regular);
        p.text(&sub, tx, y + 62.0, 19.0, Weight::Regular, MUTED);
    }

    let x1 = M + lw + M;
    let w1 = w - x1 - M;
    let ch = 226.0;
    card(p, x1, TOP, w1, ch);
    p.text(lang.pick("最近成绩", "Latest result"), x1 + 24.0, TOP + 20.0, 19.0, Weight::Regular, MUTED);
    match app.latest() {
        Some(r) => {
            let comp = r.composite_now().unwrap_or(0.0);
            let nw = p.text(&format!("{comp:.0}"), x1 + 22.0, TOP + 46.0, 72.0, Weight::Display, LIME);
            p.text(lang.pick("综合分", "composite"), x1 + 32.0 + nw, TOP + 90.0, 19.0, Weight::Regular, MUTED);
            let who =
                p.fit(&format!("{} · {}", r.device.short(), r.device.platform_label()), w1 - 48.0, 21.0, Weight::Bold);
            p.text(&who, x1 + 24.0, TOP + 138.0, 21.0, Weight::Bold, TEXT);
            let when = format!(
                "{} · {}",
                short_time(&r.ran_at),
                if r.verified {
                    lang.pick("画面校验通过", "verified")
                } else {
                    lang.pick("有项目未通过校验", "not verified")
                }
            );
            p.text(&when, x1 + 24.0, TOP + 174.0, 17.0, Weight::Regular, if r.verified { MUTED } else { CORAL });
        }
        None => {
            p.text(lang.pick("还没有成绩", "No results yet"), x1 + 24.0, TOP + 64.0, 28.0, Weight::Bold, TEXT);
            let tip =
                lang.pick("选「运行全部测试」跑一次，约一分钟。", "Choose Run all tests; it takes about a minute.");
            for (k, line) in p.wrap(tip, w1 - 48.0, 18.0, Weight::Regular).iter().enumerate() {
                p.text(line, x1 + 24.0, TOP + 112.0 + k as f32 * 28.0, 18.0, Weight::Regular, MUTED);
            }
        }
    }

    let y2 = TOP + ch + 16.0;
    let d = &app.device;
    let cpu = match d.cpu_max_mhz {
        Some(mhz) => format!("{} · {mhz} MHz", d.cpu),
        None => d.cpu.clone(),
    };
    let gpu = match d.gpu_max_mhz {
        Some(mhz) => format!("{} · {mhz} MHz", short_renderer(&d.gl_renderer)),
        None => short_renderer(&d.gl_renderer),
    };
    let screen = if d.refresh_hz > 0 {
        format!("{}×{} @ {} Hz", d.native_resolution[0], d.native_resolution[1], d.refresh_hz)
    } else {
        format!("{}×{}", d.native_resolution[0], d.native_resolution[1])
    };
    let rows = [
        (lang.pick("显卡", "GPU"), gpu),
        (lang.pick("驱动", "Driver"), d.gl_version.clone()),
        (lang.pick("处理器", "CPU"), cpu),
        (lang.pick("屏幕", "Screen"), screen),
        (lang.pick("系统", "System"), d.os.clone()),
    ];
    let rh = 34.0;
    let dh = 54.0 + rows.len() as f32 * rh;
    card(p, x1, y2, w1, dh);
    p.text(lang.pick("本机", "This device"), x1 + 24.0, y2 + 18.0, 19.0, Weight::Regular, MUTED);
    let label_w = if lang == Lang::Zh { 76.0 } else { 88.0 };
    for (k, (label, value)) in rows.iter().enumerate() {
        let y = y2 + 66.0 + k as f32 * rh;
        p.text_mid(label, x1 + 24.0, y, 17.0, Weight::Regular, FAINT);
        let v = p.fit(if value.is_empty() { "—" } else { value }, w1 - 48.0 - label_w, 18.0, Weight::Regular);
        p.text_mid(&v, x1 + 24.0 + label_w, y, 18.0, Weight::Regular, TEXT);
    }

    let mut hints = vec![hint(c, Button::A, lang.pick("选择", "Select")), hint(c, Button::Select, "中文 / English")];
    if app.can_quit {
        hints.push(hint(c, Button::B, lang.pick("退出", "Quit")));
    }
    hints
}

// ---- Single test -------------------------------------------------------

fn pick(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let (w, lang) = (p.w, app.lang);
    let n = TestId::ALL.len() as f32;
    let gap = 8.0;
    let rh = ((p.h - TOP - 92.0 - gap * (n - 1.0)) / n).min(80.0);
    let latest = app.latest();
    for (i, id) in TestId::ALL.into_iter().enumerate() {
        let y = TOP + i as f32 * (rh + gap);
        let focus = app.pick == i;
        if focus {
            focus_card(p, M, y, w - 2.0 * M, rh, LIME);
        } else {
            card(p, M, y, w - 2.0 * M, rh);
        }
        let spec = id.spec();
        p.text(name(lang, id), M + 26.0, y + rh * 0.16, 24.0, Weight::Bold, TEXT);
        let right = w - M - 26.0;
        let weight =
            tr(lang, format!("权重 {:.0}%", spec.weight * 100.0), format!("weight {:.0}%", spec.weight * 100.0));
        let ww = p.measure(&weight, 16.0, Weight::Bold) + 20.0;
        p.rect(right - ww, y + rh / 2.0 - 14.0, ww, 28.0, 14.0, alpha(LIME, 0.14));
        p.text_center(&weight, right - ww / 2.0, y + rh / 2.0, 16.0, Weight::Bold, LIME);
        let mut text_right = right - ww - 20.0;
        if let Some(t) = latest.and_then(|r| r.test(id)) {
            let s = format!("{:.0} · {}", score::score(id, t.value), value_text(id, t.value));
            let sw = p.measure(&s, 18.0, Weight::Regular);
            p.text_mid(&s, text_right - sw, y + rh / 2.0, 18.0, Weight::Regular, MUTED);
            text_right -= sw + 20.0;
        }
        let about = p.fit(lang.pick(spec.zh_about, spec.en_about), text_right - M - 26.0, 17.0, Weight::Regular);
        p.text(&about, M + 26.0, y + rh * 0.58, 17.0, Weight::Regular, MUTED);
    }
    vec![
        hint(c, Button::A, lang.pick("运行", "Run")),
        hint(c, Button::B, lang.pick("返回", "Back")),
        hint(c, Button::Select, "中文 / English"),
    ]
}

// ---- Running -----------------------------------------------------------

/// Draws `tex`, an off-screen target, right side up.
fn blit(p: &Painter, tex: ffi::Texture2D, x: f32, y: f32, w: f32, h: f32) {
    let s = p.scale;
    let src = ffi::Rectangle { x: 0.0, y: 0.0, width: tex.width as f32, height: -(tex.height as f32) };
    let dst = ffi::Rectangle { x: (x + p.origin.0) * s, y: (y + p.origin.1) * s, width: w * s, height: h * s };
    let tint = Color { r: 255, g: 255, b: 255, a: (255.0 * p.opacity) as u8 };
    unsafe { ffi::DrawTexturePro(tex, src, dst, ffi::Vector2 { x: 0.0, y: 0.0 }, 0.0, tint) };
}

fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

fn stage_text(lang: Lang, r: &Runner) -> String {
    match r.stage {
        Stage::Load | Stage::Warmup => lang.pick("预热与校准", "Warming up").into(),
        Stage::Measure => {
            tr(lang, format!("测量中 · 每批 {} 帧", r.batch), format!("Measuring · {} passes a batch", r.batch))
        }
        Stage::Probe => lang.pick("校验画面", "Checking pixels").into(),
        Stage::Native => lang.pick("原生分辨率实测", "Native resolution").into(),
        Stage::Done => lang.pick("完成", "Done").into(),
    }
}

fn run(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let lang = app.lang;
    let hints = vec![hint(c, Button::B, lang.pick("取消", "Cancel"))];
    let Some(r) = app.runner.as_ref() else { return hints };
    let (w, h) = (p.w, p.h);
    let avail = h - TOP - 200.0;
    let pw = ((w - 3.0 * M) * 0.56).min(avail * 4.0 / 3.0);
    let ph = pw * 0.75;
    p.rect(M - 6.0, TOP - 6.0, pw + 12.0, ph + 12.0, 14.0, PANEL);
    p.outline(M - 6.0, TOP - 6.0, pw + 12.0, ph + 12.0, 14.0, 1.5, LINE);
    match r.preview() {
        Some(tex) => blit(p, tex, M, TOP, pw, ph),
        None => {
            p.rect(M, TOP, pw, ph, 8.0, BG);
        }
    }
    let label = tr(
        lang,
        format!("640×480 离屏 · 第 {} 帧", r.passes_drawn()),
        format!("640×480 off-screen · pass {}", r.passes_drawn()),
    );
    let lw = p.measure(&label, 15.0, Weight::Bold) + 20.0;
    p.rect(M + 10.0, TOP + 10.0, lw, 28.0, 8.0, alpha(BG, 0.78));
    p.text_mid(&label, M + 20.0, TOP + 24.0, 15.0, Weight::Bold, TEXT);

    let y = TOP + ph + 24.0;
    let current = r.current().map(|id| name(lang, id)).unwrap_or("");
    p.text(current, M, y, 28.0, Weight::Bold, TEXT);
    let stage = stage_text(lang, r);
    let sw = p.measure(&stage, 18.0, Weight::Regular);
    p.text(&stage, M + pw - sw, y + 8.0, 18.0, Weight::Regular, MUTED);
    bar(p, M, y + 46.0, pw, 10.0, r.test_progress(), LIME);
    let mut status = tr(
        lang,
        format!(
            "第 {} / {} 项 · 已用 {}",
            (r.at + 1).min(r.plan.tests.len()),
            r.plan.tests.len(),
            clock(app.now - r.started)
        ),
        format!(
            "Test {} of {} · {}",
            (r.at + 1).min(r.plan.tests.len()),
            r.plan.tests.len(),
            clock(app.now - r.started)
        ),
    );
    if let Some(t) = r.temperature() {
        status.push_str(&format!(" · {t:.1} °C"));
    }
    p.text(&status, M, y + 68.0, 18.0, Weight::Regular, MUTED);

    let x1 = M + pw + M;
    let w1 = w - x1 - M;
    if r.plan.stress {
        stress_chart(p, lang, r.plan.seconds, &r.chart, r.live_value(), x1, TOP - 6.0, w1, ph + 12.0);
    } else {
        test_list(p, app, r, x1, TOP - 6.0, w1, h - TOP - 92.0);
    }
    hints
}

fn test_list(p: &mut Painter, app: &App, r: &Runner, x: f32, y: f32, w: f32, h: f32) {
    let lang = app.lang;
    let n = r.plan.tests.len().max(1) as f32;
    let rh = (h / n).min(72.0);
    for (i, id) in r.plan.tests.iter().copied().enumerate() {
        let ry = y + i as f32 * rh;
        let cy = ry + rh / 2.0;
        let done = i < r.at || r.done();
        let current = i == r.at && !r.done();
        let recorded = r.result.test(id);
        if current {
            p.rect(x, ry + 4.0, w, rh - 8.0, 12.0, PANEL_HI);
            let a = (app.now * 360.0) as f32 % 360.0;
            p.ring(x + 26.0, cy, 10.0, 14.0, a, a + 260.0, CYAN);
        } else if done {
            match recorded {
                Some(t) if t.verified => check_mark(p, x + 26.0, cy, 14.0, LIME),
                _ => cross_mark(p, x + 26.0, cy, 14.0),
            }
        } else {
            p.ring(x + 26.0, cy, 11.0, 13.0, 0.0, 360.0, FAINT);
        }
        let tx = x + 54.0;
        p.text_mid(name(lang, id), tx, cy - 12.0, 21.0, Weight::Bold, if done || current { TEXT } else { FAINT });
        let (detail, color) = match (done, current, recorded) {
            (true, _, Some(t)) if t.verified => {
                (format!("{:.0} · {}", score::score(id, t.value), value_text(id, t.value)), MUTED)
            }
            (true, _, _) => (lang.pick("未通过画面校验", "Pixel check failed").to_string(), CORAL),
            (_, true, _) => match r.live_value() {
                Some(v) if r.stage == Stage::Measure => (value_text(id, v), CYAN),
                _ => (stage_text(lang, r), MUTED),
            },
            _ => (lang.pick("等待中", "Waiting").to_string(), FAINT),
        };
        let detail = p.fit(&detail, w - 64.0, 17.0, Weight::Regular);
        p.text_mid(&detail, tx, cy + 14.0, 17.0, Weight::Regular, color);
    }
}

#[allow(clippy::too_many_arguments)]
fn stress_chart(
    p: &mut Painter,
    lang: Lang,
    total: f64,
    chart: &[(f64, f64, Option<f32>)],
    live: Option<f64>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) {
    card(p, x, y, w, h);
    p.text(lang.pick("帧率", "Frame rate"), x + 20.0, y + 16.0, 18.0, Weight::Bold, LIME);
    if chart.iter().any(|c| c.2.is_some()) {
        let tw = p.measure(lang.pick("帧率", "Frame rate"), 18.0, Weight::Bold);
        p.text(lang.pick("温度 30–90 °C", "Temperature 30–90 °C"), x + 36.0 + tw, y + 16.0, 18.0, Weight::Bold, AMBER);
    }
    if let Some(v) = live.or_else(|| chart.last().map(|c| c.1)) {
        let s = format!("{v:.1} FPS");
        let sw = p.measure(&s, 18.0, Weight::Bold);
        p.text(&s, x + w - 20.0 - sw, y + 16.0, 18.0, Weight::Bold, TEXT);
    }
    let (gx, gy, gw, gh) = (x + 20.0, y + 56.0, w - 40.0, h - 92.0);
    for k in 0..=4 {
        let ly = gy + gh * k as f32 / 4.0;
        p.rect(gx, ly, gw, 1.0, 0.0, alpha(LINE, 0.8));
    }
    if chart.is_empty() {
        p.text_center(lang.pick("收集中…", "Collecting…"), gx + gw / 2.0, gy + gh / 2.0, 18.0, Weight::Regular, FAINT);
        return;
    }
    let top = chart.iter().map(|c| c.1).fold(1.0, f64::max) * 1.15;
    let px = |t: f64| gx + gw * (t / total.max(1.0)).min(1.0) as f32;
    let fy = |v: f64| gy + gh * (1.0 - (v / top) as f32);
    let ty = |c: f32| gy + gh * (1.0 - ((c - 30.0) / 60.0).clamp(0.0, 1.0));
    let mut prev: Option<(f32, f32, Option<f32>)> = None;
    for &(t, fps, temp) in chart {
        let (cx, cy, tc) = (px(t), fy(fps), temp.map(ty));
        if let Some((lx, ly, lt)) = prev {
            p.line(lx, ly, cx, cy, 3.0, LIME);
            if let (Some(a), Some(b)) = (lt, tc) {
                p.line(lx, a, cx, b, 2.0, AMBER);
            }
        }
        p.circle(cx, cy, 4.0, LIME);
        prev = Some((cx, cy, tc));
    }
    p.text(&format!("{top:.0} FPS"), gx + 4.0, gy + 6.0, 14.0, Weight::Regular, FAINT);
    p.text(
        &tr(lang, format!("{:.0} 秒", total), format!("{total:.0} s")),
        gx + gw - 40.0,
        gy + gh + 6.0,
        14.0,
        Weight::Regular,
        FAINT,
    );
}

// ---- Result ------------------------------------------------------------

fn result(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let lang = app.lang;
    let mut hints = vec![hint(c, Button::B, lang.pick("返回", "Back"))];
    let Some(res) = app.shown.as_ref() else { return hints };
    let (w, h) = (p.w, p.h);
    let lw = (w * 0.36).min(380.0);
    let ch = h - TOP - 92.0;
    card(p, M, TOP, lw, ch);
    if let Some(stress) = &res.stress {
        p.text(lang.pick("保持帧率", "Frame rate kept"), M + 26.0, TOP + 20.0, 19.0, Weight::Regular, MUTED);
        let pct = format!("{:.0}%", stress.retained * 100.0);
        p.text(&pct, M + 22.0, TOP + 48.0, 84.0, Weight::Display, if stress.retained >= 0.9 { LIME } else { AMBER });
        let lines = [
            tr(lang, format!("开始 {:.1} FPS", stress.first_fps), format!("Start {:.1} FPS", stress.first_fps)),
            tr(lang, format!("结束 {:.1} FPS", stress.last_fps), format!("End {:.1} FPS", stress.last_fps)),
            tr(lang, format!("最低 {:.1} FPS", stress.min_fps), format!("Lowest {:.1} FPS", stress.min_fps)),
            match (res.thermals.start_c, res.thermals.peak_c) {
                (Some(a), Some(b)) => tr(lang, format!("温度 {a:.1} → {b:.1} °C"), format!("{a:.1} → {b:.1} °C")),
                _ => lang.pick("这台设备不报告温度", "No temperature sensor").to_string(),
            },
        ];
        for (k, line) in lines.iter().enumerate() {
            p.text(line, M + 26.0, TOP + 168.0 + k as f32 * 34.0, 19.0, Weight::Regular, TEXT);
        }
        let x1 = M + lw + M;
        stress_chart(p, lang, stress.seconds, &stress.samples, None, x1, TOP, w - x1 - M, ch);
        saved_line(app, p, M + 26.0, TOP + ch - 40.0, lw - 52.0);
        return hints;
    }

    hints.insert(0, hint(c, Button::A, lang.pick("对比", "Compare")));
    let composite = res.composite_now();
    p.text(lang.pick("综合分", "Composite"), M + 26.0, TOP + 20.0, 19.0, Weight::Regular, MUTED);
    let big = composite.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into());
    p.text(&big, M + 22.0, TOP + 46.0, 92.0, Weight::Display, LIME);
    let by = TOP + 168.0;
    if res.verified {
        check_mark(p, M + 38.0, by, 12.0, LIME);
        p.text_mid(lang.pick("全部画面校验通过", "All pixel checks passed"), M + 60.0, by, 18.0, Weight::Bold, LIME);
    } else {
        cross_mark(p, M + 38.0, by, 12.0);
        p.text_mid(lang.pick("有项目未通过校验", "Some checks failed"), M + 60.0, by, 18.0, Weight::Bold, CORAL);
    }
    let mut y = by + 40.0;
    let who =
        p.fit(&format!("{} · {}", res.device.short(), res.device.platform_label()), lw - 52.0, 19.0, Weight::Bold);
    p.text(&who, M + 26.0, y, 19.0, Weight::Bold, TEXT);
    y += 30.0;
    for line in [short_renderer(&res.device.gl_renderer), res.device.gl_version.clone(), short_time(&res.ran_at)] {
        if line.is_empty() {
            continue;
        }
        let line = p.fit(&line, lw - 52.0, 16.0, Weight::Regular);
        p.text(&line, M + 26.0, y, 16.0, Weight::Regular, MUTED);
        y += 26.0;
    }
    y += 10.0;
    if res.device.software_renderer {
        for line in p.wrap(
            lang.pick("软件渲染：显卡没参与，成绩不代表硬件。", "Software renderer: the GPU did not draw this."),
            lw - 52.0,
            16.0,
            Weight::Regular,
        ) {
            p.text(&line, M + 26.0, y, 16.0, Weight::Regular, AMBER);
            y += 24.0;
        }
    }
    if let Some(n) = res.test(TestId::Scene).and_then(|t| t.native.as_ref()) {
        let line = tr(
            lang,
            format!(
                "原生 {}×{}：平均 {:.1} FPS，1% 低帧 {:.1}",
                n.resolution[0], n.resolution[1], n.avg_fps, n.low1_fps
            ),
            format!(
                "Native {}×{}: {:.1} FPS avg, 1% low {:.1}",
                n.resolution[0], n.resolution[1], n.avg_fps, n.low1_fps
            ),
        );
        for l in p.wrap(&line, lw - 52.0, 17.0, Weight::Regular) {
            p.text(&l, M + 26.0, y, 17.0, Weight::Regular, TEXT);
            y += 26.0;
        }
    }
    if let (Some(a), Some(b)) = (res.thermals.start_c, res.thermals.peak_c) {
        p.text(
            &tr(lang, format!("温度 {a:.1} → {b:.1} °C"), format!("Temperature {a:.1} → {b:.1} °C")),
            M + 26.0,
            y,
            17.0,
            Weight::Regular,
            MUTED,
        );
        y += 26.0;
    }
    let note = lang.pick(
        "1000 分约等于 R36S V30（质子 OS）。基准值还没在真机上标定，设备之间的比例不受影响。",
        "1000 ≈ an R36S V30 on Gizlet OS. The reference is not yet calibrated on that handheld; ratios between devices are unaffected.",
    );
    let lines = p.wrap(note, lw - 52.0, 15.0, Weight::Regular);
    let ny = (TOP + ch - 70.0 - lines.len() as f32 * 22.0).max(y + 8.0);
    for (k, line) in lines.iter().enumerate() {
        p.text(line, M + 26.0, ny + k as f32 * 22.0, 15.0, Weight::Regular, FAINT);
    }
    saved_line(app, p, M + 26.0, TOP + ch - 40.0, lw - 52.0);

    let x1 = M + lw + M;
    let w1 = w - x1 - M;
    let scores = res.scores();
    let top = scores.iter().map(|s| s.1).fold(1500.0, f64::max) * 1.08;
    let n = TestId::ALL.len() as f32;
    let rh = ch / n;
    for (i, id) in TestId::ALL.into_iter().enumerate() {
        let y = TOP + i as f32 * rh;
        let t = res.test(id);
        p.text(name(lang, id), x1, y + 8.0, 22.0, Weight::Bold, TEXT);
        let (score_text, color) = match t {
            Some(t) if t.verified => (format!("{:.0}", score::score(id, t.value)), TEXT),
            Some(_) => (lang.pick("未通过", "failed").to_string(), CORAL),
            None => ("—".to_string(), FAINT),
        };
        let sw = p.measure(&score_text, 24.0, Weight::Bold);
        p.text(&score_text, x1 + w1 - sw, y + 6.0, 24.0, Weight::Bold, color);
        if let Some(t) = t {
            let raw = value_text(id, t.value);
            let rw = p.measure(&raw, 16.0, Weight::Regular);
            p.text(&raw, x1 + w1 - sw - 18.0 - rw, y + 12.0, 16.0, Weight::Regular, MUTED);
        }
        let s = scores.iter().find(|(sid, _)| *sid == id).map(|s| s.1).unwrap_or(0.0);
        let by = y + 44.0;
        bar(p, x1, by, w1, 10.0, (s / top) as f32, if t.is_some_and(|t| t.verified) { LIME } else { CORAL });
        let mark = x1 + w1 * (1000.0 / top) as f32;
        p.rect(mark - 1.0, by - 5.0, 2.0, 20.0, 0.0, alpha(TEXT, 0.55));
    }
    hints
}

fn saved_line(app: &App, p: &mut Painter, x: f32, y: f32, w: f32) {
    let line = match &app.saved_to {
        Some(Ok(path)) if path == "browser storage" => {
            app.lang.pick("已保存在浏览器里", "Saved in this browser").to_string()
        }
        Some(Ok(path)) => {
            let path = store::tilde(path);
            tr(app.lang, format!("已保存：{path}"), format!("Saved: {path}"))
        }
        Some(Err(e)) => tr(app.lang, format!("保存失败：{e}"), format!("Could not save: {e}")),
        None => return,
    };
    let line = p.fit(&line, w, 14.0, Weight::Regular);
    let color = if matches!(app.saved_to, Some(Err(_))) { CORAL } else { FAINT };
    p.text(&line, x, y, 14.0, Weight::Regular, color);
}

// ---- Compare -----------------------------------------------------------

fn compare(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let lang = app.lang;
    let mut hints = vec![hint(c, Button::B, lang.pick("返回", "Back"))];
    let (w, h) = (p.w, p.h);
    let Some((a, b)) = app.pair() else {
        let msg = if app.results.is_empty() {
            lang.pick("还没有成绩。先在本机跑一次。", "No results yet. Run the benchmark first.")
        } else {
            lang.pick("至少要两份成绩才能对比。", "Comparing needs at least two results.")
        };
        p.text_center(msg, w / 2.0, h / 2.0 - 40.0, 26.0, Weight::Bold, TEXT);
        let tip = if cfg!(target_os = "emscripten") {
            lang.pick("网页版只列出这个浏览器里跑过的成绩。", "The web version lists the results run in this browser.")
                .to_string()
        } else if cfg!(feature = "gizlet-os") {
            tr(
                lang,
                format!("在其他设备上跑完后，把成绩文件（.json）拷进这台掌机主目录的「{}」文件夹就能对比。电脑上的 Gizlet 启动器可以在 TF 卡页或掌机页拷文件。", store::SHARED_FOLDER),
                format!("Copy result files (.json) from other devices into the \"{}\" folder in this handheld's home folder. Gizlet for Mac and Windows copy files from their TF card and handheld pages.", store::SHARED_FOLDER),
            )
        } else {
            let dir = store::tilde(&store::results_dir().display().to_string());
            tr(
                lang,
                format!("把其他设备的成绩文件（.json）放进 {dir}，这里就会列出来。"),
                format!("Put result files (.json) from other devices in {dir} to compare them here."),
            )
        };
        for (k, line) in p.wrap(&tip, (w - 4.0 * M).min(760.0), 18.0, Weight::Regular).iter().enumerate() {
            p.text_center(line, w / 2.0, h / 2.0 + 10.0 + k as f32 * 28.0, 18.0, Weight::Regular, MUTED);
        }
        return hints;
    };
    hints.insert(0, hint(c, Button::Left, lang.pick("换成绩", "Change")));
    hints.insert(1, hint(c, Button::Up, lang.pick("换 A/B", "Switch A/B")));
    hints.insert(2, hint(c, Button::Y, lang.pick("交换", "Swap")));

    let cw = (w - 3.0 * M) / 2.0;
    let chh = 112.0;
    for (slot, (r, color, label)) in [(a, LIME, "A"), (b, CYAN, "B")].into_iter().enumerate() {
        let x = M + slot as f32 * (cw + M);
        if app.slot == slot {
            focus_card(p, x, TOP, cw, chh, color);
            p.text_mid("‹", x + 8.0, TOP + chh / 2.0, 30.0, Weight::Bold, color);
            p.text_mid("›", x + cw - 20.0, TOP + chh / 2.0, 30.0, Weight::Bold, color);
        } else {
            card(p, x, TOP, cw, chh);
        }
        p.rect(x + 26.0, TOP + 20.0, 30.0, 30.0, 8.0, color);
        p.text_center(label, x + 41.0, TOP + 35.0, 18.0, Weight::Bold, INK);
        let comp = r.composite_now().map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into());
        let compw = p.measure(&comp, 40.0, Weight::Display);
        p.text(&comp, x + cw - 30.0 - compw, TOP + 30.0, 40.0, Weight::Display, color);
        let who = p.fit(&r.device.short(), cw - 110.0 - compw, 21.0, Weight::Bold);
        p.text(&who, x + 68.0, TOP + 22.0, 21.0, Weight::Bold, TEXT);
        let sub = format!(
            "{} · {} · {}",
            r.device.platform_label(),
            short_renderer(&r.device.gl_renderer),
            short_time(&r.ran_at)
        );
        let sub = p.fit(&sub, cw - 56.0, 15.0, Weight::Regular);
        p.text(&sub, x + 26.0, TOP + 70.0, 15.0, Weight::Regular, MUTED);
    }

    let caveats = a.caveats(b);
    let rows_top = TOP + chh + 18.0;
    let rows_bottom = h - 92.0 - if caveats.is_empty() { 0.0 } else { 34.0 };
    let n = TestId::ALL.len() as f32 + 1.0;
    let rh = (rows_bottom - rows_top) / n;
    let mid = w / 2.0;
    let row = |p: &mut Painter, i: usize, label: &str, va: Option<f64>, vb: Option<f64>, ta: String, tb: String| {
        let y = rows_top + i as f32 * rh;
        if i % 2 == 0 {
            p.rect(M, y, w - 2.0 * M, rh, 8.0, alpha(PANEL, 0.7));
        }
        let cy = y + rh * 0.42;
        p.text_mid(label, M + 16.0, cy, 19.0, Weight::Bold, TEXT);
        let taw = p.measure(&ta, 18.0, Weight::Regular);
        p.text_mid(&ta, mid - 70.0 - taw, cy, 18.0, Weight::Regular, LIME);
        p.text_mid(&tb, mid + 70.0, cy, 18.0, Weight::Regular, CYAN);
        let (diff, dc) = match (va, vb) {
            (Some(x), Some(y)) if x > 0.0 && y > 0.0 => (score::percent(x, y), if x >= y { LIME } else { CYAN }),
            _ => ("—".into(), FAINT),
        };
        p.text_center(&diff, mid, cy, 18.0, Weight::Bold, dc);
        if let (Some(va), Some(vb)) = (va, vb) {
            let top = va.max(vb).max(1e-9);
            let bw = (w - 2.0 * M) * 0.5 - 90.0;
            let yb = y + rh * 0.78;
            p.rect(mid - 70.0 - bw * (va / top) as f32, yb, bw * (va / top) as f32, 5.0, 2.5, alpha(LIME, 0.8));
            p.rect(mid + 70.0, yb, bw * (vb / top) as f32, 5.0, 2.5, alpha(CYAN, 0.8));
        }
    };
    let comp = |r: &BenchResult| r.composite_now();
    row(
        p,
        0,
        lang.pick("综合分", "Composite"),
        comp(a),
        comp(b),
        comp(a).map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into()),
        comp(b).map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into()),
    );
    for (i, id) in TestId::ALL.into_iter().enumerate() {
        let get = |r: &BenchResult| r.test(id).filter(|t| t.verified).map(|t: &TestResult| t.value);
        let show = |v: Option<f64>| v.map(|v| value_text(id, v)).unwrap_or_else(|| "—".into());
        row(p, i + 1, name(lang, id), get(a), get(b), show(get(a)), show(get(b)));
    }
    if let Some(first) = caveats.first() {
        let note = match *first {
            "bench" => {
                lang.pick("两份成绩的测试版本不同，分数不可比。", "Different benchmark versions: not comparable.")
            }
            "platform" => lang.pick(
                "平台不同：差异里包含系统与图形接口。",
                "Different platforms: the gap includes the OS and graphics API.",
            ),
            "system" => lang.pick(
                "系统或驱动版本不同：差异里包含软件。",
                "Different OS or driver versions: the gap includes software.",
            ),
            _ => lang.pick("有一份是软件渲染，显卡没参与。", "One result used a software renderer."),
        };
        p.text_mid(note, M, h - 92.0 - 14.0, 17.0, Weight::Regular, AMBER);
    }
    hints
}

/// The banner over the native-resolution run.
pub fn native_overlay(app: &App, p: &mut Painter) {
    let Some(r) = app.runner.as_ref() else { return };
    let w = p.w;
    p.rect(0.0, 0.0, w, 64.0, 0.0, alpha(BG, 0.72));
    let (rw, rh) = unsafe { (ffi::GetRenderWidth(), ffi::GetRenderHeight()) };
    let text = tr(app.lang, format!("原生分辨率实测 · {rw}×{rh}"), format!("Native resolution · {rw}×{rh}"));
    p.text_mid(&text, M, 32.0, 22.0, Weight::Bold, TEXT);
    bar(p, w - M - 240.0, 27.0, 240.0, 10.0, r.native_progress(), LIME);
}
