//! The screens, drawn with rayui's painter in logical units: the screen's
//! short side is 720 units and its long side at least 960, so one layout
//! fits 640×480, 1024×768 and any desktop window.

use crate::api::{GraphicsApi, Suite, TestMode, TestStatus};
use crate::app::{feature_lines, App, CmpView, Screen, MENU};
use crate::bench::{self, Runner, Stage};
use crate::input::{Button, Controls};
use crate::result::{
    local_time, short_renderer, BenchResult, CommandCoverage, CommandFailure, ExtensionCoverage, TestResult,
};
use crate::score::{self, BenchTest, FullGroup, FullTestId, TestId};
use crate::store;
use crate::text::Lang;
use raylib_sys::{self as ffi, Color};
use rayui::paint::Painter;
use rayui::platform::fonts::Weight;

const M: f32 = 36.0;
const TOP: f32 = 104.0;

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

fn test_name(lang: Lang, t: BenchTest) -> &'static str {
    lang.pick(t.zh(), t.en())
}

fn test_value_text(t: BenchTest, value: f64) -> String {
    format!("{} {}", score::format_value(value), t.unit())
}

fn status_color(s: TestStatus) -> Color {
    match s {
        TestStatus::Pass => LIME,
        TestStatus::Fail | TestStatus::Crash => CORAL,
        TestStatus::Timeout => AMBER,
        TestStatus::Unsupported => FAINT,
    }
}

fn status_short(s: TestStatus) -> &'static str {
    match s {
        TestStatus::Pass => "PASS",
        TestStatus::Fail => "FAIL",
        TestStatus::Crash => "CRASH",
        TestStatus::Timeout => "TIME",
        TestStatus::Unsupported => "N/A",
    }
}

fn group_code(t: BenchTest) -> &'static str {
    match t {
        BenchTest::Basic(_) => "B",
        BenchTest::Full(id) => id.spec().group.spec().code,
    }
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
        Screen::Pick => app.lang.pick("单项测试", "Single Test"),
        Screen::Run if app.runner.as_ref().is_some_and(|r| r.plan.stress) => {
            app.lang.pick("热稳定性压测", "Thermal Stress")
        }
        Screen::Run => app.lang.pick("正在跑分", "Running"),
        Screen::Result => app.lang.pick("成绩报告", "Result"),
        Screen::Rank => app.lang.pick("成绩排行", "Ranking"),
        Screen::Compare => app.lang.pick("成绩对比", "Compare"),
    };
    header(p, app, title);
    p.opacity = ease(((app.now - app.since) / 0.2) as f32);
    let hints = match app.screen {
        Screen::Home => home(app, p, c),
        Screen::Pick => pick(app, p, c),
        Screen::Run => run(app, p, c),
        Screen::Result => result(app, p, c),
        Screen::Rank => ranking(app, p, c),
        Screen::Compare => compare(app, p, c),
    };
    p.opacity = 1.0;
    footer(p, &hints);
}

fn header(p: &mut Painter, app: &App, title: &str) {
    let w = p.w;
    p.rect(M, 26.0, 8.0, 36.0, 3.0, LIME);
    let x = M + 20.0;
    let tw = p.text(title, x, 20.0, 34.0, Weight::Display, TEXT);
    if title != app.lang.pick("显卡跑分", "GPU Bench") || app.lang == Lang::Zh {
        let minor = crate::VERSION.rfind('.').unwrap_or(crate::VERSION.len());
        p.text(&format!("v{}", &crate::VERSION[..minor]), x + tw + 12.0, 36.0, 15.0, Weight::Bold, FAINT);
    }

    match app.screen {
        Screen::Home | Screen::Pick | Screen::Rank => {
            draw_api_tabs(p, app, w - M, 44.0);
        }
        Screen::Compare => {
            draw_compare_filter_tabs(p, app, w - M, 44.0);
        }
        Screen::Run | Screen::Result => {
            let (api_label, renderer) = match app.screen {
                Screen::Run => {
                    let lbl = app
                        .runner
                        .as_ref()
                        .map(|r| r.result.api_display_label())
                        .unwrap_or_else(|| app.active_api().display_api_label());
                    let ren = app
                        .runner
                        .as_ref()
                        .map(|r| short_renderer(r.result.driver_renderer()))
                        .unwrap_or_else(|| short_renderer(&app.device.gl_renderer));
                    (lbl, ren)
                }
                _ => {
                    let lbl = app
                        .shown
                        .as_ref()
                        .map(|r| r.api_display_label())
                        .unwrap_or_else(|| app.active_api().display_api_label());
                    let ren = app
                        .shown
                        .as_ref()
                        .map(|r| short_renderer(r.driver_renderer()))
                        .unwrap_or_else(|| short_renderer(&app.device.gl_renderer));
                    (lbl, ren)
                }
            };
            let chip = format!("{api_label} · {}", if renderer.is_empty() { app.device.short() } else { renderer });
            let chip = p.fit(&chip, (w * 0.48).min(520.0), 17.0, Weight::Bold);
            let cw = p.measure(&chip, 17.0, Weight::Bold) + 28.0;
            p.rect(w - M - cw, 25.0, cw, 38.0, 19.0, PANEL);
            p.outline(w - M - cw, 25.0, cw, 38.0, 19.0, 1.5, LINE_HI);
            p.text_mid(&chip, w - M - cw + 14.0, 44.0, 17.0, Weight::Bold, CYAN);
        }
    }
    p.rect(M, 84.0, w - 2.0 * M, 1.5, 0.0, LINE);
}

fn draw_api_tabs(p: &mut Painter, app: &App, right: f32, cy: f32) {
    let tab_labels = GraphicsApi::ALL.map(|api| (api, api.label()));
    let gap = 8.0;
    let cap_w = 34.0;
    let tab_ws: Vec<f32> = tab_labels.iter().map(|(_, s)| p.measure(s, 16.0, Weight::Bold) + 34.0).collect();
    let total_w = cap_w * 2.0 + tab_ws.iter().sum::<f32>() + gap * 4.0;
    let mut x = right - total_w;

    // L1 cap
    p.rect(x, cy - 14.0, cap_w, 28.0, 7.0, PANEL_HI);
    p.outline(x, cy - 14.0, cap_w, 28.0, 7.0, 1.2, LINE_HI);
    p.text_center("L1", x + cap_w / 2.0, cy, 14.0, Weight::Bold, MUTED);
    x += cap_w + gap;

    for (i, (api, label)) in tab_labels.into_iter().enumerate() {
        let tw = tab_ws[i];
        let avail = app.api_status(api).available;
        let active = app.api == api;
        let bg = if active { PANEL_HI } else { PANEL };
        let border = if active {
            if avail {
                LIME
            } else {
                CORAL
            }
        } else {
            LINE
        };
        p.rect(x, cy - 18.0, tw, 36.0, 18.0, bg);
        p.outline(x, cy - 18.0, tw, 36.0, 18.0, if active { 2.0 } else { 1.2 }, border);
        let dot_c = if avail { LIME } else { CORAL };
        p.circle(x + 14.0, cy, 4.5, dot_c);
        let tc = if active {
            TEXT
        } else if avail {
            MUTED
        } else {
            FAINT
        };
        p.text_mid(label, x + 24.0, cy, 16.0, Weight::Bold, tc);
        x += tw + gap;
    }

    // R1 cap
    p.rect(x, cy - 14.0, cap_w, 28.0, 7.0, PANEL_HI);
    p.outline(x, cy - 14.0, cap_w, 28.0, 7.0, 1.2, LINE_HI);
    p.text_center("R1", x + cap_w / 2.0, cy, 14.0, Weight::Bold, MUTED);
}

fn draw_compare_filter_tabs(p: &mut Painter, app: &App, right: f32, cy: f32) {
    let tabs: [(Option<GraphicsApi>, &str); 4] = [
        (None, app.lang.pick("全部", "All")),
        (Some(GraphicsApi::Gles2), GraphicsApi::Gles2.label()),
        (Some(GraphicsApi::Gles3), GraphicsApi::Gles3.label()),
        (Some(GraphicsApi::Vulkan), GraphicsApi::Vulkan.label()),
    ];
    let gap = 6.0;
    let cap_w = 32.0;
    let ws: Vec<f32> = tabs.iter().map(|(_, s)| p.measure(s, 15.0, Weight::Bold) + 22.0).collect();
    let total_w = cap_w * 2.0 + ws.iter().sum::<f32>() + gap * 5.0;
    let mut x = right - total_w;

    p.rect(x, cy - 14.0, cap_w, 28.0, 7.0, PANEL_HI);
    p.outline(x, cy - 14.0, cap_w, 28.0, 7.0, 1.2, LINE_HI);
    p.text_center("L1", x + cap_w / 2.0, cy, 13.0, Weight::Bold, MUTED);
    x += cap_w + gap;

    for (i, (flt, label)) in tabs.into_iter().enumerate() {
        let tw = ws[i];
        let active = app.cmp_filter == flt;
        p.rect(x, cy - 16.0, tw, 32.0, 16.0, if active { PANEL_HI } else { PANEL });
        p.outline(x, cy - 16.0, tw, 32.0, 16.0, if active { 2.0 } else { 1.2 }, if active { CYAN } else { LINE });
        p.text_center(label, x + tw / 2.0, cy, 15.0, Weight::Bold, if active { TEXT } else { MUTED });
        x += tw + gap;
    }

    p.rect(x, cy - 14.0, cap_w, 28.0, 7.0, PANEL_HI);
    p.outline(x, cy - 14.0, cap_w, 28.0, 7.0, 1.2, LINE_HI);
    p.text_center("R1", x + cap_w / 2.0, cy, 13.0, Weight::Bold, MUTED);
}

type Hints = Vec<(String, String)>;

fn footer(p: &mut Painter, hints: &Hints) {
    let y = p.h - 36.0;
    p.rect(M, p.h - 68.0, p.w - 2.0 * M, 1.5, 0.0, LINE);
    let mut x = M;
    for (key, label) in hints {
        x += keycap(p, x, y, key) + 8.0;
        x += p.text_mid(label, x, y, 17.0, Weight::Regular, MUTED) + 22.0;
    }
}

fn keycap(p: &mut Painter, x: f32, cy: f32, key: &str) -> f32 {
    let w = (p.measure(key, 15.0, Weight::Bold) + 16.0).max(30.0);
    p.rect(x, cy - 14.0, w, 28.0, 7.0, PANEL_HI);
    p.outline(x, cy - 14.0, w, 28.0, 7.0, 1.5, LINE_HI);
    p.text_center(key, x + w / 2.0, cy, 15.0, Weight::Bold, TEXT);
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
    p.rect(x, y, w, h, 14.0, PANEL);
    p.outline(x, y, w, h, 14.0, 1.5, LINE);
}

fn focus_card(p: &mut Painter, x: f32, y: f32, w: f32, h: f32, color: Color) {
    p.shadow(x, y, w, h, 14.0, 12.0, 0.45);
    p.rect(x, y, w, h, 14.0, PANEL_HI);
    p.outline(x, y, w, h, 14.0, 2.2, color);
}

fn pill(p: &mut Painter, x: f32, cy: f32, text: &str, size: f32, fg: Color, bg: Color) -> f32 {
    let w = p.measure(text, size, Weight::Bold) + 18.0;
    let h = size + 10.0;
    p.rect(x, cy - h / 2.0, w, h, h / 2.0, bg);
    p.text_center(text, x + w / 2.0, cy, size, Weight::Bold, fg);
    w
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

// ---- Home --------------------------------------------------------------

fn home(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let (w, lang) = (p.w, app.lang);
    let lw = ((w - 3.0 * M) * 0.55).min(620.0);
    let avail = app.active_api().available;
    let (th, gap) = (92.0, 11.0);
    let basic_est = app.plan_basic().estimate().round() as i32;
    let full_est = app.plan_full().estimate().round() as i32;
    let full_groups = FullGroup::ALL.len();
    let full_total = FullTestId::ALL.len();
    let full_app = FullTestId::applicable_count(app.api);
    let minutes = (app.stress_seconds / 60.0).round() as i32;
    let n = app.own_results().count();

    let items: [(&str, String, bool); MENU] = [
        (
            lang.pick("Basic 基准跑分", "Basic Benchmark"),
            tr(
                lang,
                format!("6 项核心吞吐测试 · 约 {basic_est} 秒"),
                format!("6 core throughput tests · ~{basic_est} s"),
            ),
            avail,
        ),
        (
            lang.pick("Full 覆盖与吞吐测试", "Full Coverage & Perf"),
            tr(
                lang,
                format!("{full_groups} 组 {full_app}/{full_total} 项指令覆盖 + 吞吐 · 约 {full_est} 秒"),
                format!("{full_groups} groups, {full_app}/{full_total} coverage + perf · ~{full_est} s"),
            ),
            avail,
        ),
        (
            lang.pick("单项测试", "Single Test"),
            tr(
                lang,
                format!("Basic 6 + Full {full_total} 任选一项单独跑"),
                format!("Pick any Basic (6) or Full ({full_total}) test"),
            ),
            avail,
        ),
        (
            lang.pick("热稳定性压测", "Thermal Stress"),
            tr(
                lang,
                format!("满载 {minutes} 分钟，监测降频与温度曲线"),
                format!("{minutes} min sustained load: throttling & thermals"),
            ),
            avail,
        ),
        (
            lang.pick("成绩排行与对比", "Ranking & Compare"),
            tr(lang, format!("{n} 份成绩 · 对比不同显卡和驱动"), format!("{n} saved results: compare GPUs & drivers")),
            true,
        ),
    ];

    for (i, (title, sub, enabled)) in items.iter().enumerate() {
        let y = TOP + i as f32 * (th + gap);
        let focus = app.menu == i;
        let shift = if focus { 5.0 * ease(((app.now - app.since) / 0.25) as f32) } else { 0.0 };
        let x = M + shift;
        let accent = if *enabled { LIME } else { CORAL };
        if focus {
            focus_card(p, x, y, lw, th, accent);
            p.rect(x + 12.0, y + 18.0, 5.0, th - 36.0, 2.5, accent);
        } else {
            p.rect(x, y, lw, th, 14.0, if *enabled { PANEL } else { alpha(PANEL, 0.55) });
            p.outline(x, y, lw, th, 14.0, 1.5, if *enabled { LINE } else { alpha(LINE, 0.6) });
        }
        p.text_mid(
            &format!("{:02}", i + 1),
            x + 30.0,
            y + th / 2.0,
            26.0,
            Weight::Display,
            if focus { accent } else { FAINT },
        );
        let tx = x + 82.0;
        p.text(title, tx, y + 15.0, 24.0, Weight::Bold, if *enabled { TEXT } else { FAINT });
        if !*enabled {
            let tag = lang.pick("不可用", "Unavailable");
            let tw = p.measure(tag, 14.0, Weight::Bold) + 18.0;
            pill(p, x + lw - tw - 16.0, y + 29.0, tag, 14.0, CORAL, alpha(CORAL, 0.16));
        }
        let sub = p.fit(sub, lw - 102.0, 17.0, Weight::Regular);
        p.text(&sub, tx, y + 53.0, 17.0, Weight::Regular, if *enabled { MUTED } else { FAINT });
    }

    let x1 = M + lw + 28.0;
    let w1 = w - x1 - M;
    let ch = 224.0;

    if !avail {
        p.rect(x1, TOP, w1, ch, 14.0, PANEL);
        p.outline(x1, TOP, w1, ch, 14.0, 2.0, CORAL);
        let head = tr(lang, format!("{} 当前不可用", app.api.label()), format!("{} Unavailable", app.api.label()));
        let head = p.fit(&head, w1 - 44.0, 24.0, Weight::Bold);
        p.text(&head, x1 + 22.0, TOP + 20.0, 24.0, Weight::Bold, CORAL);
        let reason = app.active_api().reason_for(lang == Lang::Zh);
        let lines = p.wrap(reason, w1 - 44.0, 17.0, Weight::Regular);
        for (k, line) in lines.iter().take(4).enumerate() {
            p.text(line, x1 + 22.0, TOP + 62.0 + k as f32 * 25.0, 17.0, Weight::Regular, TEXT);
        }
        let tip = lang.pick("按 L1 / R1 切换到其他可用的图形 API。", "Press L1 / R1 to switch to an available API.");
        let tip = p.fit(tip, w1 - 44.0, 16.0, Weight::Bold);
        p.text(&tip, x1 + 22.0, TOP + ch - 36.0, 16.0, Weight::Bold, AMBER);
    } else {
        card(p, x1, TOP, w1, ch);
        let latest_basic = app.latest(app.api, Suite::Basic);
        let latest_full = app.latest(app.api, Suite::Full);
        let full_reserve = if let Some(full) = latest_full {
            let tag = format!("FULL {}", full.coverage.ratio_str());
            let fg = if full.coverage.all_passed() { LIME } else { AMBER };
            let pw = p.measure(&tag, 14.0, Weight::Bold) + 18.0;
            pill(p, x1 + w1 - pw - 20.0, TOP + 28.0, &tag, 14.0, fg, alpha(fg, 0.16));
            pw + 10.0
        } else {
            0.0
        };
        let hdr = tr(lang, format!("{} 最近成绩", app.api.label()), format!("Latest {} result", app.api.label()));
        let hdr = p.fit(&hdr, (w1 - 44.0 - full_reserve).max(100.0), 18.0, Weight::Regular);
        p.text(&hdr, x1 + 22.0, TOP + 18.0, 18.0, Weight::Regular, MUTED);

        match (latest_basic, latest_full) {
            (Some(r), _) => {
                let comp = r.composite_now().map_or("—".into(), |c| format!("{c:.0}"));
                let nw = p.text(&comp, x1 + 20.0, TOP + 44.0, 66.0, Weight::Display, LIME);
                p.text(
                    lang.pick("Basic 综合分", "Basic score"),
                    x1 + 28.0 + nw,
                    TOP + 82.0,
                    17.0,
                    Weight::Regular,
                    MUTED,
                );
                let who = p.fit(
                    &format!("{} · {}", r.device.short(), short_renderer(r.driver_renderer())),
                    w1 - 44.0,
                    19.0,
                    Weight::Bold,
                );
                p.text(&who, x1 + 22.0, TOP + 128.0, 19.0, Weight::Bold, TEXT);
                let ver_state = if r.verified {
                    lang.pick("校验通过", "verified")
                } else {
                    lang.pick("有失败项", "not verified")
                };
                let when = if r.api == GraphicsApi::Vulkan {
                    format!("{} · {} · {ver_state}", r.api_display_label(), local_time(&r.ran_at))
                } else {
                    format!("{} · {ver_state}", local_time(&r.ran_at))
                };
                let when = p.fit(&when, w1 - 44.0, 16.0, Weight::Regular);
                p.text(&when, x1 + 22.0, TOP + 158.0, 16.0, Weight::Regular, if r.verified { MUTED } else { CORAL });
                if let Some(full) = latest_full {
                    let fl = match (full.composite_now(), full.partial_composite_now()) {
                        (Some(c), _) => tr(
                            lang,
                            format!("Full {} · 正式综合分 {c:.0}", full.coverage.ratio_str()),
                            format!("Full {} · Official {c:.0}", full.coverage.ratio_str()),
                        ),
                        (None, Some(pc)) => tr(
                            lang,
                            format!("Full {} · 部分均值 {pc:.0}", full.coverage.ratio_str()),
                            format!("Full {} · Partial {pc:.0}", full.coverage.ratio_str()),
                        ),
                        _ => format!("Full {}", full.coverage.ratio_str()),
                    };
                    let fl = p.fit(&fl, w1 - 44.0, 16.0, Weight::Bold);
                    p.text(&fl, x1 + 22.0, TOP + 186.0, 16.0, Weight::Bold, CYAN);
                }
            }
            (None, Some(full)) => {
                let nw = p.text(
                    &full.coverage.ratio_str(),
                    x1 + 20.0,
                    TOP + 48.0,
                    62.0,
                    Weight::Display,
                    if full.coverage.all_passed() { LIME } else { AMBER },
                );
                p.text(
                    lang.pick("Full 覆盖率", "Full coverage"),
                    x1 + 28.0 + nw,
                    TOP + 82.0,
                    17.0,
                    Weight::Regular,
                    MUTED,
                );
                let sub = match (full.composite_now(), full.partial_composite_now()) {
                    (Some(c), _) => tr(lang, format!("Full 正式综合分 {c:.0}"), format!("Full Official {c:.0}")),
                    (None, Some(pc)) => {
                        tr(lang, format!("部分均值 {pc:.0}（非正式）"), format!("Partial avg {pc:.0} (unofficial)"))
                    }
                    _ => lang.pick("无通过项", "No passing tests").into(),
                };
                p.text(&sub, x1 + 22.0, TOP + 132.0, 19.0, Weight::Bold, TEXT);
                let meta = if full.api == GraphicsApi::Vulkan {
                    format!("{} · {}", full.api_display_label(), local_time(&full.ran_at))
                } else {
                    local_time(&full.ran_at)
                };
                let meta = p.fit(&meta, w1 - 44.0, 16.0, Weight::Regular);
                p.text(&meta, x1 + 22.0, TOP + 164.0, 16.0, Weight::Regular, MUTED);
            }
            (None, None) => {
                p.text(lang.pick("还没有成绩", "No results yet"), x1 + 22.0, TOP + 60.0, 26.0, Weight::Bold, TEXT);
                let tip = tr(
                    lang,
                    format!("选 Basic 跑 6 项核心吞吐，或选 Full 跑 {full_total} 项完整指令覆盖。"),
                    format!("Run Basic (6 core tests) or Full ({full_total} instruction coverage + perf tests)."),
                );
                for (k, line) in p.wrap(&tip, w1 - 44.0, 17.0, Weight::Regular).iter().enumerate() {
                    p.text(line, x1 + 22.0, TOP + 104.0 + k as f32 * 26.0, 17.0, Weight::Regular, MUTED);
                }
            }
        }
    }

    let y2 = TOP + ch + 14.0;
    let d = &app.device;
    let api_info = app.active_api().info.as_ref();
    let active_ren = api_info
        .map(|i| short_renderer(&i.driver_renderer))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| short_renderer(&d.gl_renderer));
    let active_drv =
        api_info.map(|i| i.driver_version.clone()).filter(|s| !s.is_empty()).unwrap_or_else(|| d.gl_version.clone());
    let gpu = match d.gpu_max_mhz {
        Some(mhz) => format!("{active_ren} · {mhz} MHz"),
        None => active_ren,
    };
    let cpu = match d.cpu_max_mhz {
        Some(mhz) => format!("{} · {mhz} MHz", d.cpu),
        None => d.cpu.clone(),
    };
    let isolation = if cfg!(target_os = "emscripten") {
        lang.pick("WebGL 1 浏览器沙盒", "WebGL 1 browser sandbox")
    } else {
        lang.pick("独立子进程隔离 · 4-FBO", "Isolated worker · 4-FBO")
    };
    let mut rows = Vec::with_capacity(7);
    if app.api == GraphicsApi::Vulkan {
        rows.push((lang.pick("接口", "API"), app.active_api().display_api_label()));
        let target = api_info.map(|i| i.target_dialect_label()).unwrap_or_else(|| app.api.target_spec().to_string());
        rows.push((lang.pick("目标", "Target"), target));
    } else {
        rows.push((lang.pick("接口", "API"), app.active_api().detail_api_label()));
    }
    rows.push((lang.pick("显卡", "GPU"), gpu));
    rows.push((lang.pick("驱动", "Driver"), active_drv));
    rows.push((lang.pick("处理器", "CPU"), cpu));
    rows.push((lang.pick("系统", "System"), d.os.clone()));
    rows.push((lang.pick("运行", "Mode"), isolation.to_string()));
    let (rh, pad_top, first_y) = if rows.len() > 6 { (30.0, 48.0, 58.0) } else { (34.0, 54.0, 62.0) };
    let dh = pad_top + rows.len() as f32 * rh;
    card(p, x1, y2, w1, dh);
    p.text(lang.pick("本机与当前 API", "Device & Active API"), x1 + 22.0, y2 + 16.0, 18.0, Weight::Regular, MUTED);
    let label_w = if lang == Lang::Zh { 68.0 } else { 78.0 };
    for (k, (label, value)) in rows.iter().enumerate() {
        let y = y2 + first_y + k as f32 * rh;
        p.text_mid(label, x1 + 22.0, y, 16.0, Weight::Regular, FAINT);
        let v = p.fit(if value.is_empty() { "—" } else { value }, w1 - 44.0 - label_w, 17.0, Weight::Regular);
        p.text_mid(&v, x1 + 22.0 + label_w, y, 17.0, Weight::Regular, TEXT);
    }

    let mut hints = vec![
        hint(c, Button::A, lang.pick("选择", "Select")),
        ("L1/R1".into(), lang.pick("切 API", "Switch API").into()),
        hint(c, Button::Select, "中文 / EN"),
    ];
    if app.can_quit {
        hints.push(hint(c, Button::B, lang.pick("退出", "Quit")));
    }
    hints
}

/// The two suites, with `current` lit up. Returns where the row ends.
fn suite_tabs(p: &mut Painter, lang: Lang, current: Suite, cy: f32) -> f32 {
    let mut x = M;
    let full = FullTestId::ALL.len();
    let full = tr(lang, format!("Full ({full} 项)"), format!("Full ({full})"));
    for (suite, label) in [(Suite::Basic, lang.pick("Basic (6 项)", "Basic (6)")), (Suite::Full, full.as_str())] {
        let (fg, bg) = if current == suite { (INK, LIME) } else { (MUTED, PANEL_HI) };
        x += pill(p, x, cy, label, 16.0, fg, bg) + 10.0;
    }
    x
}

// ---- Single test (Pick) ------------------------------------------------

fn pick(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let (w, h, lang) = (p.w, p.h, app.lang);
    let tests = app.pick_tests();
    let total = tests.len();

    let bar_y = TOP - 4.0;
    let bx = suite_tabs(p, lang, app.pick_suite, bar_y + 14.0);
    let applicable = tests.iter().filter(|t| t.mode_here(app.api).is_applicable()).count();
    let api_lbl = app.active_api().detail_api_label();
    let meta = tr(
        lang,
        format!("{api_lbl} · 适用 {applicable}/{total} · 第 {}/{total} 项", app.pick + 1),
        format!("{api_lbl} · {applicable}/{total} applicable · {}/{total}", app.pick + 1),
    );
    let meta = p.fit(&meta, (w - M - (bx + 10.0)).max(120.0), 16.0, Weight::Regular);
    p.text_mid(&meta, bx + 10.0, bar_y + 14.0, 16.0, Weight::Regular, MUTED);

    let list_top = TOP + 38.0;
    let list_h = h - list_top - 84.0;
    let visible = 6usize.min(total);
    let start = if total <= visible { 0 } else { app.pick.saturating_sub(visible / 2).min(total - visible) };
    let gap = 8.0;
    let rh = ((list_h - gap * (visible.saturating_sub(1) as f32)) / visible as f32).min(78.0);

    for (vi, idx) in (start..(start + visible).min(total)).enumerate() {
        let t = tests[idx];
        let y = list_top + vi as f32 * (rh + gap);
        let focus = app.pick == idx;
        let latest = app.latest_test(app.api, t);
        let mode = latest.map_or_else(|| t.mode_here(app.api), |r| r.mode);
        let ok = app.active_api().available && mode.is_applicable();
        if focus {
            focus_card(p, M, y, w - 2.0 * M, rh, if ok { LIME } else { CORAL });
        } else {
            p.rect(M, y, w - 2.0 * M, rh, 14.0, if ok { PANEL } else { alpha(PANEL, 0.55) });
            p.outline(M, y, w - 2.0 * M, rh, 14.0, 1.5, LINE);
        }

        // Group badge
        let gc = group_code(t);
        let gx = M + 18.0;
        p.rect(gx, y + rh / 2.0 - 14.0, 40.0, 28.0, 8.0, alpha(CYAN, 0.16));
        p.text_center(gc, gx + 20.0, y + rh / 2.0, 14.0, Weight::Bold, CYAN);

        let tx = gx + 54.0;
        p.text(test_name(lang, t), tx, y + rh * 0.14, 21.0, Weight::Bold, if ok { TEXT } else { FAINT });

        let right = w - M - 18.0;
        let (mc, mbg) = match mode {
            TestMode::Core => (LIME, alpha(LIME, 0.15)),
            TestMode::Reduced => (AMBER, alpha(AMBER, 0.18)),
            TestMode::Na => (CORAL, alpha(CORAL, 0.16)),
        };
        let mw = p.measure(mode.label(), 14.0, Weight::Bold) + 18.0;
        pill(p, right - mw, y + rh / 2.0, mode.label(), 14.0, mc, mbg);
        let mut text_right = right - mw - 14.0;

        if let Some(tr_res) = latest {
            let s = match tr_res.status {
                TestStatus::Pass => format!("PASS · {}", test_value_text(t, tr_res.value)),
                other => other.as_str().to_string(),
            };
            let sw = p.measure(&s, 16.0, Weight::Bold);
            p.text_mid(&s, text_right - sw, y + rh / 2.0, 16.0, Weight::Bold, status_color(tr_res.status));
            text_right -= sw + 16.0;
        }

        let about = if mode == TestMode::Na {
            let (zh, en) = t.na_note(app.api);
            lang.pick(zh, en)
        } else {
            lang.pick(t.zh_about(), t.en_about())
        };
        let about = p.fit(about, (text_right - tx).max(120.0), 15.0, Weight::Regular);
        p.text(&about, tx, y + rh * 0.56, 15.0, Weight::Regular, if ok { MUTED } else { FAINT });
    }

    vec![
        hint(c, Button::A, lang.pick("运行", "Run")),
        hint(c, Button::X, lang.pick("切 Basic/Full", "Basic/Full")),
        ("L1/R1".into(), lang.pick("切 API", "API").into()),
        hint(c, Button::B, lang.pick("返回", "Back")),
    ]
}

// ---- Running -----------------------------------------------------------

/// Draws `tex` (flipped vertically when `flipped_y` is true for raw OpenGL FBOs).
fn blit(p: &Painter, tex: ffi::Texture2D, flipped_y: bool, x: f32, y: f32, w: f32, h: f32) {
    let s = p.scale;
    let src_h = if flipped_y { -(tex.height as f32) } else { tex.height as f32 };
    let src = ffi::Rectangle { x: 0.0, y: 0.0, width: tex.width as f32, height: src_h };
    let dst = ffi::Rectangle { x: (x + p.origin.0) * s, y: (y + p.origin.1) * s, width: w * s, height: h * s };
    let tint = Color { r: 255, g: 255, b: 255, a: (255.0 * p.opacity) as u8 };
    unsafe { ffi::DrawTexturePro(tex, src, dst, ffi::Vector2 { x: 0.0, y: 0.0 }, 0.0, tint) };
}

fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

/// The one test that draws no pictures worth looking at.
fn tries_extensions(r: &Runner) -> bool {
    !r.plan.stress && r.current() == Some(bench::EXTENSIONS)
}

fn stage_text(lang: Lang, r: &Runner) -> String {
    match r.stage {
        Stage::Load => lang.pick("启动隔离进程", "Starting worker").into(),
        Stage::Warmup => lang.pick("预热与校准", "Warming up").into(),
        Stage::Measure if tries_extensions(r) => lang.pick("逐个试用", "One after the other").into(),
        Stage::Measure => {
            tr(lang, format!("测量中 · 每批 {} 帧", r.batch), format!("Measuring · {} passes/batch", r.batch))
        }
        Stage::Probe => lang.pick("像素校验与环链检查", "Verifying pixels & chain").into(),
        Stage::Native => lang.pick("原生分辨率实测", "Native resolution").into(),
        Stage::Done => lang.pick("完成", "Done").into(),
    }
}

fn run(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let lang = app.lang;
    let hints = vec![hint(c, Button::B, lang.pick("取消并终止 Worker", "Cancel & stop"))];
    let Some(r) = app.runner.as_ref() else { return hints };
    let (w, h) = (p.w, p.h);
    let avail = h - TOP - 200.0;
    let pw = ((w - 3.0 * M) * 0.54).min(avail * 4.0 / 3.0);
    let ph = pw * 0.75;
    p.rect(M - 6.0, TOP - 6.0, pw + 12.0, ph + 12.0, 14.0, PANEL);
    p.outline(M - 6.0, TOP - 6.0, pw + 12.0, ph + 12.0, 14.0, 1.5, LINE);
    match r.preview() {
        _ if tries_extensions(r) => {
            p.rect(M, TOP, pw, ph, 8.0, BG);
            let (cx, cy) = (M + pw / 2.0, TOP + ph / 2.0);
            let count = r.live_value().map_or("—".into(), |v| format!("{v:.0}"));
            p.text_center(&count, cx, cy - 14.0, 84.0, Weight::Display, LIME);
            let what = lang.pick("个扩展和可选功能试用有效", "extensions and features at work so far");
            p.text_center(what, cx, cy + 46.0, 17.0, Weight::Regular, MUTED);
        }
        Some((tex, flipped)) => blit(p, tex, flipped, M, TOP, pw, ph),
        None => {
            p.rect(M, TOP, pw, ph, 8.0, BG);
            p.text_center(
                lang.pick("等待离屏预览帧…", "Waiting for off-screen preview…"),
                M + pw / 2.0,
                TOP + ph / 2.0,
                17.0,
                Weight::Regular,
                FAINT,
            );
        }
    }

    let api_lbl = r.result.api_display_label();
    let badge = match r.worker_pid {
        Some(pid) => format!("Worker #{pid} · {api_lbl} · 4-FBO · pass {}", r.passes_drawn()),
        None => format!("{api_lbl} · 4-FBO · pass {}", r.passes_drawn()),
    };
    let badge = p.fit(&badge, pw - 20.0, 14.0, Weight::Bold);
    let lw = p.measure(&badge, 14.0, Weight::Bold) + 18.0;
    p.rect(M + 8.0, TOP + 8.0, lw, 26.0, 8.0, alpha(BG, 0.80));
    p.text_mid(&badge, M + 17.0, TOP + 21.0, 14.0, Weight::Bold, TEXT);

    let y = TOP + ph + 20.0;
    let current_name = r.current().map(|t| test_name(lang, t)).unwrap_or("");
    let current_name = p.fit(current_name, pw * 0.62, 24.0, Weight::Bold);
    p.text(&current_name, M, y, 24.0, Weight::Bold, TEXT);
    let stage = stage_text(lang, r);
    let sw = p.measure(&stage, 16.0, Weight::Regular);
    p.text(&stage, M + pw - sw, y + 6.0, 16.0, Weight::Regular, MUTED);
    bar(p, M, y + 40.0, pw, 10.0, r.test_progress(), LIME);

    let mut status = tr(
        lang,
        format!(
            "第 {} / {} 项 · 已用 {}",
            (r.at + 1).min(r.plan.tests.len()),
            r.plan.tests.len(),
            clock(app.now - r.started)
        ),
        format!(
            "Test {} / {} · {}",
            (r.at + 1).min(r.plan.tests.len()),
            r.plan.tests.len(),
            clock(app.now - r.started)
        ),
    );
    if let Some((el, lim)) = r.worker_watchdog() {
        status.push_str(&format!(" · WD {:.0}/{:.0}s", el, lim));
    }
    if let Some(t) = r.temperature() {
        status.push_str(&format!(" · {t:.1} °C"));
    }
    let status = p.fit(&status, pw, 16.0, Weight::Regular);
    p.text(&status, M, y + 60.0, 16.0, Weight::Regular, MUTED);

    let x1 = M + pw + 28.0;
    let w1 = w - x1 - M;
    if r.plan.stress {
        stress_chart(p, lang, r.plan.seconds, &r.chart, r.live_value(), x1, TOP - 6.0, w1, ph + 12.0);
    } else {
        // Live status summary pills
        let (pass_n, fail_n, crash_n, to_n) = r.live_counts();
        let mut px = x1;
        for (lbl, cnt, col) in
            [("PASS", pass_n, LIME), ("FAIL", fail_n, CORAL), ("CRASH", crash_n, CORAL), ("TIME", to_n, AMBER)]
        {
            let txt = format!("{lbl} {cnt}");
            let pw_pill = pill(
                p,
                px,
                TOP + 8.0,
                &txt,
                14.0,
                if cnt > 0 { col } else { FAINT },
                alpha(col, if cnt > 0 { 0.16 } else { 0.06 }),
            );
            px += pw_pill + 6.0;
        }
        test_list(p, app, r, x1, TOP + 30.0, w1, h - TOP - 110.0);
    }
    hints
}

fn test_list(p: &mut Painter, app: &App, r: &Runner, x: f32, y: f32, w: f32, h: f32) {
    let lang = app.lang;
    let total = r.plan.tests.len();
    let visible = 7usize.min(total).max(1);
    let start = if total <= visible { 0 } else { r.at.saturating_sub(visible / 2).min(total - visible) };
    let rh = (h / visible as f32).min(70.0);

    for (vi, idx) in (start..(start + visible).min(total)).enumerate() {
        let t = r.plan.tests[idx];
        let ry = y + vi as f32 * rh;
        let cy = ry + rh / 2.0;
        let done = idx < r.at || r.done();
        let current = idx == r.at && !r.done();
        let recorded = r.result.test_any(t);

        if current {
            p.rect(x, ry + 3.0, w, rh - 6.0, 10.0, PANEL_HI);
            let a = (app.now * 360.0) as f32 % 360.0;
            p.ring(x + 22.0, cy, 9.0, 12.5, a, a + 260.0, CYAN);
        } else if done {
            match recorded.map(|tr| tr.status) {
                Some(TestStatus::Pass) => check_mark(p, x + 22.0, cy, 12.0, LIME),
                Some(TestStatus::Unsupported) => {
                    p.circle(x + 22.0, cy, 11.0, alpha(FAINT, 0.3));
                    p.text_center("—", x + 22.0, cy, 14.0, Weight::Bold, FAINT);
                }
                Some(TestStatus::Timeout) => {
                    p.circle(x + 22.0, cy, 12.0, AMBER);
                    p.text_center("T", x + 22.0, cy, 13.0, Weight::Bold, INK);
                }
                _ => cross_mark(p, x + 22.0, cy, 12.0),
            }
        } else {
            p.ring(x + 22.0, cy, 9.5, 11.5, 0.0, 360.0, FAINT);
        }

        let tx = x + 46.0;
        let label = format!("{} · {}", group_code(t), test_name(lang, t));
        let label = p.fit(&label, w - 54.0, 18.0, Weight::Bold);
        p.text_mid(&label, tx, cy - 11.0, 18.0, Weight::Bold, if done || current { TEXT } else { FAINT });

        let (detail, color) = match (done, current, recorded) {
            (true, _, Some(tr)) if tr.status == TestStatus::Pass => {
                (format!("{:.0} · {}", score::score_test(t, tr.value), test_value_text(t, tr.value)), MUTED)
            }
            (true, _, Some(tr)) if tr.status == TestStatus::Unsupported => ("N/A".to_string(), FAINT),
            (true, _, Some(tr)) => (
                format!("{} · {}", tr.status.as_str(), tr.short_diagnostic().unwrap_or_default()),
                status_color(tr.status),
            ),
            (true, _, None) => (lang.pick("失败", "Failed").to_string(), CORAL),
            (_, true, _) => match r.live_value() {
                Some(v) if r.stage == Stage::Measure => (test_value_text(t, v), CYAN),
                _ => (stage_text(lang, r), MUTED),
            },
            _ => (lang.pick("等待中", "Waiting").to_string(), FAINT),
        };
        let detail = p.fit(&detail, w - 54.0, 15.0, Weight::Regular);
        p.text_mid(&detail, tx, cy + 12.0, 15.0, Weight::Regular, color);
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
    let lw = (w * 0.37).min(380.0);
    let ch = h - TOP - 84.0;
    card(p, M, TOP, lw, ch);

    if let Some(stress) = &res.stress {
        p.text(lang.pick("保持帧率", "Frame rate kept"), M + 24.0, TOP + 18.0, 18.0, Weight::Regular, MUTED);
        let pct = format!("{:.0}%", stress.retained * 100.0);
        p.text(&pct, M + 20.0, TOP + 44.0, 80.0, Weight::Display, if stress.retained >= 0.9 { LIME } else { AMBER });
        let mut lines = vec![format!("{} · {}", res.api_display_label(), short_renderer(res.driver_renderer()))];
        if res.api == GraphicsApi::Vulkan {
            lines.push(tr(
                lang,
                format!("目标 {}", res.api_target_dialect()),
                format!("Target {}", res.api_target_dialect()),
            ));
        }
        lines.extend([
            tr(lang, format!("开始 {:.1} FPS", stress.first_fps), format!("Start {:.1} FPS", stress.first_fps)),
            tr(lang, format!("结束 {:.1} FPS", stress.last_fps), format!("End {:.1} FPS", stress.last_fps)),
            tr(lang, format!("最低 {:.1} FPS", stress.min_fps), format!("Lowest {:.1} FPS", stress.min_fps)),
            match (res.thermals.start_c, res.thermals.peak_c) {
                (Some(a), Some(b)) => tr(lang, format!("温度 {a:.1} → {b:.1} °C"), format!("{a:.1} → {b:.1} °C")),
                _ => lang.pick("这台设备不报告温度", "No temperature sensor").to_string(),
            },
        ]);
        for (k, line) in lines.iter().enumerate() {
            let l = p.fit(line, lw - 44.0, 18.0, Weight::Regular);
            p.text(&l, M + 24.0, TOP + 156.0 + k as f32 * 32.0, 18.0, Weight::Regular, TEXT);
        }
        let x1 = M + lw + 28.0;
        stress_chart(p, lang, stress.seconds, &stress.samples, None, x1, TOP, w - x1 - M, ch);
        saved_line(app, p, M + 24.0, TOP + ch - 34.0, lw - 48.0);
        return hints;
    }

    let next = if res.is_whole_suite() { lang.pick("看排行", "Ranking") } else { lang.pick("对比", "Compare") };
    hints.insert(0, hint(c, Button::A, next));
    hints.insert(1, hint(c, Button::Up, lang.pick("看详情", "Inspect")));
    hints.insert(2, hint(c, Button::X, lang.pick("诊断日志", "Diag")));

    let suite_pill = format!("{} · {}", res.api_display_label(), res.suite.key().to_uppercase());
    let suite_pill = p.fit(&suite_pill, lw - 60.0, 14.0, Weight::Bold);
    pill(p, M + 20.0, TOP + 24.0, &suite_pill, 14.0, CYAN, alpha(CYAN, 0.16));

    let tests = BenchTest::for_suite(res.suite);
    let focused_test = tests.get(app.res_idx.min(tests.len().saturating_sub(1))).copied();
    let focused_res = focused_test.and_then(|t| res.test_any(t));

    let mut y = TOP + 48.0;
    if res.suite == Suite::Full {
        let cov_color = if res.coverage.all_passed() {
            LIME
        } else if res.coverage.passed > 0 {
            AMBER
        } else {
            CORAL
        };
        let nw = p.text(&res.coverage.ratio_str(), M + 20.0, y, 68.0, Weight::Display, cov_color);
        p.text(lang.pick("通过覆盖", "passed"), M + 28.0 + nw, y + 38.0, 17.0, Weight::Regular, MUTED);
        y += 82.0;

        let score_line = match (res.composite_now(), res.partial_composite_now()) {
            (Some(c), _) => tr(lang, format!("Full 正式综合分：{c:.0}"), format!("Full Official: {c:.0}")),
            (None, Some(pc)) => {
                tr(lang, format!("部分均值：{pc:.0}（非正式）"), format!("Partial avg: {pc:.0} (unofficial)"))
            }
            _ => lang.pick("正式综合分：—", "Official composite: —").into(),
        };
        p.text(&score_line, M + 22.0, y, 19.0, Weight::Bold, if res.composite_now().is_some() { LIME } else { AMBER });
        y += 30.0;

        let cov_detail = format!(
            "PASS {} · FAIL {} · CRASH {} · TIME {} · N/A {}",
            res.coverage.passed,
            res.coverage.failed,
            res.coverage.crashed,
            res.coverage.timed_out,
            res.coverage.unsupported
        );
        let cov_detail = p.fit(&cov_detail, lw - 44.0, 14.0, Weight::Bold);
        p.text(&cov_detail, M + 22.0, y, 14.0, Weight::Bold, MUTED);
        y += 26.0;
        if let Some(c) = res.commands() {
            let line = tr(
                lang,
                format!("API 命令：{} 个可用", c.ratio_str()),
                format!("API commands: {} work", c.ratio_str()),
            );
            let line = match res.extensions() {
                Some(e) => {
                    let n = e.working.len();
                    line + &tr(lang, format!(" · 扩展 {n} 个"), format!(" · {n} extensions"))
                }
                None => line,
            };
            let line = p.fit(&line, lw - 44.0, 15.0, Weight::Bold);
            p.text(&line, M + 22.0, y - 4.0, 15.0, Weight::Bold, if c.complete() { LIME } else { CORAL });
            y += 22.0;
        }
    } else {
        let composite = res.composite_now();
        p.text(lang.pick("综合分", "Composite"), M + 22.0, y, 17.0, Weight::Regular, MUTED);
        y += 22.0;
        let big = composite.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into());
        p.text(&big, M + 20.0, y, 78.0, Weight::Display, LIME);
        y += 90.0;
        if res.verified {
            check_mark(p, M + 32.0, y + 8.0, 10.0, LIME);
            p.text_mid(
                lang.pick("全部校验与环链通过", "All checks & chain passed"),
                M + 50.0,
                y + 8.0,
                16.0,
                Weight::Bold,
                LIME,
            );
        } else {
            cross_mark(p, M + 32.0, y + 8.0, 10.0);
            p.text_mid(
                lang.pick("存在失败或崩溃项", "Some checks failed/crashed"),
                M + 50.0,
                y + 8.0,
                16.0,
                Weight::Bold,
                CORAL,
            );
        }
        y += 30.0;
    }

    let who =
        p.fit(&format!("{} · {}", res.device.short(), res.device.platform_label()), lw - 44.0, 17.0, Weight::Bold);
    p.text(&who, M + 22.0, y, 17.0, Weight::Bold, TEXT);
    y += 24.0;
    let mut meta_lines = vec![short_renderer(res.driver_renderer()), res.driver_version().to_string()];
    if res.api == GraphicsApi::Vulkan {
        meta_lines.push(tr(
            lang,
            format!("目标：{}", res.api_target_dialect()),
            format!("Target: {}", res.api_target_dialect()),
        ));
    }
    // Clock settings change a score a lot, so photos of this screen should tell them.
    let clocks: Vec<String> = res.device.clock_limits().map(|(name, mhz)| format!("{name} {mhz}")).collect();
    if !clocks.is_empty() {
        meta_lines.push(format!("{} MHz", clocks.join(" / ")));
    }
    meta_lines.push(local_time(&res.ran_at));
    for line in meta_lines {
        if line.is_empty() {
            continue;
        }
        let l = p.fit(&line, lw - 44.0, 15.0, Weight::Regular);
        p.text(&l, M + 22.0, y, 15.0, Weight::Regular, MUTED);
        y += 21.0;
    }
    if res.is_software() {
        p.text(
            lang.pick("软件渲染：成绩不代表硬件 GPU", "Software renderer: CPU fallback"),
            M + 22.0,
            y,
            15.0,
            Weight::Bold,
            AMBER,
        );
        y += 22.0;
    }
    if let Some(n) = res.test(TestId::Scene).and_then(|t| t.native.as_ref()) {
        let line = tr(
            lang,
            format!("原生 {}×{}：{:.1} FPS（1%低 {:.1}）", n.resolution[0], n.resolution[1], n.avg_fps, n.low1_fps),
            format!("Native {}×{}: {:.1} FPS (1% {:.1})", n.resolution[0], n.resolution[1], n.avg_fps, n.low1_fps),
        );
        let l = p.fit(&line, lw - 44.0, 15.0, Weight::Regular);
        p.text(&l, M + 22.0, y, 15.0, Weight::Regular, TEXT);
        y += 22.0;
    }
    if let (Some(a), Some(b)) = (res.thermals.start_c, res.thermals.peak_c) {
        p.text(&format!("Temp {a:.1} → {b:.1} °C"), M + 22.0, y, 15.0, Weight::Regular, MUTED);
        y += 22.0;
    }

    // Focused test diagnostic card inside left panel
    if let (Some(ft), Some(fr)) = (focused_test, focused_res) {
        let box_y = (y + 8.0).min(TOP + ch - 134.0);
        let box_h = (TOP + ch - 42.0 - box_y).max(74.0);
        p.rect(M + 16.0, box_y, lw - 32.0, box_h, 10.0, BG2);
        p.outline(M + 16.0, box_y, lw - 32.0, box_h, 10.0, 1.2, status_color(fr.status));
        let fh = p.fit(&format!("{} · {}", ft.key(), fr.status.as_str()), lw - 52.0, 14.0, Weight::Bold);
        p.text(&fh, M + 24.0, box_y + 8.0, 14.0, Weight::Bold, status_color(fr.status));
        let diag_str = if let Some(d) = fr.short_diagnostic() {
            d
        } else if let Some(e) = &fr.extensions {
            extension_counts(lang, e)
        } else if let Some(chk) = &fr.check {
            format!(
                "probes {}/{} · max Δ={}/{} · chain={}",
                chk.probes_passed,
                chk.probes_total,
                chk.max_delta,
                chk.tolerance,
                if chk.chain_ok { "ok" } else { "fail" }
            )
        } else {
            test_value_text(ft, fr.value)
        };
        for (k, l) in p.wrap(&diag_str, lw - 52.0, 14.0, Weight::Regular).iter().take(3).enumerate() {
            p.text(l, M + 24.0, box_y + 28.0 + k as f32 * 19.0, 14.0, Weight::Regular, TEXT);
        }
    }
    saved_line(app, p, M + 22.0, TOP + ch - 30.0, lw - 44.0);

    // Right list: Basic 6 or scrollable Full
    let x1 = M + lw + 26.0;
    let w1 = w - x1 - M;
    if res.suite == Suite::Basic {
        let scores = res.scores();
        let top = scores.iter().map(|s| s.1).fold(1500.0, f64::max) * 1.08;
        let n = TestId::ALL.len() as f32;
        let rh = ch / n;
        for (i, id) in TestId::ALL.into_iter().enumerate() {
            let ry = TOP + i as f32 * rh;
            let focus = app.res_idx == i;
            if focus {
                p.rect(x1 - 8.0, ry + 2.0, w1 + 16.0, rh - 6.0, 10.0, PANEL_HI);
                p.outline(x1 - 8.0, ry + 2.0, w1 + 16.0, rh - 6.0, 10.0, 1.5, LIME);
            }
            let bt = BenchTest::Basic(id);
            let t = res.test(id);
            p.text(test_name(lang, bt), x1, ry + 8.0, 20.0, Weight::Bold, TEXT);
            let (st_text, scol) = match t {
                Some(t) if t.status == TestStatus::Pass => (format!("{:.0}", score::score(id, t.value)), TEXT),
                Some(t) => (t.status.as_str().to_string(), status_color(t.status)),
                None => ("—".into(), FAINT),
            };
            let sw = p.measure(&st_text, 22.0, Weight::Bold);
            p.text(&st_text, x1 + w1 - sw, ry + 6.0, 22.0, Weight::Bold, scol);
            if let Some(t) = t {
                let raw = if t.status == TestStatus::Pass {
                    test_value_text(bt, t.value)
                } else {
                    t.short_diagnostic().unwrap_or_default()
                };
                let raw = p.fit(&raw, (w1 - sw - 180.0).max(100.0), 15.0, Weight::Regular);
                let rw = p.measure(&raw, 15.0, Weight::Regular);
                p.text(
                    &raw,
                    x1 + w1 - sw - 14.0 - rw,
                    ry + 11.0,
                    15.0,
                    Weight::Regular,
                    if t.status == TestStatus::Pass { MUTED } else { scol },
                );
            }
            let s = scores.iter().find(|(sid, _)| *sid == id).map(|s| s.1).unwrap_or(0.0);
            let by = ry + 42.0;
            bar(
                p,
                x1,
                by,
                w1,
                9.0,
                (s / top) as f32,
                if t.is_some_and(|t| t.status == TestStatus::Pass) { LIME } else { CORAL },
            );
            let mark = x1 + w1 * (1000.0 / top) as f32;
            p.rect(mark - 1.0, by - 4.0, 2.0, 17.0, 0.0, alpha(TEXT, 0.5));
        }
    } else {
        let total = FullTestId::ALL.len();
        let visible = 8usize;
        let start = app.res_idx.saturating_sub(visible / 2).min(total.saturating_sub(visible));
        let rh = ch / visible as f32;
        for (vi, idx) in (start..(start + visible).min(total)).enumerate() {
            let id = FullTestId::ALL[idx];
            let bt = BenchTest::Full(id);
            let ry = TOP + vi as f32 * rh;
            let focus = app.res_idx == idx;
            let t = res.full_test(id);
            let st = t.map(|r| r.status).unwrap_or(TestStatus::Unsupported);
            if focus {
                p.rect(x1, ry + 2.0, w1, rh - 5.0, 10.0, PANEL_HI);
                p.outline(x1, ry + 2.0, w1, rh - 5.0, 10.0, 1.8, status_color(st));
            } else if vi.is_multiple_of(2) {
                p.rect(x1, ry + 2.0, w1, rh - 5.0, 10.0, alpha(PANEL, 0.65));
            }
            let cy = ry + rh / 2.0;
            p.rect(x1 + 8.0, cy - 11.0, 32.0, 22.0, 6.0, alpha(CYAN, 0.16));
            p.text_center(id.spec().group.spec().code, x1 + 24.0, cy, 13.0, Weight::Bold, CYAN);

            let nm = p.fit(test_name(lang, bt), w1 * 0.44, 17.0, Weight::Bold);
            p.text_mid(
                &nm,
                x1 + 48.0,
                cy - 9.0,
                17.0,
                Weight::Bold,
                if st == TestStatus::Unsupported { FAINT } else { TEXT },
            );

            let right = x1 + w1 - 10.0;
            let sw = p.measure(status_short(st), 13.0, Weight::Bold) + 16.0;
            pill(p, right - sw, cy, status_short(st), 13.0, status_color(st), alpha(status_color(st), 0.16));

            let sub = match t {
                Some(tr) if tr.status == TestStatus::Pass => {
                    let mut suffix = if tr.has_route() { format!(" · {}", tr.route_label()) } else { String::new() };
                    if let Some(c) = &tr.commands {
                        suffix += &format!(" · {} {}", c.ratio_str(), lang.pick("个命令", "commands"));
                    }
                    let value = match &tr.extensions {
                        Some(e) => format!("{:.0}/{} {}", tr.value, e.offered(), lang.pick("个有效", "work")),
                        None => test_value_text(bt, tr.value),
                    };
                    format!("{:.0} · {value}{suffix}", score::score_full(id, tr.value))
                }
                Some(tr) => tr.short_diagnostic().unwrap_or_else(|| tr.status.as_str().into()),
                None => "—".into(),
            };
            let sub = p.fit(&sub, (w1 - sw - 68.0).max(80.0), 14.0, Weight::Regular);
            p.text_mid(
                &sub,
                x1 + 48.0,
                cy + 12.0,
                14.0,
                Weight::Regular,
                if st == TestStatus::Pass { MUTED } else { status_color(st) },
            );
        }
    }

    // Expanded diagnostic modal (X)
    if app.res_expand {
        if let (Some(ft), Some(fr)) = (focused_test, focused_res) {
            let mw = (w - 2.0 * M).min(780.0);
            let mh = (h - 180.0).min(480.0);
            let mx = (w - mw) / 2.0;
            let my = (h - mh) / 2.0;
            p.rect(0.0, 0.0, w, h, 0.0, alpha(BG, 0.72));
            p.rect(mx, my, mw, mh, 16.0, PANEL);
            p.outline(mx, my, mw, mh, 16.0, 2.0, status_color(fr.status));
            let title = format!("{} ({}) · {}", test_name(lang, ft), ft.key(), fr.status.as_str());
            p.text(&title, mx + 24.0, my + 20.0, 22.0, Weight::Bold, status_color(fr.status));
            let mut dy = my + 58.0;
            if let Some(chk) = &fr.check {
                let s = format!(
                    "Probes: {}/{}  |  Max delta: {} (tol {})  |  4-FBO Chain: {}",
                    chk.probes_passed,
                    chk.probes_total,
                    chk.max_delta,
                    chk.tolerance,
                    if chk.chain_ok { "PASS" } else { "FAIL" }
                );
                p.text(&s, mx + 24.0, dy, 16.0, Weight::Bold, TEXT);
                dy += 26.0;
                if let Some(mm) = &chk.first_mismatch {
                    let m = format!(
                        "First mismatch at ({}, {}): expected {:?}, actual {:?}",
                        mm.x, mm.y, mm.expected, mm.actual
                    );
                    p.text(&m, mx + 24.0, dy, 16.0, Weight::Regular, CORAL);
                    dy += 26.0;
                }
            }
            if let Some(d) = &fr.diagnostic {
                let hdr = format!(
                    "Kind: {}  |  Stage: {}  |  Signal: {}",
                    d.kind,
                    d.stage.as_deref().unwrap_or("—"),
                    d.signal.as_deref().unwrap_or("—")
                );
                p.text(&hdr, mx + 24.0, dy, 16.0, Weight::Bold, AMBER);
                dy += 26.0;
                if let Some(c) = &fr.commands {
                    dy = command_list(p, lang, c, mx + 24.0, dy, mw - 48.0, my + mh - 42.0);
                } else {
                    for l in p.wrap(&d.message, mw - 48.0, 15.0, Weight::Regular).iter().take(3) {
                        p.text(l, mx + 24.0, dy, 15.0, Weight::Regular, TEXT);
                        dy += 22.0;
                    }
                }
                if !d.stderr_tail.is_empty() {
                    dy += 8.0;
                    p.text("stderr tail:", mx + 24.0, dy, 14.0, Weight::Bold, MUTED);
                    dy += 20.0;
                    for line in d.stderr_tail.iter().rev().take(8).rev() {
                        if dy > my + mh - 36.0 {
                            break;
                        }
                        let l = p.fit(line, mw - 48.0, 13.0, Weight::Regular);
                        p.text(&l, mx + 24.0, dy, 13.0, Weight::Regular, MUTED);
                        dy += 18.0;
                    }
                }
            } else if let Some(e) = &fr.extensions {
                extension_list(p, lang, e, mx + 24.0, dy, mw - 48.0, my + mh - 42.0);
            } else {
                let s = format!(
                    "Value: {}  |  Score: {:.0}  |  Passes: {} in {:.2}s  |  Batch ms: [{:.2}, {:.2}, {:.2}]",
                    test_value_text(ft, fr.value),
                    score::score_test(ft, fr.value),
                    fr.passes,
                    fr.seconds,
                    fr.batch_ms[0],
                    fr.batch_ms[1],
                    fr.batch_ms[2]
                );
                for l in p.wrap(&s, mw - 48.0, 16.0, Weight::Regular) {
                    p.text(&l, mx + 24.0, dy, 16.0, Weight::Regular, TEXT);
                    dy += 24.0;
                }
                if let Some(f) = &fr.features {
                    let (n, k) = (f.extensions.len(), f.formats.len());
                    let s = tr(
                        lang,
                        format!("驱动有 {n} 个扩展、{} 项可选功能、{k} 种格式", f.optional.len()),
                        format!("The driver has {n} extensions, {} optional features, {k} formats", f.optional.len()),
                    );
                    p.text(&s, mx + 24.0, dy, 16.0, Weight::Regular, TEXT);
                    dy += 24.0;
                }
                if let Some(c) = &fr.commands {
                    command_list(p, lang, c, mx + 24.0, dy + 6.0, mw - 48.0, my + mh - 42.0);
                }
            }
            p.text(
                lang.pick("按 X 或 B 关闭", "Press X or B to close"),
                mx + 24.0,
                my + mh - 32.0,
                15.0,
                Weight::Regular,
                FAINT,
            );
        }
    }

    hints
}

/// How many commands work, and what is wrong with the others, in two columns
/// that end above `bottom`. Returns where the list ends.
fn command_list(p: &mut Painter, lang: Lang, c: &CommandCoverage, x: f32, y: f32, w: f32, bottom: f32) -> f32 {
    let head = tr(
        lang,
        format!("{}：{} 个命令可用", c.version, c.ratio_str()),
        format!("{}: {} commands work", c.version, c.ratio_str()),
    );
    p.text(&head, x, y, 16.0, Weight::Bold, if c.complete() { LIME } else { CORAL });
    problem_list(p, lang, &c.problems().collect::<Vec<_>>(), x, y + 28.0, w, bottom)
}

/// How many extensions and optional features work, and how many do not.
fn extension_counts(lang: Lang, e: &ExtensionCoverage) -> String {
    let (working, offered) = (e.working.len(), e.offered());
    let mut line = tr(
        lang,
        format!("驱动提供 {offered} 个，试用有效 {working} 个"),
        format!("{working} of the {offered} that the driver offers work"),
    );
    if let n @ 1.. = e.broken.len() {
        line += &tr(lang, format!("，{n} 个不对"), format!(", {n} do not"));
    }
    if let n @ 1.. = e.unclear.len() {
        line += &tr(lang, format!("，{n} 个在这里没法判断"), format!(", {n} cannot be judged here"));
    }
    line
}

/// What became of the extensions and optional features: how many work, what is
/// wrong with the others, and then the names of those that the driver does not
/// have, as far as there is room.
fn extension_list(p: &mut Painter, lang: Lang, e: &ExtensionCoverage, x: f32, y: f32, w: f32, bottom: f32) {
    let absent = e.absent.len();
    let color = if e.broken.is_empty() { LIME } else { AMBER };
    p.text(&extension_counts(lang, e), x, y, 16.0, Weight::Bold, color);
    let problems: Vec<_> = e.problems().collect();
    // At least a few lines are left for the names of those that are missing.
    let room = if absent > 0 { bottom - 82.0 } else { bottom };
    let y = problem_list(p, lang, &problems, x, y + 28.0, w, room);
    if absent == 0 {
        return;
    }
    let (y, line) = (y + 12.0, 17.0);
    let head = tr(lang, format!("驱动没有的 {absent} 个"), format!("{absent} that the driver does not have"));
    p.text(&head, x, y, 14.0, Weight::Bold, MUTED);
    let names: Vec<&str> = e.absent.iter().map(|n| n.strip_prefix("VK_").unwrap_or(n)).collect();
    let rows = ((bottom - y - 21.0) / line) as usize;
    let lines = p.wrap(&names.join("  "), w, 12.0, Weight::Regular);
    for (i, l) in lines.iter().take(rows).enumerate() {
        let more = i + 1 == rows && lines.len() > rows;
        let l = if more { p.fit(&format!("{l}  {}", lines[i + 1]), w, 12.0, Weight::Regular) } else { l.clone() };
        p.text(&l, x, y + 21.0 + i as f32 * line, 12.0, Weight::Regular, FAINT);
    }
}

/// Names and what is wrong with them, in two columns that start at `top` and
/// end above `bottom`. Returns where the list ends.
fn problem_list(
    p: &mut Painter,
    lang: Lang,
    problems: &[&CommandFailure],
    x: f32,
    top: f32,
    w: f32,
    bottom: f32,
) -> f32 {
    let (line, column) = (19.0, w / 2.0);
    let rows = (((bottom - top) / line) as usize).max(1);
    // The last place says how many there are besides.
    let fits = if problems.len() <= rows * 2 { problems.len() } else { rows * 2 - 1 };
    let place = |i: usize| (x + (i / rows) as f32 * column, top + (i % rows) as f32 * line);
    for (i, problem) in problems.iter().take(fits).enumerate() {
        let (cx, cy) = place(i);
        let name = p.fit(&problem.name, column * 0.62, 13.0, Weight::Bold);
        let nw = p.text(&name, cx, cy, 13.0, Weight::Bold, TEXT);
        let why = p.fit(&problem.why, (column - nw - 20.0).max(40.0), 13.0, Weight::Regular);
        p.text(&why, cx + nw + 8.0, cy, 13.0, Weight::Regular, MUTED);
    }
    if fits < problems.len() {
        let (cx, cy) = place(fits);
        let n = problems.len() - fits;
        let more = tr(lang, format!("还有 {n} 个，见成绩文件"), format!("{n} more in the result file"));
        p.text(&more, cx, cy, 13.0, Weight::Bold, AMBER);
    }
    top + fits.min(rows) as f32 * line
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
    let line = p.fit(&line, w, 13.0, Weight::Regular);
    let color = if matches!(app.saved_to, Some(Err(_))) { CORAL } else { FAINT };
    p.text(&line, x, y, 13.0, Weight::Regular, color);
}

// ---- Ranking -----------------------------------------------------------

/// How results of other devices get into the lists.
fn more_results_tip(lang: Lang) -> String {
    if cfg!(target_os = "emscripten") {
        lang.pick("网页版只列出这个浏览器里跑过的成绩。", "The web version lists results saved in this browser.")
            .to_string()
    } else if cfg!(feature = "gizlet-os") {
        tr(
            lang,
            format!("把其他设备的 .json 成绩拷进主目录的「{}」文件夹即可跨设备对比。", store::SHARED_FOLDER),
            format!("Copy .json results into \"{}\" in this handheld's home folder to compare.", store::SHARED_FOLDER),
        )
    } else {
        let dir = store::tilde(&store::results_dir().display().to_string());
        tr(
            lang,
            format!("把其他设备的 .json 放进 {dir} 即可在此对比。"),
            format!("Put .json results in {dir} to compare them here."),
        )
    }
}

fn ranking(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let (w, h, lang) = (p.w, p.h, app.lang);
    let places = &app.ranking.places;
    let total = places.len();
    let cy = TOP + 10.0;
    let bx = suite_tabs(p, lang, app.rank_suite, cy);
    let mut meta = lang.pick("百分比是和「基准」比", "% compares with the baseline").to_string();
    if places.iter().any(|p| !p.official) {
        meta += lang.pick(" · 橙色：有项目没通过，排在后面", " · amber: tests are missing, listed last");
    }
    if app.ranking.outdated > 0 {
        let n = app.ranking.outdated;
        meta += &tr(lang, format!(" · 旧版成绩 {n} 份未列入"), format!(" · {n} from old versions left out"));
    }
    let meta = p.fit(&meta, w - M - bx - 10.0, 16.0, Weight::Regular);
    p.text_mid(&meta, bx + 10.0, cy, 16.0, Weight::Regular, MUTED);

    let mut hints = vec![
        hint(c, Button::X, lang.pick("切 Basic/Full", "Basic/Full")),
        ("L1/R1".into(), lang.pick("切 API", "API").into()),
        hint(c, Button::B, lang.pick("返回", "Back")),
    ];
    let list_top = TOP + 38.0;
    let bottom = h - 84.0;
    let tip = more_results_tip(lang);
    let own = places.iter().any(|p| app.results.get(p.at).is_some_and(|s| !s.reference));
    let run_first = lang.pick(
        "在主菜单跑一次这套测试，你的成绩就会排进来。",
        "Run this suite from the menu, and your result joins the ranking.",
    );
    if total == 0 {
        p.text_center(run_first, w / 2.0, h / 2.0 - 40.0, 22.0, Weight::Bold, TEXT);
        for (k, line) in p.wrap(&tip, (w - 4.0 * M).min(760.0), 17.0, Weight::Regular).iter().enumerate() {
            p.text_center(line, w / 2.0, h / 2.0 + 10.0 + k as f32 * 26.0, 17.0, Weight::Regular, MUTED);
        }
        return hints;
    }
    hints.insert(0, hint(c, Button::Y, lang.pick("设为基准", "Set baseline")));
    if app.rank_pair().is_some() {
        hints.insert(0, hint(c, Button::A, lang.pick("逐项对比", "Item diff")));
    }

    let visible = 6usize;
    let start = app.rank_at.saturating_sub(visible / 2).min(total.saturating_sub(visible));
    let gap = 8.0;
    let rh = (bottom - list_top - gap * (visible - 1) as f32) / visible as f32;
    let top = app.ranking.top();
    let base = app.results.get(app.rank_base).map(|s| &s.result);
    for (vi, idx) in (start..(start + visible).min(total)).enumerate() {
        let place = &places[idx];
        let Some(saved) = app.results.get(place.at) else { continue };
        let r = &saved.result;
        let y = list_top + vi as f32 * (rh + gap);
        let is_base = place.at == app.rank_base;
        let color = if place.official { LIME } else { AMBER };
        if app.rank_at == idx {
            focus_card(p, M, y, w - 2.0 * M, rh, LIME);
        } else {
            card(p, M, y, w - 2.0 * M, rh);
        }
        p.text_center(&(idx + 1).to_string(), M + 32.0, y + rh / 2.0, 26.0, Weight::Display, FAINT);

        // Right: how it compares, and the score with how much of the suite it stands for.
        let right = w - M - 20.0;
        let delta_x = right - 92.0;
        let score_right = delta_x - 22.0;
        if is_base {
            let label = lang.pick("基准", "Baseline");
            let tw = p.measure(label, 18.0, Weight::Bold);
            p.text_mid(label, right - tw, y + rh * 0.36, 18.0, Weight::Bold, CYAN);
        } else if let Some(common) = base.and_then(|b| r.common(b)) {
            let delta = common.delta();
            let color = match common.a.total_cmp(&common.b) {
                _ if delta.starts_with('±') => MUTED,
                std::cmp::Ordering::Less => CYAN,
                _ => LIME,
            };
            let tw = p.measure(&delta, 24.0, Weight::Bold);
            p.text_mid(&delta, right - tw, y + rh * 0.36, 24.0, Weight::Bold, color);
            if common.tests < common.of {
                let n = common.tests;
                let note = tr(lang, format!("共同 {n} 项"), format!("{n} shared"));
                let tw = p.measure(&note, 15.0, Weight::Regular);
                p.text_mid(&note, right - tw, y + rh * 0.75, 15.0, Weight::Regular, MUTED);
            }
        }
        let score = place.score.map_or("—".into(), |v| format!("{v:.0}"));
        let sw = p.measure(&score, 30.0, Weight::Display);
        p.text_mid(&score, score_right - sw, y + rh * 0.36, 30.0, Weight::Display, color);
        let (passed, of) = r.passed_now();
        let passed = tr(lang, format!("{passed}/{of} 项"), format!("{passed}/{of} pass"));
        let pw = p.measure(&passed, 15.0, Weight::Regular);
        let passed_color = if place.official { MUTED } else { AMBER };
        p.text_mid(&passed, score_right - pw, y + rh * 0.75, 15.0, Weight::Regular, passed_color);

        // Middle: the GPU and its driver, where and when it ran, and the bar.
        let tx = M + 64.0;
        let tw = score_right - 118.0 - tx;
        let mut tags = Vec::new();
        if app.shown.as_ref().is_some_and(|s| s.same_run(r)) {
            tags.push((lang.pick("这一次", "This run"), LIME));
        }
        if saved.reference {
            tags.push((lang.pick("参考", "Reference"), CYAN));
        }
        if r.is_software() {
            tags.push((lang.pick("软件渲染", "Software"), AMBER));
        }
        let tags_w: f32 = tags.iter().map(|(t, _)| p.measure(t, 14.0, Weight::Bold) + 26.0).sum();
        let name = p.fit(&format!("{} · {}", r.gpu_name(), r.driver_name()), tw - tags_w, 20.0, Weight::Bold);
        let mut x = tx + p.text_mid(&name, tx, y + rh * 0.24, 20.0, Weight::Bold, TEXT) + 8.0;
        for (label, color) in tags {
            x += pill(p, x, y + rh * 0.24, label, 14.0, color, alpha(color, 0.16)) + 8.0;
        }
        let mut sub = vec![r.device.short()];
        // The system's version stands for that of a driver that does not tell its own.
        if r.device.platform != "gizlet-os" || r.driver().1.is_none() {
            sub.push(r.device.os.clone());
        }
        sub.extend(r.device.clocks());
        sub.extend(r.commands().map(|c| format!("{} {}", lang.pick("命令", "commands"), c.ratio_str())));
        sub.push(local_time(&r.ran_at).get(5..).unwrap_or_default().to_string());
        if place.runs > 1 {
            let n = place.runs;
            sub.push(tr(lang, format!("{n} 次里最好的"), format!("best of {n}")));
        }
        sub.retain(|s| !s.is_empty());
        let sub = p.fit(&sub.join(" · "), tw, 15.0, Weight::Regular);
        p.text_mid(&sub, tx, y + rh * 0.54, 15.0, Weight::Regular, MUTED);
        bar(p, tx, y + rh * 0.78, tw, 7.0, (place.score.unwrap_or(0.0) / top) as f32, color);
    }

    // Few places leave room to say how there can be more.
    if total + 1 < visible {
        let mut y = list_top + total as f32 * (rh + gap) + 14.0;
        if !own {
            p.text_center(run_first, w / 2.0, y + 14.0, 20.0, Weight::Bold, TEXT);
            y += 38.0;
        }
        for (k, line) in p.wrap(&tip, w - 4.0 * M, 16.0, Weight::Regular).iter().enumerate() {
            p.text_center(line, w / 2.0, y + 10.0 + k as f32 * 24.0, 16.0, Weight::Regular, FAINT);
        }
    }
    hints
}

// ---- Compare -----------------------------------------------------------

fn compare(app: &App, p: &mut Painter, c: &Controls) -> Hints {
    let lang = app.lang;
    let mut hints =
        vec![("L1/R1".into(), lang.pick("滤 API", "Filter API").into()), hint(c, Button::B, lang.pick("返回", "Back"))];
    let (w, h) = (p.w, p.h);
    let Some((a, b)) = app.pair() else {
        let msg = if app.filtered_results().is_empty() {
            lang.pick(
                "当前筛选下还没有成绩。按 L1/R1 切换筛选或先跑一次。",
                "No results for this filter. Press L1/R1 or run a test first.",
            )
        } else {
            lang.pick("至少要两份成绩才能对比。", "Comparing needs at least two results.")
        };
        p.text_center(msg, w / 2.0, h / 2.0 - 40.0, 22.0, Weight::Bold, TEXT);
        let tip = more_results_tip(lang);
        for (k, line) in p.wrap(&tip, (w - 4.0 * M).min(760.0), 17.0, Weight::Regular).iter().enumerate() {
            p.text_center(line, w / 2.0, h / 2.0 + 10.0 + k as f32 * 26.0, 17.0, Weight::Regular, MUTED);
        }
        return hints;
    };

    hints.insert(0, hint(c, Button::Left, lang.pick("换成绩", "Change")));
    hints.insert(
        1,
        match app.cmp_view {
            CmpView::Summary => hint(c, Button::Up, lang.pick("换 A/B", "A/B")),
            _ => hint(c, Button::Up, lang.pick("滚动", "Scroll")),
        },
    );
    hints.insert(
        2,
        hint(
            c,
            Button::X,
            match app.cmp_view {
                CmpView::Summary => lang.pick("逐项对比", "Item diff"),
                CmpView::Tests => lang.pick("扩展对比", "Extensions"),
                CmpView::Features => lang.pick("摘要", "Summary"),
            },
        ),
    );
    hints.insert(3, hint(c, Button::Y, lang.pick("交换", "Swap")));

    let cw = (w - 2.0 * M - 24.0) / 2.0;
    let chh = 104.0;
    for (slot, (r, color, label)) in [(a, LIME, "A"), (b, CYAN, "B")].into_iter().enumerate() {
        let x = M + slot as f32 * (cw + 24.0);
        if app.slot == slot && app.cmp_view == CmpView::Summary {
            focus_card(p, x, TOP, cw, chh, color);
            p.text_mid("‹", x + 6.0, TOP + chh / 2.0, 28.0, Weight::Bold, color);
            p.text_mid("›", x + cw - 18.0, TOP + chh / 2.0, 28.0, Weight::Bold, color);
        } else {
            card(p, x, TOP, cw, chh);
        }
        p.rect(x + 22.0, TOP + 16.0, 28.0, 28.0, 7.0, color);
        p.text_center(label, x + 36.0, TOP + 30.0, 17.0, Weight::Bold, INK);

        let headline = if r.suite == Suite::Full {
            let sc = r
                .composite_now()
                .or_else(|| r.partial_composite_now())
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "—".into());
            format!("{} · {sc}", r.coverage.ratio_str())
        } else {
            r.composite_now().map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into())
        };
        let hw = p.measure(&headline, 28.0, Weight::Display);
        p.text(&headline, x + cw - 26.0 - hw, TOP + 14.0, 28.0, Weight::Display, color);

        let who = p.fit(&r.device.short(), (cw - 88.0 - hw).max(80.0), 19.0, Weight::Bold);
        p.text(&who, x + 58.0, TOP + 16.0, 19.0, Weight::Bold, TEXT);
        let api_line = if r.api == GraphicsApi::Vulkan {
            format!("{} · {}", r.api_display_label(), r.api_target_dialect())
        } else {
            r.api_detail_label()
        };
        let api_line = p.fit(&api_line, cw - 48.0, 15.0, Weight::Bold);
        p.text(&api_line, x + 24.0, TOP + 50.0, 15.0, Weight::Bold, color);
        let reference = app.filtered_results().get(app.cmp[slot]).is_some_and(|s| s.reference);
        let sub = format!(
            "{}{} · {} · {} · {}",
            if reference { lang.pick("参考 · ", "Reference · ") } else { "" },
            r.suite.key().to_uppercase(),
            r.gpu_name(),
            r.driver_name(),
            local_time(&r.ran_at)
        );
        let sub = p.fit(&sub, cw - 48.0, 13.5, Weight::Regular);
        p.text(&sub, x + 24.0, TOP + 74.0, 13.5, Weight::Regular, MUTED);
    }

    let caveats = a.caveats(b);
    let clocks = a.clock_differences(b);
    let show_notes = !caveats.is_empty() || !clocks.is_empty();
    let rows_top = TOP + chh + 14.0;
    let rows_bottom = h - 80.0 - if show_notes { 28.0 } else { 0.0 };
    let mid = w / 2.0;
    let is_full = a.suite == Suite::Full || b.suite == Suite::Full;
    // Where a test is missing on one side, the others still say who is faster.
    let shared = a
        .common(b)
        .filter(|c| c.tests < c.of)
        .map(|c| (tr(lang, format!("共同通过的 {} 项", c.tests), format!("The {} tests both passed", c.tests)), c));

    if app.cmp_view == CmpView::Features {
        feature_page(app, p, a, b, rows_top, rows_bottom);
    } else if app.cmp_view == CmpView::Tests {
        let list = if is_full { BenchTest::for_suite(Suite::Full) } else { BenchTest::for_suite(Suite::Basic) };
        let visible = 7usize.min(list.len()).max(1);
        let start = app.cmp_scroll.min(list.len().saturating_sub(visible));
        let rh = (rows_bottom - rows_top) / visible as f32;
        for (vi, idx) in (start..(start + visible).min(list.len())).enumerate() {
            let bt = list[idx];
            let y = rows_top + vi as f32 * rh;
            if vi.is_multiple_of(2) {
                p.rect(M, y, w - 2.0 * M, rh, 8.0, alpha(PANEL, 0.72));
            }
            let (ta, tb) = (a.test_any(bt), b.test_any(bt));
            let cy = y + rh * 0.36;
            let lbl = p.fit(
                &format!("{} {}", group_code(bt), test_name(lang, bt)),
                (mid - M - 180.0).max(120.0),
                16.0,
                Weight::Bold,
            );
            p.text_mid(&lbl, M + 12.0, cy, 16.0, Weight::Bold, TEXT);

            let cell_str = |t: Option<&TestResult>| match t {
                None => "—".into(),
                Some(t) if t.status == TestStatus::Pass => test_value_text(bt, t.value),
                Some(t) => t.status.as_str().into(),
            };
            let sa = cell_str(ta);
            let sb = cell_str(tb);
            let saw = p.measure(&sa, 15.0, Weight::Bold);
            p.text_mid(
                &sa,
                mid - 64.0 - saw,
                cy,
                15.0,
                Weight::Bold,
                ta.map(|t| if t.status == TestStatus::Pass { LIME } else { status_color(t.status) }).unwrap_or(FAINT),
            );
            p.text_mid(
                &sb,
                mid + 64.0,
                cy,
                15.0,
                Weight::Bold,
                tb.map(|t| if t.status == TestStatus::Pass { CYAN } else { status_color(t.status) }).unwrap_or(FAINT),
            );

            let delta = a.test_delta(b, bt);
            let dc = if delta == "REGRESSED" {
                CORAL
            } else if delta.contains("→PASS") || delta.starts_with('+') {
                LIME
            } else if delta.starts_with('-') {
                CYAN
            } else {
                MUTED
            };
            p.text_center(&delta, mid, cy, 15.0, Weight::Bold, dc);

            // Second sub-line: failure/crash diagnostics if either side failed/crashed
            let diag = match (
                ta.filter(|t| t.status != TestStatus::Pass && t.status != TestStatus::Unsupported)
                    .and_then(|t| t.short_diagnostic()),
                tb.filter(|t| t.status != TestStatus::Pass && t.status != TestStatus::Unsupported)
                    .and_then(|t| t.short_diagnostic()),
            ) {
                (Some(da), Some(db)) => Some(format!("[A] {da}  |  [B] {db}")),
                (Some(da), None) => Some(format!("[A] {da}")),
                (None, Some(db)) => Some(format!("[B] {db}")),
                (None, None) => None,
            };
            if let Some(diag) = diag {
                let d = p.fit(&diag, w - 2.0 * M - 24.0, 13.0, Weight::Regular);
                p.text_mid(&d, M + 12.0, y + rh * 0.76, 13.0, Weight::Regular, CORAL);
            }
        }
    } else if !is_full {
        // Basic summary table (Composite + 6 tests)
        let first_test = 1 + usize::from(shared.is_some());
        let rh = (rows_bottom - rows_top) / (TestId::ALL.len() + first_test) as f32;
        let draw_row = |p: &mut Painter,
                        i: usize,
                        label: &str,
                        va: Option<f64>,
                        vb: Option<f64>,
                        ta: String,
                        tb: String,
                        delta: String| {
            let y = rows_top + i as f32 * rh;
            if i.is_multiple_of(2) {
                p.rect(M, y, w - 2.0 * M, rh, 8.0, alpha(PANEL, 0.7));
            }
            let cy = y + rh * 0.42;
            p.text_mid(label, M + 14.0, cy, 18.0, Weight::Bold, TEXT);
            let taw = p.measure(&ta, 17.0, Weight::Regular);
            p.text_mid(&ta, mid - 68.0 - taw, cy, 17.0, Weight::Regular, LIME);
            p.text_mid(&tb, mid + 68.0, cy, 17.0, Weight::Regular, CYAN);
            let dc = if delta == "REGRESSED" {
                CORAL
            } else if delta.starts_with('+') || delta.contains("→PASS") {
                LIME
            } else if delta.starts_with('-') {
                CYAN
            } else {
                FAINT
            };
            p.text_center(&delta, mid, cy, 17.0, Weight::Bold, dc);
            if let (Some(va), Some(vb)) = (va, vb) {
                if delta.ends_with('%') && va > 0.0 && vb > 0.0 {
                    let top = va.max(vb);
                    let bw = (w - 2.0 * M) * 0.5 - 88.0;
                    let yb = y + rh * 0.78;
                    p.rect(mid - 68.0 - bw * (va / top) as f32, yb, bw * (va / top) as f32, 5.0, 2.5, alpha(LIME, 0.8));
                    p.rect(mid + 68.0, yb, bw * (vb / top) as f32, 5.0, 2.5, alpha(CYAN, 0.8));
                }
            }
        };
        let (ca, cb) = (a.composite_now(), b.composite_now());
        let cdiff = a.summary_delta(b, ca, cb);
        draw_row(
            p,
            0,
            lang.pick("综合分", "Composite"),
            ca,
            cb,
            ca.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into()),
            cb.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into()),
            cdiff,
        );
        if let Some((label, common)) = &shared {
            let [sa, sb] = [common.a, common.b].map(|v| format!("{v:.0}"));
            draw_row(p, 1, label, Some(common.a), Some(common.b), sa, sb, common.delta());
        }
        for (i, id) in TestId::ALL.into_iter().enumerate() {
            let bt = BenchTest::Basic(id);
            let (ta, tb) = (a.test(id), b.test(id));
            let va = ta.filter(|t| t.status == TestStatus::Pass).map(|t| t.value);
            let vb = tb.filter(|t| t.status == TestStatus::Pass).map(|t| t.value);
            let show = |t: Option<&TestResult>| match t {
                Some(t) if t.status == TestStatus::Pass => test_value_text(bt, t.value),
                Some(t) => t.status.as_str().into(),
                None => "—".into(),
            };
            draw_row(p, i + first_test, test_name(lang, bt), va, vb, show(ta), show(tb), a.test_delta(b, bt));
        }
    } else {
        // Full summary: Coverage + Official/Partial + commands + Group rollups
        let commands = [a.commands(), b.commands()];
        let features = [a.features(), b.features()];
        let command_row = 2 + usize::from(shared.is_some());
        let feature_row = command_row + usize::from(commands != [None, None]);
        let first_group = feature_row + usize::from(features != [None, None]);
        let rows = FullGroup::ALL.len() + first_group;
        let rh = (rows_bottom - rows_top) / rows as f32;
        let draw_line = |p: &mut Painter, i: usize, label: &str, sa: &str, sb: &str, delta: &str, dc: Color| {
            let y = rows_top + i as f32 * rh;
            if i.is_multiple_of(2) {
                p.rect(M, y, w - 2.0 * M, rh, 6.0, alpha(PANEL, 0.7));
            }
            let cy = y + rh / 2.0;
            let l = p.fit(label, (mid - M - 160.0).max(120.0), 16.0, Weight::Bold);
            p.text_mid(&l, M + 12.0, cy, 16.0, Weight::Bold, TEXT);
            let saw = p.measure(sa, 16.0, Weight::Bold);
            p.text_mid(sa, mid - 66.0 - saw, cy, 16.0, Weight::Bold, LIME);
            p.text_mid(sb, mid + 66.0, cy, 16.0, Weight::Bold, CYAN);
            p.text_center(delta, mid, cy, 16.0, Weight::Bold, dc);
        };
        let cov_d = a.coverage.passed as i64 - b.coverage.passed as i64;
        let cov_s = if cov_d > 0 {
            format!("+{cov_d}")
        } else if cov_d < 0 {
            format!("{cov_d}")
        } else {
            "±0".into()
        };
        draw_line(
            p,
            0,
            lang.pick("覆盖通过率", "Coverage"),
            &a.coverage.ratio_str(),
            &b.coverage.ratio_str(),
            &cov_s,
            if cov_d > 0 {
                LIME
            } else if cov_d < 0 {
                CORAL
            } else {
                MUTED
            },
        );
        let (pa, pb) = (
            a.composite_now().or_else(|| a.partial_composite_now()),
            b.composite_now().or_else(|| b.partial_composite_now()),
        );
        let pdiff = a.summary_delta(b, pa, pb);
        draw_line(
            p,
            1,
            lang.pick("综合 / 部分均值", "Score / Partial"),
            &pa.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into()),
            &pb.map(|v| format!("{v:.0}")).unwrap_or_else(|| "—".into()),
            &pdiff,
            if pdiff.starts_with('+') {
                LIME
            } else if pdiff.starts_with('-') {
                CYAN
            } else {
                FAINT
            },
        );
        if let Some((label, common)) = &shared {
            let [sa, sb] = [common.a, common.b].map(|v| format!("{v:.0}"));
            draw_line(p, 2, label, &sa, &sb, &common.delta(), if common.a >= common.b { LIME } else { CYAN });
        }
        // More is better, if both sides are about the same version.
        let more = |x: usize, y: usize| match x as i64 - y as i64 {
            0 => ("±0".to_string(), MUTED),
            d => (format!("{d:+}"), if d > 0 { LIME } else { CORAL }),
        };
        if feature_row > command_row {
            let [sa, sb] = commands.map(|c| c.map_or("—".into(), CommandCoverage::ratio_str));
            let (delta, dc) = match commands {
                [Some(x), Some(y)] if x.version == y.version => more(x.working as usize, y.working as usize),
                _ => ("—".to_string(), FAINT),
            };
            draw_line(p, command_row, lang.pick("可用的 API 命令", "Working API commands"), &sa, &sb, &delta, dc);
        }
        if first_group > feature_row {
            // How many are at work says more than how many there are.
            let (label, counts) = match [a.extensions(), b.extensions()] {
                [Some(x), Some(y)] => (
                    lang.pick("试用有效的扩展与功能", "Extensions at work"),
                    [Some(x.working.len()), Some(y.working.len())],
                ),
                _ => (lang.pick("扩展", "Extensions"), features.map(|f| f.map(|f| f.extensions.len()))),
            };
            let [sa, sb] = counts.map(|n| n.map_or("—".into(), |n| n.to_string()));
            let (delta, dc) = match counts {
                [Some(x), Some(y)] => more(x, y),
                _ => ("—".to_string(), FAINT),
            };
            draw_line(p, feature_row, label, &sa, &sb, &delta, dc);
        }
        for (gi, g) in FullGroup::ALL.into_iter().enumerate() {
            let group_tests: Vec<FullTestId> = FullTestId::ALL.into_iter().filter(|t| t.spec().group == g).collect();
            let stats = |r: &BenchResult| {
                let (mut pass, mut app_cnt, mut ratios) = (0u32, 0u32, Vec::new());
                for &id in &group_tests {
                    if let Some(t) = r.full_test(id) {
                        if t.status != TestStatus::Unsupported {
                            app_cnt += 1;
                            if t.status == TestStatus::Pass && t.verified && t.value.is_finite() && t.value > 0. {
                                pass += 1;
                                ratios.push(score::score_full(id, t.value));
                            }
                        }
                    }
                }
                let mean =
                    if ratios.is_empty() { None } else { Some(ratios.iter().sum::<f64>() / ratios.len() as f64) };
                (pass, app_cnt, mean)
            };
            let (pa_n, pa_a, pa_m) = stats(a);
            let (pb_n, pb_a, pb_m) = stats(b);
            let sa = if pa_a == 0 { "N/A".into() } else { format!("{pa_n}/{pa_a}") };
            let sb = if pb_a == 0 { "N/A".into() } else { format!("{pb_n}/{pb_a}") };
            let issue = a.comparison_issue(b, group_tests.iter().copied().map(BenchTest::Full));
            let (delta, dc) = match (issue, pa_m, pb_m) {
                (Some(reason), Some(_), Some(_)) if pa_n == pb_n => (reason.into(), AMBER),
                (None, Some(x), Some(y)) if pa_n == pb_n => {
                    let s = score::percent(x, y);
                    let c = if x >= y { LIME } else { CYAN };
                    (s, c)
                }
                _ if pa_n > pb_n => (format!("+{} pass", pa_n - pb_n), LIME),
                _ if pa_n < pb_n => (format!("-{} pass", pb_n - pa_n), CORAL),
                _ => ("—".into(), FAINT),
            };
            let label = format!("{} {}", g.spec().code, lang.pick(g.spec().zh, g.spec().en));
            draw_line(p, gi + first_group, &label, &sa, &sb, &delta, dc);
        }
    }

    if show_notes {
        let mut notes: Vec<String> = Vec::new();
        if !clocks.is_empty() {
            notes.push(format!("{} {}", lang.pick("频率上限", "Clock limits"), clocks.join(" · ")));
        }
        for c in &caveats {
            notes.push(match *c {
                "bench" => lang.pick("测试版本不同", "different bench version").into(),
                "suite" => lang.pick("套件不同 (Basic vs Full)", "Basic vs Full").into(),
                "api" => lang.pick("跨 API 对比（含接口与驱动开销）", "cross-API diff").into(),
                "api_version" => tr(
                    lang,
                    format!("Vulkan 版本不同（{} vs {}）", a.api_display_label(), b.api_display_label()),
                    format!("Vulkan API version differs ({} vs {})", a.api_display_label(), b.api_display_label()),
                ),
                "dialect" => tr(
                    lang,
                    format!("目标方言不同（{} vs {}）", a.api_target_dialect(), b.api_target_dialect()),
                    format!("target dialect differs ({} vs {})", a.api_target_dialect(), b.api_target_dialect()),
                ),
                "driver" => lang.pick("驱动版本不同", "different GPU driver").into(),
                "platform" => lang.pick("平台不同", "different platform").into(),
                "system" => lang.pick("系统/内核不同", "different OS/kernel").into(),
                _ => lang.pick("含软件渲染", "includes software renderer").into(),
            });
        }
        let prefix = lang.pick("注：", "Note: ");
        let line = p.fit(&format!("{prefix}{}", notes.join(" · ")), w - 2.0 * M, 15.0, Weight::Regular);
        p.text_mid(&line, M, h - 80.0 - 10.0, 15.0, Weight::Regular, AMBER);
    }

    hints
}

/// What only A and what only B offers, side by side.
fn feature_page(app: &App, p: &mut Painter, a: &BenchResult, b: &BenchResult, top: f32, bottom: f32) {
    let (w, lang) = (p.w, app.lang);
    let (Some(fa), Some(fb)) = (a.features(), b.features()) else {
        let msg = lang.pick(
            "扩展、格式和上限只记在 0.5.0 起的完整测试里。",
            "Only Full runs since version 0.5.0 know extensions, formats and limits.",
        );
        p.text_center(msg, w / 2.0, (top + bottom) / 2.0, 18.0, Weight::Regular, MUTED);
        return;
    };
    let (cw, line) = ((w - 2.0 * M - 24.0) / 2.0, 21.0);
    let first = top + 42.0;
    let visible = ((bottom - first - 6.0) / line) as usize;
    let sides = [("A", LIME, fa, a), ("B", CYAN, fb, b)];
    let all_lines = feature_lines(a, b, lang == Lang::Zh);
    for (side, ((name, color, all, result), lines)) in sides.into_iter().zip(all_lines).enumerate() {
        let x = M + side as f32 * (cw + 24.0);
        p.rect(x, top, cw, bottom - top, 10.0, alpha(PANEL, 0.72));
        let title = tr(lang, format!("只有 {name} 有"), format!("Only in {name}"));
        let tw = p.text(&title, x + 14.0, top + 10.0, 18.0, Weight::Bold, color);
        let mut has =
            tr(lang, format!("共 {} 个扩展", all.extensions.len()), format!("{} extensions", all.extensions.len()));
        if !all.optional.is_empty() {
            let n = all.optional.len();
            has += &tr(lang, format!("、{n} 项可选功能"), format!(", {n} optional features"));
        }
        if let Some(e) = result.extensions() {
            let (n, of) = (e.working.len(), e.offered());
            has = tr(lang, format!("试用 {of} 个，有效 {n} 个"), format!("{n} of {of} tried ones work"));
        }
        let has = p.fit(&has, cw - tw - 42.0, 14.0, Weight::Regular);
        let hw = p.measure(&has, 14.0, Weight::Regular);
        p.text(&has, x + cw - 14.0 - hw, top + 13.0, 14.0, Weight::Regular, MUTED);
        if lines.is_empty() {
            p.text(lang.pick("没有", "Nothing"), x + 14.0, first, 15.0, Weight::Regular, FAINT);
        }
        let start = app.cmp_scroll.min(lines.len().saturating_sub(visible));
        for (i, l) in lines[start..].iter().take(visible).enumerate() {
            let y = first + i as f32 * line;
            if l.heading {
                p.text(&l.text, x + 14.0, y, 15.0, Weight::Bold, AMBER);
                continue;
            }
            let text = p.fit(&l.text, cw - 40.0, 14.0, Weight::Regular);
            let tw = p.text(&text, x + 26.0, y, 14.0, Weight::Regular, TEXT);
            let note = p.fit(&l.note, (cw - tw - 52.0).max(0.0), 13.0, Weight::Regular);
            p.text(&note, x + 38.0 + tw, y + 1.0, 13.0, Weight::Regular, MUTED);
        }
        // Where this part of the list is.
        if lines.len() > visible {
            let (track, share) = (bottom - first - 10.0, visible as f32 / lines.len() as f32);
            let at = start as f32 / lines.len() as f32;
            p.rect(x + cw - 8.0, first + track * at, 4.0, track * share, 2.0, alpha(color, 0.6));
        }
    }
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
