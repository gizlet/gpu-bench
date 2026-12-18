//! Screens, API selector (`L1 / R1`), suite navigation and controls.

use crate::api::{ApiAvailability, ApiInfo, GraphicsApi, Suite};
use crate::bench::{Plan, Runner};
use crate::device::Thermo;
use crate::input::{Button, Controls};
use crate::result::{BenchResult, DeviceInfo};
use crate::score::{BenchTest, FullTestId, TestId};
use crate::store::{self, Saved};
use crate::text::Lang;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Home,
    Pick,
    Run,
    Result,
    Compare,
}

/// Home menu entries: Basic, Full, Single test, Thermal stress, Results & Compare.
pub const MENU: usize = 5;

pub struct App {
    pub lang: Lang,
    pub screen: Screen,
    pub since: f64,
    pub now: f64,
    pub apis: [ApiAvailability; 3],
    pub api: GraphicsApi,
    pub allow_software: bool,
    pub menu: usize,
    pub pick_suite: Suite,
    pub pick: usize,
    pub res_idx: usize,
    pub res_expand: bool,
    pub runner: Option<Runner>,
    /// The result on the result screen.
    pub shown: Option<BenchResult>,
    pub saved_to: Option<Result<String, String>>,
    /// Non-stress runs this device can see, newest first.
    pub results: Vec<Saved>,
    /// Optional API filter on Compare (`None` = All APIs).
    pub cmp_filter: Option<GraphicsApi>,
    /// Compare slots A and B (indices into `filtered_results()`).
    pub cmp: [usize; 2],
    pub slot: usize,
    pub cmp_detail: bool,
    pub cmp_scroll: usize,
    pub device: DeviceInfo,
    pub thermo: Thermo,
    /// Timed seconds per Basic test.
    pub seconds: f64,
    /// Timed seconds per Full test.
    pub full_seconds: f64,
    pub stress_seconds: f64,
    pub native: bool,
    pub can_quit: bool,
    pub quit: bool,
    /// Set when a run finishes.
    pub finished: Option<BenchResult>,
}

impl App {
    pub fn new(device: DeviceInfo, apis: [ApiAvailability; 3], thermo: Thermo, now: f64, allow_software: bool) -> App {
        let default_api = [GraphicsApi::Gles3, GraphicsApi::Gles2, GraphicsApi::Vulkan]
            .into_iter()
            .find(|&a| apis.iter().any(|p| p.api == a && p.available))
            .unwrap_or(GraphicsApi::Gles3);
        App {
            lang: Lang::detect(),
            screen: Screen::Home,
            since: now,
            now,
            apis,
            api: default_api,
            allow_software,
            menu: 0,
            pick_suite: Suite::Basic,
            pick: 0,
            res_idx: 0,
            res_expand: false,
            runner: None,
            shown: None,
            saved_to: None,
            results: Vec::new(),
            cmp_filter: None,
            cmp: [0, 1],
            slot: 0,
            cmp_detail: false,
            cmp_scroll: 0,
            device,
            thermo,
            seconds: 5.0,
            full_seconds: 2.0,
            stress_seconds: 180.0,
            native: true,
            can_quit: !cfg!(target_os = "emscripten"),
            quit: false,
            finished: None,
        }
        .reloaded()
    }

    fn reloaded(mut self) -> App {
        self.reload();
        self
    }

    pub fn reload(&mut self) {
        self.results = store::list().into_iter().filter(|s| s.result.stress.is_none()).collect();
        self.clamp_compare();
    }

    fn clamp_compare(&mut self) {
        let n = self.filtered_results().len();
        if n <= 1 {
            self.cmp = [0, 0];
        } else {
            self.cmp[0] = self.cmp[0].min(n - 1);
            self.cmp[1] = self.cmp[1].min(n - 1);
            if self.cmp[0] == self.cmp[1] {
                self.cmp[1] = (self.cmp[0] + 1) % n;
            }
        }
    }

    pub fn api_status(&self, api: GraphicsApi) -> &ApiAvailability {
        self.apis.iter().find(|a| a.api == api).unwrap_or(&self.apis[0])
    }

    pub fn active_api(&self) -> &ApiAvailability {
        self.api_status(self.api)
    }

    pub fn active_api_info(&self) -> ApiInfo {
        self.active_api().info.clone().unwrap_or_else(|| ApiInfo {
            api: self.api,
            driver_vendor: self.device.gl_vendor.clone(),
            driver_renderer: self.device.gl_renderer.clone(),
            driver_version: self.device.gl_version.clone(),
            shader_version: self.device.glsl_version.clone(),
            software_renderer: self.device.software_renderer,
            ..ApiInfo::default()
        })
    }

    /// Latest Basic result for `api` (with composite or any basic run).
    pub fn latest_basic(&self, api: GraphicsApi) -> Option<&BenchResult> {
        self.results
            .iter()
            .map(|s| &s.result)
            .find(|r| r.api == api && r.suite == Suite::Basic && r.composite_now().is_some())
            .or_else(|| self.results.iter().map(|s| &s.result).find(|r| r.api == api && r.suite == Suite::Basic))
    }

    /// Latest Full result for `api`.
    pub fn latest_full(&self, api: GraphicsApi) -> Option<&BenchResult> {
        self.results.iter().map(|s| &s.result).find(|r| r.api == api && r.suite == Suite::Full)
    }

    pub fn pick_tests(&self) -> Vec<BenchTest> {
        BenchTest::for_suite(self.pick_suite)
    }

    pub fn go(&mut self, screen: Screen) {
        self.screen = screen;
        self.since = self.now;
    }

    pub fn start(&mut self, plan: Plan) {
        let info = self.api_status(plan.api).info.clone().unwrap_or_else(|| self.active_api_info());
        self.runner = Some(Runner::new(plan, self.device.clone(), info, self.thermo.clone(), self.now));
        self.go(Screen::Run);
    }

    pub fn plan_basic(&self) -> Plan {
        Plan::basic(self.api, self.seconds, self.native, self.allow_software)
    }

    pub fn plan_full(&self) -> Plan {
        Plan::full(self.api, self.full_seconds, self.allow_software)
    }

    pub fn filtered_results(&self) -> Vec<&Saved> {
        self.results.iter().filter(|s| self.cmp_filter.is_none_or(|api| s.result.api == api)).collect()
    }

    fn cycle_cmp_filter(&mut self, forward: bool) {
        const FILTERS: [Option<GraphicsApi>; 4] =
            [None, Some(GraphicsApi::Gles2), Some(GraphicsApi::Gles3), Some(GraphicsApi::Vulkan)];
        let idx = FILTERS.iter().position(|f| *f == self.cmp_filter).unwrap_or(0);
        let next = if forward { (idx + 1) % FILTERS.len() } else { (idx + FILTERS.len() - 1) % FILTERS.len() };
        self.cmp_filter = FILTERS[next];
        self.cmp = [0, 1];
        self.cmp_scroll = 0;
        self.clamp_compare();
    }

    pub fn update(&mut self, c: &Controls, now: f64) {
        self.now = now;
        if c.pressed(Button::Select) && self.screen != Screen::Run {
            self.lang = self.lang.toggle();
        }
        match self.screen {
            Screen::Home => {
                if c.pressed(Button::L1) {
                    self.api = self.api.prev();
                }
                if c.pressed(Button::R1) {
                    self.api = self.api.next();
                }
                if c.nav(Button::Up) {
                    self.menu = (self.menu + MENU - 1) % MENU;
                }
                if c.nav(Button::Down) {
                    self.menu = (self.menu + 1) % MENU;
                }
                if c.pressed(Button::A) {
                    let avail = self.active_api().available;
                    match self.menu {
                        0 if avail => self.start(self.plan_basic()),
                        1 if avail => self.start(self.plan_full()),
                        2 if avail => {
                            self.pick = 0;
                            self.go(Screen::Pick);
                        }
                        3 if avail => self.start(Plan::stress(self.api, self.stress_seconds, self.allow_software)),
                        4 => self.open_compare(None),
                        _ => {}
                    }
                } else if c.pressed(Button::B) && self.can_quit {
                    self.quit = true;
                }
            }
            Screen::Pick => {
                if c.pressed(Button::L1) {
                    self.api = self.api.prev();
                }
                if c.pressed(Button::R1) {
                    self.api = self.api.next();
                }
                if c.pressed(Button::X) {
                    self.pick_suite = match self.pick_suite {
                        Suite::Basic => Suite::Full,
                        Suite::Full => Suite::Basic,
                    };
                    self.pick = 0;
                }
                let tests = self.pick_tests();
                let n = tests.len();
                if c.nav(Button::Up) {
                    self.pick = (self.pick + n - 1) % n;
                }
                if c.nav(Button::Down) {
                    self.pick = (self.pick + 1) % n;
                }
                if c.pressed(Button::A) {
                    if let Some(&test) = tests.get(self.pick) {
                        if self.active_api().available && test.mode_for(self.api).is_applicable() {
                            let secs = if test.suite() == Suite::Full { self.full_seconds } else { self.seconds };
                            self.start(Plan::single(self.api, test, secs, self.native, self.allow_software));
                        }
                    }
                } else if c.pressed(Button::B) {
                    self.go(Screen::Home);
                }
            }
            Screen::Run => {
                if c.pressed(Button::B) {
                    self.runner = None;
                    self.go(Screen::Home);
                }
            }
            Screen::Result => {
                let n = self
                    .shown
                    .as_ref()
                    .map(|r| if r.suite == Suite::Full { FullTestId::ALL.len() } else { TestId::ALL.len() })
                    .unwrap_or(1);
                if c.nav(Button::Up) {
                    self.res_idx = (self.res_idx + n - 1) % n;
                }
                if c.nav(Button::Down) {
                    self.res_idx = (self.res_idx + 1) % n;
                }
                if c.pressed(Button::X) {
                    self.res_expand = !self.res_expand;
                }
                if c.pressed(Button::A) {
                    let shown = self.shown.clone();
                    self.open_compare(shown.as_ref());
                } else if c.pressed(Button::B) {
                    if self.res_expand {
                        self.res_expand = false;
                    } else {
                        self.go(Screen::Home);
                    }
                }
            }
            Screen::Compare => {
                if c.pressed(Button::L1) {
                    self.cycle_cmp_filter(false);
                }
                if c.pressed(Button::R1) {
                    self.cycle_cmp_filter(true);
                }
                if c.pressed(Button::X) && self.pair().is_some() {
                    self.cmp_detail = !self.cmp_detail;
                    self.cmp_scroll = 0;
                }
                let n = self.filtered_results().len();
                if self.cmp_detail {
                    let max_rows = self
                        .pair()
                        .map(|(a, b)| {
                            if a.suite == Suite::Full || b.suite == Suite::Full {
                                FullTestId::ALL.len()
                            } else {
                                TestId::ALL.len()
                            }
                        })
                        .unwrap_or(0);
                    if c.nav(Button::Up) {
                        self.cmp_scroll = self.cmp_scroll.saturating_sub(1);
                    }
                    if c.nav(Button::Down) && self.cmp_scroll + 1 < max_rows {
                        self.cmp_scroll += 1;
                    }
                } else if c.nav(Button::Up) || c.nav(Button::Down) {
                    self.slot ^= 1;
                }
                if n > 0 {
                    let s = &mut self.cmp[self.slot];
                    if c.nav(Button::Left) {
                        *s = (*s + n - 1) % n;
                    }
                    if c.nav(Button::Right) {
                        *s = (*s + 1) % n;
                    }
                }
                if c.pressed(Button::Y) {
                    self.cmp.swap(0, 1);
                }
                if c.pressed(Button::B) {
                    if self.cmp_detail {
                        self.cmp_detail = false;
                    } else {
                        self.go(if self.shown.is_some() { Screen::Result } else { Screen::Home });
                    }
                }
            }
        }
    }

    /// Opens the compare screen with `first` in slot A and the newest other result in slot B.
    pub fn open_compare(&mut self, first: Option<&BenchResult>) {
        self.cmp_filter = None;
        self.cmp_detail = false;
        self.cmp_scroll = 0;
        self.reload();
        let list = self.filtered_results();
        let a = first
            .and_then(|r| {
                list.iter()
                    .position(|s| s.result.ran_at == r.ran_at && s.result.api == r.api && s.result.suite == r.suite)
            })
            .unwrap_or(0);
        let b = (0..list.len()).find(|&i| i != a).unwrap_or(a);
        self.cmp = [a, b];
        self.slot = 0;
        if first.is_none() {
            self.shown = None;
        }
        self.go(Screen::Compare);
    }

    /// Moves on once the run in progress has finished.
    pub fn after_frame(&mut self) {
        let Some(runner) = self.runner.as_ref() else { return };
        if !runner.done() {
            return;
        }
        let runner = self.runner.take().unwrap();
        self.saved_to = runner.saved.clone();
        self.shown = Some(runner.result.clone());
        self.finished = Some(runner.result.clone());
        self.res_idx = 0;
        self.res_expand = false;
        self.reload();
        self.go(Screen::Result);
    }

    /// The compare screen's results, when there are two different ones in the current filter.
    pub fn pair(&self) -> Option<(&BenchResult, &BenchResult)> {
        let list = self.filtered_results();
        let a = &list.get(self.cmp[0])?.result;
        let b = &list.get(self.cmp[1])?.result;
        (self.cmp[0] != self.cmp[1]).then_some((a, b))
    }
}
