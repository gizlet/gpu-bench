//! Screens, API selector (`L1 / R1`), suite navigation and controls.

use crate::api::{ApiAvailability, ApiInfo, GraphicsApi, Suite};
use crate::bench::{Plan, Runner};
use crate::device::Thermo;
use crate::features::Line;
use crate::input::{Button, Controls};
use crate::rank::{rank, same_setup, Ranking};
use crate::result::{BenchResult, DeviceInfo, TestResult};
use crate::score::{BenchTest, FullTestId, TestId};
use crate::store::{self, Saved};
use crate::text::Lang;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Home,
    Pick,
    Run,
    Result,
    Rank,
    Compare,
}

/// What Compare shows of two results: groups of tests, every test, or what
/// only one of the two drivers offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpView {
    Summary,
    Tests,
    Features,
}

impl CmpView {
    fn next(self) -> Self {
        match self {
            CmpView::Summary => CmpView::Tests,
            CmpView::Tests => CmpView::Features,
            CmpView::Features => CmpView::Summary,
        }
    }
}

/// What only A and what only B offers. Nothing where a result does not say it.
pub fn feature_lines(a: &BenchResult, b: &BenchResult, zh: bool) -> [Vec<Line>; 2] {
    match (a.features(), b.features()) {
        (Some(fa), Some(fb)) => [fa.beyond(fb).lines(zh), fb.beyond(fa).lines(zh)],
        _ => Default::default(),
    }
}

/// Home menu entries: Basic, Full, Single test, Thermal stress, Ranking & Compare.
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
    /// Non-stress runs this device can see, newest first, then the reference results.
    pub results: Vec<Saved>,
    /// Places of the runs of `rank_suite` on `api`.
    pub ranking: Ranking,
    pub rank_suite: Suite,
    /// The selected place.
    pub rank_at: usize,
    /// The run that the others are compared with (an index into `results`).
    pub rank_base: usize,
    /// Optional API filter on Compare (`None` = All APIs).
    pub cmp_filter: Option<GraphicsApi>,
    /// Compare slots A and B (indices into `filtered_results()`).
    pub cmp: [usize; 2],
    pub slot: usize,
    pub cmp_view: CmpView,
    pub cmp_scroll: usize,
    /// The screen that Compare goes back to.
    pub cmp_from: Screen,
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
            ranking: Ranking::default(),
            rank_suite: Suite::Basic,
            rank_at: 0,
            rank_base: 0,
            cmp_filter: None,
            cmp: [0, 1],
            slot: 0,
            cmp_view: CmpView::Summary,
            cmp_scroll: 0,
            cmp_from: Screen::Home,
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
        self.results.extend(store::references());
        self.clamp_compare();
    }

    /// The runs that are not reference results, newest first.
    pub fn own_results(&self) -> impl Iterator<Item = &BenchResult> {
        self.results.iter().filter(|s| !s.reference).map(|s| &s.result)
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

    /// The newest run of a whole suite on `api`, or the newest one with a
    /// composite if there is any.
    pub fn latest(&self, api: GraphicsApi, suite: Suite) -> Option<&BenchResult> {
        let runs = || self.own_results().filter(move |r| r.api == api && r.suite == suite && r.is_whole_suite());
        match suite {
            Suite::Basic => runs().find(|r| r.composite_now().is_some()).or_else(|| runs().next()),
            Suite::Full => runs().next(),
        }
    }

    /// What the newest run of `test` on `api` gave, on its own or in its suite.
    pub fn latest_test(&self, api: GraphicsApi, test: BenchTest) -> Option<&TestResult> {
        self.own_results().filter(|r| r.api == api && r.is_current(test)).find_map(|r| r.test_any(test))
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

    fn is_filtered_in(&self, s: &Saved) -> bool {
        self.cmp_filter.is_none_or(|api| s.result.api == api)
    }

    pub fn filtered_results(&self) -> Vec<&Saved> {
        self.results.iter().filter(|s| self.is_filtered_in(s)).collect()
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
                        4 => self.open_rank(None),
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
                    if let Some(shown) = self.shown.clone().filter(|r| r.stress.is_none()) {
                        self.open_rank(Some(&shown));
                    }
                } else if c.pressed(Button::B) {
                    if self.res_expand {
                        self.res_expand = false;
                    } else {
                        self.go(Screen::Home);
                    }
                }
            }
            Screen::Rank => {
                if c.pressed(Button::L1) || c.pressed(Button::R1) {
                    self.api = if c.pressed(Button::L1) { self.api.prev() } else { self.api.next() };
                    self.rank_from(None);
                }
                if c.pressed(Button::X) {
                    self.rank_by(match self.rank_suite {
                        Suite::Basic => Suite::Full,
                        Suite::Full => Suite::Basic,
                    });
                }
                let n = self.ranking.places.len();
                if n > 0 && c.nav(Button::Up) {
                    self.rank_at = (self.rank_at + n - 1) % n;
                }
                if n > 0 && c.nav(Button::Down) {
                    self.rank_at = (self.rank_at + 1) % n;
                }
                if c.pressed(Button::Y) {
                    if let Some(place) = self.ranking.places.get(self.rank_at) {
                        self.rank_base = place.at;
                    }
                }
                if c.pressed(Button::A) {
                    if let Some((a, b)) = self.rank_pair() {
                        self.open_compare(a, b, Screen::Rank);
                    }
                } else if c.pressed(Button::B) {
                    self.go(if self.shown.is_some() { Screen::Result } else { Screen::Home });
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
                    self.cmp_view = self.cmp_view.next();
                    self.cmp_scroll = 0;
                }
                let n = self.filtered_results().len();
                if self.cmp_view != CmpView::Summary {
                    let rows = self.pair().map_or(0, |(a, b)| match self.cmp_view {
                        CmpView::Features => feature_lines(a, b, true).iter().map(Vec::len).max().unwrap_or(0),
                        _ if a.suite == Suite::Full || b.suite == Suite::Full => FullTestId::ALL.len(),
                        _ => TestId::ALL.len(),
                    });
                    // The lists of features are long.
                    let step = if self.cmp_view == CmpView::Features { 5 } else { 1 };
                    if c.nav(Button::Up) {
                        self.cmp_scroll = self.cmp_scroll.saturating_sub(step);
                    }
                    if c.nav(Button::Down) && self.cmp_scroll + step < rows {
                        self.cmp_scroll += step;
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
                    if self.cmp_view != CmpView::Summary {
                        self.cmp_view = CmpView::Summary;
                        self.cmp_scroll = 0;
                    } else {
                        self.go(self.cmp_from);
                    }
                }
            }
        }
    }

    /// Opens the ranking at `run`, or at the newest one from the home menu. A
    /// single test has no place in it, so that goes straight to Compare.
    pub fn open_rank(&mut self, run: Option<&BenchResult>) {
        self.reload();
        let Some(run) = run else {
            self.shown = None;
            let newest = self.own_results().find(|r| r.api == self.api && r.is_whole_suite()).map(|r| r.suite);
            self.rank_suite = newest.unwrap_or(self.rank_suite);
            self.rank_from(None);
            return self.go(Screen::Rank);
        };
        self.api = run.api;
        self.rank_suite = run.suite;
        let at = self.results.iter().position(|s| s.result.same_run(run)).unwrap_or_else(|| {
            // It could not be saved, but it can still be ranked.
            self.results.insert(0, Saved { source: String::new(), reference: false, result: run.clone() });
            0
        });
        if run.is_whole_suite() {
            self.rank_from(Some(at));
            return self.go(Screen::Rank);
        }
        let same = |s: &Saved| s.result.api == run.api && run.tests.keys().any(|k| s.result.tests.contains_key(k));
        let others = || (0..self.results.len()).filter(|&i| i != at);
        let other = others().find(|&i| same(&self.results[i])).or_else(|| others().next());
        self.open_compare(at, other.unwrap_or(at), Screen::Result);
    }

    pub fn rank_by(&mut self, suite: Suite) {
        self.rank_suite = suite;
        self.rank_from(None);
    }

    /// Ranks the results anew. What the others are compared with is `run`, in a
    /// place of its own, or else the place of this device's newest run.
    fn rank_from(&mut self, run: Option<usize>) {
        let here =
            |s: &Saved| s.result.device.model == self.device.model && s.result.device.platform == self.device.platform;
        let listed = |s: &Saved| {
            !s.reference && s.result.api == self.api && s.result.suite == self.rank_suite && s.result.is_whole_suite()
        };
        let newest =
            self.results.iter().find(|s| listed(s) && here(s)).or_else(|| self.results.iter().find(|s| listed(s)));
        let ranking = rank(&self.results, self.api, self.rank_suite, run.as_slice());
        let place = run.and_then(|at| ranking.find(at)).or_else(|| {
            let newest = newest?;
            ranking.places.iter().position(|p| same_setup(&self.results[p.at], newest))
        });
        self.rank_at = place.unwrap_or(0);
        self.ranking = ranking;
        self.rank_base = self.ranking.places.get(self.rank_at).map_or(0, |p| p.at);
    }

    /// The selected run and the one to compare it with, or the best other run
    /// if that is the selected one.
    pub fn rank_pair(&self) -> Option<(usize, usize)> {
        let at = self.ranking.places.get(self.rank_at)?.at;
        if at != self.rank_base {
            return Some((at, self.rank_base));
        }
        self.ranking.places.iter().find(|p| p.at != at).map(|p| (at, p.at))
    }

    /// Opens the compare screen with two of `results` in the slots A and B.
    pub fn open_compare(&mut self, a: usize, b: usize, from: Screen) {
        let api = |i: usize| self.results.get(i).map(|s| s.result.api);
        self.cmp_filter = if api(a) == api(b) { api(a) } else { None };
        self.cmp_view = CmpView::Summary;
        self.cmp_scroll = 0;
        // The slots count within the filter.
        let place = |i: usize| self.results[..i].iter().filter(|s| self.is_filtered_in(s)).count();
        self.cmp = [place(a), place(b)];
        self.slot = 0;
        self.cmp_from = from;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::TestStatus;
    use crate::result::samples::{sample_basic, sample_full};
    use gizlet_device_input::{Frame, InputConfig, Raw};

    fn press(app: &mut App, c: &mut Controls, key: &str) {
        let config = InputConfig::default();
        for keys in [&[key][..], &[]] {
            let mut raw = Raw::default();
            keys.iter().for_each(|k| raw.set_key(k));
            c.update(&Frame { mapped: config.resolve(&raw), ..Frame::default() }, 1.0 / 60.0);
            app.update(c, app.now + 1.0 / 60.0);
        }
    }

    fn app_with(results: Vec<BenchResult>) -> App {
        let apis = GraphicsApi::ALL.map(|api| ApiAvailability::unavailable(api, "", ""));
        let mut app = App::new(results[0].device.clone(), apis, Thermo::default(), 0.0, false);
        app.results =
            results.into_iter().map(|result| Saved { source: String::new(), reference: false, result }).collect();
        app
    }

    #[test]
    fn the_buttons_of_the_ranking_choose_what_is_compared() {
        const MESA: &str = "OpenGL ES 3.1 Mesa 26.3.2";
        let mut g31 = sample_full(1.3, GraphicsApi::Gles3, "OpenGL ES 3.1 Gizlet G31");
        g31.tests.get_mut("query_fence").unwrap().status = TestStatus::Fail;
        let mut app = app_with(vec![
            g31,
            sample_full(1.0, GraphicsApi::Vulkan, "Vulkan 1.0.354 (drv 0x6802008)"),
            sample_full(1.0, GraphicsApi::Gles3, MESA),
            sample_basic(1.0, GraphicsApi::Gles3),
        ]);
        let mut c = Controls::with_config(InputConfig::default(), false);
        app.api = GraphicsApi::Gles3;
        app.rank_by(Suite::Full);
        app.go(Screen::Rank);
        // The newest run is the baseline, and incomplete runs come last.
        assert_eq!(app.ranking.places.iter().map(|p| p.at).collect::<Vec<_>>(), [2, 0]);
        assert_eq!((app.rank_at, app.rank_base, app.rank_pair()), (1, 0, Some((0, 2))));
        let compared = |app: &App| {
            assert_eq!(app.screen, Screen::Compare);
            let (a, b) = app.pair().unwrap();
            (a.driver_name(), b.driver_name())
        };
        press(&mut app, &mut c, "Enter");
        assert_eq!(compared(&app), ("G31".into(), "Mesa 26.3.2".into()));
        press(&mut app, &mut c, "KeyJ");
        assert_eq!(app.screen, Screen::Rank);

        press(&mut app, &mut c, "ArrowUp");
        press(&mut app, &mut c, "Enter");
        assert_eq!(compared(&app), ("Mesa 26.3.2".into(), "G31".into()));
        press(&mut app, &mut c, "KeyJ");
        press(&mut app, &mut c, "KeyU");
        assert_eq!((app.rank_at, app.rank_base), (0, 2));
        press(&mut app, &mut c, "ArrowDown");
        assert_eq!(app.rank_pair(), Some((0, 2)));

        // Nothing to compare a single place with.
        press(&mut app, &mut c, "KeyI");
        assert_eq!((app.rank_suite, app.ranking.places.len(), app.rank_base), (Suite::Basic, 1, 3));
        press(&mut app, &mut c, "Enter");
        assert_eq!(app.screen, Screen::Rank);
        press(&mut app, &mut c, "KeyI");
        press(&mut app, &mut c, "KeyE");
        assert_eq!((app.api, app.rank_base), (GraphicsApi::Vulkan, 1));
        press(&mut app, &mut c, "KeyE");
        assert!(app.ranking.places.is_empty() && app.rank_pair().is_none());
        press(&mut app, &mut c, "ArrowDown");
        press(&mut app, &mut c, "KeyU");
        press(&mut app, &mut c, "KeyJ");
        assert_eq!(app.screen, Screen::Home);
    }

    #[test]
    fn a_run_has_a_place_of_its_own_only_right_after_it() {
        let run = |speed: f64, second: u32| {
            let mut r = sample_full(speed, GraphicsApi::Gles3, "OpenGL ES 3.1 Mesa 26.3.2");
            r.ran_at = format!("2026-12-31T00:00:{second:02}Z");
            r
        };
        let mut app = app_with(vec![run(0.9, 2), run(1.0, 1)]);
        app.api = GraphicsApi::Gles3;
        app.rank_by(Suite::Full);
        assert_eq!(app.ranking.places.iter().map(|p| (p.at, p.runs)).collect::<Vec<_>>(), [(1, 2)]);
        assert_eq!((app.rank_at, app.rank_base), (0, 1));
        app.rank_from(Some(0));
        assert_eq!(app.ranking.places.iter().map(|p| p.at).collect::<Vec<_>>(), [1, 0]);
        assert_eq!((app.rank_at, app.rank_base, app.rank_pair()), (1, 0, Some((0, 1))));
    }

    #[test]
    fn a_single_test_does_not_pass_for_a_whole_suite() {
        let gles3 = |keep: Option<&str>, speed: f64| {
            let mut r = sample_full(speed, GraphicsApi::Gles3, "OpenGL ES 3.1 Mesa 26.3.2");
            r.tests.retain(|key, _| keep.is_none_or(|k| k == key));
            r.finish();
            r
        };
        let app = app_with(vec![gles3(Some("fbo_keep_load"), 2.0), gles3(None, 1.0)]);
        let full = app.latest(GraphicsApi::Gles3, Suite::Full).unwrap();
        assert_eq!(full.passed_now(), (62, 62));
        assert!(app.latest(GraphicsApi::Gles3, Suite::Basic).is_none());
        // The list of tests shows what each one gave last.
        let speed = |id: FullTestId| {
            app.latest_test(GraphicsApi::Gles3, BenchTest::Full(id)).unwrap().value / id.spec().reference
        };
        assert!(
            (speed(FullTestId::FboKeepLoad) - 2.0).abs() < 1e-9 && (speed(FullTestId::FboMrtBlit) - 1.0).abs() < 1e-9
        );
        assert!(app.latest_test(GraphicsApi::Gles2, BenchTest::Full(FullTestId::FboKeepLoad)).is_none());
    }

    #[test]
    fn a_run_that_could_not_be_saved_is_ranked_too() {
        let mut run = sample_full(1.0, GraphicsApi::Gles2, "OpenGL ES 3.1 Mesa 26.3.2");
        run.ran_at = "2099-01-01T00:00:00Z".into();
        let mut app = app_with(vec![run.clone()]);
        app.shown = Some(run.clone());
        app.open_rank(Some(&run));
        assert_eq!((app.screen, app.api, app.rank_suite), (Screen::Rank, GraphicsApi::Gles2, Suite::Full));
        assert!(app.results[app.rank_base].result.same_run(&run));
        assert!(app.ranking.find(app.rank_base).is_some());

        // A single test goes to Compare, next to a run that has the test.
        run.tests.retain(|key, _| key == "fbo_keep_load");
        app.open_rank(Some(&run));
        assert_eq!((app.screen, app.cmp_from), (Screen::Compare, Screen::Result));
        let (a, b) = app.pair().unwrap();
        assert!(a.same_run(&run) && b.tests.contains_key("fbo_keep_load") && b.api == GraphicsApi::Gles2);
    }
}
