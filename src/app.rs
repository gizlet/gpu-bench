//! Screens and what the controls do on them.

use crate::bench::{Plan, Runner};
use crate::device::Thermo;
use crate::input::{Button, Controls};
use crate::result::{BenchResult, DeviceInfo};
use crate::score::TestId;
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

/// The home menu.
pub const MENU: usize = 4;

pub struct App {
    pub lang: Lang,
    pub screen: Screen,
    pub since: f64,
    pub now: f64,
    pub menu: usize,
    pub pick: usize,
    pub runner: Option<Runner>,
    /// The result on the result screen.
    pub shown: Option<BenchResult>,
    pub saved_to: Option<Result<String, String>>,
    /// Full runs this device can see, newest first.
    pub results: Vec<Saved>,
    /// The results in the compare screen's A and B slots.
    pub cmp: [usize; 2],
    pub slot: usize,
    pub device: DeviceInfo,
    pub thermo: Thermo,
    /// Timed seconds per test.
    pub seconds: f64,
    pub stress_seconds: f64,
    pub native: bool,
    pub can_quit: bool,
    pub quit: bool,
    /// Set when a run finishes, for the command line.
    pub finished: Option<BenchResult>,
}

impl App {
    pub fn new(device: DeviceInfo, thermo: Thermo, now: f64) -> App {
        App {
            lang: Lang::detect(),
            screen: Screen::Home,
            since: now,
            now,
            menu: 0,
            pick: 0,
            runner: None,
            shown: None,
            saved_to: None,
            results: Vec::new(),
            cmp: [0, 1],
            slot: 0,
            device,
            thermo,
            seconds: 5.0,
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
        let n = self.results.len();
        self.cmp = [self.cmp[0].min(n.saturating_sub(1)), self.cmp[1].min(n.saturating_sub(1))];
    }

    /// The newest full run with a composite score.
    pub fn latest(&self) -> Option<&BenchResult> {
        self.results.iter().map(|s| &s.result).find(|r| r.composite_now().is_some())
    }

    pub fn go(&mut self, screen: Screen) {
        self.screen = screen;
        self.since = self.now;
    }

    pub fn start(&mut self, plan: Plan) {
        self.runner = Some(Runner::new(plan, self.device.clone(), self.thermo.clone(), self.now));
        self.go(Screen::Run);
    }

    pub fn plan_all(&self) -> Plan {
        Plan::all(self.seconds, self.native)
    }

    pub fn update(&mut self, c: &Controls, now: f64) {
        self.now = now;
        if c.pressed(Button::Select) && self.screen != Screen::Run {
            self.lang = self.lang.toggle();
        }
        match self.screen {
            Screen::Home => {
                if c.nav(Button::Up) {
                    self.menu = (self.menu + MENU - 1) % MENU;
                }
                if c.nav(Button::Down) {
                    self.menu = (self.menu + 1) % MENU;
                }
                if c.pressed(Button::A) {
                    match self.menu {
                        0 => self.start(self.plan_all()),
                        1 => self.go(Screen::Pick),
                        2 => self.start(Plan::stress(self.stress_seconds)),
                        _ => self.open_compare(None),
                    }
                } else if c.pressed(Button::B) && self.can_quit {
                    self.quit = true;
                }
            }
            Screen::Pick => {
                let n = TestId::ALL.len();
                if c.nav(Button::Up) {
                    self.pick = (self.pick + n - 1) % n;
                }
                if c.nav(Button::Down) {
                    self.pick = (self.pick + 1) % n;
                }
                if c.pressed(Button::A) {
                    self.start(Plan::single(TestId::ALL[self.pick], self.seconds, self.native));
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
                if c.pressed(Button::A) {
                    let shown = self.shown.clone();
                    self.open_compare(shown.as_ref());
                } else if c.pressed(Button::B) {
                    self.go(Screen::Home);
                }
            }
            Screen::Compare => {
                let n = self.results.len();
                if c.nav(Button::Up) || c.nav(Button::Down) {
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
                    self.go(if self.shown.is_some() { Screen::Result } else { Screen::Home });
                }
            }
        }
    }

    /// Opens the compare screen with `first` in slot A and the newest other
    /// result in slot B.
    pub fn open_compare(&mut self, first: Option<&BenchResult>) {
        self.reload();
        let a = first
            .and_then(|r| self.results.iter().position(|s| s.result.ran_at == r.ran_at && s.result.device == r.device))
            .unwrap_or(0);
        let b = (0..self.results.len()).find(|&i| i != a).unwrap_or(a);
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
        self.reload();
        self.go(Screen::Result);
    }

    /// The compare screen's results, when there are two different ones.
    pub fn pair(&self) -> Option<(&BenchResult, &BenchResult)> {
        let a = &self.results.get(self.cmp[0])?.result;
        let b = &self.results.get(self.cmp[1])?.result;
        (self.cmp[0] != self.cmp[1]).then_some((a, b))
    }
}
