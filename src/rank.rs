//! The ranking: which runs of one API and suite are listed, and in what order.
//!
//! Each GPU, driver and device has one place, held by its best run. Runs that
//! passed every test come first, by their composite. The others follow by the
//! mean of the tests that they did pass.

use crate::api::{GraphicsApi, Suite};
use crate::result::BenchResult;
use crate::store::Saved;
use std::cmp::Ordering;

/// One line of the ranking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// Which of the ranked results it is.
    pub at: usize,
    /// How many runs of the same GPU, driver and device there are.
    pub runs: usize,
    pub score: Option<f64>,
    /// Whether every test passed, so that `score` is the official composite.
    pub official: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ranking {
    pub places: Vec<Place>,
    /// Runs left out because the tests have changed since.
    pub outdated: usize,
}

impl Ranking {
    pub fn find(&self, at: usize) -> Option<usize> {
        self.places.iter().position(|p| p.at == at)
    }

    /// The best score listed, for the length of the bars.
    pub fn top(&self) -> f64 {
        self.places.iter().filter_map(|p| p.score).fold(1.0, f64::max)
    }
}

/// Two runs with the same setup measured the same thing. The clock limits are
/// part of it, so a device has a place for each setting of its clocks.
type Setup = (bool, String, String, String, String, Vec<(&'static str, u32)>);

fn setup(s: &Saved) -> Setup {
    let r = &s.result;
    let (driver, version) = r.driver();
    // A driver that does not tell its version is as new as the system.
    let version = version.unwrap_or_else(|| r.device.os.clone());
    let device = format!("{} {}", r.device.short(), r.device.platform);
    (s.reference, device, r.gpu_name(), driver, version, r.device.clock_limits().collect())
}

pub fn same_setup(a: &Saved, b: &Saved) -> bool {
    setup(a) == setup(b)
}

fn place(s: &Saved, at: usize) -> Place {
    let official = s.result.composite_now();
    // Compared with itself, a run shares all the tests that it passed.
    let passed = || s.result.common(&s.result).map(|c| c.a);
    Place { at, runs: 1, score: official.or_else(passed), official: official.is_some() }
}

/// Best first: complete runs before incomplete ones, then by score.
fn better(a: &Place, b: &Place) -> Ordering {
    let key = |p: &Place| p.score.unwrap_or(0.0);
    b.official.cmp(&a.official).then(key(b).total_cmp(&key(a))).then(a.at.cmp(&b.at))
}

/// Ranks the runs of `suite` on `api`. The runs in `keep` have places of their
/// own even where a better run of the same setup exists.
pub fn rank(results: &[Saved], api: GraphicsApi, suite: Suite, keep: &[usize]) -> Ranking {
    let mut ranking = Ranking::default();
    let mut setups: Vec<Setup> = Vec::new();
    for (at, s) in results.iter().enumerate() {
        let r = &s.result;
        if r.api != api || r.suite != suite || r.stress.is_some() {
            continue;
        }
        if !r.is_whole_suite() {
            ranking.outdated += usize::from(is_outdated(r));
            continue;
        }
        let new = place(s, at);
        let key = setup(s);
        match setups.iter().position(|k| *k == key) {
            None => {
                setups.push(key);
                ranking.places.push(new);
            }
            Some(i) => {
                let held = ranking.places[i];
                let runs = held.runs + 1;
                let best = if better(&new, &held) == Ordering::Less { new } else { held };
                ranking.places[i] = Place { runs, ..best };
            }
        }
    }
    for &at in keep {
        let listed = results.get(at).filter(|s| s.result.api == api && s.result.suite == suite);
        if let Some(s) = listed.filter(|s| s.result.is_whole_suite() && ranking.find(at).is_none()) {
            ranking.places.push(place(s, at));
        }
    }
    ranking.places.sort_by(better);
    ranking
}

/// The ranking as text. The percentages compare each run with the first one.
pub fn table(ranking: &Ranking, results: &[Saved], api: GraphicsApi, suite: Suite) -> String {
    use std::fmt::Write;
    let best = ranking.places.first().map(|p| &results[p.at].result);
    let rows: Vec<[String; 7]> = ranking
        .places
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let r = &results[p.at].result;
            let (passed, of) = r.passed_now();
            let mark = if p.official { "" } else { "*" };
            let common = best.filter(|_| i > 0).and_then(|b| r.common(b));
            let runs = if p.runs > 1 { format!(" (best of {})", p.runs) } else { String::new() };
            let origin = if results[p.at].reference { " (reference)" } else { "" };
            let clocks = r.device.clocks().map(|c| format!(" · {c}")).unwrap_or_default();
            [
                format!("{}", i + 1),
                p.score.map_or("—".into(), |s| format!("{s:.0}{mark}")),
                format!("{passed}/{of}"),
                common.map_or("—".into(), |c| c.delta()),
                format!("{} · {}", r.gpu_name(), r.driver_name()),
                format!("{}{clocks} · {}", r.device.short(), r.device.os),
                format!("{}{runs}{origin}", crate::result::short_time(&r.ran_at)),
            ]
        })
        .collect();
    let head = ["#", "score", "passed", "vs #1", "GPU · driver", "device · CPU/GPU/RAM · system", "ran at (UTC)"];
    let width =
        |k: usize| rows.iter().map(|r| r[k].chars().count()).chain([head[k].chars().count()]).max().unwrap_or(0);
    let w: Vec<usize> = (0..head.len()).map(width).collect();
    let line = |cells: [&str; 7]| {
        let [n, score, passed, delta, gpu, device, when] = cells;
        format!(
            "{n:>a$}  {score:>b$}  {passed:>c$}  {delta:>d$}  {gpu:<e$}  {device:<f$}  {when}",
            a = w[0],
            b = w[1],
            c = w[2],
            d = w[3],
            e = w[4],
            f = w[5]
        )
    };
    let mut out = format!("{} · {}\n", api.label(), suite.key().to_uppercase());
    let _ = writeln!(out, "{}", line(head));
    for row in &rows {
        let _ = writeln!(out, "{}", line(row.each_ref().map(String::as_str)));
    }
    if ranking.places.iter().any(|p| !p.official) {
        out += "* mean of the tests that passed; the percentages use the tests that both runs passed\n";
    }
    if ranking.outdated > 0 {
        let _ = writeln!(out, "{} runs of older benchmark versions left out", ranking.outdated);
    }
    out
}

/// A whole suite of a version whose tests no longer count.
fn is_outdated(r: &BenchResult) -> bool {
    r.tests.len() > 1 && !r.tests.keys().filter_map(|k| crate::score::BenchTest::from_key(k)).any(|t| r.is_current(t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::TestStatus;
    use crate::result::samples::{sample_basic, sample_full};
    use crate::score::FullTestId;

    const MESA: &str = "OpenGL ES 3.1 Mesa 26.3.2";
    const G31: &str = "OpenGL ES 3.1 Gizlet G31";

    fn saved(result: BenchResult) -> Saved {
        Saved { source: String::new(), reference: false, result }
    }

    fn full(speed: f64, driver: &str) -> Saved {
        saved(sample_full(speed, GraphicsApi::Gles3, driver))
    }

    fn without(mut s: Saved, test: FullTestId) -> Saved {
        let t = s.result.tests.get_mut(test.key()).unwrap();
        (t.status, t.verified) = (TestStatus::Fail, false);
        s.result.finish();
        s
    }

    #[test]
    fn the_table_names_the_driver_and_compares_with_the_first_place() {
        let results = [full(1.0, MESA), without(full(1.3, G31), FullTestId::QueryFence), full(0.9, MESA)];
        let ranking = rank(&results, GraphicsApi::Gles3, Suite::Full, &[]);
        let text = table(&ranking, &results, GraphicsApi::Gles3, Suite::Full);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "GLES 3.0 · FULL");
        assert!(lines[2].contains("1000   45/45      —") && lines[2].ends_with("(best of 2)"), "{text}");
        assert!(lines[3].contains("1300*   44/45   +30%") && lines[3].contains("· G31 "), "{text}");
        assert!(lines[4].starts_with("* mean of the tests that passed"), "{text}");
    }

    fn order(results: &[Saved], keep: &[usize]) -> Vec<(usize, usize)> {
        rank(results, GraphicsApi::Gles3, Suite::Full, keep).places.iter().map(|p| (p.at, p.runs)).collect()
    }

    #[test]
    fn each_driver_has_one_place_held_by_its_best_run() {
        let results = [full(0.9, MESA), full(1.2, G31), full(1.0, MESA), full(0.8, MESA)];
        let ranking = rank(&results, GraphicsApi::Gles3, Suite::Full, &[]);
        assert_eq!(ranking.places.iter().map(|p| (p.at, p.runs)).collect::<Vec<_>>(), [(1, 1), (2, 3)]);
        assert!(ranking.places.iter().all(|p| p.official));
        assert!((ranking.top() - 1200.0).abs() < 1e-6);
        assert_eq!((ranking.find(2), ranking.find(0)), (Some(1), None));
    }

    #[test]
    fn a_kept_run_has_a_place_of_its_own() {
        let results = [full(0.9, MESA), full(1.0, MESA)];
        assert_eq!(order(&results, &[]), [(1, 2)]);
        assert_eq!(order(&results, &[0]), [(1, 2), (0, 1)]);
        assert_eq!(order(&results, &[1]), [(1, 2)]);
    }

    #[test]
    fn runs_with_failed_tests_come_after_the_complete_ones() {
        let results = [without(full(2.0, G31), FullTestId::QueryFence), full(1.0, MESA)];
        let ranking = rank(&results, GraphicsApi::Gles3, Suite::Full, &[]);
        assert_eq!(ranking.places.iter().map(|p| p.at).collect::<Vec<_>>(), [1, 0]);
        assert!(!ranking.places[1].official);
        assert!((ranking.places[1].score.unwrap() - 2000.0).abs() < 1e-6);
        // The same goes for Basic, whose results have no composite then.
        let mut basic = sample_basic(1.4, GraphicsApi::Gles3);
        basic.tests.get_mut("tex_bw").unwrap().status = TestStatus::Crash;
        basic.finish();
        let ranking = rank(&[saved(basic)], GraphicsApi::Gles3, Suite::Basic, &[]);
        assert!(!ranking.places[0].official && (ranking.places[0].score.unwrap() - 1400.0).abs() < 1e-6);
        // Even a slower run of the same driver wins when it is complete.
        let results = [without(full(2.0, G31), FullTestId::QueryFence), full(0.5, G31)];
        assert_eq!(order(&results, &[]), [(1, 2)]);
    }

    #[test]
    fn only_whole_suites_of_the_present_tests_are_ranked() {
        let mut single = full(3.0, MESA);
        single.result.tests.retain(|key, _| key == FullTestId::QueryFence.key());
        let mut v12 = full(1.1, MESA);
        v12.result.bench_version = 12;
        v12.result.tests.retain(|key, _| crate::score::BenchTest::from_key(key).unwrap().since() <= 12);
        let mut v2 = full(1.0, MESA);
        v2.result.bench_version = 2;
        let basic = saved(sample_basic(1.0, GraphicsApi::Gles3));
        let vulkan = saved(sample_full(1.0, GraphicsApi::Vulkan, "Vulkan 1.0.0 (drv 0x0)"));
        let results = [single, v12, v2, basic, vulkan];
        let ranking = rank(&results, GraphicsApi::Gles3, Suite::Full, &[0]);
        assert_eq!(ranking.places.iter().map(|p| (p.at, p.official)).collect::<Vec<_>>(), [(1, false)]);
        assert_eq!(ranking.outdated, 1);
    }

    #[test]
    fn clock_limits_systems_and_reference_results_are_told_apart() {
        let mut fast = full(1.2, MESA);
        fast.result.device.gpu_max_mhz = Some(560);
        let mut packed = full(1.1, MESA);
        packed.reference = true;
        let mut newer = full(1.0, MESA);
        newer.result.device.os = "Gizlet OS v0.33.0".into();
        let mut slow_memory = full(0.7, MESA);
        slow_memory.result.device.mem_max_mhz = Some(328);
        let results = [fast, packed, newer, full(0.9, MESA), slow_memory];
        assert_eq!(order(&results, &[]), [(0, 1), (1, 1), (2, 2), (4, 1)]);
        // G31 does not tell its version, so the one of the system stands for it.
        let mut newer = full(1.0, G31);
        newer.result.device.os = "Gizlet OS v0.33.0".into();
        assert_eq!(order(&[newer, full(0.9, G31)], &[]), [(0, 1), (1, 1)]);
    }
}
