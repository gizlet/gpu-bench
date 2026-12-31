//! What the two sweeps, `gles_sweep` and `vulkan_sweep`, have in common: the
//! notes about each command, and a test that puts stubs in place of commands.

use crate::result::{CommandCoverage, CommandFailure};
use std::collections::BTreeMap;

enum Verdict {
    Works,
    Fails(String),
    /// Nobody can tell, because something that it needs does not work.
    Unclear(String),
}

#[derive(Default)]
pub struct Verdicts(BTreeMap<&'static str, Verdict>);

impl Verdicts {
    pub fn fine(&self, name: &str) -> bool {
        matches!(self.0.get(name), Some(Verdict::Works))
    }

    /// A command may be judged several times and has to work each time.
    pub fn note(&mut self, name: &'static str, problem: Option<String>) {
        if !matches!(self.0.get(name), Some(Verdict::Fails(_))) {
            self.0.insert(name, problem.map_or(Verdict::Works, Verdict::Fails));
        }
    }

    /// Something else went wrong. What is known about the command stays.
    pub fn unclear(&mut self, name: &'static str, exists: bool, why: &str) {
        self.0.entry(name).or_insert_with(|| match exists {
            true => Verdict::Unclear(why.into()),
            false => Verdict::Fails("missing".into()),
        });
    }

    pub fn report(&self, version: String, names: impl Iterator<Item = &'static str>) -> CommandCoverage {
        let mut out = CommandCoverage { version, ..CommandCoverage::default() };
        for name in names {
            out.total += 1;
            let entry = |why: &str| CommandFailure { name: name.into(), why: why.into() };
            match self.0.get(name) {
                Some(Verdict::Works) => out.working += 1,
                Some(Verdict::Fails(why)) => out.failed.push(entry(why)),
                Some(Verdict::Unclear(why)) => out.unclear.push(entry(why)),
                None => out.unclear.push(entry("not tried")),
            }
        }
        out
    }
}

/// Stubs in place of commands show whether a sweep notices what a driver lacks.
#[cfg(all(test, target_os = "linux"))]
pub mod stubs {
    use super::*;
    use std::ffi::{c_void, CStr};

    /// Does nothing and answers with what is left in the register: its first argument.
    extern "C" fn leaves_garbage() {}
    extern "C" fn answers_zero() -> usize {
        0
    }

    /// The address of a command, or a stub if `SWEEP_WITHOUT` names it.
    /// `SWEEP_STUB` says which: `garbage`, `zero` or `null`, no address at all.
    pub fn swap(name: &CStr, address: *const c_void) -> *const c_void {
        let without = std::env::var("SWEEP_WITHOUT").unwrap_or_default();
        if !without.split(',').any(|w| w.as_bytes() == name.to_bytes()) {
            return address;
        }
        match std::env::var("SWEEP_STUB").as_deref() {
            Ok("zero") => answers_zero as *const c_void,
            Ok("null") => std::ptr::null(),
            _ => leaves_garbage as *const c_void,
        }
    }

    /// Every command has to work, unless there are stubs.
    pub fn show(c: &CommandCoverage) {
        for (kind, list) in [("failed", &c.failed), ("unclear", &c.unclear)] {
            for f in list {
                println!("{kind} {} {}", f.name, f.why);
            }
        }
        println!("{}: {} of {} commands work", c.version, c.working, c.total);
        assert!(c.working == c.total || std::env::var_os("SWEEP_WITHOUT").is_some());
    }

    pub struct Job {
        pub api: &'static str,
        pub stub: &'static str,
        pub victim: &'static str,
        /// Nothing tells the command from a stub.
        pub silent: bool,
    }

    /// Runs `child`, a test that sweeps the driver, once for each job. The
    /// sweep has to notice the stub, and nobody else may be blamed for it.
    pub fn notices_all(child: &str, jobs: &[Job]) {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let problems = std::sync::Mutex::new(Vec::new());
        let work = || {
            while let Some(job) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "--nocapture", child])
                    .envs([("SWEEP_WITHOUT", job.victim), ("SWEEP_STUB", job.stub), ("SWEEP_API", job.api)])
                    .output()
                    .unwrap();
                let text = String::from_utf8_lossy(&out.stdout);
                let failed: Vec<&str> =
                    text.lines().filter_map(|l| l.strip_prefix("failed ")?.split(' ').next()).collect();
                let others: Vec<&str> = failed.iter().copied().filter(|&f| f != job.victim).collect();
                let note = |what: String| {
                    problems.lock().unwrap().push(format!("{} ({}, {}): {what}", job.victim, job.api, job.stub));
                };
                if !out.status.success() {
                    let log = String::from_utf8_lossy(&out.stderr);
                    let last = log.lines().rfind(|l| l.starts_with("[commands]")).unwrap_or_default();
                    note(format!("{} in {last}", out.status));
                } else if !failed.contains(&job.victim) && !job.silent {
                    note("not noticed".into());
                }
                if !others.is_empty() {
                    note(format!("blames {others:?}"));
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                scope.spawn(work);
            }
        });
        let mut problems = problems.into_inner().unwrap();
        problems.sort();
        assert!(problems.is_empty(), "{} of {} runs:\n{}", problems.len(), jobs.len(), problems.join("\n"));
    }
}
