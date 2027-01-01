//! Tries the extensions and optional features that a driver offers, one by one.
//!
//! A driver may fall over on any of them. So a process of its own does it and
//! tells about each one as it goes. When it dies or hangs, the extension that
//! it was at is the one that does not work, and another process goes on with
//! the next one.

use crate::api::ApiInfo;
use crate::result::{CommandFailure, ExtensionCoverage};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Whether an extension does what its specification says, or what it does instead.
pub type Outcome = Result<(), String>;

/// Stands before the reason why nobody can tell, which is not the extension's fault.
pub const UNKNOWN: &str = "?";

pub fn unknown(why: &str) -> Outcome {
    Err(format!("{UNKNOWN}{why}"))
}

/// Whether this one is tried. Who looks for a fault can name a part of a name
/// in `GPU_BENCH_ONLY` and leave the others out.
pub fn wanted(name: &str) -> bool {
    std::env::var("GPU_BENCH_ONLY").map_or(true, |part| name.contains(&part))
}

/// What the process that tries them has to say.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    Info(ApiInfo),
    /// How many of them are due, and which ones the driver does not offer.
    Plan(usize, Vec<String>),
    Start(String),
    /// What is wrong with it, if anything.
    Done(String, Option<String>),
}

const PREFIX: &str = "GBEX:";
/// Nothing that is tried takes this long, not even on a slow device.
const PATIENCE: Duration = Duration::from_secs(12);
/// A driver that hangs again and again does not get all evening.
const ALL_TOGETHER: Duration = Duration::from_secs(150);

/// Prints an event for the process that waits for it.
pub fn tell(event: Event) {
    if let Ok(line) = serde_json::to_string(&event) {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{PREFIX}{line}").and_then(|()| out.flush());
    }
}

/// Lets processes that `start` starts try everything from some number on, and
/// puts together what they tell. `progress` hears how much is done.
pub fn collect(
    start: &dyn Fn(usize) -> Result<Child, String>,
    describe: &dyn Fn(std::process::ExitStatus) -> String,
    progress: &mut dyn FnMut(f32, usize),
) -> Result<(ApiInfo, ExtensionCoverage), String> {
    let (mut info, mut plan, mut out) = (None, None, ExtensionCoverage::default());
    let (mut tried, begin) = (0, Instant::now());
    loop {
        let mut child = start(tried)?;
        let (send, events) = mpsc::channel();
        let pipe = child.stdout.take().ok_or("no output to read")?;
        let errors = child.stderr.take().ok_or("no errors to read")?;
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                let event = line.strip_prefix(PREFIX).and_then(|l| serde_json::from_str::<Event>(l).ok());
                if event.is_some_and(|e| send.send(e).is_err()) {
                    break;
                }
            }
        });
        let last_words = std::thread::spawn(move || {
            BufReader::new(errors).lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()).last()
        });
        let mut current = None;
        let hangs = loop {
            match events.recv_timeout(PATIENCE) {
                Ok(Event::Info(i)) => info = Some(i),
                Ok(Event::Plan(due, absent)) => (plan, out.absent) = (Some(due), absent),
                Ok(Event::Start(name)) => current = Some(name),
                Ok(Event::Done(name, problem)) => {
                    current = None;
                    tried += 1;
                    match problem {
                        None => out.working.push(name),
                        Some(why) => match why.strip_prefix(UNKNOWN) {
                            Some(why) => out.unclear.push(CommandFailure { name, why: why.into() }),
                            None => out.broken.push(CommandFailure { name, why }),
                        },
                    }
                    progress(tried as f32 / plan.unwrap_or(1).max(1) as f32, out.working.len());
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break false,
                Err(mpsc::RecvTimeoutError::Timeout) => break true,
            }
        };
        if hangs {
            let _ = child.kill();
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        let _ = reader.join();
        let last_words = last_words.join().ok().flatten();
        let (Some(info), Some(due)) = (&info, plan) else {
            return Err(last_words.unwrap_or_else(|| format!("nothing could be tried: {}", describe(status))));
        };
        if let Some(name) = current {
            let why = if hangs { "never comes back".into() } else { format!("ends the process: {}", describe(status)) };
            out.broken.push(CommandFailure { name, why });
            tried += 1;
        } else if tried < due && !status.success() && !hangs {
            return Err(format!("the process ended between two extensions: {}", describe(status)));
        }
        if tried >= due {
            return Ok((info.clone(), out));
        }
        if begin.elapsed() > ALL_TOGETHER {
            return Err(format!("{} of {due} tried, and too much time lost", tried));
        }
    }
}

/// The pipes that `collect` reads.
pub fn with_pipes(mut command: std::process::Command) -> Result<Child, String> {
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    command.spawn().map_err(|e| format!("no process to try them: {e}"))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_process_that_dies_does_not_take_the_others_with_it() {
        let line = |event: &Event| format!("echo '{PREFIX}{}';", serde_json::to_string(event).unwrap());
        let start = |skip: usize| {
            let mut script = line(&Event::Info(ApiInfo::default())) + &line(&Event::Plan(5, vec!["Z".into()]));
            for name in ["A", "B", "C", "D", "E"].into_iter().skip(skip) {
                script += &line(&Event::Start(name.into()));
                script += &match name {
                    "B" => "kill -9 $$;".into(),
                    "C" => line(&Event::Done(name.into(), Some("red".into()))),
                    "D" => line(&Event::Done(name.into(), unknown("no screen").err())),
                    _ => line(&Event::Done(name.into(), None)),
                };
            }
            let mut shell = std::process::Command::new("sh");
            shell.arg("-c").arg(script);
            with_pipes(shell)
        };
        let mut seen = Vec::new();
        let (_, got) = collect(&start, &|_| "killed".into(), &mut |_, working| seen.push(working)).unwrap();
        let failure = |name: &str, why: &str| CommandFailure { name: name.into(), why: why.into() };
        assert_eq!((got.working, got.absent), (vec!["A".into(), "E".into()], vec!["Z".into()]));
        assert_eq!(got.broken, [failure("B", "ends the process: killed"), failure("C", "red")]);
        assert_eq!(got.unclear, [failure("D", "no screen")]);
        assert_eq!(seen, [1, 1, 1, 2]);
    }

    #[test]
    fn a_process_that_says_nothing_is_an_error() {
        let start = |_: usize| {
            let mut shell = std::process::Command::new("sh");
            shell.arg("-c").arg("echo 'no such driver' >&2; exit 1");
            with_pipes(shell)
        };
        let got = collect(&start, &|_| String::new(), &mut |_, _| {});
        assert_eq!(got.unwrap_err(), "no such driver");
    }
}
