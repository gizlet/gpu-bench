//! Isolated subprocess execution (`--worker`, `--probe-apis`), watchdog timeout
//! enforcement, process-group `SIGKILL`, signal/crash classification, and Unix
//! fd-3 RGB24 preview streaming.
//!
//! On WebAssembly (`target_os = "emscripten"`), browsers do not spawn OS
//! subprocesses; the UI runs in-page WebGL 1 instead.

use crate::api::{ApiAvailability, ApiInfo, GraphicsApi, TestStatus};
use crate::backend::{self, PREVIEW_H, PREVIEW_W};
use crate::result::{Diagnostic, TestResult};
use crate::score::{BenchTest, FullTestId};
use serde::{Deserialize, Serialize};

pub const PREVIEW_BYTES: usize = PREVIEW_W * PREVIEW_H * 3;

#[cfg(not(target_os = "emscripten"))]
const EVENT_PREFIX: &str = "GBEV:";
#[cfg(not(target_os = "emscripten"))]
const PROBE_PREFIX: &str = "GBPR:";
#[cfg(unix)]
const PREVIEW_MAGIC: &[u8; 4] = b"GBPV";

/// Structured JSONL event emitted by a `--worker` child process on stdout.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerEvent {
    ApiInfo { info: ApiInfo },
    Stage { stage: String },
    Progress { progress: f32, live_value: Option<f64>, batch: u32, passes: u64 },
    StressSample { seconds: f64, fps: f64 },
    Result { result: Box<TestResult> },
    StressDone { seconds: f64, passes: u64 },
    Error { message: String },
}

/// Default per-test watchdog timeout in seconds (per spec §05/§06).
pub fn default_timeout(test: BenchTest, seconds: f64) -> f64 {
    match test {
        // Slow GPUs need several seconds per register-pressure frame (warm-up + >=1
        // measured batch + probe frame), so this test gets a longer watchdog.
        BenchTest::Full(FullTestId::ShaderRegPressure) => (seconds + 45.0).max(50.0),
        // It looks after its processes itself, and knows which one takes too long.
        BenchTest::Full(FullTestId::ApiExtensions) => 240.0,
        BenchTest::Full(_) => (seconds + 13.0).max(15.0),
        BenchTest::Basic(_) => seconds + 15.0,
    }
}

/// Non-blocking snapshot of an active worker process for UI rendering.
#[derive(Clone, Debug, Default)]
pub struct WorkerSnapshot {
    pub pid: u32,
    pub stage: String,
    pub progress: f32,
    pub live_value: Option<f64>,
    pub batch: u32,
    pub passes: u64,
    pub api_info: Option<ApiInfo>,
}

/// Final outcome once a worker process completes, crashes or times out.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum WorkerOutcome {
    TestDone {
        api_info: Option<ApiInfo>,
        result: TestResult,
    },
    StressDone {
        api_info: Option<ApiInfo>,
        seconds: f64,
        #[allow(dead_code)]
        passes: u64,
        error: Option<String>,
    },
}

// ============================================================================
// Native implementation (Linux / Gizlet OS / macOS / Windows)
// ============================================================================

#[cfg(not(target_os = "emscripten"))]
mod native {
    use super::*;
    use crate::backend::extensions;
    use crate::result::ExtensionCoverage;
    use std::collections::VecDeque;
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    fn emit_event(ev: &WorkerEvent) {
        if let Ok(line) = serde_json::to_string(ev) {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{EVENT_PREFIX}{line}");
            let _ = out.flush();
        }
    }

    fn trigger_fault_if_requested(stage: &str) {
        let Some(fault) = backend::injected_fault() else { return };
        match fault.as_str() {
            "segv" => {
                emit_event(&WorkerEvent::Stage { stage: stage.into() });
                #[cfg(unix)]
                unsafe {
                    libc::signal(libc::SIGSEGV, libc::SIG_DFL);
                    libc::raise(libc::SIGSEGV);
                }
                #[cfg(not(unix))]
                unsafe {
                    std::ptr::null_mut::<u8>().write_volatile(0);
                }
                std::process::exit(139);
            }
            "abort" => {
                emit_event(&WorkerEvent::Stage { stage: stage.into() });
                std::process::abort();
            }
            "hang" => {
                emit_event(&WorkerEvent::Stage { stage: "Measure".into() });
                loop {
                    std::thread::sleep(Duration::from_secs(60));
                }
            }
            _ => {}
        }
    }

    /// Child entrypoint for `--probe-apis [--api <api>] [--allow-software]`.
    pub fn run_probe_worker(api: Option<GraphicsApi>, allow_software: bool) -> i32 {
        let apis: Vec<GraphicsApi> = match api {
            Some(a) => vec![a],
            None => GraphicsApi::ALL.to_vec(),
        };
        let mut results = Vec::with_capacity(apis.len());
        for a in apis {
            results.push(backend::probe_api(a, allow_software));
        }
        if let Ok(json) = serde_json::to_string(&results) {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{PROBE_PREFIX}{json}");
            let _ = out.flush();
        }
        0
    }

    /// Child entrypoint for `--worker --api <api> --test <key> ...`.
    pub fn run_test_worker(
        api: GraphicsApi,
        test: BenchTest,
        seconds: f64,
        warmup: f64,
        allow_software: bool,
        preview_fd: Option<i32>,
    ) -> i32 {
        trigger_fault_if_requested("Load");

        #[cfg(unix)]
        let mut preview_file: Option<std::fs::File> = preview_fd.map(|fd| {
            use std::os::unix::io::FromRawFd;
            unsafe { std::fs::File::from_raw_fd(fd) }
        });
        #[cfg(not(unix))]
        let _ = preview_fd;

        let mut on_stage = |s: backend::WorkerStage| {
            emit_event(&WorkerEvent::Stage { stage: s.as_str().into() });
        };
        let mut on_progress = |progress: f32, live_value: Option<f64>, batch: u32, passes: u64| {
            emit_event(&WorkerEvent::Progress { progress, live_value, batch, passes });
        };
        let mut on_preview = |rgb: &[u8]| {
            #[cfg(unix)]
            if let Some(f) = preview_file.as_mut() {
                if rgb.len() == PREVIEW_BYTES {
                    let _ = f.write_all(PREVIEW_MAGIC);
                    let _ = f.write_all(rgb);
                    let _ = f.flush();
                }
            }
            #[cfg(not(unix))]
            let _ = rgb;
        };

        let mut cb = backend::RunCallbacks {
            on_stage: &mut on_stage,
            on_progress: &mut on_progress,
            on_preview: &mut on_preview,
        };
        let (info, result) = if test == BenchTest::Full(FullTestId::ApiExtensions) {
            count_extensions(api, allow_software, &mut cb)
        } else {
            backend::run_test(api, test, seconds, warmup, allow_software, &mut cb)
        };
        if let Some(info) = info {
            emit_event(&WorkerEvent::ApiInfo { info });
        }
        emit_event(&WorkerEvent::Result { result: Box::new(result) });
        0
    }

    /// The result of `api_extensions`, which is how many of them work. An
    /// extension that does not is no failure of the test: most drivers have some.
    fn count_extensions(
        api: GraphicsApi,
        allow_software: bool,
        cb: &mut backend::RunCallbacks<'_>,
    ) -> (Option<ApiInfo>, TestResult) {
        let test = BenchTest::Full(FullTestId::ApiExtensions);
        let (mode, begin) = (test.mode_here(api), Instant::now());
        (cb.on_stage)(backend::WorkerStage::Measure);
        let on_progress = &mut cb.on_progress;
        let tried = try_extensions(api, allow_software, &mut |progress, working| {
            on_progress(progress, Some(working as f64), 1, 0);
        });
        let (info, extensions) = match tried {
            Ok(tried) => tried,
            Err(e) => return (None, backend::fail_result(test, mode, "api_error", "Measure", e, None)),
        };
        let value = extensions.working.len() as f64;
        let passed = value > 0.0;
        let result = TestResult {
            group: test.group_id().into(),
            status: if passed { TestStatus::Pass } else { TestStatus::Fail },
            mode,
            value,
            unit: test.unit().into(),
            score: crate::score::score_test(test, value),
            passes: extensions.offered() as u64,
            seconds: begin.elapsed().as_secs_f64(),
            verified: passed,
            extensions: Some(Box::new(extensions)),
            ..TestResult::default()
        };
        (Some(info), result)
    }

    /// Child entrypoint for `--worker-extensions <count> --api <api> ...`. It
    /// leaves out the first `skip` extensions.
    pub fn run_extension_worker(api: GraphicsApi, skip: usize, allow_software: bool) -> i32 {
        match backend::try_extensions(api, allow_software, skip, &mut extensions::tell) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        }
    }

    /// Tries the extensions of the driver in processes that may fall over.
    fn try_extensions(
        api: GraphicsApi,
        allow_software: bool,
        progress: &mut dyn FnMut(f32, usize),
    ) -> Result<(ApiInfo, ExtensionCoverage), String> {
        let start = |skip: usize| {
            let mut cmd = self_command()?;
            cmd.args(["--worker-extensions", &skip.to_string(), "--api", api.key()]);
            if allow_software {
                cmd.arg("--allow-software");
            }
            extensions::with_pipes(cmd)
        };
        let describe = |status| format_signal(status).unwrap_or_else(|| status.to_string());
        extensions::collect(&start, &describe, progress)
    }

    /// Child entrypoint for `--worker --api <api> --stress <seconds> ...`.
    pub fn run_stress_worker(api: GraphicsApi, seconds: f64, allow_software: bool, preview_fd: Option<i32>) -> i32 {
        trigger_fault_if_requested("Load");

        #[cfg(unix)]
        let mut preview_file: Option<std::fs::File> = preview_fd.map(|fd| {
            use std::os::unix::io::FromRawFd;
            unsafe { std::fs::File::from_raw_fd(fd) }
        });
        #[cfg(not(unix))]
        let _ = preview_fd;

        emit_event(&WorkerEvent::Stage { stage: "Measure".into() });
        let mut on_sample = |sec: f64, fps: f64| {
            emit_event(&WorkerEvent::StressSample { seconds: sec, fps });
        };
        let mut on_preview = |rgb: &[u8]| {
            #[cfg(unix)]
            if let Some(f) = preview_file.as_mut() {
                if rgb.len() == PREVIEW_BYTES {
                    let _ = f.write_all(PREVIEW_MAGIC);
                    let _ = f.write_all(rgb);
                    let _ = f.flush();
                }
            }
            #[cfg(not(unix))]
            let _ = rgb;
        };

        match backend::run_stress(api, seconds, allow_software, &mut on_sample, &mut on_preview) {
            Ok((info, secs, passes)) => {
                emit_event(&WorkerEvent::ApiInfo { info });
                emit_event(&WorkerEvent::StressDone { seconds: secs, passes });
                0
            }
            Err(e) => {
                emit_event(&WorkerEvent::Error { message: e });
                1
            }
        }
    }

    /// Formats signal termination cleanly (e.g. `SIGSEGV (11)`).
    pub fn format_signal(status: ExitStatus) -> Option<String> {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            status.signal().map(|sig| {
                let name = match sig {
                    4 => "SIGILL",
                    6 => "SIGABRT",
                    7 => "SIGBUS",
                    8 => "SIGFPE",
                    9 => "SIGKILL",
                    11 => "SIGSEGV",
                    15 => "SIGTERM",
                    _ => "SIGNAL",
                };
                format!("{name} ({sig})")
            })
        }
        #[cfg(not(unix))]
        {
            let code = status.code()?;
            // Common Windows NTSTATUS crash codes
            let name = match code as u32 {
                0xC000_0005 => "ACCESS_VIOLATION",
                0xC000_001D => "ILLEGAL_INSTRUCTION",
                0xC000_0094 => "INT_DIVIDE_BY_ZERO",
                0xC000_00FD => "STACK_OVERFLOW",
                0xC000_0409 => "STACK_BUFFER_OVERRUN",
                _ => return None,
            };
            Some(format!("{name} (0x{:08X})", code as u32))
        }
    }

    fn kill_child_group(child: &mut Child) {
        #[cfg(unix)]
        unsafe {
            let pgid = -(child.id() as libc::pid_t);
            if pgid < 0 {
                libc::kill(pgid, libc::SIGKILL);
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    }

    /// Extracts the dynamic-loader prefix (e.g. `ld-linux-aarch64.so.1
    /// --library-path <dir> <binary>`) when the current process was started via
    /// an explicit ELF interpreter like Gizlet OS's `gizlet-run`.
    ///
    /// In that mode `/proc/self/exe` resolves to `ld-linux-*.so.*` rather than
    /// `gpu-bench`, while `/proc/self/cmdline` preserves the full loader
    /// command line preceding `std::env::args_os()`.
    #[cfg(any(target_os = "linux", test))]
    pub(super) fn loader_reexec_prefix(
        cmdline: &[std::ffi::OsString],
        args: &[std::ffi::OsString],
    ) -> Option<Vec<std::ffi::OsString>> {
        if args.is_empty() || cmdline.len() <= args.len() {
            return None;
        }
        let prefix_len = cmdline.len() - args.len() + 1;
        if cmdline[prefix_len - 1] != args[0] || cmdline[prefix_len..] != args[1..] {
            return None;
        }
        Some(cmdline[..prefix_len].to_vec())
    }

    fn self_command() -> Result<Command, String> {
        #[cfg(target_os = "linux")]
        {
            use std::ffi::OsString;
            use std::os::unix::ffi::OsStringExt;
            if let Ok(raw) = std::fs::read("/proc/self/cmdline") {
                let mut cmdline: Vec<OsString> =
                    raw.split(|&b| b == 0).map(|slice| OsString::from_vec(slice.to_vec())).collect();
                while cmdline.last().is_some_and(|s| s.is_empty()) {
                    cmdline.pop();
                }
                let args: Vec<OsString> = std::env::args_os().collect();
                if let Some(prefix) = loader_reexec_prefix(&cmdline, &args) {
                    let mut cmd = Command::new(&prefix[0]);
                    cmd.args(&prefix[1..]);
                    return Ok(cmd);
                }
            }
        }
        let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
        Ok(Command::new(exe))
    }

    fn spawn_probe_cmd(
        api: Option<GraphicsApi>,
        allow_software: bool,
        timeout: Duration,
    ) -> Result<Vec<ApiAvailability>, String> {
        let mut cmd = self_command()?;
        cmd.arg("--worker-probe");
        if let Some(a) = api {
            cmd.arg("--api").arg(a.key());
        }
        if allow_software {
            cmd.arg("--allow-software");
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(unix)]
        unsafe {
            use std::os::unix::process::CommandExt;
            cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                Ok(())
            });
        }
        let mut child = cmd.spawn().map_err(|e| format!("failed to spawn probe worker: {e}"))?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let out_handle = std::thread::spawn(move || {
            let mut found = None;
            if let Some(out) = stdout {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    if let Some(rest) = line.strip_prefix(PROBE_PREFIX) {
                        if let Ok(parsed) = serde_json::from_str::<Vec<ApiAvailability>>(rest) {
                            found = Some(parsed);
                        }
                    }
                }
            }
            found
        });
        let err_handle = std::thread::spawn(move || {
            let mut tail = Vec::new();
            if let Some(err) = stderr {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    tail.push(line);
                    if tail.len() > 8 {
                        tail.remove(0);
                    }
                }
            }
            tail
        });

        let start = Instant::now();
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Ok(st),
                Ok(None) => {
                    if start.elapsed() > timeout {
                        kill_child_group(&mut child);
                        break Err(format!("probe timed out after {:.1}s", timeout.as_secs_f64()));
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => {
                    kill_child_group(&mut child);
                    break Err(format!("wait failed: {e}"));
                }
            }
        };

        let parsed = out_handle.join().ok().flatten();
        let err_tail = err_handle.join().ok().unwrap_or_default();
        match status {
            Ok(st) if st.success() => parsed.ok_or_else(|| {
                if err_tail.is_empty() {
                    "probe worker returned no payload".into()
                } else {
                    err_tail.join("; ")
                }
            }),
            Ok(st) => {
                if let Some(sig) = format_signal(st) {
                    Err(format!("probe crashed with {sig}"))
                } else {
                    let code = st.code().unwrap_or(-1);
                    if err_tail.is_empty() {
                        Err(format!("probe exited with status {code}"))
                    } else {
                        Err(format!("probe exited with status {code}: {}", err_tail.join("; ")))
                    }
                }
            }
            Err(e) => Err(e),
        }
    }

    fn probe_single_isolated(api: GraphicsApi, allow_software: bool) -> ApiAvailability {
        match spawn_probe_cmd(Some(api), allow_software, Duration::from_secs(4)) {
            Ok(list) => list.into_iter().find(|a| a.api == api).unwrap_or_else(|| {
                ApiAvailability::unavailable(
                    api,
                    format!("{} probe returned no result", api.label()),
                    format!("{} 探测未返回结果", api.label()),
                )
            }),
            Err(e) => ApiAvailability::unavailable(
                api,
                format!("{} probe failed: {e}", api.label()),
                format!("{} 探测失败：{e}", api.label()),
            ),
        }
    }

    /// Probes all 3 graphics APIs in isolated child processes.
    ///
    /// First tries a single fast combined probe; if any ICD crashes or hangs,
    /// falls back to probing each API in its own isolated child process so a
    /// broken Vulkan ICD can never break GLES 2.0 or GLES 3.0.
    pub fn probe_all_apis(allow_software: bool) -> [ApiAvailability; 3] {
        if let Ok(list) = spawn_probe_cmd(None, allow_software, Duration::from_secs(5)) {
            let es2 = list.iter().find(|a| a.api == GraphicsApi::Gles2).cloned();
            let es3 = list.iter().find(|a| a.api == GraphicsApi::Gles3).cloned();
            let vk = list.iter().find(|a| a.api == GraphicsApi::Vulkan).cloned();
            if let (Some(a), Some(b), Some(c)) = (es2, es3, vk) {
                return [a, b, c];
            }
        }
        [
            probe_single_isolated(GraphicsApi::Gles2, allow_software),
            probe_single_isolated(GraphicsApi::Gles3, allow_software),
            probe_single_isolated(GraphicsApi::Vulkan, allow_software),
        ]
    }

    struct WorkerShared {
        api_info: Option<ApiInfo>,
        stage: String,
        progress: f32,
        live_value: Option<f64>,
        batch: u32,
        passes: u64,
        stress_samples: Vec<(f64, f64)>,
        result: Option<TestResult>,
        stress_done: Option<(f64, u64)>,
        error: Option<String>,
        stderr_tail: VecDeque<String>,
        preview: Option<Vec<u8>>,
    }

    impl Default for WorkerShared {
        fn default() -> Self {
            Self {
                api_info: None,
                stage: "Load".into(),
                progress: 0.0,
                live_value: None,
                batch: 0,
                passes: 0,
                stress_samples: Vec::new(),
                result: None,
                stress_done: None,
                error: None,
                stderr_tail: VecDeque::new(),
                preview: None,
            }
        }
    }

    pub struct WorkerHandle {
        child: Option<Child>,
        pid: u32,
        started: Instant,
        timeout: Duration,
        api: GraphicsApi,
        test: Option<BenchTest>,
        shared: Arc<Mutex<WorkerShared>>,
        readers: Vec<JoinHandle<()>>,
        outcome: Option<WorkerOutcome>,
    }

    impl WorkerHandle {
        pub fn spawn_test(
            api: GraphicsApi,
            test: BenchTest,
            seconds: f64,
            warmup: f64,
            timeout_secs: f64,
            allow_software: bool,
            with_preview: bool,
        ) -> Result<Self, String> {
            let mut args = vec![
                "--worker".into(),
                "--api".into(),
                api.key().into(),
                "--test".into(),
                test.key().into(),
                "--seconds".into(),
                format!("{seconds:.4}"),
                "--warmup".into(),
                format!("{warmup:.4}"),
            ];
            if allow_software {
                args.push("--allow-software".into());
            }
            Self::spawn_inner(api, Some(test), args, timeout_secs, with_preview)
        }

        pub fn spawn_stress(
            api: GraphicsApi,
            seconds: f64,
            timeout_secs: f64,
            allow_software: bool,
            with_preview: bool,
        ) -> Result<Self, String> {
            let mut args =
                vec!["--worker".into(), "--api".into(), api.key().into(), "--stress".into(), format!("{seconds:.4}")];
            if allow_software {
                args.push("--allow-software".into());
            }
            Self::spawn_inner(api, None, args, timeout_secs, with_preview)
        }

        fn spawn_inner(
            api: GraphicsApi,
            test: Option<BenchTest>,
            mut args: Vec<String>,
            timeout_secs: f64,
            with_preview: bool,
        ) -> Result<Self, String> {
            let mut cmd = self_command()?;
            let shared = Arc::new(Mutex::new(WorkerShared::default()));
            let mut readers = Vec::new();

            #[cfg(unix)]
            let preview_pipe = if with_preview {
                let mut fds = [0i32; 2];
                if unsafe { libc::pipe(fds.as_mut_ptr()) } == 0 {
                    unsafe {
                        // Mark both CLOEXEC first; pre_exec clears CLOEXEC on wfd only.
                        // Never dup2 onto a fixed fd like 3 because std::process::Command
                        // uses low fds internally for stdio and exec-error reporting!
                        libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC);
                        libc::fcntl(fds[1], libc::F_SETFD, libc::FD_CLOEXEC);
                    }
                    args.push("--preview-fd".into());
                    args.push(fds[1].to_string());
                    Some((fds[0], fds[1]))
                } else {
                    None
                }
            } else {
                None
            };
            #[cfg(not(unix))]
            let _ = with_preview;

            cmd.args(&args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());

            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                let pipe_fds = preview_pipe;
                unsafe {
                    cmd.pre_exec(move || {
                        libc::setpgid(0, 0);
                        if let Some((_rfd, wfd)) = pipe_fds {
                            libc::fcntl(wfd, libc::F_SETFD, 0);
                        }
                        Ok(())
                    });
                }
            }

            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    #[cfg(unix)]
                    if let Some((rfd, wfd)) = preview_pipe {
                        unsafe {
                            libc::close(rfd);
                            libc::close(wfd);
                        }
                    }
                    return Err(format!("failed to spawn worker: {e}"));
                }
            };
            let pid = child.id();

            #[cfg(unix)]
            if let Some((rfd, wfd)) = preview_pipe {
                unsafe { libc::close(wfd) };
                let sh = Arc::clone(&shared);
                readers.push(std::thread::spawn(move || {
                    use std::io::Read;
                    use std::os::unix::io::FromRawFd;
                    let mut f = unsafe { std::fs::File::from_raw_fd(rfd) };
                    let mut magic = [0u8; 4];
                    let mut buf = vec![0u8; PREVIEW_BYTES];
                    while f.read_exact(&mut magic).is_ok() {
                        if &magic != PREVIEW_MAGIC {
                            break;
                        }
                        if f.read_exact(&mut buf).is_err() {
                            break;
                        }
                        if let Ok(mut guard) = sh.lock() {
                            guard.preview = Some(buf.clone());
                        }
                    }
                }));
            }

            if let Some(stdout) = child.stdout.take() {
                let sh = Arc::clone(&shared);
                readers.push(std::thread::spawn(move || {
                    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                        if let Some(rest) = line.strip_prefix(EVENT_PREFIX) {
                            if let Ok(ev) = serde_json::from_str::<WorkerEvent>(rest) {
                                if let Ok(mut g) = sh.lock() {
                                    match ev {
                                        WorkerEvent::ApiInfo { info } => g.api_info = Some(info),
                                        WorkerEvent::Stage { stage } => g.stage = stage,
                                        WorkerEvent::Progress { progress, live_value, batch, passes } => {
                                            g.progress = progress;
                                            g.live_value = live_value;
                                            g.batch = batch;
                                            g.passes = passes;
                                        }
                                        WorkerEvent::StressSample { seconds, fps } => {
                                            g.stress_samples.push((seconds, fps));
                                        }
                                        WorkerEvent::Result { result } => g.result = Some(*result),
                                        WorkerEvent::StressDone { seconds, passes } => {
                                            g.stress_done = Some((seconds, passes));
                                        }
                                        WorkerEvent::Error { message } => g.error = Some(message),
                                    }
                                }
                            }
                        } else if !line.trim().is_empty() {
                            if let Ok(mut g) = sh.lock() {
                                g.stderr_tail.push_back(line);
                                while g.stderr_tail.len() > 20 {
                                    g.stderr_tail.pop_front();
                                }
                            }
                        }
                    }
                }));
            }

            if let Some(stderr) = child.stderr.take() {
                let sh = Arc::clone(&shared);
                readers.push(std::thread::spawn(move || {
                    for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                        if let Ok(mut g) = sh.lock() {
                            g.stderr_tail.push_back(line);
                            while g.stderr_tail.len() > 20 {
                                g.stderr_tail.pop_front();
                            }
                        }
                    }
                }));
            }

            Ok(Self {
                child: Some(child),
                pid,
                started: Instant::now(),
                timeout: Duration::from_secs_f64(timeout_secs.max(0.5)),
                api,
                test,
                shared,
                readers,
                outcome: None,
            })
        }

        pub fn snapshot(&self) -> WorkerSnapshot {
            let g = self.shared.lock().unwrap();
            WorkerSnapshot {
                pid: self.pid,
                stage: g.stage.clone(),
                progress: g.progress,
                live_value: g.live_value,
                batch: g.batch,
                passes: g.passes,
                api_info: g.api_info.clone(),
            }
        }

        pub fn take_preview(&self) -> Option<Vec<u8>> {
            self.shared.lock().ok()?.preview.take()
        }

        pub fn take_stress_samples(&self) -> Vec<(f64, f64)> {
            self.shared.lock().map(|mut g| std::mem::take(&mut g.stress_samples)).unwrap_or_default()
        }

        pub fn elapsed_secs(&self) -> f64 {
            self.started.elapsed().as_secs_f64()
        }

        pub fn timeout_secs(&self) -> f64 {
            self.timeout.as_secs_f64()
        }

        fn join_readers(&mut self) {
            for h in self.readers.drain(..) {
                let _ = h.join();
            }
        }

        fn build_fault_outcome(
            &self,
            status: TestStatus,
            kind: &str,
            signal: Option<String>,
            message: String,
        ) -> WorkerOutcome {
            let g = self.shared.lock().unwrap();
            let tail: Vec<String> = g.stderr_tail.iter().cloned().collect();
            let stage = Some(g.stage.clone());
            if let Some(test) = self.test {
                WorkerOutcome::TestDone {
                    api_info: g.api_info.clone(),
                    result: TestResult {
                        group: test.group_id().into(),
                        status,
                        mode: test.mode_here(self.api),
                        unit: test.unit().into(),
                        verified: false,
                        diagnostic: Some(Diagnostic { kind: kind.into(), signal, stage, message, stderr_tail: tail }),
                        ..TestResult::default()
                    },
                }
            } else {
                WorkerOutcome::StressDone {
                    api_info: g.api_info.clone(),
                    seconds: self.started.elapsed().as_secs_f64(),
                    passes: g.passes,
                    error: Some(message),
                }
            }
        }

        /// Non-blocking poll; returns `Some(outcome)` once finished, crashed or timed out.
        pub fn poll(&mut self) -> Option<WorkerOutcome> {
            if let Some(done) = &self.outcome {
                return Some(done.clone());
            }
            let Some(child) = self.child.as_mut() else {
                return self.outcome.clone();
            };

            match child.try_wait() {
                Ok(Some(exit)) => {
                    self.child = None;
                    self.join_readers();
                    let out = self.classify_exit(exit);
                    self.outcome = Some(out.clone());
                    Some(out)
                }
                Ok(None) => {
                    if self.started.elapsed() > self.timeout {
                        let mut c = self.child.take().unwrap();
                        kill_child_group(&mut c);
                        self.join_readers();
                        let msg = format!("worker pid {} timed out after {:.1}s", self.pid, self.timeout.as_secs_f64());
                        let out = self.build_fault_outcome(TestStatus::Timeout, "timeout", None, msg);
                        self.outcome = Some(out.clone());
                        Some(out)
                    } else {
                        None
                    }
                }
                Err(e) => {
                    if let Some(mut c) = self.child.take() {
                        kill_child_group(&mut c);
                    }
                    self.join_readers();
                    let out =
                        self.build_fault_outcome(TestStatus::Crash, "signal", None, format!("worker wait error: {e}"));
                    self.outcome = Some(out.clone());
                    Some(out)
                }
            }
        }

        fn classify_exit(&self, exit: ExitStatus) -> WorkerOutcome {
            let (api_info, result, stress_done, error, stage, tail, passes) = {
                let g = self.shared.lock().unwrap();
                (
                    g.api_info.clone(),
                    g.result.clone(),
                    g.stress_done,
                    g.error.clone(),
                    g.stage.clone(),
                    g.stderr_tail.iter().cloned().collect::<Vec<_>>(),
                    g.passes,
                )
            };

            if let Some(mut res) = result {
                if let Some(d) = res.diagnostic.as_mut() {
                    if d.stderr_tail.is_empty() && !tail.is_empty() {
                        d.stderr_tail = tail;
                    }
                }
                return WorkerOutcome::TestDone { api_info, result: res };
            }
            if let Some((secs, p)) = stress_done {
                return WorkerOutcome::StressDone { api_info, seconds: secs, passes: p, error };
            }
            if self.test.is_none() {
                let sig = format_signal(exit);
                let msg = error.unwrap_or_else(|| match sig {
                    Some(s) => format!("stress worker crashed with {s}"),
                    None => format!("stress worker exited with status {:?}", exit.code()),
                });
                return WorkerOutcome::StressDone {
                    api_info,
                    seconds: self.started.elapsed().as_secs_f64(),
                    passes,
                    error: Some(msg),
                };
            }

            let sig = format_signal(exit);
            let msg = if let Some(s) = &sig {
                format!("worker pid {} terminated by {s} during {stage}", self.pid)
            } else if let Some(err) = error {
                err
            } else {
                format!("worker pid {} exited abnormally (code {:?}) during {stage}", self.pid, exit.code())
            };
            self.build_fault_outcome(TestStatus::Crash, "signal", sig, msg)
        }

        /// Blocking helper for CLI runs.
        pub fn wait_test(mut self) -> (Option<ApiInfo>, TestResult) {
            loop {
                if let Some(WorkerOutcome::TestDone { api_info, result }) = self.poll() {
                    return (api_info, result);
                }
                std::thread::sleep(Duration::from_millis(15));
            }
        }

        /// Immediately terminates the worker process group (e.g. user pressed B to cancel).
        pub fn kill(&mut self) {
            if let Some(mut c) = self.child.take() {
                kill_child_group(&mut c);
            }
            self.join_readers();
        }
    }

    impl Drop for WorkerHandle {
        fn drop(&mut self) {
            self.kill();
        }
    }
}

#[cfg(not(target_os = "emscripten"))]
pub use native::{
    probe_all_apis, run_extension_worker, run_probe_worker, run_stress_worker, run_test_worker, WorkerHandle,
};

// ============================================================================
// WebAssembly / Emscripten stubs (in-page WebGL 1 only; no OS subprocesses)
// ============================================================================

#[cfg(target_os = "emscripten")]
pub fn probe_all_apis(allow_software: bool) -> [ApiAvailability; 3] {
    [
        backend::probe_api(GraphicsApi::Gles2, allow_software),
        ApiAvailability::unavailable(
            GraphicsApi::Gles3,
            "GLES 3.0 is unavailable in WebGL 1 browser mode",
            "浏览器 WebGL 1 环境不支持 GLES 3.0",
        ),
        ApiAvailability::unavailable(
            GraphicsApi::Vulkan,
            "Vulkan 1.0 is unavailable in WebAssembly browsers",
            "Web 浏览器不支持 Vulkan 1.0 接口",
        ),
    ]
}

#[cfg(all(test, not(target_os = "emscripten")))]
mod tests {
    use super::*;

    #[test]
    fn default_timeouts_follow_spec() {
        assert!((default_timeout(BenchTest::Full(FullTestId::AluFp32Trans), 2.0) - 15.0).abs() < 1e-6);
        assert!((default_timeout(BenchTest::Basic(crate::score::TestId::Fill), 5.0) - 20.0).abs() < 1e-6);
    }

    #[test]
    fn loader_reexec_prefix_preserves_ld_linux_args() {
        use std::ffi::OsString;
        let cmdline: Vec<OsString> = [
            "/data/device/runtime/1/lib/ld-linux-aarch64.so.1",
            "--library-path",
            "/data/device/runtime/1/lib",
            "/app/gpu-bench",
            "--probe-apis",
            "--json",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        let args: Vec<OsString> =
            ["/app/gpu-bench", "--probe-apis", "--json"].into_iter().map(OsString::from).collect();
        let prefix = native::loader_reexec_prefix(&cmdline, &args).expect("should detect loader prefix");
        assert_eq!(
            prefix,
            vec![
                OsString::from("/data/device/runtime/1/lib/ld-linux-aarch64.so.1"),
                OsString::from("--library-path"),
                OsString::from("/data/device/runtime/1/lib"),
                OsString::from("/app/gpu-bench"),
            ]
        );
    }

    #[test]
    fn loader_reexec_prefix_none_for_direct_exec() {
        use std::ffi::OsString;
        let direct: Vec<OsString> = ["/app/gpu-bench", "--probe-apis"].into_iter().map(OsString::from).collect();
        assert!(native::loader_reexec_prefix(&direct, &direct).is_none());
    }

    #[test]
    fn worker_event_roundtrip() {
        let ev = WorkerEvent::Progress { progress: 0.42, live_value: Some(123.4), batch: 8, passes: 64 };
        let s = serde_json::to_string(&ev).unwrap();
        let back: WorkerEvent = serde_json::from_str(&s).unwrap();
        match back {
            WorkerEvent::Progress { batch, passes, .. } => {
                assert_eq!(batch, 8);
                assert_eq!(passes, 64);
            }
            _ => panic!("wrong variant"),
        }
    }
}
