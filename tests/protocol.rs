// SPDX-License-Identifier: GPL-3.0-only
//! The binary as the daemon runs it: spawned with its environment, serving
//! `/v1` on the Unix socket it was handed, and gone on `SIGTERM`. On Windows
//! it serves a named pipe instead, set up as the daemon sets it up: the test
//! creates the pipe's first instance and hands it down.
//!
//! Needs no weights. Everything checked here is answered before a model is
//! loaded — which is exactly the part of the contract the daemon relies on to
//! tell a backend that is starting from one that is broken.

use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A running backend, stopped as the daemon stops one when the test is done
/// with it.
struct Backend {
    child: Child,
    /// The socket, or on Windows the pipe.
    socket: PathBuf,
    dir: TempDir,
}

impl Backend {
    /// `SIGTERM`, as the daemon sends, and the exit it causes.
    #[cfg(unix)]
    fn terminate(&mut self) -> std::process::ExitStatus {
        let status = Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()
            .expect("running kill");
        assert!(status.success());
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(exit) = self.child.try_wait().unwrap() {
                return exit;
            }
            assert!(
                Instant::now() < deadline,
                "still running 10 s after SIGTERM"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Backend {
    /// A clean exit rather than a kill, which also lets a coverage build
    /// write what the process ran. A process that ignores `SIGTERM` is killed.
    /// On Windows, where the daemon ends a backend's job, it is a kill.
    fn drop(&mut self) {
        #[cfg(unix)]
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = Command::new("kill")
                .args(["-TERM", &self.child.id().to_string()])
                .status();
            let deadline = Instant::now() + Duration::from_secs(10);
            while matches!(self.child.try_wait(), Ok(None)) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A directory removed when dropped. Short, under `/tmp` on Unix: a socket
/// path is limited to 108 bytes.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        // Unique per test: they run in parallel in one process, and every
        // `RandomState` is seeded afresh.
        let unique = format!("qasr-{}-{:016x}", std::process::id(), rand_seed());
        let dir = if cfg!(unix) {
            Path::new("/tmp").join(unique)
        } else {
            std::env::temp_dir().join(unique)
        };
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rand_seed() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(0u64)
}

fn spawn() -> Backend {
    spawn_with_cache(Cache::Granted)
}

/// The cache directory a backend is started with.
#[derive(Clone, Copy)]
enum Cache {
    /// A writable one, as the daemon grants.
    Granted,
    /// None: an older daemon, which grants none.
    Absent,
    /// One that cannot be created: its parent is a file.
    Unwritable,
}

/// The daemon a backend is started by, which decides how its variables are
/// spelled.
#[derive(Clone, Copy)]
enum Daemon {
    /// `SUPER_VOICE_BACKEND_*`.
    SuperVoice,
    /// `SUPER_STT_BACKEND_*`, from a Super STT release.
    SuperStt,
}

impl Daemon {
    fn var(self, name: &str) -> String {
        match self {
            Self::SuperVoice => format!("SUPER_VOICE_BACKEND_{name}"),
            Self::SuperStt => format!("SUPER_STT_BACKEND_{name}"),
        }
    }
}

fn spawn_with_cache(cache: Cache) -> Backend {
    spawn_by(Daemon::SuperVoice, cache)
}

fn spawn_by(daemon: Daemon, cache: Cache) -> Backend {
    let dir = TempDir::new();
    let mut command = Command::new(env!("CARGO_BIN_EXE_super-voice-backend-qwen-asr"));
    // Neither spelling comes in from the environment the tests run in.
    for name in ["SOCKET", "PIPE_HANDLE", "DIR", "CACHE_DIR"] {
        for spelling in [Daemon::SuperVoice, Daemon::SuperStt] {
            command.env_remove(spelling.var(name));
        }
    }
    command.env(daemon.var("DIR"), dir.0.join("backend"));
    match cache {
        Cache::Granted => command.env(daemon.var("CACHE_DIR"), dir.0.join("cache")),
        Cache::Absent => &mut command,
        Cache::Unwritable => {
            let file = dir.0.join("a-file");
            std::fs::write(&file, b"").unwrap();
            command.env(daemon.var("CACHE_DIR"), file.join("cache"))
        }
    };
    command.stdout(Stdio::null()).stderr(Stdio::null());
    let (child, socket) = spawn_serving(&mut command, daemon, &dir);
    let backend = Backend { child, socket, dir };
    let deadline = Instant::now() + Duration::from_secs(10);
    while !backend.serves() {
        assert!(Instant::now() < deadline, "the backend never served");
        std::thread::sleep(Duration::from_millis(20));
    }
    backend
}

impl Backend {
    /// Whether the socket is there. On Windows the pipe is there from the
    /// start, made by the test, so whether the backend answers on it.
    fn serves(&self) -> bool {
        if cfg!(unix) {
            self.socket.exists()
        } else {
            request(&self.socket, "GET", "/v1/ping", None).0 == 200
        }
    }
}

/// Spawn `command` binding a Unix socket in `dir`. Returns the child and the
/// socket.
#[cfg(unix)]
fn spawn_serving(command: &mut Command, daemon: Daemon, dir: &TempDir) -> (Child, PathBuf) {
    let socket = dir.0.join("b.sock");
    let child = command
        .env(daemon.var("SOCKET"), &socket)
        .spawn()
        .expect("spawning the backend");
    (child, socket)
}

/// Spawn `command` serving a pipe of its own, as the daemon does: create the
/// pipe's first instance here, let the child inherit it, and name its handle
/// in `SUPER_VOICE_BACKEND_PIPE_HANDLE`. Returns the child and the pipe.
///
/// The instance is made with `CreateNamedPipeW` rather than tokio, as the
/// daemon makes it: tokio would tie it to a completion port, and a handle can
/// be tied to one port only, so the backend could not serve it.
#[cfg(windows)]
fn spawn_serving(command: &mut Command, daemon: Daemon, dir: &TempDir) -> (Child, PathBuf) {
    use std::os::windows::ffi::OsStrExt as _;
    use std::os::windows::io::{FromRawHandle as _, OwnedHandle};
    use std::sync::Mutex;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, PIPE_ACCESS_DUPLEX,
    };
    use windows_sys::Win32::System::Pipes::{
        CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE,
        PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
    };

    /// tokio's own buffer size for a pipe instance.
    const PIPE_BUFFER: u32 = 65_536;
    /// A child inherits every inheritable handle, so one spawn at a time:
    /// each backend gets only its own pipe.
    static SPAWN: Mutex<()> = Mutex::new(());

    let name = dir.0.file_name().unwrap().to_string_lossy();
    let pipe = PathBuf::from(format!(r"\\.\pipe\{name}"));
    let wide: Vec<u16> = pipe.as_os_str().encode_wide().chain(Some(0)).collect();
    let inheritable = SECURITY_ATTRIBUTES {
        nLength: u32::try_from(std::mem::size_of::<SECURITY_ATTRIBUTES>()).unwrap(),
        lpSecurityDescriptor: std::ptr::null_mut(),
        bInheritHandle: 1,
    };
    let _one_at_a_time = SPAWN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `wide` is NUL terminated, and `inheritable` outlives the call.
    let handle = unsafe {
        CreateNamedPipeW(
            wide.as_ptr(),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_UNLIMITED_INSTANCES,
            PIPE_BUFFER,
            PIPE_BUFFER,
            0,
            &raw const inheritable,
        )
    };
    assert_ne!(
        handle,
        INVALID_HANDLE_VALUE,
        "creating the pipe {}: {}",
        pipe.display(),
        std::io::Error::last_os_error()
    );
    // SAFETY: `handle` is the instance just made, and nothing else owns it.
    let first = unsafe { OwnedHandle::from_raw_handle(handle) };
    let child = command
        .env(daemon.var("SOCKET"), &pipe)
        .env(daemon.var("PIPE_HANDLE"), (handle as usize).to_string())
        .spawn()
        .expect("spawning the backend");
    // The child has its own copy now.
    drop(first);
    (child, pipe)
}

/// Connect to the backend's Unix socket.
#[cfg(unix)]
fn connect(socket: &Path) -> UnixStream {
    UnixStream::connect(socket).expect("connecting to the socket")
}

/// Connect to the backend's pipe, waiting while every instance is busy.
#[cfg(windows)]
fn connect(pipe: &Path) -> std::fs::File {
    /// `ERROR_PIPE_BUSY`.
    const PIPE_BUSY: i32 = 231;
    loop {
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(pipe)
        {
            Err(e) if e.raw_os_error() == Some(PIPE_BUSY) => {
                std::thread::sleep(Duration::from_millis(10));
            }
            result => return result.expect("connecting to the pipe"),
        }
    }
}

/// One HTTP/1.1 exchange over the socket or pipe: the status code and the
/// body.
fn request(socket: &Path, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = connect(socket);
    let body = body.unwrap_or("");
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: backend\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let status = response
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("a status line");
    let body = response
        .split_once("\r\n\r\n")
        .map_or_default(|(_, b)| b.to_string());
    (status, body)
}

fn json(body: &str) -> serde_json::Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body:?}"))
}

#[test]
fn serves_the_contract_before_any_load() {
    let backend = spawn();
    let socket = &backend.socket;

    let (status, body) = request(socket, "GET", "/v1/ping", None);
    assert_eq!(status, 200);
    assert_eq!(json(&body)["message"], "pong");

    let (status, body) = request(socket, "GET", "/v1/status", None);
    assert_eq!(status, 200);
    assert_eq!(json(&body)["state"], "starting");

    let (status, body) = request(
        socket,
        "POST",
        "/v1/load",
        Some(r#"{"name":"whisper-tiny"}"#),
    );
    assert_eq!(status, 400);
    assert_eq!(json(&body)["message"], "invalid_model");

    let (status, body) = request(
        socket,
        "POST",
        "/v1/transcribe",
        Some(r#"{"audio_data":[0.1,0.2],"sample_rate":16000}"#),
    );
    assert_eq!(status, 409);
    assert_eq!(json(&body)["message"], "not_ready");

    let (status, body) = request(socket, "POST", "/v1/cancel", None);
    assert_eq!(status, 409);
    assert_eq!(json(&body)["message"], "nothing_in_progress");
}

/// A declared model whose files were never downloaded fails its load, and
/// says so in the contract's words rather than staying `loading`.
#[test]
fn a_load_without_weights_reports_load_failed() {
    let backend = spawn();
    let socket = &backend.socket;
    let (status, _) = request(
        socket,
        "POST",
        "/v1/load",
        Some(r#"{"name":"qwen3-asr-0.6b"}"#),
    );
    assert_eq!(status, 202);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (_, body) = request(socket, "GET", "/v1/status", None);
        let body = json(&body);
        if body["state"] == "error" {
            assert_eq!(body["reason"], "load_failed");
            break;
        }
        assert!(Instant::now() < deadline, "still {body} after 30 s");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The daemon stops a backend with `SIGTERM`: it exits promptly and takes its
/// socket with it.
#[cfg(unix)]
#[test]
fn exits_on_sigterm_and_removes_its_socket() {
    let mut backend = spawn();
    let exit = backend.terminate();
    assert!(exit.success(), "exited with {exit}");
    assert!(!backend.socket.exists(), "the socket was left behind");
}

/// Neither a daemon that grants no cache directory nor one that cannot be
/// created stops the backend: it serves, and compiles its kernels again on
/// every load.
#[test]
fn serves_without_a_usable_cache_directory() {
    for cache in [Cache::Absent, Cache::Unwritable] {
        let backend = spawn_with_cache(cache);
        let (code, body) = request(&backend.socket, "GET", "/v1/ping", None);
        assert_eq!(code, 200, "{body}");
    }
}

/// Super STT releases are still installed, and their daemon spells the
/// variables `SUPER_STT_BACKEND_*`: the backend starts under those names, and
/// keeps its kernels in the cache directory they grant.
#[test]
fn starts_under_the_super_stt_names() {
    let backend = spawn_by(Daemon::SuperStt, Cache::Granted);
    let (code, body) = request(&backend.socket, "GET", "/v1/ping", None);
    assert_eq!(code, 200, "{body}");
    let cache = backend.dir.0.join("cache");
    assert!(cache.is_dir(), "{} was not created", cache.display());
}
