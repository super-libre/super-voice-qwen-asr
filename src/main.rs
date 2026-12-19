// SPDX-License-Identifier: GPL-3.0-only
//! Qwen3-ASR speech-to-text backend for Super Voice.
//!
//! A subprocess backend: the daemon spawns this binary inside a hardened
//! `systemd-run --user` transient unit and drives the `/v1` contract over a
//! Unix socket. Environment variables are the whole interface —
//! `SUPER_VOICE_BACKEND_SOCKET` names the socket to bind,
//! `SUPER_VOICE_BACKEND_DIR` the directory holding `backend.toml` and the
//! downloaded weights, and `SUPER_VOICE_BACKEND_CACHE_DIR`, when the daemon
//! grants one, the one writable place anything may be kept between runs. A
//! Super STT daemon spells them `SUPER_STT_BACKEND_*`, and those are read when
//! the Super Voice names are not set.
//!
//! The sandbox shapes the design more than anything else: there is no network
//! (`PrivateNetwork=yes`) and the backend directory is mounted read-only, so
//! this process never downloads or writes a model file. The daemon fetches
//! everything named in `[[models.files]]` before the first `POST /v1/load`.

mod audio;
mod context;
#[cfg(test)]
mod fixture;
mod lang;
#[cfg(test)]
mod manifest_probe;
mod model;
mod model_thread;
mod progress;
mod prompt;
mod qwen3;
mod server;
mod words;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use tokio::net::UnixListener;

/// Names the Unix socket to bind.
const ENV_SOCKET: &str = "SUPER_VOICE_BACKEND_SOCKET";
/// Names the backend's own directory.
const ENV_DIR: &str = "SUPER_VOICE_BACKEND_DIR";
/// Names the one writable directory the sandbox grants for keeping things
/// across runs. A daemon may grant none; see [`cache_dir`] for what happens
/// then.
const ENV_CACHE_DIR: &str = "SUPER_VOICE_BACKEND_CACHE_DIR";

/// One of the `ENV_*` variables, or its Super STT spelling when it is not set.
///
/// A Super Voice daemon sets both spellings. A Super STT daemon sets only
/// `SUPER_STT_BACKEND_*`, and its releases are still installed.
fn backend_var(name: &str) -> Option<OsString> {
    std::env::var_os(name).or_else(|| {
        let rest = name.strip_prefix("SUPER_VOICE_")?;
        std::env::var_os(format!("SUPER_STT_{rest}"))
    })
}

/// Where the compiled kernels go.
///
/// The granted directory when there is one. Otherwise a directory under the
/// unit's private `/tmp`, which is writable but dies with the process, so the
/// kernels are compiled and tuned again on every load, and every load reports
/// itself as an initial setup.
fn cache_dir() -> PathBuf {
    if let Some(dir) = backend_var(ENV_CACHE_DIR) {
        log::info!("keeping compiled kernels in {}", Path::new(&dir).display());
        return PathBuf::from(dir);
    }
    let dir = std::env::temp_dir().join("qwen3-asr-cache");
    log::warn!(
        "{ENV_CACHE_DIR} is not set, so compiled GPU kernels live in {} and are rebuilt on \
         every start; a daemon that grants a cache directory makes them persist",
        dir.display()
    );
    dir
}

fn main() -> Result<()> {
    // Asked by `just stage`, for the `build.json` it writes beside the binary.
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--built-for")
    {
        println!("{}", model::BUILT_FOR);
        return Ok(());
    }

    // CubeCL's ROCm compiler goes through pliron, which logs its whole IR
    // after every pass at `info`: a cold ROCm load under the daemon's
    // `RUST_LOG=info` wrote 10 GB of log. `RUST_LOG` is parsed after this
    // default, so `pliron=info` there still brings it back.
    env_logger::Builder::new()
        .filter_module("pliron", log::LevelFilter::Warn)
        .parse_env(env_logger::Env::default().default_filter_or("info"))
        .init();

    // Before anything touches a device: the kernel cache's location is frozen
    // the first time `CubeCL` reads its configuration, and the driver's own
    // cache setting the first time CUDA initializes.
    let cache = cache_dir();
    if let Err(e) = std::fs::create_dir_all(&cache) {
        log::warn!("creating {}: {e}", cache.display());
    }
    // CubeCL keeps the machine code of every kernel in its own cache, so the
    // NVIDIA driver's copy is never read back (`docs/cuda-driver-cache.md`).
    // A value the environment already sets wins.
    if cfg!(feature = "cuda") && std::env::var_os("CUDA_CACHE_DISABLE").is_none() {
        // Safety: no other thread exists yet — the runtime is built below, and
        // nothing before this line spawns one.
        unsafe { std::env::set_var("CUDA_CACHE_DISABLE", "1") };
    }
    model::configure_kernel_cache(&cache);

    let backend_dir =
        PathBuf::from(backend_var(ENV_DIR).with_context(|| format!("{ENV_DIR} is not set"))?);

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building the async runtime")?
        .block_on(serve(backend_dir))
}

/// End the process now, skipping its exit's teardown, for a shutdown that
/// found the model thread busy: a kernel build or a load cannot be stopped
/// partway.
///
/// A normal exit first closes `CubeCL`'s device services, and waits up to
/// 30 seconds for each runner to reach the close, which a runner compiling a
/// batch of kernels does not until the batch ends. The work on it then fails
/// against the closed service and panics, and the CUDA driver's own teardown
/// runs under threads still using it: a cold CUDA load stopped mid-batch took
/// 73 seconds to exit, panicking. `_exit` ends it as the daemon's `SIGKILL`
/// would; what the kernel cache holds is already committed, entry by entry,
/// and the next load goes on from it.
fn exit_now() -> ! {
    log::logger().flush();
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn _exit(status: std::ffi::c_int) -> !;
        }
        // Safety: `_exit` takes any status and does not return; it runs no
        // handler and touches no state of this process.
        unsafe { _exit(0) }
    }
    #[cfg(not(unix))]
    std::process::exit(0)
}

async fn serve(backend_dir: PathBuf) -> Result<()> {
    let socket_path =
        PathBuf::from(backend_var(ENV_SOCKET).with_context(|| format!("{ENV_SOCKET} is not set"))?);
    // Before the socket exists: the daemon may send SIGTERM as soon as it
    // sees it, and one that lands before the handler kills the process
    // outright, leaving the socket behind.
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .context("installing the SIGTERM handler")?;
    // The socket directory is the one path the sandbox leaves writable, and a
    // stale socket from a killed unit would make `bind` fail with EADDRINUSE.
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let _ = std::fs::remove_file(&socket_path);
    let listener = UnixListener::bind(&socket_path)
        .with_context(|| format!("binding {}", socket_path.display()))?;
    log::info!(
        "qwen3-asr backend listening on {} (dir {})",
        socket_path.display(),
        backend_dir.display()
    );

    let state = Arc::new(server::AppState::new(backend_dir));
    let app = server::router(Arc::clone(&state));

    loop {
        let (stream, _) = tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok(pair) => pair,
                Err(e) => {
                    log::error!("accept failed: {e}");
                    continue;
                }
            },
            // The daemon stops a backend with SIGTERM: close the socket and go.
            _ = terminate.recv() => {
                log::info!("SIGTERM; shutting down");
                let _ = std::fs::remove_file(&socket_path);
                if !state.shut_down().await {
                    exit_now();
                }
                return Ok(());
            }
        };
        let service = TowerToHyperService::new(app.clone());
        tokio::spawn(async move {
            if let Err(e) = hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .await
            {
                log::debug!("connection ended: {e}");
            }
        });
    }
}
