// SPDX-License-Identifier: GPL-3.0-only
//! The Qwen3-ASR session: which device to run on, how a `/v1/transcribe`
//! request becomes a prompt, and how the answer becomes text.
//!
//! The model itself is in [`crate::qwen3`]. Everything here is the part that
//! faces the daemon, and it follows what the Python backend it replaces did
//! through the `qwen-asr` package, step for step: audio normalized and cut as
//! [`crate::audio`] describes, the chat template of [`crate::prompt`] with the
//! user's dictation context as its system turn (empty, as the Python backend
//! always sent it, when they have none), greedy decoding, and the answer
//! parsed back to its text.
//!
//! Everything here is synchronous and compute-bound, and the model is not
//! `Send`, so it lives on [`crate::model_thread`] and the handlers send it
//! jobs.

use std::fmt::Write as _;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use burn::prelude::Device;
use burn::tensor::DType;
use tokenizers::Tokenizer;

use crate::audio;
use crate::lang::Language;
use crate::progress::{Finish, Measure, Phase, Report, Step, Tracker};
use crate::prompt;
use crate::qwen3::Precision;
use crate::qwen3::audio::{MelFilters, SAMPLE_RATE, frame_count, log_mel_spectrogram};
use crate::qwen3::config::{Config, GenerationConfig};
use crate::qwen3::model::{Prompt, Qwen3Asr, Scoring};
use crate::words::{self, Scored, Word};

/// The models `backend.toml` declares, by wire name. A load naming another is
/// `400 invalid_model`, and a test holds this list to the manifest's.
pub const MODELS: &[&str] = &["qwen3-asr-0.6b", "qwen3-asr-1.7b"];

/// The fewest tokens a transcription may run to.
///
/// What the Python backend allowed every transcription, whatever its length.
/// It is a floor here rather than the whole rule, because at a flat 256 the
/// Python backend cut off anything past a minute and a half of speech.
const MIN_NEW_TOKENS: usize = 256;

/// Tokens allowed per second of audio above [`MIN_NEW_TOKENS`].
///
/// Well past what speech produces — fast English is four tokens a second and
/// fast Mandarin about six — so it never truncates a real transcription. What
/// it bounds is a decoder that has fallen into a loop and would otherwise run
/// until the cache could hold no more.
const NEW_TOKENS_PER_SECOND: f64 = 12.0;

/// The token budget of a piece of audio `samples` long.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn max_new_tokens(samples: usize) -> usize {
    let seconds = samples as f64 / f64::from(SAMPLE_RATE);
    MIN_NEW_TOKENS.max((seconds * NEW_TOKENS_PER_SECOND).ceil() as usize)
}

/// Lengths of audio, in seconds, the warm-up transcribes on a GPU, in the
/// order it does.
///
/// `CubeCL` compiles and tunes a kernel per shape, and the model buckets its
/// shapes so that few exist: the encoder runs a power of two of eight-second
/// windows, the prefill a power of two of prompt positions from 64, and each
/// decode step a power of two of cache positions from 256 (see
/// [`crate::qwen3::model`]). These rungs land on every bucket up to 32
/// windows and 4096 positions — a little over four minutes of audio, with a
/// dictation context of up to [`crate::context::MAX_TOKENS`] in the prompt:
///
/// | audio | windows | prefill | decode window |
/// | ----: | ------: | ------: | ------------: |
/// |   1 s |       1 |      64 |           256 |
/// | 240 s |      32 |    4096 |          4096 |
/// |  90 s |      16 |    2048 |          2048 |
/// |  40 s |       8 |    1024 |          1024 |
/// |  20 s |       4 |     512 |           512 |
/// |  10 s |       2 |     256 |           256 |
/// |   4 s |       1 |     128 |           256 |
///
/// A context moves a prompt up a bucket or two, never past the last: it is
/// cut to 512 tokens, and a minute of audio and the longest context come to
/// 2048 positions, four minutes and it to 4096. The longest rung runs second,
/// after the first has shown the model transcribes at all, and on two of the
/// decoder's layers: every layer runs the same kernels, and the whole cache of
/// four minutes would set what a first load takes. It runs only on a load that
/// builds the kernels: what it tunes is kept with them, keyed on this build as
/// the marker that says so is, and a later load would spend its time and
/// memory on a shape a request reads back on its own.
///
/// The rest go from the longest down. A rung past [`RESERVED_POSITIONS`] gives
/// its cache back and loses the steps captured over it, so the ones that fit
/// come last, and leave theirs for the first requests.
///
/// A longer recording meets a bucket the warm-up did not, and pays for its
/// kernels once, on its own request.
const WARM_UP_SECONDS: [f64; 7] = [1.0, LONGEST_WARM_UP_SECONDS, 90.0, 40.0, 20.0, 10.0, 4.0];

/// The longest rung of [`WARM_UP_SECONDS`], which runs on [`BUILD_LAYERS`].
const LONGEST_WARM_UP_SECONDS: f64 = 240.0;

/// The one rung a CPU build warms, which compiles nothing: it only proves the
/// whole path runs before `ready` says so.
const CPU_WARM_UP_SECONDS: f64 = 2.0;

/// The audio lengths this build's warm-up transcribes.
fn warm_up_ladder() -> &'static [f64] {
    if ON_GPU {
        &WARM_UP_SECONDS
    } else {
        &[CPU_WARM_UP_SECONDS]
    }
}

/// Transcriptions a warm-up runs: every length, in both prompts, but the
/// longest on a load that does not build the kernels.
fn warm_up_runs(build: bool) -> u64 {
    let skipped = usize::from(ON_GPU && !build);
    2 * (warm_up_ladder().len() - skipped) as u64
}

/// Tokens each warm-up rung decodes. Enough to replay the captured step, and
/// no more: the step's shape does not change from one token to the next.
const WARM_UP_TOKENS: usize = 4;

/// The positions the decode's cache holds between requests, 112 KiB each: some
/// thirty seconds of audio, with the text it is decoded into. A longer
/// recording, or a long dictation context, gets a cache its own size for as
/// long as it runs, and captures its steps over it, some 60 ms on an AMD
/// BC-250.
const RESERVED_POSITIONS: usize = 512;

/// Encoder and decoder layers [`QwenAsr::build_kernels`] keeps, and decoder
/// layers the longest warm-up runs: two, so that what runs between one layer
/// and the next is built too.
const BUILD_LAYERS: usize = 2;

/// Audio for the warm-up to transcribe.
///
/// Two tones under a slow tremolo with a little noise rather than silence:
/// silence gives the mel filterbank a log of zero, and the point is only to
/// put a signal with energy across the band through the encoder, not to sound
/// like anything.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn warm_up_audio(seconds: f64) -> Vec<f32> {
    let rate = f64::from(SAMPLE_RATE);
    let samples = (seconds * rate) as usize;
    let mut noise = 0x2545_f491_4f6c_dd1d_u64;
    (0..samples)
        .map(|i| {
            let t = i as f64 / rate;
            // xorshift64, for a little broadband energy.
            noise ^= noise << 13;
            noise ^= noise >> 7;
            noise ^= noise << 17;
            let white = (noise >> 40) as f64 / f64::from(1u32 << 24) - 0.5;
            let tremolo = 0.5 + 0.5 * (std::f64::consts::TAU * 3.0 * t).sin();
            let tones = (std::f64::consts::TAU * 220.0 * t).sin()
                + 0.5 * (std::f64::consts::TAU * 1310.0 * t).sin();
            (0.2 * tremolo * tones + 0.02 * white) as f32
        })
        .collect()
}

/// The accelerator this build was compiled for, as the contract names it.
///
/// One build serves one accelerator: Burn's backends are cargo features, and
/// the asset that carries this binary declares the matching `accel`. The
/// constant is what `GET /v1/status` reports and what the mismatch warning in
/// [`select_device`] compares against. The contract has no word for `wgpu`,
/// which is Vulkan underneath on Linux, the one platform this ships for.
pub const BUILT_FOR: &str = if cfg!(feature = "cuda") {
    "cuda"
} else if cfg!(feature = "rocm") {
    "rocm"
} else if cfg!(any(feature = "vulkan", feature = "wgpu")) {
    "vulkan"
} else if cfg!(feature = "metal") {
    "metal"
} else {
    "cpu"
};

/// Whether [`BUILT_FOR`] is a GPU, which decides the dtype and the warm-up.
const ON_GPU: bool = cfg!(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal",
    feature = "wgpu"
));

/// The type the model computes in on `device`.
///
/// A half-width type halves the weights and the bandwidth on a GPU. On the CPU
/// it is slower than f32 rather than faster.
///
/// bf16 is what the reference ran in and what CUDA gets, where the device
/// computes in it. Never on Vulkan, whatever the device reports: the
/// SPIR-V extension for bf16 allows no arithmetic on it, yet CubeCL emits some,
/// and NVIDIA's driver crashes compiling it. Vulkan gets f16 instead. It
/// holds this model's activations, which peak near 1.1e4 in the 1.7B decoder,
/// and is the closer of the two to f32: for the 0.6B model, 2.3e-2 worst
/// relative error against the reference on Vulkan and 3.8e-2 on CUDA, where
/// bf16 is 6.5e-2, with the same transcript. It is also 4.6 to 6.2 times as
/// fast as f32 on an RTX 3090's Vulkan driver.
///
/// Metal gets f16 too. Every Metal GPU computes in it natively, where bf16
/// arrived with Apple's M-series GPUs and a recent Metal, and CubeCL's bf16
/// has only ever run here on CUDA. A device that computes in neither type gets
/// f32.
///
/// So does ROCm, on every AMD card. CubeCL's HIP runtime compiles through its
/// LLVM backend, which has no type for bf16 and now says so; before, it
/// reported bf16 supported and every kernel using it failed to compile. The
/// Voxtral backend met that on a gfx1013 and gets CUDA's transcripts word for
/// word there in f16.
fn compute_dtype(device: &Device) -> DType {
    let half = if matches!(BUILT_FOR, "vulkan" | "metal" | "rocm") {
        DType::F16
    } else {
        DType::BF16
    };
    if ON_GPU && device.supports_dtype(half) {
        half
    } else {
        DType::F32
    }
}

/// The device this build runs on, and the name to report for it.
///
/// The daemon sends the accelerator the *installed asset* targets, and it is
/// absent when the daemon has no record of one — an install from a local
/// directory, for instance. Either way the answer is the same: a build has
/// exactly one backend compiled into it, so the request is a cross-check
/// rather than a choice, and a mismatch is worth a line in the log because it
/// means the wrong asset was installed for the host.
#[must_use]
pub fn select_device(requested: Option<&str>) -> (Device, &'static str) {
    if let Some(d) = requested.map(str::trim).filter(|s| !s.is_empty())
        && !d.eq_ignore_ascii_case(BUILT_FOR)
    {
        log::warn!(
            "the daemon asked for {d:?} but this build only has {BUILT_FOR}; using {BUILT_FOR}"
        );
    }
    // One arm per backend, in the order a build that somehow enabled several
    // would prefer them. Cargo features are additive, so the arms have to
    // exclude each other by hand.
    #[cfg(feature = "cuda")]
    return (Device::cuda(0), BUILT_FOR);
    #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
    return (Device::rocm(0), BUILT_FOR);
    #[cfg(all(not(feature = "cuda"), not(feature = "rocm"), feature = "vulkan"))]
    return (
        Device::vulkan(burn::prelude::DeviceKind::DefaultDevice),
        BUILT_FOR,
    );
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        feature = "metal"
    ))]
    return (Device::metal(), BUILT_FOR);
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        feature = "wgpu"
    ))]
    return (
        Device::wgpu(burn::prelude::DeviceKind::DefaultDevice),
        BUILT_FOR,
    );
    // Both CPU backends report `cpu`: they are one accelerator as far as the
    // manifest and the daemon are concerned.
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        not(feature = "wgpu"),
        feature = "cpu"
    ))]
    return (Device::cpu(), BUILT_FOR);
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        not(feature = "wgpu"),
        not(feature = "cpu"),
        feature = "flex"
    ))]
    return (Device::flex(), BUILT_FOR);
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        not(feature = "metal"),
        not(feature = "wgpu"),
        not(feature = "cpu"),
        not(feature = "flex")
    ))]
    (Device::default(), BUILT_FOR)
}

// What a cold warm-up wrote (see [`expected_cache_entries`]): CUDA and Vulkan
// on an RTX 3090, ROCm on an AMD BC-250, Metal on an Apple M2.
const CUDA_ENTRIES_0_6B: u64 = 2184;
const CUDA_ENTRIES_1_7B: u64 = 2131;
const ROCM_ENTRIES_0_6B: u64 = 842;
const ROCM_ENTRIES_1_7B: u64 = 844;
const METAL_ENTRIES_0_6B: u64 = 579;
const METAL_ENTRIES_1_7B: u64 = 586;
const VULKAN_ENTRIES_0_6B: u64 = 983;
const VULKAN_ENTRIES_1_7B: u64 = 971;

/// Where `CubeCL` keeps this backend's kernels, once [`configure_kernel_cache`]
/// has said.
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// The entries a first load's warm-up writes to the kernel cache, which is
/// what its `building_kernels` progress is measured against: tuning results
/// and compiled kernels both. Only the pace of the bar rides on it; past the
/// estimate it slows down short of the end rather than stopping (see
/// [`crate::progress`]).
fn expected_cache_entries(model_name: &str) -> u64 {
    let large = model_name.ends_with("1.7b");
    if cfg!(feature = "cuda") {
        if large {
            CUDA_ENTRIES_1_7B
        } else {
            CUDA_ENTRIES_0_6B
        }
    } else if cfg!(feature = "rocm") {
        if large {
            ROCM_ENTRIES_1_7B
        } else {
            ROCM_ENTRIES_0_6B
        }
    } else if BUILT_FOR == "metal" {
        if large {
            METAL_ENTRIES_1_7B
        } else {
            METAL_ENTRIES_0_6B
        }
    } else if large {
        VULKAN_ENTRIES_1_7B
    } else {
        VULKAN_ENTRIES_0_6B
    }
}

/// Where a load records that `model` finished a warm-up with this build, so
/// that the next load of it is not an initial setup. It sits beside the
/// kernels it vouches for, so clearing the cache clears it too.
///
/// Named by the binary's build ID, which is what `CubeCL` keys its compiled
/// kernels on: any rebuild, a release that keeps its version included,
/// recompiles all of them, and should say so. Without a build ID the crate
/// version stands in; every release asset has one, the GNU build ID on Linux
/// and `LC_UUID` on macOS.
fn warm_marker(model: &str) -> Option<PathBuf> {
    let build = buildid::build_id().map_or_else(
        || env!("CARGO_PKG_VERSION").to_string(),
        |id| {
            id.iter().fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            })
        },
    );
    CACHE_DIR.get().map(|dir| {
        dir.join("qwen3-asr-warm")
            .join(format!("{model}-{BUILT_FOR}-{build}"))
    })
}

/// Writes `marker`, if there is one, recording a finished warm-up.
fn mark_warm(marker: Option<&Path>) {
    let Some(marker) = marker else {
        return;
    };
    let written = marker
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(marker, b""));
    if let Err(e) = written {
        log::warn!("could not mark {} warm: {e}", marker.display());
    }
}

/// The most memory one of `CubeCL`'s throughput probes may take. Without a bound
/// a first load's bandwidth probes allocate two buffers of 1 GiB each on top of
/// the model.
const MAX_PROBE_BYTES: u64 = 128 * 1024 * 1024;

/// The most scratch a tune reads before each timing, to clear the GPU's
/// last-level cache. No GPU runtime reports that cache's size, so without a
/// bound the read is 256 MiB, held on top of the model while a first load
/// tunes. 64 MiB is still more than the last-level cache of most GPUs.
const MAX_COLD_READ_BYTES: u64 = 64 * 1024 * 1024;

/// The most memory an attention candidate may ask for its partial results and
/// still be raced. An attention split along its keys keeps one for each split,
/// and a tune holds enough for the largest candidate it races.
const MAX_WORKSPACE_BYTES: u64 = 80 * 1024 * 1024;

/// The stack a CUDA thread keeps, and the most a raced candidate may spill to
/// it. The driver reserves the stack for every thread the GPU can hold: its
/// own default, 1 KiB, takes 123 MiB of an RTX 3090. A kernel that needs more
/// raises it when it launches, and a memory cleanup lowers it again.
const MIN_STACK_BYTES: u64 = 32;

/// Point `CubeCL`'s kernel cache at `cache_dir`, and bound the memory its
/// tuning takes.
///
/// `CubeCL` compiles every kernel it meets at runtime and keeps them on disk so
/// only the first run of a build pays. Left to itself it would write under
/// `$HOME`, which the sandbox mounts read-only, so it would recompile on every
/// load.
///
/// Must run before the first device is created, because the configuration is
/// frozen the first time anything reads it.
pub fn configure_kernel_cache(cache_dir: &Path) {
    use burn::cubecl::config::{CacheConfig, CubeClRuntimeConfig, RuntimeConfig};

    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    config.environment.path = CacheConfig::Directory(cache_dir.to_path_buf());
    // What a first load's tuning may hold on top of the model. The
    // environment's own values, read above, win:
    // CUBECL_THROUGHPUT_PROBE_MAX_BYTES, CUBECL_AUTOTUNE_COLD_READ_MAX_BYTES,
    // CUBECL_AUTOTUNE_WORKSPACE_MAX_BYTES, CUBECL_MIN_STACK_BYTES and
    // CUBECL_MAX_RACED_SPILL_BYTES.
    config
        .throughput
        .max_probe_bytes
        .get_or_insert(MAX_PROBE_BYTES);
    config
        .autotune
        .max_cold_read_bytes
        .get_or_insert(MAX_COLD_READ_BYTES);
    config
        .autotune
        .max_workspace_bytes
        .get_or_insert(MAX_WORKSPACE_BYTES);
    if cfg!(feature = "cuda") {
        // One attention candidate spills 6984 bytes a thread: launching it in
        // a race would take 840 MiB of an RTX 3090.
        config
            .compilation
            .min_stack_bytes
            .get_or_insert(MIN_STACK_BYTES);
        config
            .compilation
            .max_raced_spill_bytes
            .get_or_insert(MIN_STACK_BYTES);
    }
    let _ = CACHE_DIR.set(cache_dir.to_path_buf());
    // `false` means something already read the configuration and this call is
    // too late to matter. Nothing in this backend touches a device before
    // `main` calls this, so it is a guard rather than a case to handle.
    if !CubeClRuntimeConfig::try_set(config) {
        log::warn!("the CubeCL configuration was already read; the kernel cache keeps its default");
    }
}

/// Why a load failed, in the two words `GET /v1/status` has for it.
#[derive(Debug)]
pub enum LoadError {
    /// The build's accelerator could not be initialized: no driver, no device.
    DeviceUnavailable(String),
    /// Anything else: a missing file, a checkpoint this port cannot read.
    Failed(anyhow::Error),
}

impl LoadError {
    /// The contract's machine-readable `reason`.
    #[must_use]
    pub fn reason(&self) -> &'static str {
        match self {
            Self::DeviceUnavailable(_) => "device_unavailable",
            Self::Failed(_) => "load_failed",
        }
    }
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeviceUnavailable(m) => write!(f, "the {BUILT_FOR} device is unavailable: {m}"),
            Self::Failed(e) => write!(f, "{e:#}"),
        }
    }
}

impl From<anyhow::Error> for LoadError {
    fn from(e: anyhow::Error) -> Self {
        Self::Failed(e)
    }
}

/// How a transcription ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The model finished; the text is the whole transcription.
    Finished(String),
    /// The caller asked to stop; the text is what was transcribed by then.
    Stopped(String),
}

/// A loaded Qwen3-ASR checkpoint, its tokenizer and its feature extractor.
pub struct QwenAsr {
    model: Qwen3Asr,
    tokenizer: Tokenizer,
    filters: MelFilters,
    /// The tokens that end an answer, from `generation_config.json`.
    eos: Vec<u32>,
    device_name: &'static str,
}

// The tokenizer has no `Debug` and the model nothing worth printing.
impl std::fmt::Debug for QwenAsr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QwenAsr")
            .field("model", &self.model)
            .field("eos", &self.eos)
            .field("device_name", &self.device_name)
            .finish_non_exhaustive()
    }
}

/// The one file layout this backend and its manifest agree on.
fn model_file(model_dir: &Path, relative: &str) -> Result<PathBuf> {
    let path = model_dir.join(relative);
    if !path.is_file() {
        bail!(
            "{} is missing; the daemon downloads it from `[[models.files]]` before loading",
            path.display()
        );
    }
    Ok(path)
}

/// The safetensors files of a checkpoint: `model.safetensors`, or the shards
/// its `model.safetensors.index.json` names.
///
/// `QWEN_ASR_GGUF`, comma-separated paths, names llama.cpp GGUF files to load
/// instead: a `Q4_K_M` text model and its `mmproj` (see `qwen3::gguf`). So does
/// a model directory holding `*.gguf` files.
fn weight_files(model_dir: &Path) -> Result<Vec<PathBuf>> {
    if let Ok(spec) = std::env::var("QWEN_ASR_GGUF")
        && !spec.trim().is_empty()
    {
        return spec
            .split(',')
            .map(|p| {
                let path = PathBuf::from(p.trim());
                if path.is_file() {
                    Ok(path)
                } else {
                    bail!("QWEN_ASR_GGUF names {}, which is no file", path.display())
                }
            })
            .collect();
    }
    let mut ggufs: Vec<PathBuf> = std::fs::read_dir(model_dir).map_or_else(
        |_| Vec::new(),
        |entries| {
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
                .collect()
        },
    );
    if !ggufs.is_empty() {
        ggufs.sort();
        return Ok(ggufs);
    }
    let single = model_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index = model_file(model_dir, "model.safetensors.index.json")?;
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)
        .with_context(|| format!("parsing {}", index.display()))?;
    let map = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| anyhow!("the safetensors index has no weight_map"))?;
    let mut shards: Vec<&str> = map.values().filter_map(serde_json::Value::as_str).collect();
    shards.sort_unstable();
    shards.dedup();
    shards
        .into_iter()
        .map(|shard| model_file(model_dir, shard))
        .collect()
}

/// Hold the tokenizer and the template to the checkpoint's own ids.
///
/// The template names the audio tokens by their text and the configuration by
/// their ids; a checkpoint whose tokenizer disagrees would splice the audio in
/// the wrong place and transcribe nothing, quietly. And a language the table in
/// [`crate::lang`] forces but the checkpoint does not list would prompt it with
/// a name it was never trained on — worth a line in the log, not a refusal,
/// since the other twenty-nine still work.
fn check_vocabulary(config: &Config, tokenizer: &Tokenizer) -> Result<()> {
    let thinker = &config.thinker_config;
    for (token, id) in [
        ("<|audio_start|>", thinker.audio_start_token_id),
        ("<|audio_pad|>", thinker.audio_token_id),
        ("<|audio_end|>", thinker.audio_end_token_id),
    ] {
        let found = tokenizer.token_to_id(token);
        if found != Some(id) {
            bail!("the tokenizer has {token} as {found:?}, the configuration as {id}");
        }
    }
    if !config.support_languages.is_empty() {
        for (_, name) in crate::lang::LANGUAGES {
            if !config.support_languages.iter().any(|l| l == name) {
                log::warn!("this checkpoint does not list {name}; forcing it may not work");
            }
        }
    }
    Ok(())
}

/// Run `f` and turn a panic into an error: `CubeCL` panics rather than returns
/// when a runtime cannot find its driver or device.
pub(crate) fn catching<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|panic| {
        panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_else(|| "panicked".to_string())
    })
}

impl QwenAsr {
    /// Load `model_name` from a backend directory, then warm it up, reporting
    /// how far it has got into `report` as it goes.
    ///
    /// # Errors
    /// [`LoadError::DeviceUnavailable`] if the accelerator cannot be
    /// initialized, [`LoadError::Failed`] for anything else.
    pub fn load(
        backend_dir: &Path,
        model_name: &str,
        device: Option<&str>,
        report: &(dyn Fn(Report) + Sync),
    ) -> Result<Self, LoadError> {
        // A CPU build compiles no kernels, so it has no first load to set
        // apart. A GPU build without a cache directory compiles on every load,
        // and every load is an initial setup.
        let marker = warm_marker(model_name).filter(|_| ON_GPU);
        let phase = if !ON_GPU || marker.as_ref().is_some_and(|m| m.exists()) {
            Phase::Loading
        } else {
            Phase::InitialSetup
        };
        log::info!("loading {model_name} ({phase:?})");
        let tracker = Tracker::new(phase, report);
        let (model, warmed) = std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            // Stops the sampler however this ends, a panic included: the
            // scope waits for it before it lets a panic through.
            let _finish = Finish(&tracker);
            Self::load_tracked(backend_dir, model_name, device, phase, &tracker)
        })?;
        if warmed {
            mark_warm(marker.as_deref());
        }
        Ok(model)
    }

    /// Compile and tune the kernels a load of `model_name` needs from its
    /// `config.json` and tokenizer alone, while its weights are still on their
    /// way: the load's warm-up, on a model of [`BUILD_LAYERS`] layers whose
    /// weights are zeros. Its memory is handed back before this returns.
    ///
    /// # Errors
    /// If a file is missing or unreadable, or the warm-up cannot transcribe.
    pub fn build_kernels(
        backend_dir: &Path,
        model_name: &str,
        device: Option<&str>,
        report: &(dyn Fn(Report) + Sync),
    ) -> Result<()> {
        let dir = backend_dir.join("models").join(model_name);
        let config_file = model_file(&dir, "config.json")?;
        let mut config: Config = serde_json::from_slice(
            &std::fs::read(&config_file)
                .with_context(|| format!("reading {}", config_file.display()))?,
        )
        .with_context(|| format!("parsing {}", config_file.display()))?;
        let thinker = &mut config.thinker_config;
        thinker.audio_config.encoder_layers = thinker.audio_config.encoder_layers.min(BUILD_LAYERS);
        thinker.text_config.num_hidden_layers =
            thinker.text_config.num_hidden_layers.min(BUILD_LAYERS);
        let tokenizer = prompt::load_tokenizer(&dir)?;

        let (device, device_name) = select_device(device);
        let dtype = compute_dtype(&device);
        log::info!(
            "building {model_name}'s kernels on {device_name} ({dtype:?}) from {}",
            dir.display()
        );
        let entries = crate::progress::cache_entries();
        let tracker = Tracker::new(Phase::InitialSetup, report);
        let warmed = std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            let _finish = Finish(&tracker);
            tracker.enter(
                Step::BuildingKernels,
                Measure::cache_entries(expected_cache_entries(model_name)),
            );
            let mut model = Self {
                model: Qwen3Asr::zeroed(
                    &config,
                    dtype,
                    Precision::for_device(&device).map_err(|e| anyhow!(e))?,
                    &device,
                )
                .map_err(|e| anyhow!(e))?,
                tokenizer,
                filters: MelFilters::slaney(config.thinker_config.audio_config.num_mel_bins),
                eos: Vec::new(),
                device_name,
            };
            model.warm_up(&AtomicU64::new(0), true)
        });
        device.memory_cleanup();
        if let Err(e) = device.sync() {
            log::warn!("syncing the device after building the kernels failed: {e:?}");
        }
        log::info!(
            "the kernel build wrote {} kernel-cache entries",
            crate::progress::cache_entries().saturating_sub(entries)
        );
        if warmed? {
            mark_warm(warm_marker(model_name).as_deref());
        }
        Ok(())
    }

    /// Whether a load of `model_name` would find its kernels built by this
    /// build. Always, on the CPU, which builds none.
    #[must_use]
    pub fn kernels_built(model_name: &str) -> bool {
        !ON_GPU || warm_marker(model_name).is_some_and(|marker| marker.exists())
    }

    /// [`Self::load`] under its tracker. Returns the model and whether its
    /// warm-up ran to the end.
    fn load_tracked(
        backend_dir: &Path,
        model_name: &str,
        device: Option<&str>,
        phase: Phase,
        tracker: &Tracker<'_>,
    ) -> Result<(Self, bool), LoadError> {
        let dir = backend_dir.join("models").join(model_name);
        let config_file = model_file(&dir, "config.json")?;
        let generation_file = model_file(&dir, "generation_config.json")?;
        let weights = weight_files(&dir)?;

        let config: Config = serde_json::from_slice(
            &std::fs::read(&config_file)
                .with_context(|| format!("reading {}", config_file.display()))?,
        )
        .with_context(|| format!("parsing {}", config_file.display()))?;
        let generation: GenerationConfig = serde_json::from_slice(
            &std::fs::read(&generation_file)
                .with_context(|| format!("reading {}", generation_file.display()))?,
        )
        .with_context(|| format!("parsing {}", generation_file.display()))?;
        let tokenizer = prompt::load_tokenizer(&dir)?;
        check_vocabulary(&config, &tokenizer)?;

        let (device, device_name) = select_device(device);
        // One tensor through the device before a gigabyte of weights: the
        // runtime initializes on first use, and a host without the driver or
        // the device fails here, where it can be named for what it is.
        catching(|| {
            let probe = burn::prelude::Tensor::<1>::zeros([1], &device);
            let _ = probe.into_data();
        })
        .map_err(LoadError::DeviceUnavailable)?;
        crate::vram::report(&device, "device up", false);

        let dtype = compute_dtype(&device);
        let precision = Precision::for_device(&device).map_err(|e| anyhow!(e))?;
        log::info!(
            "loading {model_name} on {device_name} ({dtype:?}, decoder {}) from {}",
            precision.tag(),
            dir.display()
        );
        let started = std::time::Instant::now();
        let total = weights.iter().try_fold(0, |sum, shard| {
            std::fs::metadata(shard)
                .map(|m| sum + m.len())
                .with_context(|| format!("reading {}", shard.display()))
        })?;
        let read = Arc::new(AtomicU64::new(0));
        tracker.enter(
            Step::LoadingWeights,
            Measure::Count {
                done: Arc::clone(&read),
                total,
            },
        );
        let model = Qwen3Asr::load(
            &config,
            &weights,
            dtype,
            &device,
            &read,
            precision,
            CACHE_DIR.get().map(PathBuf::as_path),
        )
        .map_err(|e| anyhow!("building the model from {}: {e}", dir.display()))?;
        // The uploads went through staging buffers, which the runtime hands
        // back only once the device has caught up with them: synced here, they
        // are gone before the warm-up puts its working memory on top.
        if let Err(e) = device.sync() {
            log::warn!("syncing the device after uploading the weights failed: {e:?}");
        }
        device.memory_cleanup();
        log::info!("mapped the weights in {:.1?}", started.elapsed());
        crate::vram::report(&device, "weights loaded", false);

        let mut model = Self {
            model,
            tokenizer,
            filters: MelFilters::slaney(config.thinker_config.audio_config.num_mel_bins),
            eos: generation.eos_token_id,
            device_name,
        };
        let runs = Arc::new(AtomicU64::new(0));
        let measure = match phase {
            Phase::InitialSetup => (
                Step::BuildingKernels,
                Measure::cache_entries(expected_cache_entries(model_name)),
            ),
            Phase::Loading => (
                Step::WarmingUp,
                Measure::Count {
                    done: Arc::clone(&runs),
                    total: warm_up_runs(false),
                },
            ),
        };
        let entries = crate::progress::cache_entries();
        tracker.enter(measure.0, measure.1);
        let warmed = model
            .warm_up(&runs, phase == Phase::InitialSetup)
            .map_err(LoadError::Failed);
        // The warm-up's longer clips need more scratch than most requests do,
        // and the pools would keep every page they took.
        crate::vram::report(&device, "warm-up done", false);
        device.memory_cleanup();
        crate::vram::report(&device, "after the warm-up's cleanup", false);
        // What `expected_cache_entries` is calibrated against, on a cold load.
        log::info!(
            "the warm-up wrote {} kernel-cache entries",
            crate::progress::cache_entries().saturating_sub(entries)
        );
        Ok((model, warmed?))
    }

    /// The device the model is actually running on, as `GET /v1/status`
    /// reports it.
    #[must_use]
    pub fn device_name(&self) -> &'static str {
        self.device_name
    }

    /// Drop the model and wait until the device has freed it.
    pub fn release(self) {
        let device = self.model.device().clone();
        drop(self);
        if let Err(e) = device.sync() {
            log::warn!("syncing the device after freeing the model failed: {e:?}");
        }
    }

    /// Compile and tune the kernels, so the first request does not.
    ///
    /// `CubeCL` compiles every GPU kernel the first time it meets one and tunes
    /// each operation against its candidates, and on a cold cache that is
    /// minutes — which would otherwise land on whoever speaks first, after
    /// `GET /v1/status` has already said `ready`. See [`WARM_UP_SECONDS`] for
    /// why the clips are several lengths rather than one.
    ///
    /// A failure after the first run is logged and swallowed: the model
    /// transcribes, and refusing the load over a longer clip would turn a slow
    /// first request into no service at all. A failure on the first run fails
    /// the load, because then nothing transcribes — a device that says it
    /// computes in a type its compiler cannot lower fails every kernel, and a
    /// load that reported `ready` would fail every request after it.
    ///
    /// Counts each run into `runs` as it ends, and returns whether all
    /// [`warm_up_runs`] of them did.
    fn warm_up(&mut self, runs: &AtomicU64, build: bool) -> Result<bool> {
        let ladder = warm_up_ladder();
        let started = std::time::Instant::now();
        if ON_GPU {
            self.model.reserve(RESERVED_POSITIONS);
            crate::vram::report(self.model.device(), "cache reserved", false);
        }
        let mut all = true;
        for (rung, &seconds) in ladder.iter().enumerate() {
            let last = rung + 1 == ladder.len();
            let longest = ON_GPU && (seconds - LONGEST_WARM_UP_SECONDS).abs() < f64::EPSILON;
            if longest && !build {
                continue;
            }
            let samples = warm_up_audio(seconds);
            // The longest rung's cache is twice what a load otherwise holds,
            // so it runs on two layers, which take a fourteenth of it.
            let whole = longest.then(|| self.model.shorten(BUILD_LAYERS));
            // Both prompts a request can make: a language to detect and one
            // named. They differ in length, and a fresh machine that warmed
            // only one compiled the other's kernels inside its first request —
            // two seconds of it, measured, against 0.17 once compiled.
            for language in [Language::Detect, Language::Forced("English")] {
                let mut tokens = 0;
                let keep_going = || {
                    tokens += 1;
                    tokens <= WARM_UP_TOKENS
                };
                // The last clip also builds and captures the steps that
                // score their choices, for the first transcription that asks
                // for words.
                let words = ON_GPU && last && language == Language::Detect;
                let result = catching(|| {
                    self.transcribe_with_words(&samples, language, "", words, keep_going, |_| {})
                });
                let error = match result {
                    Ok(Ok(_)) => None,
                    Ok(Err(e)) => Some(format!("{e:#}")),
                    Err(panic) => Some(format!("panicked: {panic}")),
                };
                if let Some(error) = error {
                    if runs.load(Ordering::Relaxed) == 0 {
                        anyhow::bail!("the model cannot transcribe: {error}");
                    }
                    log::warn!("the warm-up failed at {seconds}s: {error}");
                    // A card too small for one length still warms every
                    // shorter one. Four minutes is more than a load needs.
                    all &= longest;
                }
                runs.fetch_add(1, Ordering::Relaxed);
                crate::vram::report(
                    self.model.device(),
                    &format!("warm-up of {seconds}s"),
                    false,
                );
            }
            if let Some(whole) = whole {
                self.model.restore(whole);
                self.model.reserve(RESERVED_POSITIONS);
            } else if ON_GPU {
                self.model.release_positions(RESERVED_POSITIONS);
            }
        }
        log::info!(
            "warmed {} audio lengths up in {:.1?}",
            ladder.len(),
            started.elapsed()
        );
        Ok(all)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| anyhow!("tokenizing the prompt: {e}"))
    }

    fn decode(tokenizer: &Tokenizer, ids: &[u32]) -> String {
        tokenizer.decode(ids, true).unwrap_or_default()
    }

    /// Transcribe `samples`, mono 16 kHz in `[-1, 1]` (see
    /// [`crate::audio::normalize`]), without words: see
    /// [`Self::transcribe_with_words`].
    ///
    /// # Errors
    /// If the prompt cannot be tokenized.
    #[cfg(test)]
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: Language,
        context: &str,
        should_continue: impl FnMut() -> bool,
        on_preview: impl FnMut(&str),
    ) -> Result<Outcome> {
        self.transcribe_with_words(
            samples,
            language,
            context,
            false,
            should_continue,
            on_preview,
        )
        .map(|(outcome, _)| outcome)
    }

    /// Hands the pools' free pages back to the driver, once a request is
    /// done: what a transcription needed beyond the model and its cache
    /// stays free between requests, and a pool keeps every page it took
    /// until told otherwise. It takes a few milliseconds, and the next
    /// request takes the pages again.
    pub fn release_memory(&mut self) {
        crate::vram::report(self.model.device(), "request done", true);
        if ON_GPU {
            self.model.release_positions(RESERVED_POSITIONS);
        }
        self.model.device().memory_cleanup();
        crate::vram::report(self.model.device(), "after a request's cleanup", true);
    }

    /// Transcribe `samples`, mono 16 kHz in `[-1, 1]` (see
    /// [`crate::audio::normalize`]), and when `words`, score the words of a
    /// finished transcription and find their alternatives.
    ///
    /// `context` is the user's dictation context, as [`crate::context`] folds
    /// it, or empty; it is cut to [`crate::context::MAX_TOKENS`], and every
    /// piece of a long recording is prompted with it.
    ///
    /// `should_continue` is checked once per decoded token, so a cancel is
    /// noticed within a token. `on_preview` sees the transcription so far each
    /// time it grows; a recording long enough to be cut into pieces previews
    /// the finished pieces' text followed by the current one's.
    ///
    /// The words come back only for a finished transcription in a script
    /// that separates its words with spaces, and only when every piece's text
    /// can be traced to the tokens it was decoded from (see [`crate::words`]).
    ///
    /// # Errors
    /// If the prompt cannot be tokenized.
    pub fn transcribe_with_words(
        &mut self,
        samples: &[f32],
        language: Language,
        context: &str,
        words: bool,
        mut should_continue: impl FnMut() -> bool,
        mut on_preview: impl FnMut(&str),
    ) -> Result<(Outcome, Option<Vec<Word>>)> {
        let context = prompt::fit_context(&self.tokenizer, context, crate::context::MAX_TOKENS)?;
        let (before, after) = prompt::template(context, language);
        let prefix = self.encode(&before)?;
        let suffix = self.encode(&after)?;
        let scoring = if words {
            Scoring::Alternatives
        } else {
            Scoring::Off
        };

        let mut pieces: Vec<String> = Vec::new();
        // Each piece's text with the tokens of its characters, while every
        // piece so far has one.
        let mut scored: Option<Vec<Scored>> = (scoring != Scoring::Off).then(Vec::new);
        for range in audio::split_points(samples) {
            let begun = std::time::Instant::now();
            let piece = audio::pad_short(&samples[range]);
            let frames = frame_count(piece.len());
            let mel = log_mel_spectrogram(&piece, &self.filters);
            let spectrogram = begun.elapsed();
            let encoded = self
                .model
                .encode_audio(&mel, frames, &mut crate::qwen3::Taps::off());
            crate::vram::report(
                self.model.device(),
                &format!("encoder of {frames} frames"),
                true,
            );
            let queued = begun.elapsed().saturating_sub(spectrogram);

            let Self {
                model, tokenizer, ..
            } = self;
            let done = pieces.concat();
            let mut stopped = false;
            let mut so_far: Vec<u32> = Vec::new();
            let mut shown = String::new();
            let decoded = model.generate(
                Prompt {
                    prefix: &prefix,
                    suffix: &suffix,
                },
                encoded,
                max_new_tokens(piece.len()),
                &self.eos,
                scoring,
                |token| {
                    if !should_continue() {
                        stopped = true;
                        return ControlFlow::Break(());
                    }
                    so_far.push(token);
                    if let Some(text) = prompt::preview(&Self::decode(tokenizer, &so_far), language)
                        && text != shown
                    {
                        on_preview(&format!("{done}{text}"));
                        shown = text;
                    }
                    ControlFlow::Continue(())
                },
            );
            log_timing(piece.len(), &decoded, spectrogram, queued);
            let raw = Self::decode(tokenizer, &decoded.tokens);
            if stopped {
                // An answer cut off may not have reached its text yet: before
                // `<asr_text>` it is the model naming the language, and
                // `parse_answer` would read a tagless answer as all text. What
                // a preview would show is what was transcribed.
                pieces.push(prompt::preview(&raw, language).unwrap_or_default());
                return Ok((Outcome::Stopped(pieces.concat()), None));
            }
            let text = prompt::parse_answer(&raw, language);
            if let Some(parts) = &mut scored {
                match Self::scored_answer(tokenizer, &decoded, &raw, &text, language) {
                    Some(mut part) => {
                        // On the cache this piece's decode left, before the
                        // next piece's prefill overwrites it.
                        Self::check_guesses(model, tokenizer, &self.eos, &decoded, &mut part);
                        parts.push(part);
                    }
                    None => scored = None,
                }
            }
            pieces.push(text);
        }
        // The reference joins the pieces' texts with nothing between them,
        // which reads right for Chinese and runs two words together in
        // English — only past twenty minutes of audio, where a cut is made.
        let text = pieces.concat();
        let words = scored.and_then(|parts| {
            if words::spaceless(&text) {
                return None;
            }
            let joined = Scored::concat(parts);
            if joined.text != text {
                return None;
            }
            joined.words()
        });
        Ok((Outcome::Finished(text), words))
    }

    /// Marks the guesses in `part`, a piece's answer just decoded as
    /// `decoded`, that the decoder shows are whole words: one unscored step
    /// each (see [`Qwen3Asr::check_guesses`]), for the guesses its words
    /// could send ([`Scored::checks`]).
    fn check_guesses(
        model: &mut Qwen3Asr,
        tokenizer: &Tokenizer,
        eos: &[u32],
        decoded: &crate::qwen3::model::Decoded,
        part: &mut Scored,
    ) {
        let checks = part.checks();
        if checks.is_empty() {
            return;
        }
        let guesses: Vec<(usize, u32)> = checks.iter().map(|&(token, _, id)| (token, id)).collect();
        let next = model.check_guesses(decoded, &guesses);
        for (&(token, guess, _), next) in checks.iter().zip(next) {
            let complete =
                eos.contains(&next) || words::ends_word(&Self::decode(tokenizer, &[next]));
            part.mark(token, guess, complete);
        }
        log::debug!("checked {} guesses for whole words", checks.len());
    }

    /// The text of one piece's answer with the tokens of its characters:
    /// `None` when `text` cannot be traced to them.
    fn scored_answer(
        tokenizer: &Tokenizer,
        decoded: &crate::qwen3::model::Decoded,
        raw: &str,
        text: &str,
        language: Language,
    ) -> Option<Scored> {
        if decoded.scores.len() != decoded.tokens.len() {
            return None;
        }
        let pieces = words::token_texts(&decoded.tokens, |ids| {
            tokenizer.decode(ids, true).map_err(|_| ())
        })
        .ok()??;
        let piece_of = |id: u32| tokenizer.decode(&[id], true).ok();
        let tokens = words::scored_tokens(&pieces, &decoded.scores, &decoded.tokens, piece_of);
        let whole = Scored::from_pieces(&pieces, tokens);
        if whole.text != raw.trim_end_matches('\u{FFFD}') {
            return None;
        }
        let span = prompt::answer_span(raw, language)?;
        let answer = whole.slice(span);
        (answer.text == text).then_some(answer)
    }
}

/// Logs how long one piece took: no text, only lengths and times.
#[allow(clippy::cast_precision_loss)]
fn log_timing(
    samples: usize,
    decoded: &crate::qwen3::model::Decoded,
    spectrogram: std::time::Duration,
    queued: std::time::Duration,
) {
    let tokens = decoded.tokens.len();
    let per_token = if tokens > 1 {
        decoded.rest.as_secs_f64() * 1e3 / (tokens - 1) as f64
    } else {
        0.0
    };
    log::info!(
        "piece of {:.2}s: first token after {:.1} ms, {tokens} tokens, {:.2} ms a token after it; \
         spectrogram {:.1} ms, encoder queued in {:.1} ms",
        samples as f64 / f64::from(SAMPLE_RATE),
        decoded.first_token.as_secs_f64() * 1e3,
        per_token,
        spectrogram.as_secs_f64() * 1e3,
        queued.as_secs_f64() * 1e3,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_list_is_the_manifests() {
        let manifest = include_str!("../backend.toml");
        let declared: Vec<&str> = crate::manifest_probe::model_blocks(manifest)
            .iter()
            .filter_map(|block| crate::manifest_probe::string_field(block, "name"))
            .collect();
        assert_eq!(declared, MODELS);
    }

    #[test]
    fn the_token_budget_grows_with_the_audio() {
        let rate = SAMPLE_RATE as usize;
        assert_eq!(max_new_tokens(rate), MIN_NEW_TOKENS);
        assert_eq!(max_new_tokens(21 * rate), MIN_NEW_TOKENS);
        assert_eq!(max_new_tokens(60 * rate), 720);
    }

    #[test]
    fn the_warm_up_audio_has_energy_and_stays_in_range() {
        let audio = warm_up_audio(1.0);
        assert_eq!(audio.len(), 16_000);
        assert!(audio.iter().all(|s| s.abs() <= 1.0));
        let energy: f32 = audio.iter().map(|s| s * s).sum::<f32>() / 16_000.0;
        assert!(energy > 1e-3, "energy {energy}");
    }

    #[test]
    fn a_missing_checkpoint_fails_the_load_with_its_reason() {
        let err =
            QwenAsr::load(Path::new("/nonexistent"), "qwen3-asr-0.6b", None, &|_| {}).unwrap_err();
        assert_eq!(err.reason(), "load_failed");
        assert!(err.to_string().contains("config.json"), "{err}");
    }

    /// Transcribes the JFK clip end to end through the session — the audio
    /// path, the prompt, the decoding and the parsing — when a checkpoint is
    /// at hand: `QWEN3_ASR_BACKEND_DIR` names a backend directory holding
    /// `models/qwen3-asr-0.6b`.
    ///
    /// The words are checked, not the punctuation: dense weights put a
    /// semicolon after "for you", the `Q4_K_M` ones of the published GGUF a
    /// full stop.
    #[test]
    fn transcribes_the_fixture_when_weights_are_present() {
        let Some(dir) = std::env::var_os("QWEN3_ASR_BACKEND_DIR") else {
            eprintln!("skipping: QWEN3_ASR_BACKEND_DIR is not set");
            return;
        };
        let samples = crate::audio::tests::read_wav(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jfk.wav"),
        );
        let samples = crate::audio::normalize(samples, SAMPLE_RATE);
        let mut model = QwenAsr::load(Path::new(&dir), "qwen3-asr-0.6b", None, &|_| {}).unwrap();
        let expected = "and so my fellow americans ask not what your country can do for you \
                        ask what you can do for your country";
        let words = |text: &str| -> String {
            text.split_whitespace()
                .map(|w| {
                    w.chars()
                        .filter(|c| c.is_alphanumeric())
                        .flat_map(char::to_lowercase)
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut finished = String::new();
        for language in [Language::Detect, Language::Forced("English")] {
            let mut previews = Vec::new();
            let outcome = model
                .transcribe(
                    &samples,
                    language,
                    "",
                    || true,
                    |p| previews.push(p.to_string()),
                )
                .unwrap();
            let Outcome::Finished(text) = outcome else {
                panic!("the transcription did not finish: {outcome:?}");
            };
            assert_eq!(words(&text), expected, "{text:?}");
            assert!(previews.len() > 5, "{previews:?}");
            assert_eq!(previews.last(), Some(&text));
            assert!(text.starts_with(&previews[0]), "{previews:?}");
            finished = text;
        }
        // A stop after five tokens keeps what those five said.
        let mut tokens = 0;
        let outcome = model
            .transcribe(
                &samples,
                Language::Forced("English"),
                "",
                || {
                    tokens += 1;
                    tokens <= 5
                },
                |_| {},
            )
            .unwrap();
        let Outcome::Stopped(text) = outcome else {
            panic!("the transcription was not stopped: {outcome:?}");
        };
        assert!(!text.is_empty() && finished.starts_with(&text), "{text:?}");
        // Detecting, the first tokens name the language: a stop there has
        // transcribed nothing yet, and must not answer with the word
        // `language`.
        let mut tokens = 0;
        let outcome = model
            .transcribe(
                &samples,
                Language::Detect,
                "",
                || {
                    tokens += 1;
                    tokens <= 1
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(outcome, Outcome::Stopped(String::new()));
    }

    /// With a checkpoint at hand (`QWEN3_ASR_BACKEND_DIR`, as above), words
    /// asked for leave the JFK clip's transcript as it was, line up with it,
    /// and carry at most three alternatives, each one word the decoder showed
    /// is whole.
    #[test]
    fn scores_the_fixtures_words_when_weights_are_present() {
        let Some(dir) = std::env::var_os("QWEN3_ASR_BACKEND_DIR") else {
            eprintln!("skipping: QWEN3_ASR_BACKEND_DIR is not set");
            return;
        };
        let samples = crate::audio::tests::read_wav(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jfk.wav"),
        );
        let samples = crate::audio::normalize(samples, SAMPLE_RATE);
        // The clip under loud noise too, for words the model is unsure of.
        let mut seed = 1u32;
        let noisy: Vec<f32> = samples
            .iter()
            .map(|s| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                #[allow(clippy::cast_precision_loss)]
                let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                s + noise * 0.6
            })
            .collect();
        let mut model = QwenAsr::load(Path::new(&dir), "qwen3-asr-0.6b", None, &|_| {}).unwrap();
        let mut with_alternatives = 0;
        for (samples, language, clean) in [
            (&samples, Language::Detect, true),
            (&samples, Language::Forced("English"), true),
            (&noisy, Language::Forced("English"), false),
        ] {
            let plain = model
                .transcribe(samples, language, "", || true, |_| {})
                .unwrap();
            let (outcome, words) = model
                .transcribe_with_words(samples, language, "", true, || true, |_| {})
                .unwrap();
            assert_eq!(outcome, plain);
            let Outcome::Finished(text) = outcome else {
                panic!("the transcription did not finish: {outcome:?}");
            };
            // A noisy answer may repeat itself, which costs it its words.
            let Some(words) = words.or_else(|| (!clean).then(Vec::new)) else {
                panic!("no words for {text:?}");
            };
            if !clean && words.is_empty() {
                continue;
            }
            eprintln!("{}", serde_json::to_string(&words).unwrap());
            assert!(
                words
                    .iter()
                    .map(|w| w.text.as_str())
                    .eq(text.split_whitespace())
            );
            with_alternatives += words.iter().filter(|w| !w.alternatives.is_empty()).count();
            for word in &words {
                assert!((0.0..=1.0).contains(&word.confidence), "{word:?}");
                assert!(word.alternatives.len() <= 3, "{word:?}");
                for alternative in &word.alternatives {
                    assert!(!alternative.is_empty(), "{word:?}");
                    assert!(!alternative.contains(char::is_whitespace), "{word:?}");
                    assert_ne!(
                        alternative.to_lowercase(),
                        word.text
                            .trim_matches(|c: char| !c.is_alphanumeric())
                            .to_lowercase(),
                        "{word:?}"
                    );
                }
            }
        }
        eprintln!("{with_alternatives} words with alternatives");
    }

    use crate::fixture::{self, Layout};
    use crate::progress::{Phase, Step};

    fn load_fixture(backend: &fixture::Backend) -> Result<QwenAsr, LoadError> {
        QwenAsr::load(&backend.dir, fixture::MODEL, None, &|_| {})
    }

    #[test]
    fn a_load_reports_each_step_and_ends_ready_to_transcribe() {
        let backend = fixture::backend(Layout::Single);
        let reports = std::sync::Mutex::new(Vec::new());
        let model = QwenAsr::load(&backend.dir, fixture::MODEL, None, &|r| {
            reports.lock().unwrap().push(r);
        })
        .unwrap();
        assert_eq!(model.device_name(), BUILT_FOR);
        assert!(format!("{model:?}").contains("QwenAsr"));
        let reports = reports.into_inner().unwrap();
        // A CPU build compiles nothing, so every load is a plain one; a GPU
        // build with no cache directory to find a marker in builds kernels.
        let (phase, warming) = if ON_GPU {
            (Phase::InitialSetup, Step::BuildingKernels)
        } else {
            (Phase::Loading, Step::WarmingUp)
        };
        assert!(reports.iter().all(|r| r.phase == Some(phase)));
        let steps: Vec<Step> = reports.iter().filter_map(|r| r.step).collect();
        let first_warm = steps.iter().position(|s| *s == warming).unwrap();
        assert!(
            steps[..first_warm]
                .iter()
                .all(|s| *s == Step::LoadingWeights)
        );
        assert_ne!(steps[..first_warm], []);
        assert!(reports.iter().filter_map(|r| r.progress).all(|p| p < 1.0));
    }

    /// The manifest's `prepare_files` of `model`, and the destinations of its
    /// `files`.
    fn prepare_files(model: &str) -> (Vec<&'static str>, Vec<&'static str>) {
        let manifest = include_str!("../backend.toml");
        let block = crate::manifest_probe::model_blocks(manifest)
            .into_iter()
            .find(|block| crate::manifest_probe::string_field(block, "name") == Some(model))
            .unwrap();
        let prepare = crate::manifest_probe::string_list(&block, "prepare_files").unwrap();
        let destinations = block
            .iter()
            .filter_map(|line| line.split_once("destination = \""))
            .filter_map(|(_, rest)| rest.split('"').next())
            .collect();
        (prepare, destinations)
    }

    #[test]
    fn every_model_prepares_from_files_it_downloads() {
        for model in MODELS {
            let (prepare, destinations) = prepare_files(model);
            assert!(!prepare.is_empty(), "{model}");
            for file in prepare {
                assert!(destinations.contains(&file), "{file} is not a destination");
            }
        }
    }

    #[test]
    fn kernels_build_from_the_prepare_files_alone() {
        let backend = fixture::backend(Layout::Single);
        let (prepare, _) = prepare_files(fixture::MODEL);
        for entry in std::fs::read_dir(backend.model_dir()).unwrap() {
            let path = entry.unwrap().path();
            let name = format!(
                "models/{}/{}",
                fixture::MODEL,
                path.file_name().unwrap().display()
            );
            if !prepare.contains(&name.as_str()) {
                std::fs::remove_file(path).unwrap();
            }
        }
        backend.edit_json("config.json", |c| {
            c["thinker_config"]["text_config"]["num_hidden_layers"] = 28.into();
        });
        let reports = std::sync::Mutex::new(Vec::new());
        QwenAsr::build_kernels(&backend.dir, fixture::MODEL, None, &|r| {
            reports.lock().unwrap().push(r);
        })
        .unwrap();
        let reports = reports.into_inner().unwrap();
        assert!(reports.iter().all(|r| r.phase == Some(Phase::InitialSetup)));
        let steps: Vec<Step> = reports.iter().filter_map(|r| r.step).collect();
        assert_ne!(steps, []);
        assert!(steps.iter().all(|s| *s == Step::BuildingKernels));
        // No cache directory in a test, so nothing records the build.
        assert_eq!(QwenAsr::kernels_built(fixture::MODEL), !ON_GPU);
    }

    #[test]
    fn a_kernel_build_without_its_files_fails() {
        let err =
            QwenAsr::build_kernels(Path::new("/nonexistent"), "qwen3-asr-0.6b", None, &|_| {})
                .unwrap_err();
        assert!(format!("{err:#}").contains("config.json"), "{err:#}");
    }

    #[test]
    fn a_sharded_checkpoint_loads() {
        let backend = fixture::backend(Layout::Sharded);
        load_fixture(&backend).unwrap();
    }

    #[test]
    fn transcribes_previews_and_stops() {
        let backend = fixture::backend(Layout::Single);
        let mut model = load_fixture(&backend).unwrap();
        let samples = warm_up_audio(3.0);
        for language in [Language::Detect, Language::Forced("English")] {
            let mut previews: Vec<String> = Vec::new();
            let outcome = model
                .transcribe(&samples, language, "", || true, |p| previews.push(p.into()))
                .unwrap();
            let Outcome::Finished(text) = outcome else {
                panic!("{language:?} was not finished: {outcome:?}");
            };
            // Noise, but each preview extends the one before it.
            for pair in previews.windows(2) {
                assert_ne!(pair[0], pair[1]);
            }
            if let Some(last) = previews.last() {
                assert!(!last.is_empty(), "{text:?}");
            }
        }
        let mut tokens = 0;
        let outcome = model
            .transcribe(
                &samples,
                Language::Forced("English"),
                "",
                || {
                    tokens += 1;
                    tokens <= 3
                },
                |_| {},
            )
            .unwrap();
        assert!(matches!(outcome, Outcome::Stopped(_)), "{outcome:?}");
    }

    /// Words come back only when asked for, line up with the text, and carry
    /// a confidence in `[0, 1]` and at most three alternatives; the fixture's
    /// noise is whatever it decodes, so the words are checked against it
    /// rather than against a transcript. Asking for them changes nothing of
    /// the text.
    #[test]
    fn transcribes_with_words_when_asked() {
        let backend = fixture::backend(Layout::Single);
        let mut model = load_fixture(&backend).unwrap();
        let samples = warm_up_audio(3.0);
        for language in [Language::Detect, Language::Forced("English")] {
            let (plain, none) = model
                .transcribe_with_words(&samples, language, "", false, || true, |_| {})
                .unwrap();
            assert!(none.is_none());
            let (outcome, words) = model
                .transcribe_with_words(&samples, language, "", true, || true, |_| {})
                .unwrap();
            assert_eq!(outcome, plain);
            let Outcome::Finished(text) = outcome else {
                panic!("not finished: {outcome:?}");
            };
            if let Some(words) = words {
                assert!(
                    words
                        .iter()
                        .map(|w| w.text.as_str())
                        .eq(text.split_whitespace())
                );
                for word in &words {
                    assert!((0.0..=1.0).contains(&word.confidence), "{word:?}");
                    assert!(word.alternatives.len() <= 3, "{word:?}");
                }
            } else {
                // Only a transcript a repetition fix edited, or one in a
                // script without spaces, goes without.
                assert!(
                    crate::words::spaceless(&text)
                        || prompt::fix_repetitions(&text, 20) != text
                        || text.chars().count() > 2 * 20,
                    "{text:?}"
                );
            }
        }
    }

    /// A context lengthens the prompt: a short one within the prefill's first
    /// bucket, and one over the budget, cut to it, across several. The
    /// fixture's tokenizer has no merges, so every byte is a token.
    #[test]
    fn transcribes_with_a_context() {
        let backend = fixture::backend(Layout::Single);
        let mut model = load_fixture(&backend).unwrap();
        let samples = warm_up_audio(1.0);
        let long = (0..400)
            .map(|i| format!("Term{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(long.len() > 2 * crate::context::MAX_TOKENS);
        for context in ["Qwen", long.as_str()] {
            for language in [Language::Detect, Language::Forced("English")] {
                let outcome = model
                    .transcribe(&samples, language, context, || true, |_| {})
                    .unwrap();
                assert!(matches!(outcome, Outcome::Finished(_)), "{outcome:?}");
            }
        }
    }

    /// A load that fails says why, with `load_failed`.
    fn load_error(backend: &fixture::Backend) -> String {
        let err = load_fixture(backend).unwrap_err();
        assert_eq!(err.reason(), "load_failed");
        format!("{err:#}")
    }

    #[test]
    fn a_tokenizer_that_disagrees_with_the_config_fails_the_load() {
        let backend = fixture::backend(Layout::Single);
        backend.edit_json("config.json", |c| {
            c["thinker_config"]["audio_start_token_id"] = 262.into();
        });
        let err = load_error(&backend);
        assert!(err.contains("<|audio_start|>"), "{err}");
    }

    #[test]
    fn a_config_this_port_cannot_run_fails_the_load() {
        let backend = fixture::backend(Layout::Single);
        backend.edit_json("config.json", |c| {
            c["thinker_config"]["audio_config"]["scale_embedding"] = true.into();
        });
        let err = load_error(&backend);
        assert!(err.contains("scale_embedding"), "{err}");
    }

    #[test]
    fn an_unreadable_config_fails_the_load() {
        let backend = fixture::backend(Layout::Single);
        std::fs::write(backend.model_dir().join("generation_config.json"), "{").unwrap();
        let err = load_error(&backend);
        assert!(err.contains("generation_config.json"), "{err}");
    }

    #[test]
    fn a_missing_shard_fails_the_load_by_name() {
        let backend = fixture::backend(Layout::Sharded);
        std::fs::remove_file(backend.model_dir().join("model-00002-of-00002.safetensors")).unwrap();
        let err = load_error(&backend);
        assert!(err.contains("model-00002-of-00002"), "{err}");
    }

    #[test]
    fn an_index_without_a_weight_map_fails_the_load() {
        let backend = fixture::backend(Layout::Sharded);
        backend.edit_json("model.safetensors.index.json", |i| {
            *i = serde_json::json!({ "metadata": {} });
        });
        let err = load_error(&backend);
        assert!(err.contains("weight_map"), "{err}");
    }

    #[test]
    fn a_checkpoint_missing_a_tensor_fails_the_load() {
        let backend = fixture::backend(Layout::Sharded);
        // Each shard alone is partial; without the second the first's gaps
        // are nobody's.
        backend.edit_json("model.safetensors.index.json", |i| {
            let map = i["weight_map"].as_object_mut().unwrap();
            map.retain(|_, file| file == "model-00001-of-00002.safetensors");
        });
        let err = load_error(&backend);
        assert!(err.contains("not found in any shard"), "{err}");
    }

    #[test]
    fn an_index_naming_no_shard_fails_the_load() {
        let backend = fixture::backend(Layout::Sharded);
        backend.edit_json("model.safetensors.index.json", |i| {
            i["weight_map"] = serde_json::json!({});
        });
        let err = load_error(&backend);
        assert!(err.contains("no shards"), "{err}");
    }

    #[test]
    fn tensors_no_parameter_takes_fail_the_load() {
        let backend = fixture::backend(Layout::Single);
        // One decoder layer fewer than the checkpoint holds.
        backend.edit_json("config.json", |c| {
            c["thinker_config"]["text_config"]["num_hidden_layers"] = 1.into();
        });
        let err = load_error(&backend);
        assert!(err.contains("belong to no parameter"), "{err}");
    }

    #[test]
    fn a_tensor_of_the_wrong_shape_fails_the_load() {
        let backend = fixture::backend(Layout::Single);
        backend.edit_json("config.json", |c| {
            c["thinker_config"]["text_config"]["vocab_size"] = 300.into();
        });
        let err = load_error(&backend);
        assert!(err.contains("embed_tokens"), "{err}");
    }

    #[test]
    fn a_request_for_another_accelerator_gets_this_builds() {
        let (_, name) = select_device(Some("some-other-accelerator"));
        assert_eq!(name, BUILT_FOR);
        let (_, name) = select_device(Some(BUILT_FOR));
        assert_eq!(name, BUILT_FOR);
    }

    #[test]
    fn a_first_load_is_expected_to_write_the_measured_cache_entries() {
        let small = expected_cache_entries("qwen3-asr-0.6b");
        let large = expected_cache_entries("qwen3-asr-1.7b");
        assert!(small > 0 && large > 0);
    }

    #[test]
    fn load_errors_name_their_reason() {
        let unavailable = LoadError::DeviceUnavailable("no driver".into());
        assert_eq!(unavailable.reason(), "device_unavailable");
        assert!(unavailable.to_string().contains("no driver"));
        let failed = LoadError::from(anyhow!("broken"));
        assert_eq!(failed.reason(), "load_failed");
        assert!(failed.to_string().contains("broken"));
    }

    #[test]
    fn a_panic_is_caught_with_its_message() {
        assert_eq!(catching(|| 1), Ok(1));
        assert_eq!(
            catching(|| panic!("{}", String::from("owned"))),
            Err::<(), _>("owned".into())
        );
        assert_eq!(catching(|| panic!("static")), Err::<(), _>("static".into()));
        assert_eq!(
            catching(|| std::panic::panic_any(7)),
            Err::<(), _>("panicked".into())
        );
    }
}
