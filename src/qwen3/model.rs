// SPDX-License-Identifier: GPL-3.0-only
//! The Qwen3-ASR thinker: the audio tower and the text decoder joined, and
//! greedy decoding over the result.
//!
//! A transcription is one prompt — the chat template with one
//! `<|audio_pad|>` per encoded audio frame — prefilled up to
//! [`MAX_PREFILL_PIECE`] positions at a time, then decoded a token at a time
//! until an end-of-text token. The placeholders are
//! never embedded: the prompt is built as the embeddings of the text before
//! them, the encoded audio, and the embeddings of the text after, which is
//! what the reference's `masked_scatter` computes.
//!
//! The decoder's projections and its output head are `Q4_K` and `Q6_K` blocks on
//! a GPU, made from the checkpoint's bf16 weights as it loads (see
//! [`super::Precision`] and [`super::kquant`]), and kept in a cache next to
//! the compiled kernels, so only the first load of a checkpoint quantizes.
//!
//! Decoding a token is one pass of the decoder on one row, a few hundred small
//! kernels, and launching them one at a time is most of what it costs on a
//! GPU. So the step is captured as a graph and replayed: the token and its
//! position are read from a device buffer the host rewrites in place, and the
//! key/value cache is preallocated so that the step's shapes do not change
//! with the position.
//!
//! The captured step only reads the cache. Burn writes nothing in place while
//! it captures, so a step that stored its keys and values would store them in
//! a buffer of its own, and every replay would read the cache as it was at the
//! capture. The step returns them instead, with its greedy choice, and the host
//! stores them at the token's position after each replay, one write outside
//! the graph that lands in place. On a device without graph support the same
//! closure simply runs again.
//!
//! The host reads each choice back, to see whether it ended the text, but the
//! device does not wait for that round trip: the choice is copied into the next
//! step's inputs on the device, and that step is queued before the host has
//! the choice. A step queued after the one that ended the text is wasted and
//! leaves nothing behind but keys and values past the transcription's end,
//! which nothing reads. See [`Qwen3Asr::generate`].
//!
//! A transcription that asks for word confidence decodes through steps that
//! also score their choice: its softmax probability, and the likeliest
//! tokens, from the logits on the device ([`score_logits`]). The host stores
//! those beside the keys and values and reads them once, at the end of the
//! piece: a few numbers a token. A transcription that does not ask runs steps
//! captured without them.
//!
//! Every shape here is bucketed, because `CubeCL` compiles and tunes per
//! shape: the prompt is padded at its end to a power of two for the prefill,
//! and a step attends over a power-of-two window of the cache — one captured
//! step per window, all reading the same cache. See [`Decoder`].

// `slice_assign` takes one range per dimension, in an array: one for a one-dimensional tensor.
#![allow(clippy::single_range_in_vec_init)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use burn::module::{ModuleMapper, Param};
use burn::prelude::*;
use burn::tensor::{DType, Graph, IndexingUpdateOp, bf16, capture, f16};
use burn_std::RuntimeKind;
use burn_store::{
    ApplyResult, FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, SafetensorsStore,
};

use crate::qwen3::config::{Config, TextConfig};
use crate::qwen3::encoder::{AudioEncoder, AudioTower};
use crate::qwen3::kquant::{self, QLinear, TokenTable, Weights, ZeroBlocks};
use crate::qwen3::transformer::{Transformer, TransformerState};
use crate::qwen3::{Kernels, Precision, Taps};

/// The checkpoint's output head.
pub const HEAD: &str = "thinker.lm_head.weight";

/// The checkpoint's token embedding.
pub const EMBED: &str = "thinker.model.embed_tokens.weight";

/// What the checkpoint's decoder layers are named after: layer `i`'s query
/// projection is `{LAYERS}{i}.self_attn.q_proj.weight`.
pub const LAYERS: &str = "thinker.model.layers.";

#[derive(Module, Debug)]
struct TextModel {
    embed_tokens: TokenTable,
    transformer: Transformer,
}

#[derive(Module, Debug)]
struct Thinker {
    audio_tower: AudioEncoder,
    model: TextModel,
    lm_head: QLinear,
}

/// The root of a Qwen3-ASR checkpoint.
#[derive(Module, Debug)]
struct Model {
    thinker: Thinker,
}

impl Model {
    /// The model `cfg` describes, its decoder's projections and head kept as
    /// `weights` says, running `kernels`. With `tied`, a head kept as blocks
    /// is the token embedding too.
    fn init(
        cfg: &Config,
        weights: Weights<'_>,
        kernels: Kernels,
        tied: bool,
        device: &Device,
    ) -> Self {
        let text = &cfg.thinker_config.text_config;
        let head =
            crate::qwen3::linear_config(text.hidden_size, text.vocab_size, device).with_bias(false);
        let lm_head = QLinear::init(&head, HEAD, weights, device);
        let embed_tokens = if tied && lm_head.is_blocks() {
            TokenTable::tied(text.vocab_size, text.hidden_size)
        } else {
            TokenTable::dense(text.vocab_size, text.hidden_size, device)
        };
        Self {
            thinker: Thinker {
                audio_tower: AudioEncoder::init(&cfg.thinker_config.audio_config, device),
                model: TextModel {
                    embed_tokens,
                    transformer: Transformer::init(text, LAYERS, weights, kernels, device),
                },
                lm_head,
            },
        }
    }
}

/// Maps the checkpoint's names onto the module tree above: the decoder's
/// layers and final norm sit next to its embedding table in the checkpoint and
/// one level down, inside [`Transformer`], here; and a projection's dense
/// weight is its [`QLinear`]'s `dense` layer's.
fn remapper() -> Result<KeyRemapper, String> {
    KeyRemapper::from_patterns(vec![
        (
            r"^(thinker\.model\.layers\.\d+\.(?:self_attn|mlp)\.\w+_proj)\.weight$".to_string(),
            "$1.dense.weight".to_string(),
        ),
        (
            r"^thinker\.(lm_head|model\.embed_tokens)\.weight$".to_string(),
            "thinker.$1.dense.weight".to_string(),
        ),
        (
            r"^thinker\.model\.(layers|norm)\.".to_string(),
            "thinker.model.transformer.$1.".to_string(),
        ),
    ])
    .map_err(|err| format!("invalid remapping: {err}"))
}

/// The name [`remapper`] gives the checkpoint's projection or head `name`.
fn remapped(name: &str) -> String {
    let name = name
        .strip_suffix(".weight")
        .map_or_else(|| name.to_string(), |stem| format!("{stem}.dense.weight"));
    name.replacen(
        "thinker.model.layers.",
        "thinker.model.transformer.layers.",
        1,
    )
}

/// Replaces every float parameter with zeros of its shape in `dtype`, made the
/// way the store makes a loaded one, and without initializing it first.
struct Zeros {
    dtype: DType,
}

impl ModuleMapper for Zeros {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.lazy_shape();
        let device = param.lazy_device();
        let data = match self.dtype {
            DType::BF16 => TensorData::zeros::<bf16, _>(shape),
            DType::F16 => TensorData::zeros::<f16, _>(shape),
            _ => TensorData::zeros::<f32, _>(shape),
        };
        let id = param.id;
        param.transform_for_load(Tensor::from_data(data, (&device, self.dtype)), id)
    }
}

/// Fills `model` from the checkpoint's `shards`, casting every weight to
/// `dtype`; `blocks` names the tensors the model already holds as blocks,
/// which no parameter claims.
fn load_shards(
    mut model: Model,
    shards: &[PathBuf],
    dtype: DType,
    device: &Device,
    read: &Arc<AtomicU64>,
    blocks: &[String],
) -> Result<Model, String> {
    let mut results: Vec<ApplyResult> = Vec::with_capacity(shards.len());
    for file in shards {
        let mut store = SafetensorsStore::from_file(file)
            .with_from_adapter(
                crate::qwen3::ReadCounter(Arc::clone(read))
                    .chain(crate::qwen3::CheckpointAdapter::for_device(device))
                    .chain(crate::qwen3::HalfCast { target: dtype })
                    .chain(FloatCastAdapter::to(dtype)),
            )
            .remap(remapper()?)
            .allow_partial(true);
        // The store reads a tensor's bytes only when a parameter takes it, so
        // the tensors already made blocks are left unread, reported unused.
        results.push(
            model
                .load_from(&mut store)
                .map_err(|err| format!("loading {}: {err}", file.display()))?,
        );
    }
    for result in &mut results {
        result
            .unused
            .retain(|name| !blocks.iter().any(|b| b == name || remapped(b) == *name));
        // The blocks were made before the store ran: no shard holds them.
        if !blocks.is_empty() {
            result
                .missing
                .retain(|(path, _)| !path.ends_with(".blocks"));
        }
    }
    crate::qwen3::check_shards(&results)?;
    Ok(model)
}

/// Whether `weights` are GGUF files (see [`crate::qwen3::gguf`]) rather than
/// safetensors.
pub fn is_gguf(weights: &[PathBuf]) -> bool {
    !weights.is_empty()
        && weights
            .iter()
            .all(|w| w.extension().is_some_and(|e| e == "gguf"))
}

/// Builds the model from llama.cpp GGUF files, the text model and its
/// `mmproj`: the decoder's matrices as the file's blocks where `precision`
/// keeps any (on a GPU), every other tensor dequantized into `dtype`.
fn load_gguf(
    cfg: &Config,
    files: &[PathBuf],
    dtype: DType,
    device: &Device,
    read: &Arc<AtomicU64>,
    precision: Precision,
    kernels: Kernels,
) -> Result<Model, String> {
    let source = Arc::new(crate::qwen3::gguf::GgufSource::open(files, read)?);
    let weights = if precision.any_blocks() {
        Weights::Blocks(source.as_ref())
    } else {
        Weights::Dense
    };
    let tied = cfg.thinker_config.text_config.tie_word_embeddings;
    let mut model = Model::init(cfg, weights, kernels, tied, device);
    if let Some(error) = source.error() {
        return Err(format!("reading the decoder's blocks: {error}"));
    }
    let blocks = source.taken();
    log::info!(
        "took {} of the decoder's matrices as the GGUF's blocks",
        blocks.len()
    );
    if precision.any_blocks() {
        model = kquant::pack_blocks(model, device);
    }
    // The files carry the table twice, the embedding in Q4_K and the head in
    // Q6_K. The head's is the finer of the two, and one copy is enough.
    let tied = model.thinker.model.embed_tokens.is_tied().then_some(EMBED);
    let eight_bit = if precision.any_blocks() {
        source.take_eight_bit(&mut model.thinker.audio_tower, device)?
    } else {
        Vec::new()
    };
    let skip: Vec<&str> = eight_bit.iter().map(String::as_str).chain(tied).collect();
    let tensors = source.dense_tensors(dtype, &skip)?;
    let mut result = crate::qwen3::gguf::apply(
        &mut model,
        tensors,
        &remapper()?,
        crate::qwen3::gguf::adapter(device, dtype),
    );
    if !blocks.is_empty() {
        result
            .missing
            .retain(|(path, _)| !path.ends_with(".blocks"));
    }
    result.missing.retain(|(path, _)| !eight_bit.contains(path));
    crate::qwen3::check_shards(&[result])?;
    if precision.any_blocks() {
        model = kquant::pack_dense(model, device);
    }
    Ok(model)
}

/// A prompt around the encoded audio: the token ids before the audio and
/// after it. The `<|audio_pad|>` placeholders between them are implied, one per
/// encoded frame.
#[derive(Debug, Clone, Copy)]
pub struct Prompt<'a> {
    /// Up to and including `<|audio_start|>`.
    pub prefix: &'a [u32],
    /// From `<|audio_end|>` to the end of the prompt.
    pub suffix: &'a [u32],
}

/// What a decode keeps of every choice besides the token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scoring {
    /// Nothing: a transcription that asks for no words pays for none.
    Off,
    /// The choice's probability and the likeliest tokens at its position.
    Alternatives,
}

/// How many of the likeliest tokens a step keeps when alternatives are asked
/// for: the choice and up to five others, of which a word sends at most three
/// that the decoder shows are whole words.
pub const ALTERNATIVES: usize = 6;

/// What a step's logits say of its choice: the choice's probability, (1),
/// and the [`ALTERNATIVES`] likeliest tokens, choice included, and their
/// probabilities, (K) each.
#[derive(Clone)]
pub struct ScoreRow {
    prob: Tensor<1>,
    top: (Tensor<1>, Tensor<1, Int>),
}

/// What the logits (V) of a step say of their choice, the argmax: its softmax
/// probability, `exp(max - logsumexp)`, which is one over the sum of
/// `exp(logit - max)`; and the [`ALTERNATIVES`] likeliest tokens and
/// theirs. Computed in f32 on the device, so only these few numbers are
/// ever read.
///
/// The top-k is Burn's `topk_with_indices`, which sorts the whole vocabulary
/// on the device: the simple way first, measured in `results.md`; a top-k
/// reduction in cubek would replace it.
pub fn score_logits(logits: Tensor<1>) -> ScoreRow {
    let logits = logits.cast(DType::F32);
    // `(1)`, which broadcasts over the vocabulary.
    let max = logits.clone().max();
    let shifted = logits - max;
    let sum = shifted.clone().exp().sum();
    let prob = sum.recip();
    let (values, ids) = shifted.topk_with_indices(ALTERNATIVES, 0);
    let top = (values.exp() * prob.clone(), ids);
    ScoreRow { prob, top }
}

/// The scores of one choice, as read back.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenScore {
    /// The choice's probability.
    pub prob: f32,
    /// The likeliest tokens at its position and their probabilities,
    /// likeliest first, the choice among them; empty unless asked for.
    pub top: Vec<(u32, f32)>,
}

/// What a decode chose, and when asked, what it made of each choice.
#[derive(Clone, Debug, Default)]
pub struct Decoded {
    /// The tokens chosen, without the ending one.
    pub tokens: Vec<u32>,
    /// One a token of `tokens`, when the decode scored them; empty otherwise.
    pub scores: Vec<TokenScore>,
    /// The prompt's length: `tokens[i]` was fed at `prompt_len + i`.
    pub prompt_len: usize,
    /// From the start of the decode to the first token's read: the prefill,
    /// with the audio tower's work still queued before it.
    pub first_token: std::time::Duration,
    /// From the first token's read to the last one's.
    pub rest: std::time::Duration,
}

/// What the captured decode steps read besides the model, shared by all of
/// them and by the host, which writes them between replays.
struct StepState {
    transformer: TransformerState,
    /// The token a step feeds and its position, (2).
    inputs: Tensor<1, Int>,
    /// `(capacity)`, f32: the probability of the choice made at every
    /// position, when the steps score them.
    probs: Tensor<1>,
    /// `(capacity, K)`: the likeliest tokens at every position and their
    /// probabilities, when the steps keep alternatives.
    top: (Tensor<2>, Tensor<2, Int>),
}

/// What a decode step returns: the token it chose, (1), the keys and values
/// of the token it fed, for the host to store, and when it scores, the
/// choice's scores.
type StepOutput = (Tensor<1, Int>, Tensor<4>, Option<ScoreRow>);

/// A captured decode step.
type Step = Graph<StepOutput, Box<dyn FnMut() -> StepOutput>>;

/// The decode steps: one captured per attention window and scoring, all over
/// the same cache.
///
/// A step's shape is fixed by the window it attends over, not by the
/// position it feeds, so a handful of windows — powers of two from
/// [`MIN_WINDOW`] — serve every position, and the warm-up compiles, tunes and
/// captures each of them before the first request. The warm-up sizes the
/// cache for its longest clip up front ([`Qwen3Asr::reserve`]); a longer
/// transcription grows it by doubling. A grown cache has moved, and every step
/// captured over the old one is captured again, lazily.
struct Decoder {
    state: Rc<RefCell<StepState>>,
    steps: HashMap<(usize, Scoring), Step>,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // The graphs go before the buffers they were captured on.
        self.steps.clear();
    }
}

/// The smallest attention window a decode step uses.
const MIN_WINDOW: usize = 256;

/// The window a step at `pos` attends over: the smallest power of two that
/// holds its position, and at least [`MIN_WINDOW`].
fn window_for(pos: usize) -> usize {
    (pos + 1).next_power_of_two().max(MIN_WINDOW)
}

/// The shortest prompt the prefill runs on.
const MIN_PREFILL: usize = 64;

/// The length a prompt of `len` tokens is padded to for the prefill: a power
/// of two, so that the prefill's shapes are a handful the warm-up covers
/// rather than one per request. The padding goes at the end, where causal
/// attention never sees it and the decode steps overwrite or mask it.
fn prefill_len(len: usize) -> usize {
    len.next_power_of_two().max(MIN_PREFILL)
}

/// The most positions the prefill runs at once; a longer prompt goes through
/// in pieces at increasing offsets, which computes the same.
///
/// Only memory rides on it. The attention of 2048 positions at once, about
/// ninety seconds of audio, took 1.7 GB of scratch on an RTX 3090 with the
/// 1.7B model, where two pieces of 1024 took 0.1 GB and ran as fast.
const MAX_PREFILL_PIECE: usize = 1024;

/// The layers [`Qwen3Asr::shorten`] took from a decoder, all of them.
pub struct WholeDecoder {
    transformer: Transformer,
    layers: usize,
}

/// A loaded Qwen3-ASR checkpoint.
pub struct Qwen3Asr {
    audio: AudioTower,
    text: TextModel,
    lm_head: QLinear,
    /// Built on the first transcription and kept for the next, whose prefill
    /// simply overwrites the caches from position 0.
    decoder: Option<Decoder>,
    text_config: TextConfig,
    precision: Precision,
    device: Device,
    dtype: DType,
}

// The graph and the modules have nothing printable; the configuration and the
// placement are what a log wants.
impl std::fmt::Debug for Qwen3Asr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3Asr")
            .field("text_config", &self.text_config)
            .field("precision", &self.precision)
            .field("decode_capacity", &self.decode_capacity())
            .field("device", &self.device)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

impl Qwen3Asr {
    /// Loads a checkpoint from its safetensors files — one, or the shards the
    /// 1.7B checkpoint is split into — casting the weights to `dtype`, its
    /// decoder's projections and head made blocks as `precision` says. The
    /// blocks are taken from, or written to, a cache in `cache_dir` when there
    /// is one. `read` counts the checkpoint's bytes as they are read.
    ///
    /// # Errors
    /// If the configuration describes a model this port does not implement,
    /// a file cannot be read, or the files do not fill every parameter.
    pub fn load(
        cfg: &Config,
        weights: &[PathBuf],
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
        precision: Precision,
        cache_dir: Option<&Path>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        // The weights go to the persistent pool: exact-fit slices that live
        // for the process. In the dynamic pools they would share pages with
        // the activations, and the 1.7B model's 4.5 GB of them took 5.1 GB
        // there.
        Self::load_as(
            cfg,
            weights,
            dtype,
            device,
            read,
            precision,
            cache_dir,
            Kernels::Fused,
        )
    }

    /// [`Self::load`], with the decoder running `kernels`.
    #[allow(clippy::too_many_arguments)]
    fn load_as(
        cfg: &Config,
        weights: &[PathBuf],
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
        precision: Precision,
        cache_dir: Option<&Path>,
        kernels: Kernels,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let model = device.memory_persistent_allocations((), |()| {
            Self::load_weights(
                cfg, weights, dtype, device, read, precision, cache_dir, kernels,
            )
        })?;
        Ok(Self::assemble(model, cfg, precision, dtype, device))
    }

    /// The model `cfg` describes with every weight zero, in `dtype`, its
    /// blocks where `precision` places them: the shapes, dtypes and layouts
    /// of a loaded one, so it runs the same kernels without the checkpoint.
    /// Unlike [`Self::load`]'s, its weights live in the pools a cleanup hands
    /// back to the driver.
    ///
    /// # Errors
    /// If the configuration describes a model this port does not implement.
    pub fn zeroed(
        cfg: &Config,
        dtype: DType,
        precision: Precision,
        device: &Device,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let placement = precision.placement(cfg.thinker_config.text_config.num_hidden_layers);
        let blocks = ZeroBlocks { kind: &placement };
        let weights = if precision.any_blocks() {
            Weights::Blocks(&blocks)
        } else {
            Weights::Dense
        };
        let tied = cfg.thinker_config.text_config.tie_word_embeddings;
        let model =
            Model::init(cfg, weights, Kernels::Fused, tied, device).map(&mut Zeros { dtype });
        Ok(Self::assemble(model, cfg, precision, dtype, device))
    }

    fn assemble(
        model: Model,
        cfg: &Config,
        precision: Precision,
        dtype: DType,
        device: &Device,
    ) -> Self {
        let Model {
            thinker:
                Thinker {
                    audio_tower,
                    model: text,
                    lm_head,
                },
        } = model;
        // What the model derives from its weights lives as long as they do, so
        // it goes where they go: in the dynamic pools each would keep a page
        // from going back to the driver.
        let (audio, text) =
            device.memory_persistent_allocations((audio_tower, text), |(audio, mut text)| {
                text.transformer.pack();
                let cfg = &cfg.thinker_config.audio_config;
                (AudioTower::new(audio, cfg, dtype, device), text)
            });
        Self {
            audio,
            text,
            lm_head,
            decoder: None,
            text_config: cfg.thinker_config.text_config.clone(),
            precision,
            device: device.clone(),
            dtype,
        }
    }

    /// The model's parameters, read from `weights` and cast to `dtype`, the
    /// decoder's blocks made as `precision` says.
    #[allow(clippy::too_many_arguments)]
    fn load_weights(
        cfg: &Config,
        weights: &[PathBuf],
        dtype: DType,
        device: &Device,
        read: &Arc<AtomicU64>,
        precision: Precision,
        cache_dir: Option<&Path>,
        kernels: Kernels,
    ) -> Result<Model, String> {
        if is_gguf(weights) {
            return load_gguf(cfg, weights, dtype, device, read, precision, kernels);
        }
        if !precision.any_blocks() {
            let model = Model::init(cfg, Weights::Dense, kernels, false, device);
            return load_shards(model, weights, dtype, device, read, &[]);
        }
        let layers = cfg.thinker_config.text_config.num_hidden_layers;
        let checkpoint = burn_kquant::loader::Checkpoint::open(weights)
            .map_err(|err| format!("reading the checkpoint: {err}"))?;
        let mut quantizer =
            burn_kquant::loader::Quantizer::new(checkpoint, precision.placement(layers))
                .with_read_counter(Arc::clone(read));
        if let Some(path) = cache_dir
            .and_then(|dir| burn_kquant::loader::BlockCache::path(dir, weights, &precision.tag()))
        {
            let cache = burn_kquant::loader::BlockCache::open(path);
            log::info!(
                "{} the decoder's blocks ({}) {} {}",
                if cache.is_whole() {
                    "reading"
                } else {
                    "making"
                },
                precision.tag(),
                if cache.is_whole() { "from" } else { "into" },
                cache.file_path().display()
            );
            quantizer = quantizer.with_cache(cache);
        }
        let model = Model::init(cfg, Weights::Blocks(&quantizer), kernels, false, device);
        if let Some(error) = quantizer.error() {
            return Err(format!("quantizing the decoder: {error}"));
        }
        let model = load_shards(model, weights, dtype, device, read, &quantizer.taken())?;
        quantizer.finish();
        Ok(model)
    }

    /// The device the model runs on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Encodes a log-mel spectrogram of `frames` frames into the (N, hidden)
    /// embeddings the prompt's placeholders stand for, recording every stage
    /// in `taps` (see [`AudioTower::forward`]).
    pub fn encode_audio(&self, mel: &[f32], frames: usize, taps: &mut Taps) -> Tensor<2> {
        self.audio.forward(mel, frames, &self.device, taps)
    }

    /// See [`AudioTower::full_attention`].
    #[cfg(test)]
    pub(crate) fn set_full_attention(&mut self, full: bool) {
        self.audio.full_attention = full;
    }

    /// How many embeddings [`Self::encode_audio`] makes of `frames` frames.
    #[cfg(test)]
    pub fn audio_len(&self, frames: usize) -> usize {
        self.audio.output_len(frames)
    }

    fn embed(&self, ids: &[u32]) -> Tensor<3> {
        let len = ids.len();
        let ids: Vec<i64> = ids.iter().map(|&id| i64::from(id)).collect();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, len]), &self.device);
        self.text
            .embed_tokens
            .forward(ids, &self.lm_head, self.dtype)
    }

    /// The prompt's embeddings, (1, L, hidden): the text before the audio,
    /// the audio, and the text after it.
    fn splice(&self, prompt: Prompt<'_>, audio: Tensor<2>) -> Tensor<3> {
        let [n, hidden] = audio.dims();
        Tensor::cat(
            vec![
                self.embed(prompt.prefix),
                audio.cast(self.dtype).reshape([1, n, hidden]),
                self.embed(prompt.suffix),
            ],
            1,
        )
    }

    /// Decodes greedily after `prompt` and `audio`, (N, hidden) from
    /// [`Self::encode_audio`], until one of `eos` or `max_new_tokens` tokens,
    /// keeping what `scoring` asks of every choice.
    ///
    /// `on_token` sees every token as it is chosen, the ending one excluded,
    /// and [`ControlFlow::Break`] ends the decoding after it — how a cancel
    /// stops paying for the rest of a transcription.
    ///
    /// # Panics
    /// If the device fails a read.
    pub fn generate(
        &mut self,
        prompt: Prompt<'_>,
        audio: Tensor<2>,
        max_new_tokens: usize,
        eos: &[u32],
        scoring: Scoring,
        mut on_token: impl FnMut(u32) -> ControlFlow<()>,
    ) -> Decoded {
        let started = std::time::Instant::now();
        let embeds = self.splice(prompt, audio);
        let [_, len, hidden] = embeds.dims();
        let padded = prefill_len(len);
        let embeds = if padded > len {
            let padding = Tensor::zeros([1, padded - len, hidden], (&self.device, self.dtype));
            Tensor::cat(vec![embeds, padding], 1)
        } else {
            embeds
        };
        // The prefill writes every padded position, and the first step
        // attends over its window.
        self.fresh_capacity(padded.max(window_for(len)));

        let first = {
            let decoder = self.decoder.as_ref().expect("just ensured");
            let state = &mut *decoder.state.borrow_mut();
            let mut last = None;
            for start in (0..padded).step_by(MAX_PREFILL_PIECE) {
                let n = MAX_PREFILL_PIECE.min(padded - start);
                let hidden = self.text.transformer.forward(
                    embeds.clone().narrow(1, start, n),
                    start,
                    &mut state.transformer,
                    &mut Taps::off(),
                );
                if (start..start + n).contains(&(len - 1)) {
                    last = Some(hidden.narrow(1, len - 1 - start, 1));
                }
            }
            let last = last.expect("the last position lies in some piece");
            let logits = self.lm_head.forward(last).reshape([-1]);
            if scoring != Scoring::Off {
                let row = score_logits(logits.clone());
                let at = position(len - 1, &self.device);
                store_scores(state, &at, row);
            }
            read_token(&logits.argmax(0))
        };
        crate::vram::report(&self.device, &format!("prefill of {padded}"), true);
        let first_token = started.elapsed();

        let mut tokens = Vec::new();
        let mut token = first;
        // The step already running at the next position, fed the choice the
        // last one left on the device, and the choice it leaves there.
        let mut ahead: Option<Tensor<1, Int>> = None;
        while !eos.contains(&token) {
            tokens.push(token);
            if on_token(token).is_break() || tokens.len() >= max_new_tokens {
                break;
            }
            // The token just chosen is fed at the position after the prompt
            // and every token before it.
            let pos = len + tokens.len() - 1;
            let next = match ahead.take() {
                Some(next) => next,
                None => self.enqueue_step(pos, Fed::Host(token), scoring),
            };
            // Read before the next step is queued: that step writes the same
            // output buffer, and the copy runs in stream order.
            let read = start_read(next.clone());
            // The step after is queued before the host knows what this one
            // chose, so the device never waits on the round trip. It is wasted
            // when the choice ends the text or the transcription is cancelled,
            // and skipped when the cap ends the decode after this choice
            // anyway.
            if tokens.len() + 1 < max_new_tokens {
                ahead = Some(self.enqueue_step(pos + 1, Fed::Device(next), scoring));
            }
            token = finish_read(read);
        }
        let scores = if scoring == Scoring::Off {
            Vec::new()
        } else {
            self.read_scores(len - 1, tokens.len())
        };
        Decoded {
            tokens,
            scores,
            prompt_len: len,
            first_token,
            rest: started.elapsed().saturating_sub(first_token),
        }
    }

    /// [`Self::generate`] one operation at a time, recording in `taps` the
    /// spliced prompt (`dec.embeds`), the prefill's layers (see
    /// [`Transformer::forward`]) and the logits of every step (`logits.{n}`).
    ///
    /// With `forced`, the decoding is teacher-forced: step `n` is fed
    /// `forced[n - 1]` whatever it chose, for `forced.len()` steps, so that
    /// every step's logits can be compared with a reference's even past a
    /// near-tie that would otherwise send the two down different paths. The
    /// return is then the model's own choice at every step, the ending token
    /// included.
    #[cfg(test)]
    pub fn generate_tapped(
        &self,
        prompt: Prompt<'_>,
        audio: Tensor<2>,
        max_new_tokens: usize,
        eos: &[u32],
        forced: Option<&[u32]>,
        taps: &mut Taps,
    ) -> Vec<u32> {
        let embeds = self.splice(prompt, audio);
        taps.record("dec.embeds", &embeds);
        let prefix_len = embeds.dims()[1];
        let steps = forced.map_or(max_new_tokens + 1, <[u32]>::len);
        let mut state = TransformerState::new(
            &self.text_config,
            prefix_len + steps,
            self.dtype,
            &self.device,
        );
        let hidden = self.text.transformer.forward(embeds, 0, &mut state, taps);
        let mut logits = self.lm_head.forward(hidden.narrow(1, prefix_len - 1, 1));
        let mut chosen = Vec::new();
        for n in 0..steps {
            taps.record_with(|| format!("logits.{n}"), &logits);
            let token = read_token(&logits.clone().argmax(2).reshape([1]));
            chosen.push(token);
            let feed = match forced {
                Some(forced) => forced[n],
                None if eos.contains(&token) => {
                    chosen.pop();
                    break;
                }
                None => token,
            };
            if n + 1 == steps {
                break;
            }
            let hidden = self.text.transformer.forward(
                self.embed(&[feed]),
                prefix_len + n,
                &mut state,
                &mut Taps::off(),
            );
            logits = self.lm_head.forward(hidden);
        }
        chosen
    }

    /// Sizes the cache for `positions` up front, so that a transcription
    /// reaching them never grows it. A grown cache leaves its old buffer in
    /// the memory pool, which keeps it for the process.
    pub fn reserve(&mut self, positions: usize) {
        self.ensure_capacity(positions);
    }

    /// Gives back a decode cache grown past `positions`, holding one of that
    /// many again, and every step captured over it: what the warm-up's
    /// longest clip grows the cache to is more than a transcription usually
    /// needs, and the next transcription that does grows it again.
    pub fn release_positions(&mut self, positions: usize) {
        if self.decode_capacity().is_some_and(|c| c > positions) {
            self.drop_decoder();
            self.ensure_capacity(positions);
        }
    }

    /// Leaves the decoder its first `layers` layers, and so a cache for no more
    /// than those, until [`Self::restore`] is given what this returns. A warm-up
    /// builds the kernels of a length whose whole cache it would rather not
    /// hold this way: every layer runs the same ones, at the same shapes.
    pub fn shorten(&mut self, layers: usize) -> WholeDecoder {
        self.drop_decoder();
        let count = self.text_config.num_hidden_layers;
        self.text_config.num_hidden_layers = layers.min(count);
        let first = self.text.transformer.first_layers(layers);
        WholeDecoder {
            transformer: std::mem::replace(&mut self.text.transformer, first),
            layers: count,
        }
    }

    /// Puts back the layers [`Self::shorten`] took, with no cache yet.
    pub fn restore(&mut self, whole: WholeDecoder) {
        self.drop_decoder();
        self.text.transformer = whole.transformer;
        self.text_config.num_hidden_layers = whole.layers;
    }

    /// Hands the cache, and the steps captured over it, back to the driver.
    fn drop_decoder(&mut self) {
        if self.decoder.take().is_some() {
            self.device.memory_cleanup();
        }
    }

    /// The positions the decode's cache holds, once a transcription or
    /// [`Self::reserve`] has made one.
    pub fn decode_capacity(&self) -> Option<usize> {
        self.decoder
            .as_ref()
            .map(|d| d.state.borrow().transformer.capacity())
    }

    /// Makes sure the caches hold at least `needed` positions when nothing in
    /// them is needed any more, as a prefill starts: caches too small go back
    /// to the driver before larger ones are made, where growing them holds
    /// both at once.
    fn fresh_capacity(&mut self, needed: usize) {
        if self.decode_capacity().is_some_and(|c| c < needed) {
            self.drop_decoder();
        }
        self.ensure_capacity(needed);
    }

    /// Makes sure the caches hold at least `needed` positions, growing them —
    /// and dropping every captured step, which reads the old ones — when they
    /// do not.
    fn ensure_capacity(&mut self, needed: usize) {
        let capacity = needed.next_power_of_two();
        match &mut self.decoder {
            Some(decoder) if decoder.state.borrow().transformer.capacity() >= needed => {}
            Some(decoder) => {
                // The steps replay against the old caches, so they go before
                // the caches move.
                decoder.steps.clear();
                let state = &mut *decoder.state.borrow_mut();
                let old = state.transformer.capacity();
                state.transformer.grow(capacity);
                state.probs = Tensor::zeros([capacity], (&self.device, DType::F32))
                    .slice_assign([0..old], state.probs.clone());
                let (probs, ids) = &mut state.top;
                *probs = Tensor::zeros([capacity, ALTERNATIVES], (&self.device, DType::F32))
                    .slice_assign([0..old, 0..ALTERNATIVES], probs.clone());
                *ids = Tensor::zeros([capacity, ALTERNATIVES], &self.device)
                    .slice_assign([0..old, 0..ALTERNATIVES], ids.clone());
            }
            None => {
                self.decoder = Some(Decoder {
                    state: Rc::new(RefCell::new(StepState {
                        transformer: TransformerState::new(
                            &self.text_config,
                            capacity,
                            self.dtype,
                            &self.device,
                        ),
                        inputs: Tensor::zeros([2], &self.device),
                        probs: Tensor::zeros([capacity], (&self.device, DType::F32)),
                        top: (
                            Tensor::zeros([capacity, ALTERNATIVES], (&self.device, DType::F32)),
                            Tensor::zeros([capacity, ALTERNATIVES], &self.device),
                        ),
                    })),
                    steps: HashMap::new(),
                });
            }
        }
    }

    /// Queues the step that feeds `token` at `pos`, scoring its choice as
    /// `scoring` says, and returns the token it chooses, on the device: an
    /// output of the captured step, which the next step overwrites, so it is
    /// read, or fed, before that one is queued.
    fn enqueue_step(&mut self, pos: usize, token: Fed, scoring: Scoring) -> Tensor<1, Int> {
        let window = window_for(pos);
        self.ensure_capacity(window);
        let at = position(pos, &self.device);
        let inputs = match token {
            Fed::Host(token) => Tensor::cat(
                vec![
                    Tensor::<1, Int>::from_data([i64::from(token)], &self.device),
                    at.clone(),
                ],
                0,
            ),
            Fed::Device(token) => Tensor::cat(vec![token, at.clone()], 0),
        };
        let decoder = self.decoder.as_mut().expect("just ensured");
        // In place: the buffer is what the captured steps read.
        decoder
            .state
            .borrow_mut()
            .inputs
            .inplace(|buffer| buffer.slice_assign([0..2], inputs));
        let (next, kv, row) = match decoder.steps.entry((window, scoring)) {
            // Safety: every buffer the step reads or writes is kept alive by
            // the shared state, by the modules its closure owns or by the
            // graph, the writes before and after go through the same device
            // client and stream as the replay, and nothing else touches those
            // buffers meanwhile.
            Entry::Occupied(mut step) => unsafe { step.get_mut().replay() }.clone(),
            // A capture ends by running the step once, on the inputs just
            // written.
            Entry::Vacant(slot) => slot
                .insert(capture_step(
                    &self.text,
                    &self.lm_head,
                    &decoder.state,
                    window,
                    scoring,
                    &self.device,
                ))
                .output()
                .clone(),
        };
        // Also in place, for the steps to read at the next position. The
        // position is this step's own, not the shared buffer's, which the
        // next step overwrites: a tensor written before a replay keeps its
        // value through it, as CubeCL hands a replay none of the memory it
        // gave out since the capture.
        let state = &mut *decoder.state.borrow_mut();
        state.transformer.store(kv, at.clone());
        if let Some(row) = row {
            store_scores(state, &at, row);
        }
        next
    }

    /// The scores of the `count` choices made from position `from` on: a few
    /// numbers a choice, the vocabulary's logits never leave the device.
    fn read_scores(&self, from: usize, count: usize) -> Vec<TokenScore> {
        if count == 0 {
            return Vec::new();
        }
        let decoder = self.decoder.as_ref().expect("a decode made the decoder");
        let state = decoder.state.borrow();
        let probs = read_f32(state.probs.clone().narrow(0, from, count));
        let top = {
            let (top_probs, ids) = &state.top;
            let top_probs = read_f32(top_probs.clone().narrow(0, from, count));
            let ids: Vec<i64> = ids
                .clone()
                .narrow(0, from, count)
                .into_data()
                .convert::<i64>()
                .iter::<i64>()
                .collect();
            (top_probs, ids)
        };
        probs
            .into_iter()
            .enumerate()
            .map(|(i, prob)| TokenScore {
                prob,
                top: (0..ALTERNATIVES)
                    .filter_map(|k| {
                        let at = i * ALTERNATIVES + k;
                        u32::try_from(top.1[at]).ok().map(|id| (id, top.0[at]))
                    })
                    .collect(),
            })
            .collect()
    }

    /// The model's next choice after each guess in `guesses`, (index, token):
    /// `token` fed in place of `decoded.tokens[index]`, at its position, with
    /// what the decode fed before it as its context. One unscored step a
    /// guess, which shows whether the guess is a whole word (see
    /// [`crate::words::ends_word`]).
    ///
    /// Runs right after the decode of `decoded`, on the cache it left. A
    /// check writes its guess's keys and values at its own position, where
    /// a later step would only read them, so the checks go from the last
    /// position back: each reads the decode's own context before it. The
    /// next decode runs its prompt from position 0 again.
    ///
    /// # Panics
    /// If the device fails a read.
    pub fn check_guesses(&mut self, decoded: &Decoded, guesses: &[(usize, u32)]) -> Vec<u32> {
        let mut order: Vec<usize> = (0..guesses.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(guesses[k].0));
        let mut reads = Vec::with_capacity(guesses.len());
        for k in order {
            let (index, token) = guesses[k];
            let next =
                self.enqueue_step(decoded.prompt_len + index, Fed::Host(token), Scoring::Off);
            // Read before the next check is queued: it writes the same output
            // buffer, and the copy runs in stream order.
            reads.push((k, start_read(next)));
        }
        let mut next = vec![0; guesses.len()];
        for (k, read) in reads {
            next[k] = finish_read(read);
        }
        next
    }
}

/// `tensor`'s values, read back as f32.
fn read_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().iter::<f32>().collect()
}

/// Writes `row` at position `at` (1) of the score buffers, in place.
fn store_scores(state: &mut StepState, at: &Tensor<1, Int>, row: ScoreRow) {
    state
        .probs
        .inplace(|probs| probs.select_assign(0, at.clone(), row.prob, IndexingUpdateOp::Assign));
    let (top_probs, top_ids) = row.top;
    let (probs, ids) = &mut state.top;
    probs.inplace(|probs| {
        probs.select_assign(
            0,
            at.clone(),
            top_probs.unsqueeze::<2>(),
            IndexingUpdateOp::Assign,
        )
    });
    ids.inplace(|ids| {
        ids.select_assign(
            0,
            at.clone(),
            top_ids.unsqueeze::<2>(),
            IndexingUpdateOp::Assign,
        )
    });
}

/// `pos` as a one-element tensor on `device`.
fn position(pos: usize, device: &Device) -> Tensor<1, Int> {
    let pos = i64::try_from(pos).expect("a position fits in an i64");
    Tensor::<1, Int>::from_data([pos], device)
}

/// The token a decode step is fed.
// One lives at a time, for the call it is passed to.
#[allow(clippy::large_enum_variant)]
enum Fed {
    /// Chosen by the host: the prefill's choice.
    Host(u32),
    /// The choice the previous step left on the device, (1).
    Device(Tensor<1, Int>),
}

/// Captures the decode step attending over `window` positions of the cache in
/// `state`, scoring its choice as `scoring` says.
fn capture_step(
    text: &TextModel,
    lm_head: &QLinear,
    state: &Rc<RefCell<StepState>>,
    window: usize,
    scoring: Scoring,
    device: &Device,
) -> Step {
    let text = text.clone();
    let lm_head = lm_head.clone();
    let state = Rc::clone(state);
    let dtype = state.borrow().transformer.dtype();
    let mut run: Box<dyn FnMut() -> StepOutput> = Box::new(move || {
        let state = &*state.borrow();
        let token = state.inputs.clone().narrow(0, 0, 1).reshape([1, 1]);
        let pos = state.inputs.clone().narrow(0, 1, 1);
        let xs = text.embed_tokens.forward(token, &lm_head, dtype);
        let (hidden, kv) = text
            .transformer
            .forward_at(xs, &pos, &state.transformer, window);
        let logits = lm_head.forward(hidden).reshape([-1]);
        let row = (scoring != Scoring::Off).then(|| score_logits(logits.clone()));
        (logits.argmax(0), kv, row)
    });
    // Compiled and autotuned outside the capture: tuning allocates the buffers
    // of every candidate it benchmarks, which a capture would keep. The step
    // writes nothing, so running it is harmless.
    let _ = run().0.into_data();
    capture(device, run)
}

/// Starts reading `token` now, in stream order: an ordinary read copies the
/// bytes only once they are first looked at, after whatever was queued
/// meanwhile, the next step included.
fn start_read(
    token: Tensor<1, Int>,
) -> impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>> {
    // Eager reads are what a backend serving an async runtime does.
    eager_reads(|| token.into_data_async())
}

/// Held while [`eager_reads`] has every read of the process declared eager:
/// the kind is one process-wide switch, so two threads flipping it at once
/// would interleave, one's restore ending the other's eager read early or
/// leaving every read eager for good.
static EAGER_READS: Mutex<()> = Mutex::new(());

/// Runs `read` with the reads it starts declared eager, then puts back the
/// kind it found, on a panic too.
///
/// A per-read way to ask for an eager read in Burn, an option on
/// `into_data_async` or a method of its own, would replace this flip of a
/// global.
fn eager_reads<T>(read: impl FnOnce() -> T) -> T {
    /// Restores the kind when dropped, before it releases the lock.
    struct Restore {
        kind: RuntimeKind,
        _held: MutexGuard<'static, ()>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            burn_std::set_runtime_kind(self.kind);
        }
    }
    // A thread that panicked holding the lock has already put the kind back.
    let held = EAGER_READS.lock().unwrap_or_else(PoisonError::into_inner);
    let _restore = Restore {
        kind: burn_std::runtime_kind(),
        _held: held,
    };
    burn_std::set_runtime_kind(RuntimeKind::Async);
    read()
}

/// The token `read` was started on.
fn finish_read(
    read: impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>>,
) -> u32 {
    let data = burn::tensor::read_sync(read).expect("the device reads back a token");
    let value = data
        .convert::<i64>()
        .iter::<i64>()
        .next()
        .expect("a token tensor holds one value");
    u32::try_from(value).expect("a token id is a vocabulary index")
}

/// The token in `token`, (1), read back at once.
fn read_token(token: &Tensor<1, Int>) -> u32 {
    let value = token
        .clone()
        .into_data()
        .convert::<i64>()
        .iter::<i64>()
        .next()
        .expect("a token tensor holds one value");
    u32::try_from(value).expect("a token id is a vocabulary index")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{self, Layout};
    use crate::qwen3::audio::{MelFilters, frame_count, log_mel_spectrogram};

    /// The fixture, loaded straight from its files in `dtype`, with `edit`
    /// applied to its configuration first.
    fn load(dtype: DType, edit: impl FnOnce(&mut serde_json::Value)) -> Qwen3Asr {
        let backend = fixture::backend(Layout::Single);
        let mut config = fixture::config();
        edit(&mut config);
        let config: Config = serde_json::from_value(config).unwrap();
        let weights = [backend.model_dir().join("model.safetensors")];
        let read = Arc::default();
        let device = crate::qwen3::test_device();
        let precision = Precision::for_device(&device).unwrap();
        let model =
            Qwen3Asr::load(&config, &weights, dtype, &device, &read, precision, None).unwrap();
        assert!(read.load(std::sync::atomic::Ordering::Relaxed) > 0);
        model
    }

    /// The spectrogram of `seconds` of a tone, and its frame count.
    fn mel(seconds: f32) -> (Vec<f32>, usize) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let len = (seconds * 16_000.0) as usize;
        #[allow(clippy::cast_precision_loss)]
        let samples: Vec<f32> = (0..len).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        (
            log_mel_spectrogram(&samples, &MelFilters::slaney(128)),
            frame_count(len),
        )
    }

    const PROMPT: Prompt<'static> = Prompt {
        prefix: &[257, 115, fixture::AUDIO_START],
        suffix: &[260, 258, 257, 97],
    };

    /// The captured decode, and a decode far enough to grow its caches past
    /// the first window, choose the tokens a plain step-by-step decode does.
    #[test]
    fn the_captured_decode_matches_the_step_by_step_one() {
        let mut model = load(DType::F32, |_| {});
        let (mel, frames) = mel(2.0);
        let mut taps = Taps::on();
        let audio = model.encode_audio(&mel, frames, &mut taps);
        assert_eq!(audio.dims()[0], model.audio_len(frames));
        let recorded: Vec<String> = taps.into_records().into_iter().map(|t| t.name).collect();
        for name in [
            "enc.conv1",
            "enc.conv_out",
            "enc.layers.0",
            "enc.ln_post",
            "enc.proj2",
        ] {
            assert!(recorded.iter().any(|r| r == name), "{name}: {recorded:?}");
        }

        let steps = 300;
        let mut seen = Vec::new();
        let captured = model
            .generate(PROMPT, audio.clone(), steps, &[], Scoring::Off, |t| {
                seen.push(t);
                ControlFlow::Continue(())
            })
            .tokens;
        assert_eq!(captured.len(), steps);
        assert_eq!(seen, captured);
        // Noise, but not one token over and over: the comparisons below
        // would hold of that trivially.
        let distinct: std::collections::HashSet<u32> = captured.iter().copied().collect();
        assert!(distinct.len() > 10, "{captured:?}");
        assert!(captured.iter().position(|&t| t == captured[5]).unwrap() > 0);
        let mut taps = Taps::on();
        let plain = model.generate_tapped(PROMPT, audio.clone(), steps, &[], None, &mut taps);
        assert_eq!(plain[..steps], captured[..]);
        assert!(taps.into_records().iter().any(|t| t.name == "logits.0"));
        assert!(format!("{model:?}").contains("decode_capacity"));

        // Teacher-forced on its own choices, a decode chooses them again.
        let forced = model.generate_tapped(
            PROMPT,
            audio.clone(),
            0,
            &[],
            Some(&captured[..10]),
            &mut Taps::off(),
        );
        assert_eq!(forced[..], captured[..10]);

        // An ending token ends it, and is not returned.
        let eos = captured[5];
        let first = captured.iter().position(|&t| t == eos).unwrap();
        let ended = model
            .generate(PROMPT, audio.clone(), steps, &[eos], Scoring::Off, |_| {
                ControlFlow::Continue(())
            })
            .tokens;
        assert_eq!(ended[..], captured[..first]);
        let ended =
            model.generate_tapped(PROMPT, audio.clone(), steps, &[eos], None, &mut Taps::off());
        assert_eq!(ended[..], captured[..first]);

        // The step queued past the ending token changes nothing for the next
        // transcription, and a cap ends the decode exactly where it says.
        for cap in [1, 2, 3, 40] {
            let capped = model
                .generate(PROMPT, audio.clone(), cap, &[], Scoring::Off, |_| {
                    ControlFlow::Continue(())
                })
                .tokens;
            assert_eq!(capped[..], captured[..cap], "cap {cap}");
        }
    }

    /// A decode that scores its choices chooses the tokens one that does not
    /// does, and scores each with its softmax probability: the probability of
    /// the step's argmax, the likeliest of the alternatives, which come
    /// likeliest first.
    #[test]
    fn a_scored_decode_chooses_the_same_tokens_and_scores_them() {
        let mut model = load(DType::F32, |_| {});
        let (mel, frames) = mel(2.0);
        let audio = model.encode_audio(&mel, frames, &mut Taps::off());
        let steps = 40;
        let plain = model.generate(PROMPT, audio.clone(), steps, &[], Scoring::Off, |_| {
            ControlFlow::Continue(())
        });
        assert_eq!(plain.scores, []);
        let scored = model.generate(
            PROMPT,
            audio.clone(),
            steps,
            &[],
            Scoring::Alternatives,
            |_| ControlFlow::Continue(()),
        );
        assert_eq!(scored.tokens, plain.tokens);
        assert_eq!(scored.scores.len(), steps);
        for (token, score) in plain.tokens.iter().zip(&scored.scores) {
            assert!(score.prob > 0.0 && score.prob <= 1.0, "{score:?}");
            assert_eq!(score.top.len(), ALTERNATIVES);
            assert_eq!(score.top[0].0, *token, "{score:?}");
            assert!((score.top[0].1 - score.prob).abs() < 1e-5);
            assert!(score.top.windows(2).all(|w| w[0].1 >= w[1].1), "{score:?}");
        }

        // A check feeds a guess at its token's position, after the decode's
        // own context: fed the token the decode chose there, it chooses what
        // the decode chose next, a guess checked before it at a later
        // position or after it at an earlier one notwithstanding.
        let tokens = &scored.tokens;
        let other = scored.scores[5].top[1].0;
        let guesses = [
            (20, tokens[20]),
            (5, other),
            (4, tokens[4]),
            (30, tokens[30]),
        ];
        let next = model.check_guesses(&scored, &guesses);
        assert_eq!(next.len(), guesses.len());
        assert_eq!(next[0], tokens[21]);
        assert_eq!(next[2], tokens[5]);
        assert_eq!(next[3], tokens[31]);

        // The first choice's probability is the softmax of the prefill's
        // logits, computed on the host.
        let embeds = model.splice(PROMPT, audio);
        let len = embeds.dims()[1];
        let mut state = TransformerState::new(&model.text_config, len, model.dtype, &model.device);
        let hidden = model
            .text
            .transformer
            .forward(embeds, 0, &mut state, &mut Taps::off());
        let logits: Vec<f32> = model
            .lm_head
            .forward(hidden.narrow(1, len - 1, 1))
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|l| (l - max).exp()).sum();
        let expected = 1.0 / sum;
        assert!(
            (scored.scores[0].prob - expected).abs() < 1e-4,
            "{} against {expected}",
            scored.scores[0].prob
        );
    }

    /// The fused kernels — the projections fused, the norms one kernel each,
    /// the head norms with the rotation — compute the logits the composed
    /// operations they replace do, through a prefill and through one token.
    #[test]
    fn the_fused_kernels_compute_what_the_composed_ones_do() {
        let backend = fixture::backend(Layout::Single);
        let config: Config = serde_json::from_value(fixture::config()).unwrap();
        let weights = [backend.model_dir().join("model.safetensors")];
        let device = crate::qwen3::test_device();
        let precision = Precision::for_device(&device).unwrap();
        let load = |kernels| {
            let read = Arc::default();
            Qwen3Asr::load_as(
                &config,
                &weights,
                DType::F32,
                &device,
                &read,
                precision,
                None,
                kernels,
            )
            .unwrap()
        };
        let (composed, fused) = (load(Kernels::Composed), load(Kernels::Fused));
        let logits = |model: &Qwen3Asr, ids: &[u32]| -> Vec<f32> {
            let mut state =
                TransformerState::new(&model.text_config, ids.len(), model.dtype, &model.device);
            let hidden =
                model
                    .text
                    .transformer
                    .forward(model.embed(ids), 0, &mut state, &mut Taps::off());
            model
                .lm_head
                .forward(hidden.narrow(1, ids.len() - 1, 1))
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .collect()
        };
        for ids in [&PROMPT.prefix[..1], PROMPT.prefix] {
            let (want, got) = (logits(&composed, ids), logits(&fused, ids));
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * scale.max(1.0),
                    "{} tokens, logit {i}: {g} {w}",
                    ids.len()
                );
            }
        }
    }

    #[test]
    fn a_break_ends_the_decode_after_that_token() {
        let mut model = load(DType::F32, |_| {});
        let (mel, frames) = mel(1.0);
        let audio = model.encode_audio(&mel, frames, &mut Taps::off());
        let mut count = 0;
        let tokens = model.generate(PROMPT, audio, 50, &[], Scoring::Off, |_| {
            count += 1;
            if count == 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert_eq!(tokens.tokens.len(), 3);
    }

    /// Convolving a few chunks at a time, and attending over the whole clip
    /// rather than eight-second windows, both run; the first changes nothing.
    #[test]
    fn the_encoder_runs_in_small_groups_and_with_full_attention() {
        let (mel, frames) = mel(12.0);
        let whole = load(DType::F32, |_| {});
        let expected = whole.encode_audio(&mel, frames, &mut Taps::off());
        let mut grouped = load(DType::F32, |c| {
            c["thinker_config"]["audio_config"]["conv_chunksize"] = 3.into();
        });
        let actual = grouped.encode_audio(&mel, frames, &mut Taps::on());
        expected
            .clone()
            .into_data()
            .assert_approx_eq::<f32>(&actual.into_data(), burn::tensor::Tolerance::default());
        grouped.set_full_attention(true);
        let full = grouped.encode_audio(&mel, frames, &mut Taps::off());
        assert_eq!(full.dims(), expected.dims());
    }

    /// In f16 the checkpoint's bf16 weights go through [`crate::qwen3::HalfCast`].
    #[test]
    fn a_checkpoint_loads_and_decodes_in_f16() {
        let mut model = load(DType::F16, |_| {});
        let (mel, frames) = mel(1.0);
        let audio = model.encode_audio(&mel, frames, &mut Taps::off());
        let tokens = model.generate(PROMPT, audio, 4, &[], Scoring::Off, |_| {
            ControlFlow::Continue(())
        });
        assert_eq!(tokens.tokens.len(), 4);
    }

    #[test]
    fn windows_and_prefills_come_in_powers_of_two() {
        assert_eq!(window_for(0), MIN_WINDOW);
        assert_eq!(window_for(MIN_WINDOW), 2 * MIN_WINDOW);
        assert_eq!(prefill_len(1), MIN_PREFILL);
        assert_eq!(prefill_len(MIN_PREFILL + 1), 2 * MIN_PREFILL);
    }
}
