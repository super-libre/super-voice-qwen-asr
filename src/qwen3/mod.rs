// SPDX-License-Identifier: GPL-3.0-only
//! Qwen3-ASR, Qwen's speech recognition model, ported to Burn.
//!
//! The checkpoint is a *thinker* in two pieces, each a module here:
//!
//! - [`encoder`]: the audio tower. Three stride-2 convolutions over one-second
//!   chunks of a 128-bin log-mel spectrogram, sinusoidal positions restarting
//!   at every chunk, then pre-norm transformer layers that attend within
//!   eight-second windows, and a projection to the decoder's width;
//! - [`transformer`]: the text decoder, a Qwen3 stack (RMS norm, per-head query
//!   and key norms, rotary positions, grouped-query attention, `SwiGLU`).
//!
//! [`model`] joins them — the encoded audio replaces the `<|audio_pad|>`
//! placeholders of the chat prompt — and decodes greedily over the result.
//! [`audio`] turns 16 kHz samples into the spectrogram the encoder reads.
//!
//! # Provenance
//!
//! Ported from the `transformers` implementation that ships in the `qwen-asr`
//! package (`qwen_asr/core/transformers_backend/modeling_qwen3_asr.py`, version
//! 0.0.6), which is what this backend ran before, and checked against it on the
//! same clip layer by layer (see `parity`, and [`Taps`]). The decoder stack and the
//! checkpoint adapter below are adapted from the `qwen3-tts` example of
//! `jorge-menjivar/burn` at `9cd83cc49`, with what Qwen3-TTS needs and
//! Qwen3-ASR does not (layer scales, sliding windows) taken out.

pub mod audio;
pub mod config;
pub mod encoder;
pub mod gguf;
pub mod kquant;
pub mod model;
#[cfg(test)]
mod parity;
pub mod transformer;

use burn::nn::{LinearConfig, LinearLayout};
use burn::prelude::*;
use burn::tensor::{DType, TensorData, bf16, f16};
use burn_kquant::BlockKind;
use burn_kquant::loader::{Mix, Placement, Role, layer_role};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use burn_store::{
    ApplyResult, ModuleAdapter, ModuleContext, PyTorchToBurnAdapter, StoreTensor, bridge,
};

/// The kernels the decoder runs where it has a choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernels {
    /// The fused ones, wherever the device and the weights allow them: the
    /// query and key, and the gate and up, projections as one matrix each; the
    /// down projection with the `SiLU` and product in its matvec; the hidden
    /// norms as `burn_kquant::rms_norm`; and the head norms with their
    /// rotation as `burn_kquant::norm_rope`.
    Fused,
    /// The composed operations those replace: separate projections, the
    /// `SiLU` and product before the down projection, Burn's `RmsNorm` for the
    /// hidden norms, and the head norms (`burn_kquant::rms_norm`) then the
    /// rotation (`rotary_encoding`). Only tests build it, to hold the fused
    /// kernels to what they replace.
    #[cfg(test)]
    Composed,
}

impl Kernels {
    /// Whether these are [`Kernels::Composed`]: never outside tests.
    pub(crate) fn composed(self) -> bool {
        match self {
            Kernels::Fused => false,
            #[cfg(test)]
            Kernels::Composed => true,
        }
    }
}

/// Which of the text decoder's matrices a load keeps as `Q4_K` and `Q6_K` blocks:
/// its layers' projections, and its output head. The audio tower, the token
/// embedding and the decoder's norms stay dense: the tower runs once a clip,
/// like a prefill, compute-bound, and a step reads one row of the embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Precision {
    pub decoder: Mix,
    pub head: Mix,
}

impl Precision {
    /// Every weight dense.
    pub const DENSE: Self = Self {
        decoder: Mix::Dense,
        head: Mix::Dense,
    };

    /// llama.cpp's `Q4_K_M` for the layers, `Q6_K` for the head.
    pub const DEFAULT: Self = Self {
        decoder: Mix::Q4KM,
        head: Mix::Q6K,
    };

    /// What `QWEN_ASR_WEIGHTS` says: `dense`, nothing or `blocks` for the
    /// default, a mix for the layers (`q4km`, `q4km+`, `q4k`, `q6k`), or parts
    /// named `decoder=…,head=…`, the parts left out keeping the default's.
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim() {
            "" | "blocks" | "default" => return Ok(Self::DEFAULT),
            "dense" => return Ok(Self::DENSE),
            _ => {}
        }
        let mut precision = Self::DEFAULT;
        for part in spec.split(',') {
            let (name, mix) = part.split_once('=').unwrap_or(("decoder", part));
            let mix = Mix::parse(mix).ok_or_else(|| format!("unknown mix {mix:?}"))?;
            match name.trim() {
                "decoder" => precision.decoder = mix,
                "head" => precision.head = mix,
                other => return Err(format!("unknown part {other:?}")),
            }
        }
        Ok(precision)
    }

    /// The precision a load on `device` uses: [`Self::parse`] of
    /// `QWEN_ASR_WEIGHTS` on a GPU, where `burn-kquant`'s kernels run, and
    /// every weight dense on the CPU.
    ///
    /// # Errors
    /// If `QWEN_ASR_WEIGHTS` names no precision.
    pub fn for_device(device: &Device) -> Result<Self, String> {
        if !burn_kquant::available(device) {
            return Ok(Self::DENSE);
        }
        let spec = std::env::var("QWEN_ASR_WEIGHTS").unwrap_or_default();
        Self::parse(&spec).map_err(|err| format!("QWEN_ASR_WEIGHTS: {err}"))
    }

    /// Whether any matrix is blocks.
    pub fn any_blocks(self) -> bool {
        self != Self::DENSE
    }

    /// The precision as the block cache's name and the logs give it.
    pub fn tag(self) -> String {
        format!("decoder={},head={}", self.decoder, self.head)
    }

    /// The weights part of the confidence `scorer` id the contract asks for
    /// (`<weights>.<recipe>`, `[a-z0-9_.-]`): `q4km` for the default, the
    /// compute dtype when every weight is dense. A 4-bit decoder's softmax is
    /// not the dense one's, so scores from each need their own calibration.
    pub fn scorer_weights(self, dtype: DType) -> String {
        if self == Self::DENSE {
            return format!("{dtype:?}").to_lowercase();
        }
        let name = |mix: Mix| mix.to_string().replace('+', "p");
        let mut weights = name(self.decoder);
        if self.head != Mix::Q6K {
            weights.push_str("-head");
            weights.push_str(&name(self.head));
        }
        weights
    }

    /// The kind the checkpoint's tensor `name` is kept as, of a decoder of
    /// `layers` layers, `None` for dense.
    pub fn kind(self, name: &str, layers: usize) -> Option<BlockKind> {
        if name == model::HEAD {
            return self.head.kind(Role::Head, 0, 1);
        }
        let (layer, role) = layer_role(name, model::LAYERS)?;
        self.decoder.kind(role, layer, layers)
    }

    /// [`Self::kind`] as the loader takes it.
    pub fn placement(self, layers: usize) -> Placement {
        Box::new(move |name| self.kind(name, layers))
    }
}

/// Intermediate outputs, recorded by name for the layer-by-layer comparison
/// with the reference (see `parity`).
///
/// Off in production, where recording is one branch per tap and no tensor is
/// touched. On, every tap is read back to the host in f32, which synchronizes
/// the device at every layer — a test-only cost.
#[derive(Debug, Default)]
pub struct Taps {
    records: Option<Vec<Tap>>,
}

/// One recorded output: its name, shape and values. Only the parity check
/// reads them.
#[derive(Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub struct Tap {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

impl Taps {
    /// Taps that record nothing.
    #[must_use]
    pub fn off() -> Self {
        Self::default()
    }

    /// Taps that record everything, in f32.
    #[cfg(test)]
    pub fn on() -> Self {
        Self {
            records: Some(Vec::new()),
        }
    }

    /// Whether anything is being recorded.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.records.is_some()
    }

    /// Record `tensor` under `name`.
    pub fn record<const D: usize>(&mut self, name: &str, tensor: &Tensor<D>) {
        self.record_with(|| name.to_string(), tensor);
    }

    /// Record `tensor` under the name `name` builds, which is only called when
    /// recording — so a per-layer name costs nothing in production.
    pub fn record_with<const D: usize>(
        &mut self,
        name: impl FnOnce() -> String,
        tensor: &Tensor<D>,
    ) {
        if let Some(records) = &mut self.records {
            let data = tensor.clone().cast(DType::F32).into_data();
            let values = data
                .try_to_vec::<f32>()
                .expect("a tensor cast to f32 reads back as f32");
            records.push(Tap {
                name: name(),
                shape: data.shape().to_vec(),
                values,
            });
        }
    }

    /// What was recorded, in order.
    #[cfg(test)]
    pub fn into_records(self) -> Vec<Tap> {
        self.records.unwrap_or_default()
    }
}

/// The configuration of every linear layer here, on `device`.
///
/// On a GPU the weight keeps the column-major, `[d_output, d_input]` layout of
/// the checkpoints. That is not only about loading without a transpose.
/// Decoding a token runs every linear layer of the decoder on a single row, and
/// the matmul kernels for that product are very sensitive to the layout of the
/// matrix: the Burn port of Qwen3-TTS measured ~55 µs with a row-major weight
/// against ~12 µs, the memory-bandwidth limit, with a column-major one on an
/// RTX 3090.
///
/// Burn's flex CPU backend is the other way round. It multiplies by a
/// column-major matrix through a strided path, and on one thread below 192³
/// multiply-adds, which is every projection of a decode step. On the 0.6B
/// model's shapes that came to 1.48 s a token, against 0.04 s row-major, on a
/// Ryzen 9 5900X. So on flex the weights are row-major, `[d_input, d_output]`,
/// and transposed once as they are loaded (see [`CheckpointAdapter`]).
pub(crate) fn linear_config(d_input: usize, d_output: usize, device: &Device) -> LinearConfig {
    LinearConfig::new(d_input, d_output).with_layout(linear_layout(device))
}

/// The layout [`linear_config`] gives a weight on `device`.
fn linear_layout(device: &Device) -> LinearLayout {
    if is_flex(device) {
        LinearLayout::Row
    } else {
        LinearLayout::Col
    }
}

/// Whether `device` is Burn's flex CPU backend.
#[cfg(feature = "flex")]
fn is_flex(device: &Device) -> bool {
    *device == Device::flex()
}

/// Whether `device` is Burn's flex CPU backend, which a build without the
/// `flex` feature does not have.
#[cfg(not(feature = "flex"))]
fn is_flex(_: &Device) -> bool {
    false
}

/// Counts the checkpoint's bytes into `read` as each tensor's are drawn, which
/// is how far a load has got. First in the chain, so it counts what the file
/// holds rather than what a cast turns it into.
///
/// Adapted from the Voxtral backend's adapter of the same name.
#[derive(Debug, Clone)]
pub(crate) struct ReadCounter(pub Arc<AtomicU64>);

impl ModuleAdapter for ReadCounter {
    fn adapt(&self, tensor: StoreTensor, _ctx: ModuleContext<'_>) -> StoreTensor {
        let read = Arc::clone(&self.0);
        let bytes = tensor.byte_len() as u64;
        let (name, dtype, shape) = (
            tensor.name().to_string(),
            tensor.dtype(),
            tensor.shape().into(),
        );
        bridge::map_data(tensor, name, dtype, shape, move |data| {
            read.fetch_add(bytes, Ordering::Relaxed);
            data
        })
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Casts the checkpoint's bf16 weights to f16 on every core, when f16 is what
/// the model computes in: on Vulkan, Metal and ROCm.
///
/// burn-store's `FloatCastAdapter` converts one element at a time on one
/// thread, which took 7 to 11 s of a warm 1.7B load on Vulkan, where this
/// takes 4. The arithmetic is the same — through f32, rounding to nearest
/// even — so the weights come out bit for bit as they did. Anything else is
/// left to the `FloatCastAdapter` after it; its bf16 to f32 for the CPU build
/// is already as fast as this.
///
/// Adapted from the Voxtral backend's adapter of the same name.
#[derive(Debug, Clone)]
pub(crate) struct HalfCast {
    pub target: DType,
}

impl ModuleAdapter for HalfCast {
    fn adapt(&self, tensor: StoreTensor, _ctx: ModuleContext<'_>) -> StoreTensor {
        if self.target != DType::F16 || tensor.dtype() != DType::BF16 {
            return tensor;
        }
        let (name, shape) = (tensor.name().to_string(), tensor.shape().into());
        bridge::map_data(tensor, name, DType::F16, shape, |data| bf16_to_f16(&data))
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Below this many elements a tensor is converted on the calling thread.
const PARALLEL_CAST_MIN: usize = 1 << 16;

fn bf16_to_f16(data: &TensorData) -> TensorData {
    let source = data.as_slice::<bf16>().expect("a bf16 tensor holds bf16");
    let mut out = vec![f16::ZERO; source.len()];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(source.len().div_ceil(PARALLEL_CAST_MIN))
        .max(1);
    let chunk = source.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (from, to) in source.chunks(chunk).zip(out.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (value, cast) in from.iter().zip(to) {
                    *cast = f16::from_f32(value.to_f32());
                }
            });
        }
    });
    TensorData::new(out, data.shape().clone())
}

/// Loads the PyTorch checkpoints into modules built with [`linear_config`].
///
/// Renames the parameters of the normalization layers — `weight` and `bias` in
/// PyTorch, `gamma` and `beta` in Burn. A column-major linear layer stores its
/// weight as `[d_output, d_input]`, which is exactly the PyTorch layout, so on
/// a GPU the linear weights are left alone. A row-major one, on flex, needs
/// them transposed, which is what `burn-store`'s own PyTorch adapter does on
/// top of the renaming, so there the work is handed to it.
#[derive(Debug, Clone)]
pub(crate) struct CheckpointAdapter {
    transpose: bool,
}

impl CheckpointAdapter {
    /// The adapter for the modules [`linear_config`] builds on `device`.
    pub(crate) fn for_device(device: &Device) -> Self {
        Self {
            transpose: matches!(linear_layout(device), LinearLayout::Row),
        }
    }

    fn is_normalization_layer(module_type: &str) -> bool {
        matches!(
            module_type,
            "Struct:BatchNorm" | "Struct:LayerNorm" | "Struct:GroupNorm" | "Struct:RmsNorm"
        )
    }
}

impl ModuleAdapter for CheckpointAdapter {
    fn adapt(&self, mut tensor: StoreTensor, ctx: ModuleContext<'_>) -> StoreTensor {
        if self.transpose {
            return PyTorchToBurnAdapter.adapt(tensor, ctx);
        }
        let Some(module_type) = ctx.module_type() else {
            return tensor;
        };
        if !Self::is_normalization_layer(module_type) {
            return tensor;
        }
        let name = tensor.name();
        let start = name.rfind('.').map_or(0, |dot| dot + 1);
        let renamed = match &name[start..] {
            "weight" => "gamma",
            "bias" => "beta",
            _ => return tensor,
        };
        let renamed = format!("{}{renamed}", &name[..start]);
        tensor.set_name(renamed);
        tensor
    }

    /// The store looks the parameters up under their Burn names, which the
    /// checkpoint does not use for the normalization layers.
    fn get_alternative_param_name(&self, param_name: &str, module_type: &str) -> Option<String> {
        if !Self::is_normalization_layer(module_type) {
            return None;
        }
        match param_name {
            "gamma" => Some("weight".to_string()),
            "beta" => Some("bias".to_string()),
            _ => None,
        }
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Folds the outcome of loading every shard of a checkpoint into one verdict.
///
/// A sharded checkpoint — the 1.7B one is two files — is loaded one file at a
/// time, each allowed to be partial, so a parameter one shard does not carry is
/// reported missing by that shard even when another fills it. What is really
/// missing is what *every* shard reported missing. Tensors no parameter claims
/// are an error too: a checkpoint carrying weights this port never reads is one
/// it does not implement, and running it anyway would be quietly wrong.
pub(crate) fn check_shards(results: &[ApplyResult]) -> Result<(), String> {
    let errors: Vec<String> = results
        .iter()
        .flat_map(|r| r.errors.iter().map(ToString::to_string))
        .collect();
    if !errors.is_empty() {
        return Err(errors.join(", "));
    }
    let Some((first, rest)) = results.split_first() else {
        return Err("the checkpoint has no shards".to_string());
    };
    let missing: Vec<&str> = first
        .missing
        .iter()
        .map(|(path, _)| path.as_str())
        .filter(|path| {
            rest.iter()
                .all(|r| r.missing.iter().any(|(p, _)| p == path))
        })
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{} parameters were not found in any shard, e.g. {:?}",
            missing.len(),
            &missing[..missing.len().min(5)]
        ));
    }
    let unused: Vec<&str> = results
        .iter()
        .flat_map(|r| r.unused.iter().map(String::as_str))
        .collect();
    if !unused.is_empty() {
        return Err(format!(
            "{} tensors of the checkpoint belong to no parameter, e.g. {:?}",
            unused.len(),
            &unused[..unused.len().min(5)]
        ));
    }
    Ok(())
}

/// The device the unit tests run on.
#[cfg(test)]
pub(crate) fn test_device() -> burn::prelude::Device {
    crate::model::select_device(None).0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every bf16 bit pattern, NaNs included, against Burn's own conversion.
    #[test]
    fn the_half_cast_matches_burns_bit_for_bit() {
        let values: Vec<bf16> = (0..=u16::MAX).map(bf16::from_bits).collect();
        let data = TensorData::new(values, [1 << 16]);
        let bits = |d: &TensorData| -> Vec<u16> {
            d.as_slice::<f16>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let burns = data.clone().convert_dtype(DType::F16);
        assert_eq!(bits(&bf16_to_f16(&data)), bits(&burns));
    }

    /// A spec names the weights a load keeps, and the scorer id says them in
    /// lowercase, `+` spelled `p`, the head only when it is not the default.
    #[test]
    fn a_precision_parses_and_names_its_scorer() {
        let scorer = |spec: &str| Precision::parse(spec).unwrap().scorer_weights(DType::F16);
        assert_eq!(scorer(""), "q4km");
        assert_eq!(scorer("dense"), "f16");
        assert_eq!(scorer("q4km+"), "q4kmp");
        assert_eq!(scorer("decoder=q4km,head=q4km"), "q4km-headq4km");
        assert!(Precision::parse("q3").is_err());
    }

    /// The store asks for a norm's `gamma` and `beta`; the checkpoint has
    /// them as `weight` and `bias`, and nothing else is renamed.
    #[test]
    fn norm_parameters_are_found_under_their_pytorch_names() {
        let adapter = CheckpointAdapter { transpose: false };
        let alternative =
            |param: &str, module: &str| adapter.get_alternative_param_name(param, module);
        assert_eq!(
            alternative("gamma", "Struct:LayerNorm").as_deref(),
            Some("weight")
        );
        assert_eq!(
            alternative("beta", "Struct:LayerNorm").as_deref(),
            Some("bias")
        );
        assert_eq!(
            alternative("gamma", "Struct:RmsNorm").as_deref(),
            Some("weight")
        );
        assert_eq!(alternative("running_mean", "Struct:BatchNorm"), None);
        assert_eq!(alternative("weight", "Struct:Linear"), None);
    }
}
