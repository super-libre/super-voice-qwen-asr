// SPDX-License-Identifier: GPL-3.0-only
//! The text decoder's projections kept as `Q4_K` and `Q6_K` blocks on the GPU.
//!
//! The checkpoints ship bf16 weights, and a decoding step reads every one of
//! the decoder's: about 3.4 GB a token for the 1.7B model's in f16, with its
//! output head. `burn-kquant` keeps the blocks and computes with them instead:
//!
//! - one row times a matrix's transpose reads each block once and unpacks it
//!   in registers, so a step reads about a third of the bytes it read in f16;
//! - a prefill runs `burn-kquant`'s product of many rows by the blocks, which
//!   decodes them a stage at a time beside the activations rather than
//!   unpacking the whole matrix: on an AMD BC-250 the first token comes 22%
//!   (1.7B) and 17% (0.6B) sooner than when each projection is unpacked into
//!   a scratch matrix for the tuned matmul, which `QWEN_ASR_PREFILL=unpack`
//!   still does (see [`Prefill`]).
//!
//! The blocks come from the published GGUF files as they are
//! ([`super::gguf`]), or, from a safetensors checkpoint, are made as the
//! weights are read by `burn-kquant`'s loader (see [`super::Precision`]),
//! whose quantizer is llama.cpp's reference one. This module holds the layers
//! that choose between them and the dense weights that
//! `QWEN_ASR_WEIGHTS=dense`, and the CPU build, keep.
//!
//! Taken from the Voxtral backend's port to the same loader
//! (`super-voice-voxtral`, `src/voxtral/kquant.rs`), with one change: the
//! dense weight is a [`Linear`] of its own, so that the CPU build's row-major
//! layout is still made by the store's transpose of a `Linear`'s weight (see
//! [`super::linear_config`]). The checkpoint's `….q_proj.weight` is loaded as
//! `….q_proj.dense.weight` ([`super::model`]'s remapper).

use std::collections::HashMap;

use burn::module::{ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::kind::Basic;
use burn::tensor::{DType, Float, TensorData};
use burn_kquant::BlockKind;
use burn_kquant::loader::Quantizer;

/// Where a model built with blocks gets them.
pub trait BlockSource: Sync {
    /// The repacked blocks of the checkpoint's tensor `name`, a `rows × cols`
    /// matrix, as a one-dimensional `u32` tensor: `None` where that tensor
    /// stays dense.
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<(BlockKind, TensorData)>;

    /// The kind [`Self::blocks`] would give the tensor `name` of `cols`
    /// columns, without making them.
    fn kind(&self, name: &str, cols: usize) -> Option<BlockKind>;
}

impl BlockSource for Quantizer {
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<(BlockKind, TensorData)> {
        let (kind, words) = Quantizer::blocks(self, name, rows, cols)?;
        let len = words.len();
        Some((kind, TensorData::new(words, [len])))
    }

    fn kind(&self, name: &str, cols: usize) -> Option<BlockKind> {
        Quantizer::kind(self, name, cols)
    }
}

/// Zero blocks where a placement would make blocks, for a model that only
/// compiles its kernels.
pub struct ZeroBlocks<'a> {
    pub kind: &'a (dyn Fn(&str) -> Option<BlockKind> + Sync),
}

impl BlockSource for ZeroBlocks<'_> {
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<(BlockKind, TensorData)> {
        let kind = self.kind(name, cols)?;
        let words = burn_kquant::loader::zeros(kind, rows, cols);
        let len = words.len();
        Some((kind, TensorData::new(words, [len])))
    }

    fn kind(&self, name: &str, cols: usize) -> Option<BlockKind> {
        if !cols.is_multiple_of(burn_kquant::QK_K) {
            return None;
        }
        (self.kind)(name)
    }
}

/// How a model keeps its projection weights.
#[derive(Clone, Copy)]
pub enum Weights<'a> {
    /// Dense, in the compute type, filled in afterwards by the store.
    Dense,
    /// As blocks where the source has them, while the model is built; dense
    /// elsewhere.
    Blocks(&'a dyn BlockSource),
}

impl Weights<'_> {
    /// Whether the tensors `names`, of `cols` columns, are all blocks of one
    /// kind: what [`QFused`] keeps as one matrix.
    pub fn same_kind(self, names: &[String], cols: usize) -> bool {
        let Weights::Blocks(source) = self else {
            return false;
        };
        let mut kinds = names.iter().map(|name| source.kind(name, cols));
        let Some(Some(first)) = kinds.next() else {
            return false;
        };
        kinds.all(|kind| kind == Some(first))
    }

    /// The blocks of `name`, a `rows × cols` matrix, on `device`, where there
    /// are any.
    fn blocks(
        self,
        name: &str,
        rows: usize,
        cols: usize,
        device: &Device,
    ) -> Option<Param<Tensor<1, Int>>> {
        let Weights::Blocks(source) = self else {
            return None;
        };
        let (_, data) = source.blocks(name, rows, cols)?;
        let blocks = Tensor::<1, Int>::from_data(data, (device, DType::U32));
        Some(Param::initialized(ParamId::new(), blocks))
    }
}

/// A bias-free linear layer whose weight is dense or blocks.
#[derive(Module, Debug)]
pub struct QLinear {
    /// The dense weight, as [`Linear`] keeps it; its checkpoint name is the
    /// layer's own `weight`.
    dense: Option<Linear>,
    blocks: Option<Param<Tensor<1, Int>>>,
    d_input: usize,
    d_output: usize,
}

impl QLinear {
    /// The layer `config` describes, its weight the checkpoint's tensor `name`
    /// as blocks where `weights` has them.
    pub fn init(config: &LinearConfig, name: &str, weights: Weights<'_>, device: &Device) -> Self {
        assert!(!config.bias, "the projections here have no bias");
        let blocks = weights.blocks(name, config.d_output, config.d_input, device);
        Self {
            dense: blocks.is_none().then(|| config.init(device)),
            blocks,
            d_input: config.d_input,
            d_output: config.d_output,
        }
    }

    /// A layer with no weight at all, standing in for one whose blocks a
    /// [`QFused`] holds.
    pub fn absent(d_input: usize, d_output: usize) -> Self {
        Self {
            dense: None,
            blocks: None,
            d_input,
            d_output,
        }
    }

    /// Whether the weight is blocks.
    pub fn is_blocks(&self) -> bool {
        self.blocks.is_some()
    }

    /// `xs` (…, `d_input`) times the weight's transpose: (…, `d_output`).
    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Tensor<D> {
        let Some(blocks) = &self.blocks else {
            return self
                .dense
                .as_ref()
                .expect("a dense layer has its weight")
                .forward(xs);
        };
        let dims = xs.dims();
        let rows: usize = dims[..D - 1].iter().product();
        let xs = xs.reshape([rows, self.d_input]);
        let out = if rows == 1 {
            burn_kquant::matvec(xs, blocks.val(), self.d_output)
        } else if Prefill::get() == Prefill::Matmul {
            burn_kquant::matmul(xs, blocks.val(), self.d_output)
        } else {
            // A prefill: the whole matrix, unpacked into a scratch the matmul
            // reads column-major, as it reads a dense weight on a GPU.
            let dtype = xs.dtype();
            let weight =
                burn_kquant::dequantize_all(blocks.val(), self.d_output, self.d_input, dtype);
            xs.matmul(weight.transpose())
        };
        let mut shape = dims;
        shape[D - 1] = self.d_output;
        out.reshape(shape)
    }

    /// `silu(gate) * up` times the weight's transpose, given `gate_up` (1, 1,
    /// 2 · `d_input`), the gate then the up projection, in one kernel: `None`
    /// unless the weight is blocks and `gate_up` one row.
    pub fn forward_gated(&self, gate_up: Tensor<3>) -> Option<Tensor<3>> {
        let blocks = self.blocks.as_ref()?;
        let [b, l, width] = gate_up.dims();
        if b * l != 1 || width != 2 * self.d_input {
            return None;
        }
        let out =
            burn_kquant::matvec_gated(gate_up.reshape([1, width]), blocks.val(), self.d_output);
        Some(out.reshape([1, 1, self.d_output]))
    }
}

/// Bias-free projections of one input whose weights are blocks of one kind,
/// kept as one matrix, their rows one after the other: a decoding step runs
/// one matvec for all of them, and each output row is computed exactly as its
/// own layer computes it. A prefill runs one product by all of them too, or,
/// with [`Prefill::Unpack`], unpacks and multiplies each projection on its own.
#[derive(Module, Debug)]
pub struct QFused {
    blocks: Param<Tensor<1, Int>>,
    d_input: usize,
    /// The output width of each projection, in order.
    parts: Vec<usize>,
}

impl QFused {
    /// The checkpoint's tensors `names`, `parts[i]` × `d_input` each, as one
    /// matrix: `None` unless `weights` has them all as blocks of one kind.
    ///
    /// Asks the source for every tensor, so the caller checks
    /// [`Weights::same_kind`] first.
    pub fn init(
        names: &[String],
        d_input: usize,
        parts: &[usize],
        weights: Weights<'_>,
        device: &Device,
    ) -> Option<Self> {
        let Weights::Blocks(source) = weights else {
            return None;
        };
        let mut words = Vec::new();
        let mut kind = None;
        for (name, &rows) in names.iter().zip(parts) {
            let (k, part) = source.blocks(name, rows, d_input)?;
            if *kind.get_or_insert(k) != k {
                return None;
            }
            words.extend(part.try_into_vec::<u32>().ok()?);
        }
        let len = words.len();
        let blocks =
            Tensor::<1, Int>::from_data(TensorData::new(words, [len]), (device, DType::U32));
        Some(Self {
            blocks: Param::initialized(ParamId::new(), blocks),
            d_input,
            parts: parts.to_vec(),
        })
    }

    /// All the projections of `xs` (1, 1, `d_input`), side by side: (1, 1, Σ
    /// `parts`). `None` for more than one row.
    pub fn forward_row(&self, xs: Tensor<3>) -> Option<Tensor<3>> {
        let [b, l, _] = xs.dims();
        if b * l != 1 {
            return None;
        }
        let total: usize = self.parts.iter().sum();
        Some(
            burn_kquant::matvec(xs.reshape([1, self.d_input]), self.blocks.val(), total)
                .reshape([1, 1, total]),
        )
    }

    /// Each projection of `xs` (…, `d_input`): (…, `parts[i]`).
    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Vec<Tensor<D>> {
        let dims = xs.dims();
        let rows: usize = dims[..D - 1].iter().product();
        let xs = xs.reshape([rows, self.d_input]);
        let total: usize = self.parts.iter().sum();
        let shape = |width: usize| {
            let mut shape = dims;
            shape[D - 1] = width;
            shape
        };
        if rows == 1 {
            let out = burn_kquant::matvec(xs, self.blocks.val(), total);
            let mut start = 0;
            return self
                .parts
                .iter()
                .map(|&width| {
                    let part = out.clone().narrow(1, start, width).reshape(shape(width));
                    start += width;
                    part
                })
                .collect();
        }
        if Prefill::get() == Prefill::Matmul {
            let out = burn_kquant::matmul(xs, self.blocks.val(), total);
            let mut start = 0;
            return self
                .parts
                .iter()
                .map(|&width| {
                    let part = out.clone().narrow(1, start, width).reshape(shape(width));
                    start += width;
                    part
                })
                .collect();
        }
        let words_per_row = self.blocks.val().dims()[0] / total;
        let dtype = xs.dtype();
        let mut start = 0;
        self.parts
            .iter()
            .map(|&width| {
                let blocks =
                    self.blocks
                        .val()
                        .narrow(0, start * words_per_row, width * words_per_row);
                start += width;
                let weight = burn_kquant::dequantize_all(blocks, width, self.d_input, dtype);
                xs.clone().matmul(weight.transpose()).reshape(shape(width))
            })
            .collect()
    }
}

/// The token embedding: a dense table, or none of its own where the output
/// head it is tied to is kept as blocks, whose rows it then reads.
#[derive(Module, Debug)]
pub struct TokenTable {
    dense: Option<Embedding>,
    vocab: usize,
    hidden: usize,
}

impl TokenTable {
    /// A dense table, which the store fills.
    pub fn dense(vocab: usize, hidden: usize, device: &Device) -> Self {
        Self {
            dense: Some(EmbeddingConfig::new(vocab, hidden).init(device)),
            vocab,
            hidden,
        }
    }

    /// No table of its own: the output head's blocks.
    pub fn tied(vocab: usize, hidden: usize) -> Self {
        Self {
            dense: None,
            vocab,
            hidden,
        }
    }

    /// Whether it has no table of its own.
    pub fn is_tied(&self) -> bool {
        self.dense.is_none()
    }

    /// The rows of `ids` (B, L): (B, L, hidden), in `dtype` where they are
    /// `head`'s, the output head's.
    pub fn forward(&self, ids: Tensor<2, Int>, head: &QLinear, dtype: DType) -> Tensor<3> {
        if let Some(dense) = &self.dense {
            return dense.forward(ids);
        }
        let blocks = head.blocks.as_ref().expect("a tied head is kept as blocks");
        let [b, l] = ids.dims();
        burn_kquant::dequantize_rows(
            blocks.val(),
            ids.reshape([b * l]),
            self.vocab,
            self.hidden,
            dtype,
        )
        .reshape([b, l, self.hidden])
    }
}

/// The most bytes one packed buffer holds.
const PACK_BYTES: usize = 32 << 20;

/// Where each tensor starts in a packed buffer: a multiple of this many
/// bytes, which every runtime's buffer offsets accept, so that each is a view
/// of the buffer.
const PACK_ALIGN_BYTES: usize = 4096;

/// `module` with its tensors under [`PACK_BYTES`] moved into a few buffers of
/// up to that size, each tensor a view of one: those of one type together.
///
/// A device allocation's size is rounded up by the driver: CUDA takes every one
/// past 1 MiB in steps of 2 MiB, so one buffer a tensor took 170 MiB more than
/// the 0.6B model's 740 MiB of weights on an RTX 3090. Packed, the rounding is
/// paid once a buffer. Each buffer is filled from the tensors it replaces, which
/// are dropped and handed back to the driver before the next is made, so a load
/// holds one buffer more than its weights at most. The data and the kernels are
/// the same: only where the weights live changes. A tensor past the size, the
/// output head, keeps its own buffer.
///
/// Call it inside the persistent window the weights were made in: the buffers
/// go to that pool. A load packs its blocks before it makes its dense weights,
/// and those with [`pack_dense`] after, so that the two are never both held
/// unpacked; this one leaves the dense weights as they are, made or not.
pub fn pack_blocks<M: Module>(module: M, device: &Device) -> M {
    let mut found = Tensors::default();
    module.visit(&mut found);
    chunks(found.blocks)
        .into_iter()
        .fold(module, |module, chunk| {
            replace(module, join(chunk, device), HashMap::new(), device)
        })
}

/// [`pack_blocks`] for the dense weights of `module`, all of them made.
pub fn pack_dense<M: Module>(module: M, device: &Device) -> M {
    let mut found = Tensors {
        dense: Some(Vec::new()),
        ..Tensors::default()
    };
    module.visit(&mut found);
    chunks(found.dense.unwrap_or_default())
        .into_iter()
        .fold(module, |module, chunk| {
            replace(module, HashMap::new(), join(chunk, device), device)
        })
}

/// A parameter's tensor, flat, as it lies in memory.
struct Flat<K: Basic> {
    id: ParamId,
    tensor: Tensor<1, K>,
}

/// `tensors` in runs of one type that fit one packed buffer, those too large
/// for one, or whose end no view can have, left out.
fn chunks<K: Basic>(mut tensors: Vec<Flat<K>>) -> Vec<Vec<Flat<K>>> {
    // Stable: those of one type stay in the module's order.
    tensors.sort_by_key(|flat| format!("{:?}", flat.tensor.dtype()));
    let mut chunks: Vec<Vec<Flat<K>>> = Vec::new();
    let mut end = 0usize;
    for flat in tensors {
        let dtype = flat.tensor.dtype();
        let bytes = flat.tensor.dims()[0] * dtype.size();
        // A view's end needs 32-byte alignment.
        if bytes >= PACK_BYTES || !bytes.is_multiple_of(32) {
            continue;
        }
        let start = end.next_multiple_of(PACK_ALIGN_BYTES);
        match chunks.last_mut() {
            Some(chunk) if start + bytes <= PACK_BYTES && chunk[0].tensor.dtype() == dtype => {
                chunk.push(flat);
                end = start + bytes;
            }
            _ => {
                chunks.push(vec![flat]);
                end = bytes;
            }
        }
    }
    chunks
}

/// The tensors of `chunk` copied into one buffer, as views of it.
fn join<K: Basic>(chunk: Vec<Flat<K>>, device: &Device) -> HashMap<ParamId, Tensor<1, K>> {
    let dtype = chunk[0].tensor.dtype();
    let align = PACK_ALIGN_BYTES / dtype.size();
    let mut parts = Vec::with_capacity(2 * chunk.len());
    let mut ranges = Vec::with_capacity(chunk.len());
    let mut end = 0usize;
    let pad = |parts: &mut Vec<_>, end: usize| {
        let start = end.next_multiple_of(align);
        if start > end {
            parts.push(Tensor::empty([start - end], (device, dtype)));
        }
        start
    };
    for Flat { id, tensor } in chunk {
        let start = pad(&mut parts, end);
        let len = tensor.dims()[0];
        ranges.push((id, start, len));
        parts.push(tensor);
        end = start + len;
    }
    pad(&mut parts, end);
    let buffer = Tensor::cat(parts, 0);
    ranges
        .into_iter()
        .map(|(id, start, len)| (id, buffer.clone().narrow(0, start, len)))
        .collect()
}

/// `module` with the parameters named in `blocks` and `dense` replaced by those
/// views, and the tensors they held handed back to the driver.
fn replace<M: Module>(
    module: M,
    blocks: HashMap<ParamId, Tensor<1, Int>>,
    dense: HashMap<ParamId, Tensor<1>>,
    device: &Device,
) -> M {
    let mut views = Views {
        blocks,
        dense,
        inside: Containers::default(),
    };
    let module = module.map(&mut views);
    assert!(
        views.blocks.is_empty() && views.dense.is_empty(),
        "every packed tensor is a parameter"
    );
    // The copies run before the originals are handed back: fusion holds them
    // until then.
    if let Err(e) = device.sync() {
        log::warn!("syncing the device while packing the weights failed: {e:?}");
    }
    device.memory_cleanup();
    module
}

/// The modules a visit is inside of, outermost first, by type.
#[derive(Default)]
struct Containers(Vec<String>);

impl Containers {
    /// `tensor` as it lies in memory, or, given that, as its module holds it: a
    /// linear layer's weight here is column-major ([`super::linear_config`]),
    /// held transposed over its buffer; every other tensor is held as it lies.
    fn stored<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        if D == 2 && self.0.last().is_some_and(|c| c == "Struct:Linear") {
            tensor.swap_dims(0, 1)
        } else {
            tensor
        }
    }
}

/// The parameters of a module that [`pack_blocks`] and [`pack_dense`] move, in
/// the order they visit them: the `u32` ones of one dimension, and, when asked
/// for, the floating-point ones, which looking at would make if they weren't.
#[derive(Default)]
struct Tensors {
    blocks: Vec<Flat<Int>>,
    dense: Option<Vec<Flat<Float>>>,
    inside: Containers,
}

impl ModuleVisitor for Tensors {
    fn enter_module(&mut self, _name: &str, container_type: &str) {
        self.inside.0.push(container_type.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.inside.0.pop();
    }

    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<D, Int>>) {
        let tensor = param.val();
        if D == 1 && tensor.dtype() == DType::U32 {
            let len = tensor.dims()[0];
            self.blocks.push(Flat {
                id: param.id,
                tensor: tensor.reshape([len]),
            });
        }
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(dense) = &mut self.dense else {
            return;
        };
        let tensor = param.val();
        // Not a quantized tensor, whose scales lie after its values.
        if matches!(tensor.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            let len: usize = tensor.dims().iter().product();
            dense.push(Flat {
                id: param.id,
                tensor: self.inside.stored(tensor).reshape([len]),
            });
        }
    }
}

/// Replaces each parameter named here with its view.
struct Views {
    blocks: HashMap<ParamId, Tensor<1, Int>>,
    dense: HashMap<ParamId, Tensor<1>>,
    inside: Containers,
}

impl ModuleMapper for Views {
    fn enter_module(&mut self, _name: &str, container_type: &str) {
        self.inside.0.push(container_type.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.inside.0.pop();
    }

    fn map_int<const D: usize>(&mut self, param: Param<Tensor<D, Int>>) -> Param<Tensor<D, Int>> {
        let Some(view) = self.blocks.remove(&param.id) else {
            return param;
        };
        param.map(|tensor| view.reshape(tensor.dims()))
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(view) = self.dense.remove(&param.id) else {
            return param;
        };
        let inside = &self.inside;
        param.map(|tensor| {
            let stored = inside.stored(tensor).dims();
            inside.stored(view.reshape(stored))
        })
    }
}

/// How a prefill, more than one row, multiplies by the blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prefill {
    /// `burn_kquant::matmul`: cubek's product by the blocks, which decodes
    /// them a stage at a time into shared memory beside the activations. Up
    /// to 8 rows it unpacks instead, which is the faster there.
    Matmul,
    /// The whole matrix unpacked into a scratch in the activations' type, then
    /// Burn's tuned matmul: the prefill before the product existed.
    Unpack,
}

impl Prefill {
    /// What `QWEN_ASR_PREFILL` says, `matmul` or `unpack`; [`Self::Matmul`]
    /// when it is unset or says neither. Read once.
    pub fn get() -> Self {
        static PREFILL: std::sync::OnceLock<Prefill> = std::sync::OnceLock::new();
        *PREFILL.get_or_init(
            || match std::env::var("QWEN_ASR_PREFILL").as_deref().map(str::trim) {
                Ok("unpack") => Self::Unpack,
                Ok("" | "matmul") | Err(_) => Self::Matmul,
                Ok(other) => {
                    log::warn!("QWEN_ASR_PREFILL={other:?} names no prefill; using matmul");
                    Self::Matmul
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Module, Debug)]
    struct Packable {
        blocks: Vec<Param<Tensor<1, Int>>>,
        layers: Vec<Linear>,
        table: Embedding,
        norm: Param<Tensor<1>>,
    }

    fn u32s(tensor: Tensor<1, Int>) -> Vec<u32> {
        let data = tensor.into_data().convert::<u32>();
        data.try_into_vec().unwrap()
    }

    fn f32s<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        let data = tensor.into_data().convert::<f32>();
        data.try_into_vec().unwrap()
    }

    /// Packed, every tensor holds what it held, and a layer computes what it
    /// did: blocks and dense weights, one of a length no view can end at
    /// included, in more than one buffer when they outgrow one.
    #[test]
    fn packed_weights_hold_what_they_held() {
        let device = crate::qwen3::test_device();
        let lens = [8, 2000, 13, PACK_BYTES / 4 - 512, 4096];
        let words = |at: usize, len: usize| -> Vec<u32> {
            (0..len)
                .map(|i| u32::try_from((at * 7919 + i) % 65_521).unwrap())
                .collect()
        };
        let module = Packable {
            blocks: lens
                .iter()
                .enumerate()
                .map(|(at, &len)| {
                    let blocks = TensorData::new(words(at, len), [len]);
                    let blocks = Tensor::from_data(blocks, (&device, DType::U32));
                    Param::initialized(ParamId::new(), blocks)
                })
                .collect(),
            layers: [(24, 40), (7, 16), (128, 3)]
                .into_iter()
                .map(|(d_in, d_out)| {
                    crate::qwen3::linear_config(d_in, d_out, &device).init(&device)
                })
                .collect(),
            table: EmbeddingConfig::new(10, 24).init(&device),
            norm: Param::initialized(ParamId::new(), Tensor::ones([48], &device)),
        };
        let table = f32s(module.table.weight.val());
        let input = |layer: &Linear| {
            let [d_in, _] = layer.weight.dims();
            Tensor::<1, Int>::arange(0..i64::try_from(2 * d_in).unwrap(), &device)
                .float()
                .reshape([2, d_in])
        };
        let outputs = |module: &Packable| -> Vec<Vec<f32>> {
            let run = |layer: &Linear| f32s(layer.forward(input(layer)));
            module.layers.iter().map(run).collect()
        };
        let weights = |module: &Packable| -> Vec<Vec<f32>> {
            module.layers.iter().map(|l| f32s(l.weight.val())).collect()
        };
        let (before, computed) = (weights(&module), outputs(&module));
        let packed = pack_dense(pack_blocks(module, &device), &device);
        for (at, (param, &len)) in packed.blocks.iter().zip(&lens).enumerate() {
            assert_eq!(u32s(param.val()), words(at, len), "tensor {at}");
        }
        assert_eq!(weights(&packed), before);
        assert_eq!(f32s(packed.table.weight.val()), table);
        assert_eq!(f32s(packed.norm.val()), vec![1.0; 48]);
        for (got, want) in outputs(&packed)
            .iter()
            .flatten()
            .zip(computed.iter().flatten())
        {
            assert!(
                (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
    }

    /// The rows a tied table reads from the output head's blocks are the rows
    /// the host dequantizes.
    #[test]
    fn a_tied_table_gives_the_rows_the_host_does() {
        let device = crate::qwen3::test_device();
        if !burn_kquant::available(&device) {
            return;
        }
        let (vocab, hidden) = (12, 512);
        #[allow(clippy::cast_precision_loss)]
        let values: Vec<f32> = (0..vocab * hidden)
            .map(|i| ((i * 37 % 1009) as f32 / 500.0 - 1.0).sin())
            .collect();
        let bytes = burn_kquant::quantize(BlockKind::Q6K, &values);
        let want = burn_kquant::dequantize(BlockKind::Q6K, &bytes);
        let words = burn_kquant::repack(BlockKind::Q6K, &bytes);
        let len = words.len();
        let blocks = Tensor::from_data(TensorData::new(words, [len]), (&device, DType::U32));
        let blocks = Param::initialized(ParamId::new(), blocks);
        let mut head = QLinear::absent(hidden, vocab);
        head.blocks = Some(blocks);
        let table = TokenTable::tied(vocab, hidden);
        let ids = [7usize, 0, 11];
        #[allow(clippy::cast_possible_wrap)]
        let tensor = Tensor::<2, Int>::from_data(
            TensorData::new(ids.map(|id| id as i64).to_vec(), [1, 3]),
            &device,
        );
        let got = f32s(table.forward(tensor, &head, DType::F32));
        for (row, id) in got.chunks(hidden).zip(ids) {
            for (g, w) in row.iter().zip(&want[id * hidden..]) {
                assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} {w}");
            }
        }
    }
}
