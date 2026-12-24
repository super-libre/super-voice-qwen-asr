// SPDX-License-Identifier: GPL-3.0-only
//! The Qwen3 text decoder: pre-norm, `SwiGLU` MLP, rotary positions,
//! grouped-query attention with per-head RMS normalization of the queries and
//! keys.
//!
//! The checkpoints configure multimodal `RoPE` (`mrope`). Speech recognition only
//! ever feeds the decoder text and audio positions, never an image grid, so the
//! three position streams are the same sequence and the result is exactly the
//! standard 1D rotary embedding implemented here; [`Config::validate`] refuses a
//! checkpoint that would scale it.
//!
//! The parameters live in [`Transformer`], everything that changes while
//! decoding (the rotary tables and the key/value cache) lives in
//! [`TransformerState`], so the stack is shared while each transcription keeps
//! its own cache.
//!
//! The projections are dense or `Q4_K/Q6_K` blocks ([`crate::qwen3::kquant`]),
//! and on a GPU the norms, and Qwen3's per-head norm with the rotation, run as
//! one `burn-kquant` kernel each. This is S1-mini's decoder
//! (`super-voice-s1-mini`, `src/qwen3/transformer.rs`), itself taken from this
//! one, with the checkpoint's names and the taps the parity check records put
//! back.
//!
//! [`Config::validate`]: crate::qwen3::config::Config::validate

use burn::nn::{RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::module::{AttentionCache, RotaryPairing, attention, rotary_encoding};
use burn::tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn::tensor::{DType, IndexingUpdateOp};

use crate::qwen3::config::{Activation, TextConfig};
use crate::qwen3::kquant::{QFused, QLinear, Weights};
use crate::qwen3::{Kernels, Taps};

/// Precomputed rotary tables, `(positions, head_dim / 2)`: the cosine and
/// the sine of every position's angle for each pair of channels.
///
/// The rotation pairs channel `i` with `i + D / 2`, the convention of the
/// reference implementation: `out = x * cos + rotate_half(x) * sin` where
/// `rotate_half` swaps the two halves and negates the first. `burn-kquant`'s
/// `norm_rope` computes it from the tables and the positions, read on the
/// device, after the RMS norm Qwen3 gives every head: cubek's rotary routine
/// with its norm stage, one kernel on a GPU.
#[derive(Debug, Clone)]
struct RotaryEmbedding {
    cos: Tensor<2>,
    sin: Tensor<2>,
}

impl RotaryEmbedding {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn new(dim: usize, theta: f64, positions: usize, dtype: DType, device: &Device) -> Self {
        let half = dim / 2;
        // In f32, as the reference computes its inverse frequencies and angles.
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1f32 / (theta as f32).powf((2 * i) as f32 / dim as f32))
            .collect();
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        for pos in 0..positions {
            let angles = inv_freq.iter().map(|freq| pos as f32 * freq);
            cos.extend(angles.clone().map(f32::cos));
            sin.extend(angles.map(f32::sin));
        }
        let shape = [positions, half];
        Self {
            cos: Tensor::<2>::from_data(TensorData::new(cos, shape), device).cast(dtype),
            sin: Tensor::<2>::from_data(TensorData::new(sin, shape), device).cast(dtype),
        }
    }

    /// The rotation at the `seq_len` positions starting at `offset`, shared by
    /// every layer of one forward pass.
    fn slice(&self, offset: usize, seq_len: usize) -> Rotation {
        let range = |at: usize| i64::try_from(at).expect("a position fits in an i64");
        let positions =
            Tensor::<1, Int>::arange(range(offset)..range(offset + seq_len), &self.cos.device());
        self.at(positions)
    }

    /// The rotation at the positions `positions` (L) holds, read on the
    /// device so that the pass does not depend on their values.
    fn at(&self, positions: Tensor<1, Int>) -> Rotation {
        Rotation {
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            positions: positions.unsqueeze(),
        }
    }
}

/// The rotary tables and the positions, (1, L), of one forward pass.
#[derive(Debug, Clone)]
struct Rotation {
    cos: Tensor<2>,
    sin: Tensor<2>,
    positions: Tensor<2, Int>,
}

impl Rotation {
    /// Applies an RMS norm by `weight`, (D) or (H, D), to every head of `xs`
    /// (B, H, L, D), then `RoPE`, with `kernels`.
    fn apply_normed<const W: usize>(
        &self,
        xs: Tensor<4>,
        weight: Tensor<W>,
        epsilon: f64,
        kernels: Kernels,
    ) -> Tensor<4> {
        if kernels.composed() {
            // The norm and the rotation a kernel each, for a weight of (D).
            let [_, _, _, d] = xs.dims();
            let normed = burn_kquant::rms_norm(xs, weight.reshape([d]), epsilon);
            return rotary_encoding(
                normed,
                self.cos.clone(),
                self.sin.clone(),
                self.positions.clone(),
                RotaryPairing::Halves,
            );
        }
        burn_kquant::norm_rope(
            xs,
            weight,
            epsilon,
            self.cos.clone(),
            self.sin.clone(),
            self.positions.clone(),
        )
    }
}

/// The keys and values of every attention layer in one buffer,
/// (2 × layers, Hkv, capacity, D): layer `i`'s keys at `2i`, its values at
/// `2i + 1`. Preallocated to a fixed capacity, so that a decode step's shapes
/// do not change with its position, and written only in place, so that the
/// buffer never moves under the captured steps that read it.
#[derive(Debug, Clone)]
struct KvCache {
    kv: Tensor<4>,
}

impl KvCache {
    /// The first `len` positions of layer `layer`'s keys and values,
    /// (1, Hkv, len, D) each.
    fn layer(&self, layer: usize, len: usize) -> (Tensor<4>, Tensor<4>) {
        let at = |row| self.kv.clone().narrow(0, row, 1).narrow(2, 0, len);
        (at(2 * layer), at(2 * layer + 1))
    }

    /// Stores layer `layer`'s keys and values `k` and `v` (1, Hkv, L, D) of
    /// the tokens at positions `pos..pos + L` and returns everything it has
    /// cached so far, (1, Hkv, pos + L, D).
    fn append(
        &mut self,
        layer: usize,
        k: Tensor<4>,
        v: Tensor<4>,
        pos: usize,
    ) -> (Tensor<4>, Tensor<4>) {
        let [_, h, capacity, d] = self.kv.dims();
        let len = k.dims()[2];
        assert!(
            pos + len <= capacity,
            "a cache of {capacity} positions cannot hold positions {pos}..{}",
            pos + len
        );
        // Nothing else refers to the cache buffer by then, so the assignments
        // write into it rather than into a copy, and it never moves.
        let row = 2 * layer;
        let at = |row: usize| [row..row + 1, 0..h, pos..pos + len, 0..d];
        self.kv.inplace(|cache| cache.slice_assign(at(row), k));
        self.kv.inplace(|cache| cache.slice_assign(at(row + 1), v));
        self.layer(layer, pos + len)
    }

    /// Stores the keys and values `new` (2 × layers, Hkv, 1, D) a decode step
    /// returned at the position `pos` (1) holds.
    fn store(&mut self, new: Tensor<4>, pos: Tensor<1, Int>) {
        self.kv
            .inplace(|cache| cache.select_assign(2, pos, new, IndexingUpdateOp::Assign));
    }
}

/// A cache buffer of `shape`, zeros, in the persistent pool.
///
/// The cache is the largest buffer the model allocates past its weights,
/// 224 MiB at 2048 positions, and lives as long as the model. In the dynamic
/// pools it would set the size of every page they carve from then on, the
/// pages the prefill's and the steps' temporaries take included: a request
/// that needed a few megabytes of those would hold a page the cache's size.
/// The persistent pool fits it exactly, and a cleanup hands it back once
/// nothing holds it.
fn cache_buffer(shape: [usize; 4], dtype: DType, device: &Device) -> Tensor<4> {
    device.memory_persistent_allocations((), |()| Tensor::zeros(shape, (device, dtype)))
}

/// Everything a [`Transformer`] needs on top of its parameters to decode.
#[derive(Debug, Clone)]
pub struct TransformerState {
    rotary_emb: RotaryEmbedding,
    cache: KvCache,
    head_dim: usize,
    rope_theta: f64,
    dtype: DType,
    device: Device,
}

impl TransformerState {
    /// A cache for one sequence of at most `capacity` positions.
    pub fn new(cfg: &TextConfig, capacity: usize, dtype: DType, device: &Device) -> Self {
        let shape = [
            2 * cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            capacity,
            cfg.head_dim,
        ];
        Self {
            rotary_emb: RotaryEmbedding::new(cfg.head_dim, cfg.rope_theta, capacity, dtype, device),
            cache: KvCache {
                kv: cache_buffer(shape, dtype, device),
            },
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            dtype,
            device: device.clone(),
        }
    }

    /// The type the cache holds.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The number of positions the cache holds.
    pub fn capacity(&self) -> usize {
        self.cache.kv.dims()[2]
    }

    /// Moves the cache to a buffer of `capacity` positions, keeping its
    /// content.
    pub fn grow(&mut self, capacity: usize) {
        let old = self.capacity();
        assert!(
            capacity >= old,
            "a cache cannot shrink from {old} to {capacity} positions"
        );
        let [rows, h, _, d] = self.cache.kv.dims();
        let mut grown = cache_buffer([rows, h, capacity, d], self.dtype, &self.device);
        let old_kv = self.cache.kv.clone();
        grown.inplace(|cache| cache.slice_assign([0..rows, 0..h, 0..old, 0..d], old_kv));
        self.cache.kv = grown;
        self.rotary_emb = RotaryEmbedding::new(
            self.head_dim,
            self.rope_theta,
            capacity,
            self.dtype,
            &self.device,
        );
    }

    /// Stores the keys and values `new` (2 × layers, Hkv, 1, D) that
    /// [`Transformer::forward_at`] returned for the token at the position `pos`
    /// (1) holds, in place.
    pub fn store(&mut self, new: Tensor<4>, pos: Tensor<1, Int>) {
        self.cache.store(new, pos);
    }
}

/// What a decode step attends with besides the cache.
struct StepAttention {
    /// The step's position (u32, (1)): the cached positions it attends before its own.
    position: Tensor<1, Int>,
    /// The rotation at that position.
    rotation: Rotation,
}

#[derive(Module, Debug)]
struct Mlp {
    gate_proj: QLinear,
    up_proj: QLinear,
    /// The gate and up projections as one matrix, when their weights are blocks of one kind;
    /// `gate_proj` and `up_proj` are then [`QLinear::absent`].
    gate_up: Option<QFused>,
    down_proj: QLinear,
    #[module(skip)]
    act_fn: Activation,
}

impl Mlp {
    fn init(
        cfg: &TextConfig,
        prefix: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        let linear = |d_in, d_out, tensor: &str| {
            let config = crate::qwen3::linear_config(d_in, d_out, device).with_bias(false);
            QLinear::init(
                &config,
                &format!("{prefix}mlp.{tensor}.weight"),
                weights,
                device,
            )
        };
        let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let gate_up = fuse(
            weights,
            kernels,
            &format!("{prefix}mlp."),
            &["gate_proj", "up_proj"],
            hidden,
            &[inter, inter],
            device,
        );
        let (gate_proj, up_proj) = if gate_up.is_some() {
            (
                QLinear::absent(hidden, inter),
                QLinear::absent(hidden, inter),
            )
        } else {
            (
                linear(hidden, inter, "gate_proj"),
                linear(hidden, inter, "up_proj"),
            )
        };
        Self {
            gate_proj,
            up_proj,
            gate_up,
            down_proj: linear(inter, hidden, "down_proj"),
            act_fn: cfg.hidden_act,
        }
    }

    fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        // A decode step on blocks: the gate and up projections in one matvec, and the SiLU and
        // product in the down projection's, which reads them side by side. Composed kernels
        // leave `gate_up` unfused.
        if let Some(fused) = &self.gate_up
            && self.down_proj.is_blocks()
            && let Some(gate_up) = fused.forward_row(xs.clone())
        {
            return self
                .down_proj
                .forward_gated(gate_up)
                .expect("a row, and blocks");
        }
        let (gate, up) = match &self.gate_up {
            Some(fused) => {
                let mut parts = fused.forward(xs).into_iter();
                (parts.next().expect("a gate"), parts.next().expect("an up"))
            }
            None => (self.gate_proj.forward(xs.clone()), self.up_proj.forward(xs)),
        };
        self.down_proj.forward(self.act_fn.forward(gate) * up)
    }
}

/// The checkpoint's tensors `{prefix}{tensor}.weight` for each of `tensors`,
/// `parts[i]` × `d_input` each, as one [`QFused`] matrix: when the weights are
/// blocks, all of one kind, and `kernels` are the fused ones.
fn fuse(
    weights: Weights<'_>,
    kernels: Kernels,
    prefix: &str,
    tensors: &[&str],
    d_input: usize,
    parts: &[usize],
    device: &Device,
) -> Option<QFused> {
    if kernels.composed() {
        return None;
    }
    let names: Vec<String> = tensors
        .iter()
        .map(|t| format!("{prefix}{t}.weight"))
        .collect();
    if !weights.same_kind(&names, d_input) {
        return None;
    }
    QFused::init(&names, d_input, parts, weights, device)
}

/// The fused kernel's options for causal attention, aligned on the bottom
/// right corner. Leaving `scale` unset keeps the default `1/sqrt(head_dim)`
/// and the flash-attention path.
fn causal() -> AttentionModuleOptions {
    AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: true,
        causal_alignment: CausalAlignment::BottomRight,
        sliding_window: None,
    }
}

/// Repeats each key/value head `n_rep` times, the grouped-query attention
/// expansion.
fn repeat_kv(xs: Tensor<4>, n_rep: usize) -> Tensor<4> {
    if n_rep == 1 {
        return xs;
    }
    let [b, h, l, d] = xs.dims();
    xs.unsqueeze_dim::<5>(2)
        .expand([b, h, n_rep, l, d])
        .reshape([b, h * n_rep, l, d])
}

#[derive(Module, Debug)]
struct Attention {
    q_proj: QLinear,
    k_proj: QLinear,
    /// The query and key projections as one matrix, when their weights are blocks of one kind;
    /// `q_proj` and `k_proj` are then [`QLinear::absent`].
    qk: Option<QFused>,
    v_proj: QLinear,
    o_proj: QLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    /// The query norm's weight once a query head, then the key norm's once a
    /// key head, (H + Hkv, D): the weight a row of `qk`, turned as one set of
    /// heads, is normalized by. Built from the norms by [`Self::pack_norms`].
    #[module(skip)]
    qk_norm: Option<Tensor<2>>,
    #[module(skip)]
    kernels: Kernels,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
}

impl Attention {
    fn init(
        cfg: &TextConfig,
        prefix: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        let head_dim = cfg.head_dim;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        // No bias: the configuration refuses `attention_bias`.
        let linear = |d_in, d_out, tensor: &str| {
            let config = crate::qwen3::linear_config(d_in, d_out, device).with_bias(false);
            QLinear::init(
                &config,
                &format!("{prefix}self_attn.{tensor}.weight"),
                weights,
                device,
            )
        };
        let norm = || {
            RmsNormConfig::new(head_dim)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device)
        };
        let (hidden, q_out, kv_out) = (
            cfg.hidden_size,
            num_heads * head_dim,
            num_kv_heads * head_dim,
        );
        let qk = fuse(
            weights,
            kernels,
            &format!("{prefix}self_attn."),
            &["q_proj", "k_proj"],
            hidden,
            &[q_out, kv_out],
            device,
        );
        let (q_proj, k_proj) = if qk.is_some() {
            (
                QLinear::absent(hidden, q_out),
                QLinear::absent(hidden, kv_out),
            )
        } else {
            (
                linear(hidden, q_out, "q_proj"),
                linear(hidden, kv_out, "k_proj"),
            )
        };
        Self {
            q_proj,
            k_proj,
            qk,
            v_proj: linear(cfg.hidden_size, num_kv_heads * head_dim, "v_proj"),
            o_proj: linear(num_heads * head_dim, cfg.hidden_size, "o_proj"),
            q_norm: norm(),
            k_norm: norm(),
            qk_norm: None,
            kernels,
            num_heads,
            num_kv_heads,
            num_kv_groups: num_heads / num_kv_heads,
            head_dim,
        }
    }

    /// Packs the query and key norms' weights for a fused projection's row,
    /// once they hold the checkpoint's.
    fn pack_norms(&mut self) {
        if self.qk.is_none() {
            return;
        }
        let heads = |norm: &RmsNorm, heads: usize| {
            norm.gamma
                .val()
                .unsqueeze_dim::<2>(0)
                .expand([heads, self.head_dim])
        };
        self.qk_norm = Some(Tensor::cat(
            vec![
                heads(&self.q_norm, self.num_heads),
                heads(&self.k_norm, self.num_kv_heads),
            ],
            0,
        ));
    }

    /// The query and key projections of `xs` (B, L, hidden).
    fn query_key(&self, xs: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        match &self.qk {
            Some(fused) => {
                let mut parts = fused.forward(xs).into_iter();
                (parts.next().expect("a query"), parts.next().expect("a key"))
            }
            None => (self.q_proj.forward(xs.clone()), self.k_proj.forward(xs)),
        }
    }

    /// The queries (B, H, L, D) and the keys and values (B, Hkv, L, D) of
    /// `xs` (B, L, hidden), normalized and rotated.
    #[allow(clippy::many_single_char_names)]
    fn project(&self, xs: Tensor<3>, rotary: &Rotation) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let [b, l, _] = xs.dims();

        // (B, L, H * D) -> (B, H, L, D)
        let split =
            |xs: Tensor<3>, heads: usize| xs.reshape([b, l, heads, self.head_dim]).swap_dims(1, 2);
        // Qwen3 normalizes every head of the queries and keys, over their last
        // dimension, before the rotation: `norm_rope` does both, one kernel on
        // a GPU. One token's queries and keys from the fused projection are one
        // row: viewed as H + Hkv heads, each by its own norm's weight (both
        // norms share the config's epsilon), they take one launch, not two.
        // Composed kernels leave `qk` unfused.
        if let (Some(fused), Some(weight)) = (&self.qk, &self.qk_norm)
            && let Some(row) = fused.forward_row(xs.clone())
        {
            let v = split(self.v_proj.forward(xs), self.num_kv_heads);
            let heads = self.num_heads + self.num_kv_heads;
            let qk = rotary.apply_normed(
                split(row, heads),
                weight.clone(),
                self.q_norm.epsilon,
                self.kernels,
            );
            let q = qk.clone().narrow(1, 0, self.num_heads);
            let k = qk.narrow(1, self.num_heads, self.num_kv_heads);
            return (q, k, v);
        }
        let (q, k) = self.query_key(xs.clone());
        let q = split(q, self.num_heads);
        let k = split(k, self.num_kv_heads);
        let v = split(self.v_proj.forward(xs), self.num_kv_heads);
        let q = rotary.apply_normed(
            q,
            self.q_norm.gamma.val(),
            self.q_norm.epsilon,
            self.kernels,
        );
        let k = rotary.apply_normed(
            k,
            self.k_norm.gamma.val(),
            self.k_norm.epsilon,
            self.kernels,
        );
        (q, k, v)
    }

    /// Attention of the tokens `xs` (1, L, hidden) at positions
    /// `offset..offset + L`, which stores their keys and values in `cache` as
    /// layer `layer`'s.
    #[allow(clippy::many_single_char_names)]
    fn forward(
        &self,
        xs: Tensor<3>,
        rotary: &Rotation,
        cache: &mut KvCache,
        layer: usize,
        offset: usize,
    ) -> Tensor<3> {
        let [b, l, _] = xs.dims();
        let (q, k, v) = self.project(xs, rotary);
        let (k, v) = cache.append(layer, k, v, offset);
        let out = if l == 1 {
            self.decode(q, k, v)
        } else {
            let k = repeat_kv(k, self.num_kv_groups);
            let v = repeat_kv(v, self.num_kv_groups);
            // One fused kernel rather than a matmul/softmax/matmul chain.
            attention(q, k, v, None, None, None, causal())
                .swap_dims(1, 2)
                .reshape([b, l, self.num_heads * self.head_dim])
        };
        self.o_proj.forward(out)
    }

    /// Attention of one token `xs` (1, 1, hidden) over the positions of layer
    /// `layer`'s cache before its own, `attend.position` of the first `window`,
    /// and over the token itself.
    ///
    /// Reads the cache and writes nothing: the token's keys and values come
    /// back with the output, (2, Hkv, 1, D), for the caller to store.
    #[allow(clippy::many_single_char_names)]
    fn forward_step(
        &self,
        xs: Tensor<3>,
        cache: &KvCache,
        layer: usize,
        attend: &StepAttention,
        window: usize,
    ) -> (Tensor<3>, Tensor<4>) {
        let [b, l, _] = xs.dims();
        let (cached_k, cached_v) = cache.layer(layer, window);
        let (q, k, v) = self.project(xs, &attend.rotation);
        // The token's own keys and values follow the cached ones: the cache holds them only once
        // the host stores what the step returns.
        let cached = AttentionCache::new(attend.position.clone(), window)
            .with_appended(k.clone(), v.clone());
        let out = attention(q, cached_k, cached_v, None, None, Some(cached), causal())
            .swap_dims(1, 2)
            .reshape([b, l, self.num_heads * self.head_dim]);
        (self.o_proj.forward(out), Tensor::cat(vec![k, v], 0))
    }

    /// The query heads (B, H, 1, D) grouped by the key/value head they share,
    /// (B, Hkv, G, D), so that `(B, Hkv, G, D) @ (B, Hkv, D, L)` scores every
    /// head at once and the result comes out in the head order.
    ///
    /// The attention op has no kernel for one query and falls back to a dozen
    /// small ones on top of the copies expanding the keys and values to every
    /// head; the grouping turns that expansion into a reshape.
    fn group(&self, q: Tensor<4>) -> Tensor<4> {
        let [b, _, _, _] = q.dims();
        q.reshape([b, self.num_kv_heads, self.num_kv_groups, self.head_dim])
    }

    /// The scores of the grouped queries `q` against the keys `k`
    /// (B, Hkv, L, D), scaled, in f32 as the attention kernels and the
    /// reference compute the softmax.
    #[allow(clippy::cast_precision_loss)]
    fn scores(&self, q: Tensor<4>, k: Tensor<4>) -> Tensor<4> {
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        q.matmul(k.transpose()).mul_scalar(scale).cast(DType::F32)
    }

    /// Attention of a single query (B, H, 1, D) over the keys and values
    /// (B, Hkv, L, D).
    fn decode(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<3> {
        let [b, _, _, _] = q.dims();
        let dtype = q.dtype();
        let q = self.group(q);
        let probs = burn::tensor::activation::softmax(self.scores(q, k), 3).cast(dtype);
        probs
            .matmul(v)
            .reshape([b, 1, self.num_heads * self.head_dim])
    }
}

/// `xs` normalized by `norm`: `burn-kquant`'s RMS norm, one launch of cubek's
/// tuned kernel on a GPU. Burn's own `RmsNorm` is a composition there, which
/// its fusion compiles into kernels shared with the neighbouring operations;
/// on S1-mini's shapes the one launch is the faster of the two. The CPU build
/// runs Burn's either way, and so do composed `kernels`.
fn rms_norm<const D: usize>(norm: &RmsNorm, xs: Tensor<D>, kernels: Kernels) -> Tensor<D> {
    if kernels.composed() {
        return norm.forward(xs);
    }
    burn_kquant::rms_norm(xs, norm.gamma.val(), norm.epsilon)
}

#[derive(Module, Debug)]
struct DecoderLayer {
    self_attn: Attention,
    mlp: Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    #[module(skip)]
    kernels: Kernels,
}

impl DecoderLayer {
    fn init(
        cfg: &TextConfig,
        prefix: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        let norm = || {
            RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device)
        };
        Self {
            self_attn: Attention::init(cfg, prefix, weights, kernels, device),
            mlp: Mlp::init(cfg, prefix, weights, kernels, device),
            input_layernorm: norm(),
            post_attention_layernorm: norm(),
            kernels,
        }
    }

    /// The layer on `xs` given what its attention made of them, `attend`.
    fn around(&self, xs: Tensor<3>, attend: impl FnOnce(Tensor<3>) -> Tensor<3>) -> Tensor<3> {
        let hidden = attend(rms_norm(&self.input_layernorm, xs.clone(), self.kernels));
        let xs = xs + hidden;
        let hidden = self.mlp.forward(rms_norm(
            &self.post_attention_layernorm,
            xs.clone(),
            self.kernels,
        ));
        xs + hidden
    }

    fn forward(
        &self,
        xs: Tensor<3>,
        rotary: &Rotation,
        cache: &mut KvCache,
        layer: usize,
        offset: usize,
    ) -> Tensor<3> {
        self.around(xs, |xs| {
            self.self_attn.forward(xs, rotary, cache, layer, offset)
        })
    }

    /// [`Self::forward`] for one token that reads the cache and returns its
    /// keys and values, (2, Hkv, 1, D), instead of storing them. See
    /// [`Attention::forward_step`].
    fn forward_step(
        &self,
        xs: Tensor<3>,
        cache: &KvCache,
        layer: usize,
        attend: &StepAttention,
        window: usize,
    ) -> (Tensor<3>, Tensor<4>) {
        let mut kv = None;
        let xs = self.around(xs, |xs| {
            let (out, new) = self
                .self_attn
                .forward_step(xs, cache, layer, attend, window);
            kv = Some(new);
            out
        });
        (xs, kv.expect("the attention ran"))
    }
}

/// A stack of decoder layers followed by the final RMS normalization.
///
/// The stack works on input embeddings rather than token ids: the prompt is
/// token embeddings with the encoded audio spliced in.
#[derive(Module, Debug)]
pub struct Transformer {
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    #[module(skip)]
    kernels: Kernels,
}

impl Transformer {
    /// Packs what the layers derive from their weights, once they hold the
    /// checkpoint's.
    pub fn pack(&mut self) {
        for layer in &mut self.layers {
            layer.self_attn.pack_norms();
        }
    }

    /// The first `layers` layers and the final norm, over the same weights.
    pub fn first_layers(&self, layers: usize) -> Self {
        Self {
            layers: self.layers.iter().take(layers).cloned().collect(),
            ..self.clone()
        }
    }

    /// The stack `cfg` describes, its projections' weights kept as `weights`
    /// says, running `kernels`. Layer `i`'s tensors are named
    /// `{layers}{i}.self_attn.q_proj.weight` and so on in the checkpoint.
    pub(crate) fn init(
        cfg: &TextConfig,
        layers: &str,
        weights: Weights<'_>,
        kernels: Kernels,
        device: &Device,
    ) -> Self {
        Self {
            layers: (0..cfg.num_hidden_layers)
                .map(|layer| {
                    let prefix = format!("{layers}{layer}.");
                    DecoderLayer::init(cfg, &prefix, weights, kernels, device)
                })
                .collect(),
            norm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.rms_norm_eps)
                .init(device),
            kernels,
        }
    }

    /// Runs the stack on `xs` (1, L, hidden) whose first token sits at position
    /// `offset` and returns the normalized hidden states (1, L, hidden). Keys
    /// and values are written to the cache of `state`, so consecutive calls
    /// must use increasing offsets.
    ///
    /// `taps` records every layer's output as `dec.layers.{i}` and the final
    /// norm's as `dec.norm`.
    pub fn forward(
        &self,
        xs: Tensor<3>,
        offset: usize,
        state: &mut TransformerState,
        taps: &mut Taps,
    ) -> Tensor<3> {
        let [_b, seq_len, _] = xs.dims();
        let rotary = state.rotary_emb.slice(offset, seq_len);
        let mut xs = xs;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(xs, &rotary, &mut state.cache, i, offset);
            taps.record_with(|| format!("dec.layers.{i}"), &xs);
        }
        let xs = rms_norm(&self.norm, xs, self.kernels);
        taps.record("dec.norm", &xs);
        xs
    }

    /// Runs the stack on one token `xs` (1, 1, hidden) at the position held by
    /// `pos`, which is not read on the host: the pass is the same for every
    /// position, so it can be captured once and replayed. The token attends to
    /// the first `window` positions of the cache, up to its own position, which
    /// must lie inside the window, and to itself.
    ///
    /// Returns the normalized hidden state (1, 1, hidden) and the token's keys
    /// and values for every layer, (2 × layers, Hkv, 1, D), which the pass
    /// does not store: it only reads the cache, so that a captured pass reads
    /// the cache the host keeps writing rather than its own copy of it. Give
    /// them to [`TransformerState::store`] before the next position's pass.
    ///
    /// The window is what keeps a short transcription cheap on a cache sized
    /// for a long one: a step reads every key and value it attends to, and at
    /// 4096 positions that is about 470 MB a token for the 0.6B checkpoint.
    pub fn forward_at(
        &self,
        xs: Tensor<3>,
        pos: &Tensor<1, Int>,
        state: &TransformerState,
        window: usize,
    ) -> (Tensor<3>, Tensor<4>) {
        assert!(
            window <= state.capacity(),
            "a window of {window} positions over a cache of {}",
            state.capacity()
        );
        // Cast once rather than by every layer's attention, which reads the lengths as u32, and
        // its rotation, which reads the position on the device.
        let position = pos.clone().cast(burn::tensor::IntDType::U32);
        let attend = StepAttention {
            rotation: state.rotary_emb.at(position.clone()),
            position,
        };
        let mut xs = xs;
        let mut kv = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let (out, new) = layer.forward_step(xs, &state.cache, i, &attend, window);
            xs = out;
            kv.push(new);
        }
        (rms_norm(&self.norm, xs, self.kernels), Tensor::cat(kv, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::test_device;

    fn tiny_config() -> TextConfig {
        TextConfig {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 24,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            hidden_act: Activation::Silu,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            attention_bias: false,
            rope_scaling: None,
            tie_word_embeddings: false,
        }
    }

    /// A decode step at the position `at` holds, its keys and values then
    /// stored as the model stores them.
    fn step_at(
        stack: &Transformer,
        xs: Tensor<3>,
        at: &Tensor<1, Int>,
        state: &mut TransformerState,
        window: usize,
    ) -> Tensor<3> {
        let (out, kv) = stack.forward_at(xs, at, state, window);
        state.store(kv, at.clone());
        out
    }

    fn max_abs_diff(a: Tensor<3>, b: Tensor<3>) -> f32 {
        (a - b).abs().max().into_scalar::<f32>()
    }

    /// What a comparison of two passes is held to, `cpu` on the CPU. On a GPU
    /// the two run different shapes, which may be tuned to different kernels
    /// at TF32, the tensor cores' 10-bit mantissa: that alone moves a value by
    /// about 1e-4. A pass that attended to the wrong positions would move it
    /// by orders more.
    fn bound(cpu: f32) -> f32 {
        if crate::model::BUILT_FOR == "cpu" {
            cpu
        } else {
            1e-3
        }
    }

    /// Decoding one token at a time through [`Transformer::forward_at`] must
    /// agree with one pass over the whole sequence: the captured decode step
    /// relies on it, and it is the one property a mask or rotary lookup off by
    /// one position would break.
    #[test]
    fn stepping_one_token_at_a_time_matches_one_pass() {
        let device = test_device();
        let cfg = tiny_config();
        let stack = Transformer::init(&cfg, "layers.", Weights::Dense, Kernels::Fused, &device);
        let xs = Tensor::<3>::random(
            [1, 6, cfg.hidden_size],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );

        let mut whole = TransformerState::new(&cfg, 16, DType::F32, &device);
        let expected = stack.forward(xs.clone(), 0, &mut whole, &mut Taps::off());

        // Two tokens as a prefill, then one at a time at a device-held
        // position, the way a request runs.
        let mut stepped = TransformerState::new(&cfg, 16, DType::F32, &device);
        let mut outputs = vec![stack.forward(
            xs.clone().narrow(1, 0, 2),
            0,
            &mut stepped,
            &mut Taps::off(),
        )];
        for pos in 2..6 {
            let at = Tensor::<1, Int>::from_data([i64::try_from(pos).unwrap()], &device);
            outputs.push(step_at(
                &stack,
                xs.clone().narrow(1, pos, 1),
                &at,
                &mut stepped,
                16,
            ));
        }
        let got = Tensor::cat(outputs, 1);
        let diff = max_abs_diff(expected, got);
        assert!(diff < bound(1e-4), "stepwise decoding differs by {diff}");
    }

    /// Growing the cache mid-sequence keeps what it held.
    #[test]
    fn a_grown_cache_decodes_as_a_large_one() {
        let device = test_device();
        let cfg = tiny_config();
        let stack = Transformer::init(&cfg, "layers.", Weights::Dense, Kernels::Fused, &device);
        let xs = Tensor::<3>::random(
            [1, 5, cfg.hidden_size],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let step = |state: &mut TransformerState, pos: usize| {
            let at = Tensor::<1, Int>::from_data([i64::try_from(pos).unwrap()], &device);
            step_at(&stack, xs.clone().narrow(1, pos, 1), &at, state, 8)
        };

        let mut large = TransformerState::new(&cfg, 8, DType::F32, &device);
        let _ = stack.forward(xs.clone().narrow(1, 0, 4), 0, &mut large, &mut Taps::off());
        let expected = step(&mut large, 4);

        let mut small = TransformerState::new(&cfg, 4, DType::F32, &device);
        let _ = stack.forward(xs.clone().narrow(1, 0, 4), 0, &mut small, &mut Taps::off());
        small.grow(8);
        let got = step(&mut small, 4);
        let diff = max_abs_diff(expected, got);
        assert!(diff < bound(1e-5), "a grown cache differs by {diff}");
    }

    /// A step attending to a window of the cache sees exactly what one
    /// attending to all of it sees, as long as its position is inside: what
    /// lies past it is masked either way.
    #[test]
    fn a_window_of_the_cache_decodes_as_the_whole() {
        let device = test_device();
        let cfg = tiny_config();
        let stack = Transformer::init(&cfg, "layers.", Weights::Dense, Kernels::Fused, &device);
        let xs = Tensor::<3>::random(
            [1, 6, cfg.hidden_size],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let run = |window: usize| {
            let mut state = TransformerState::new(&cfg, 32, DType::F32, &device);
            let _ = stack.forward(xs.clone().narrow(1, 0, 5), 0, &mut state, &mut Taps::off());
            let at = Tensor::<1, Int>::from_data([5i64], &device);
            step_at(&stack, xs.clone().narrow(1, 5, 1), &at, &mut state, window)
        };
        let diff = max_abs_diff(run(8), run(32));
        assert!(diff < bound(1e-5), "the window changed the step by {diff}");
    }

    /// Padding a prefill at its end changes nothing before the padding, and a
    /// step written where the padding was decodes as if it had never been
    /// there: causal attention never looks ahead, and the step masks what lies
    /// past it. This is what lets the prompt be padded to a length whose
    /// kernels are already compiled.
    #[test]
    fn a_prefill_padded_at_its_end_decodes_as_an_unpadded_one() {
        let device = test_device();
        let cfg = tiny_config();
        let stack = Transformer::init(&cfg, "layers.", Weights::Dense, Kernels::Fused, &device);
        let hidden = cfg.hidden_size;
        let xs = Tensor::<3>::random(
            [1, 6, hidden],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let prompt = xs.clone().narrow(1, 0, 5);
        let next = xs.narrow(1, 5, 1);
        let at = Tensor::<1, Int>::from_data([5i64], &device);

        let mut plain = TransformerState::new(&cfg, 16, DType::F32, &device);
        let plain_prefill = stack.forward(prompt.clone(), 0, &mut plain, &mut Taps::off());
        let plain_step = step_at(&stack, next.clone(), &at, &mut plain, 16);

        let padding = Tensor::<3>::ones([1, 3, hidden], &device);
        let mut padded = TransformerState::new(&cfg, 16, DType::F32, &device);
        let padded_prefill = stack.forward(
            Tensor::cat(vec![prompt, padding], 1),
            0,
            &mut padded,
            &mut Taps::off(),
        );
        let padded_step = step_at(&stack, next, &at, &mut padded, 16);

        let diff = max_abs_diff(plain_prefill, padded_prefill.narrow(1, 0, 5));
        assert!(diff < bound(1e-5), "the padding moved the prompt by {diff}");
        let diff = max_abs_diff(plain_step, padded_step);
        assert!(
            diff < bound(1e-5),
            "the padding moved the next step by {diff}"
        );
    }

    /// A prefill run in pieces at increasing offsets is the prefill run
    /// whole, and so is the step after it: each piece's queries attend to the
    /// cache up to their own position, causal from the bottom right corner.
    /// This is what lets a long prompt's prefill run a bounded piece at a
    /// time.
    #[test]
    fn a_prefill_in_pieces_is_the_prefill_whole() {
        let device = test_device();
        let cfg = tiny_config();
        let stack = Transformer::init(&cfg, "layers.", Weights::Dense, Kernels::Fused, &device);
        let xs = Tensor::<3>::random(
            [1, 13, cfg.hidden_size],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let prompt = xs.clone().narrow(1, 0, 12);
        let next = xs.narrow(1, 12, 1);
        let at = Tensor::<1, Int>::from_data([12i64], &device);

        let mut whole = TransformerState::new(&cfg, 16, DType::F32, &device);
        let whole_prefill = stack.forward(prompt.clone(), 0, &mut whole, &mut Taps::off());
        let whole_step = step_at(&stack, next.clone(), &at, &mut whole, 16);

        let mut pieces = TransformerState::new(&cfg, 16, DType::F32, &device);
        let pieces_prefill = Tensor::cat(
            [0, 4, 8]
                .into_iter()
                .map(|start| {
                    stack.forward(
                        prompt.clone().narrow(1, start, 4),
                        start,
                        &mut pieces,
                        &mut Taps::off(),
                    )
                })
                .collect(),
            1,
        );
        let pieces_step = step_at(&stack, next, &at, &mut pieces, 16);

        let diff = max_abs_diff(whole_prefill, pieces_prefill);
        assert!(diff < bound(1e-5), "the pieces moved the prompt by {diff}");
        let diff = max_abs_diff(whole_step, pieces_step);
        assert!(
            diff < bound(1e-5),
            "the pieces moved the next step by {diff}"
        );
    }
}
