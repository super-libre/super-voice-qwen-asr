// SPDX-License-Identifier: GPL-3.0-only
//! A checkpoint published as llama.cpp GGUF files: the text decoder as one
//! file (`qwen3vl`, already `Q4_K_M`) and the audio tower as its `mmproj`
//! (`clip`, projector `qwen3a`).
//!
//! The decoder's matrices are taken as the file's blocks, as the file places
//! them ([`burn_kquant::gguf::GgufBlocks`]), with no quantizing and no block
//! cache: a `Q4_K_M` file has the placement this backend's `q4km` makes, the
//! value and down projections of llama.cpp's `use_more_bits` layers and the
//! head in `Q6_K`, the rest in `Q4_K`. Every other tensor is dequantized as it
//! is applied, into the type the model computes in, by the same store path a
//! safetensors checkpoint takes, under the checkpoint's own names.
//!
//! The token embedding is in such a file a second time, in `Q4_K`, though the
//! checkpoints tie it to the output head. Where the head is kept as blocks the
//! model reads the embedding from those ([`super::kquant::TokenTable`]), and
//! the second copy is left in the file; elsewhere it is dequantized into the
//! dense table the model has.
//!
//! Where the model keeps no blocks — the CPU build, or `QWEN_ASR_WEIGHTS=dense`
//! — the decoder's matrices are dequantized too, so the CPU computes in f32
//! with the file's `Q4_K_M` values. That is why the manifest has no dense
//! download for the CPU: on kilima (Ryzen 9 5900X) a 1.7B load and the
//! fixture's transcriptions took 40 s and 11.2 GiB at most from these files,
//! against 39 s and 12.5 GiB from the bf16 safetensors, for 1.9 GB of
//! download instead of 4.7.
//!
//! llama.cpp's Qwen2/Qwen3 converters do not reorder the query and key rows
//! (only its Llama-family one does), and its `qwen3a` encoder has no rotary
//! positions, so every tensor is read in the file's row order. Its converter
//! writes the encoder's convolution biases as `[n, 1, 1]`, flattened back
//! here; and the sinusoidal position table it adds (`a.position_embd`) is
//! computed by the encoder itself and not read.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::{Param, ParamId};
use burn::prelude::*;
use burn::tensor::quantization::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use burn::tensor::{Bytes, DType, Shape, TensorData, bf16, f16};
use burn_kquant::BlockKind;
use burn_kquant::gguf::{Dense, GgmlType, Gguf, GgufBlocks, RowOrder, TensorInfo};
use burn_store::burn_pack::Error as PackError;
use burn_store::{FloatCastAdapter, ModuleAdapter, ModuleSnapshot, StoreTensor, bridge};

use crate::qwen3::encoder::AudioEncoder;
use crate::qwen3::kquant::BlockSource;

/// The GGUF tensor of the checkpoint's tensor `name`, `None` for one the files
/// do not carry.
pub fn gguf_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("thinker.audio_tower.") {
        return audio_name(rest);
    }
    let top = match name {
        "thinker.model.embed_tokens.weight" => Some("token_embd.weight"),
        "thinker.lm_head.weight" => Some("output.weight"),
        "thinker.model.norm.weight" => Some("output_norm.weight"),
        _ => None,
    };
    if let Some(top) = top {
        return Some(top.to_string());
    }
    let (layer, tensor) = name.strip_prefix(super::model::LAYERS)?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let tensor = match tensor {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        _ => return None,
    };
    Some(format!("blk.{layer}.{tensor}"))
}

/// The `mmproj` tensor of the audio tower's tensor `rest` (its name after
/// `thinker.audio_tower.`).
fn audio_name(rest: &str) -> Option<String> {
    let (stem, suffix) = rest.rsplit_once('.')?;
    if !matches!(suffix, "weight" | "bias") {
        return None;
    }
    let mapped = match stem {
        "conv2d1" => "a.conv2d.1".to_string(),
        "conv2d2" => "a.conv2d.2".to_string(),
        "conv2d3" => "a.conv2d.3".to_string(),
        "conv_out" => "a.conv_out".to_string(),
        "ln_post" => "a.post_ln".to_string(),
        "proj1" => "mm.a.mlp.1".to_string(),
        "proj2" => "mm.a.mlp.2".to_string(),
        _ => {
            let (layer, tensor) = stem.strip_prefix("layers.")?.split_once('.')?;
            let layer: usize = layer.parse().ok()?;
            let tensor = match tensor {
                "self_attn.q_proj" => "attn_q",
                "self_attn.k_proj" => "attn_k",
                "self_attn.v_proj" => "attn_v",
                "self_attn.out_proj" => "attn_out",
                "self_attn_layer_norm" => "ln1",
                "final_layer_norm" => "ln2",
                "fc1" => "ffn_up",
                "fc2" => "ffn_down",
                _ => return None,
            };
            format!("a.blk.{layer}.{tensor}")
        }
    };
    Some(format!("{mapped}.{suffix}"))
}

/// The checkpoint's name of the GGUF tensor `gguf`, the inverse of
/// [`gguf_name`]: `None` for one this port reads nothing from.
pub fn checkpoint_name(gguf: &str) -> Option<String> {
    if let Some(top) = match gguf {
        "token_embd.weight" => Some("thinker.model.embed_tokens.weight"),
        "output.weight" => Some("thinker.lm_head.weight"),
        "output_norm.weight" => Some("thinker.model.norm.weight"),
        _ => None,
    } {
        return Some(top.to_string());
    }
    let (stem, suffix) = gguf.rsplit_once('.')?;
    if let Some(rest) = stem.strip_prefix("blk.") {
        let (layer, tensor) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let tensor = match tensor {
            "attn_norm" => "input_layernorm",
            "ffn_norm" => "post_attention_layernorm",
            "attn_q" => "self_attn.q_proj",
            "attn_k" => "self_attn.k_proj",
            "attn_v" => "self_attn.v_proj",
            "attn_output" => "self_attn.o_proj",
            "attn_q_norm" => "self_attn.q_norm",
            "attn_k_norm" => "self_attn.k_norm",
            "ffn_gate" => "mlp.gate_proj",
            "ffn_up" => "mlp.up_proj",
            "ffn_down" => "mlp.down_proj",
            _ => return None,
        };
        return Some(format!("{}{layer}.{tensor}.{suffix}", super::model::LAYERS));
    }
    let audio = match stem {
        "a.conv2d.1" => "conv2d1".to_string(),
        "a.conv2d.2" => "conv2d2".to_string(),
        "a.conv2d.3" => "conv2d3".to_string(),
        "a.conv_out" => "conv_out".to_string(),
        "a.post_ln" => "ln_post".to_string(),
        "mm.a.mlp.1" => "proj1".to_string(),
        "mm.a.mlp.2" => "proj2".to_string(),
        _ => {
            let (layer, tensor) = stem.strip_prefix("a.blk.")?.split_once('.')?;
            let layer: usize = layer.parse().ok()?;
            let tensor = match tensor {
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_out" => "self_attn.out_proj",
                "ln1" => "self_attn_layer_norm",
                "ln2" => "final_layer_norm",
                "ffn_up" => "fc1",
                "ffn_down" => "fc2",
                _ => return None,
            };
            format!("layers.{layer}.{tensor}")
        }
    };
    Some(format!("thinker.audio_tower.{audio}.{suffix}"))
}

/// The GGUF tensors this port reads nothing from.
fn ignored(gguf: &str) -> bool {
    // The sinusoidal table llama.cpp writes out; the encoder computes it.
    gguf == "a.position_embd.weight"
}

/// The files, with the blocks they hold found by the checkpoint's names.
pub struct GgufSource {
    blocks: GgufBlocks,
    read: Arc<AtomicU64>,
}

impl GgufSource {
    /// Opens `files`, the text model and its `mmproj`, in either order, and
    /// checks that they are a Qwen3-ASR checkpoint's.
    ///
    /// # Errors
    /// If a file cannot be read, or they are not the two pieces of a Qwen3-ASR
    /// checkpoint.
    pub fn open(files: &[PathBuf], read: &Arc<AtomicU64>) -> Result<Self, String> {
        let gguf = Gguf::open(files).map_err(|e| format!("reading the GGUF files: {e}"))?;
        let text = gguf.text().and_then(|f| f.architecture()).unwrap_or("none");
        if text != "qwen3vl" {
            return Err(format!(
                "the text model's GGUF is of architecture {text}, not qwen3vl as llama.cpp \
                 writes Qwen3-ASR's"
            ));
        }
        let projector = gguf
            .mmproj()
            .and_then(|f| f.get("clip.audio.projector_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("none");
        if projector != "qwen3a" {
            return Err(format!(
                "no mmproj GGUF with Qwen3-ASR's audio tower (projector qwen3a) among the \
                 files, found {projector}"
            ));
        }
        let names = Box::new(|name: &str| gguf_name(name).map(|n| (n, RowOrder::AsStored)));
        Ok(Self {
            blocks: GgufBlocks::new(gguf, names).with_read_counter(Arc::clone(read)),
            read: Arc::clone(read),
        })
    }

    /// The first failure to read blocks, if there was one.
    pub fn error(&self) -> Option<String> {
        self.blocks.error()
    }

    /// The checkpoint names taken as blocks.
    pub fn taken(&self) -> Vec<String> {
        self.blocks.taken()
    }

    /// Keeps the audio tower's matrices the files hold in `Q8_0` as they are, a
    /// signed byte a value and a half-precision scale for every 32, where the
    /// model would hold them dense, and returns their names. The encoder
    /// unpacks such a weight for each product.
    ///
    /// # Errors
    /// If a matrix cannot be read.
    pub fn take_eight_bit(
        &self,
        encoder: &mut AudioEncoder,
        device: &Device,
    ) -> Result<Vec<String>, String> {
        let gguf = self.blocks.gguf();
        let mut taken = Vec::new();
        for (name, linear) in encoder.linears_mut() {
            let name = format!("{name}.weight");
            let Some(stored) = gguf_name(&name) else {
                continue;
            };
            let eight_bit = |t: &TensorInfo| t.ggml_type == GgmlType::Q8_0;
            if !gguf.tensor(&stored).is_some_and(eight_bit) {
                continue;
            }
            let (info, bytes) = gguf
                .bytes(&stored, RowOrder::AsStored)
                .map_err(|e| format!("reading {stored}: {e}"))?;
            let weight = eight_bit_data(&bytes, &info.shape)?;
            // As the store hands a column-major layer its weight: the file's
            // rows, held transposed.
            linear.weight = Param::initialized(
                ParamId::new(),
                Tensor::<2>::from_data(weight, device).transpose(),
            );
            taken.push(name);
        }
        Ok(taken)
    }

    /// Every tensor the model takes dense, under the checkpoint's name and
    /// shape, to be dequantized into `dtype` as it is applied: all of the
    /// files' tensors but those in `taken`, the ignored ones, and those of
    /// `skip`, which are only counted as read.
    ///
    /// # Errors
    /// If the files hold a tensor this port has no name for.
    pub fn dense_tensors(
        self: &Arc<Self>,
        dtype: DType,
        skip: &[&str],
    ) -> Result<Vec<StoreTensor>, String> {
        let taken = self.taken();
        let gguf = self.blocks.gguf();
        let mut tensors = Vec::new();
        for name in gguf.names() {
            if ignored(name) {
                continue;
            }
            let checkpoint = checkpoint_name(name)
                .ok_or_else(|| format!("the GGUF tensor {name} belongs to no parameter"))?;
            let info = gguf.tensor(name).expect("listed");
            if skip.contains(&checkpoint.as_str()) {
                let (values, bytes) = info.ggml_type.block().unwrap_or((1, 0));
                self.read
                    .fetch_add((info.elements() / values * bytes) as u64, Ordering::Relaxed);
                continue;
            }
            if taken.contains(&checkpoint) {
                continue;
            }
            // A bias is a vector, whatever trailing dimensions llama.cpp gave it.
            let shape = if checkpoint
                .rsplit_once('.')
                .is_some_and(|(_, s)| s == "bias")
            {
                vec![info.elements()]
            } else {
                info.shape.clone()
            };
            let dtype = match dtype {
                DType::F16 | DType::BF16 => dtype,
                _ => DType::F32,
            };
            let source = Arc::clone(self);
            let (key, data_shape) = (checkpoint.clone(), shape.clone());
            tensors.push(StoreTensor::from(bridge::deferred(
                checkpoint,
                dtype,
                Shape::from(shape),
                None,
                move || {
                    let fail =
                        |e: std::io::Error| PackError::IoError(format!("reading {key}: {e}"));
                    Ok(match dtype {
                        DType::F16 => {
                            data::<f16>(&source.blocks, &key, &data_shape).map_err(fail)?
                        }
                        DType::BF16 => {
                            data::<bf16>(&source.blocks, &key, &data_shape).map_err(fail)?
                        }
                        _ => data::<f32>(&source.blocks, &key, &data_shape).map_err(fail)?,
                    })
                },
            )));
        }
        Ok(tensors)
    }
}

/// The `Q8_0` blocks `bytes` of a matrix of `shape` as Burn's quantized data:
/// the same bytes and scales, the bytes first and then the scales, where the
/// file alternates them.
fn eight_bit_data(bytes: &[u8], shape: &[usize]) -> Result<TensorData, String> {
    let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
        .with_levels([BlockScale::per_block([32], ScaleDtype::F16)]);
    let blocks = bytes.as_chunks::<34>().0;
    let mut values = Vec::with_capacity(blocks.len() * 32);
    let mut scales = Vec::with_capacity(blocks.len() * 2);
    for block in blocks {
        scales.extend_from_slice(&block[..2]);
        values.extend_from_slice(&block[2..]);
    }
    TensorData::from_quantized_parts(
        Bytes::from_bytes_vec(values),
        &scales,
        None,
        shape.to_vec(),
        scheme,
    )
    .map_err(|e| format!("8-bit blocks of {shape:?}: {e}"))
}

/// The checkpoint's tensor `name`, dequantized into `E`, as `shape`.
fn data<E: Dense + burn::tensor::Element>(
    blocks: &GgufBlocks,
    name: &str,
    shape: &[usize],
) -> std::io::Result<TensorData> {
    let (_, values) = blocks.dense::<E>(name)?;
    Ok(TensorData::new(values, shape.to_vec()))
}

impl BlockSource for GgufSource {
    fn blocks(&self, name: &str, rows: usize, cols: usize) -> Option<(BlockKind, TensorData)> {
        let (kind, words) = self.blocks.blocks(name, rows, cols)?;
        let len = words.len();
        Some((kind, TensorData::new(words, [len])))
    }

    fn kind(&self, name: &str, _cols: usize) -> Option<BlockKind> {
        self.blocks.kind(name)
    }
}

/// The adapters a GGUF's dense tensors pass through on their way into
/// `model`: the checkpoint's layout for `device`, then the compute type.
pub fn adapter(device: &Device, dtype: DType) -> Box<dyn ModuleAdapter> {
    Box::new(crate::qwen3::CheckpointAdapter::for_device(device).chain(FloatCastAdapter::to(dtype)))
}

/// Applies `tensors` to `model` under the remapped names; see
/// [`super::model`].
pub fn apply<M: ModuleSnapshot>(
    model: &mut M,
    tensors: Vec<StoreTensor>,
    remapper: &burn_store::KeyRemapper,
    adapter: Box<dyn ModuleAdapter>,
) -> burn_store::ApplyResult {
    let (tensors, _) = remapper.remap(tensors);
    model.apply(tensors, None, Some(adapter), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 8-bit matrix the audio tower keeps is the file's: its bytes and
    /// scales, and on a GPU, whose kernels read them, its values.
    #[test]
    fn eight_bit_blocks_keep_the_files_values() {
        let (rows, cols) = (3, 64);
        let bytes: Vec<u8> = (0..rows * cols / 32)
            .flat_map(|block| {
                #[allow(clippy::cast_precision_loss)]
                let scale = f16::from_f32(0.01 + block as f32 * 0.003).to_le_bytes();
                #[allow(clippy::cast_possible_truncation)]
                scale
                    .into_iter()
                    .chain((0..32).map(move |i| (block * 37 + i * 11) as u8))
            })
            .collect();
        let data = eight_bit_data(&bytes, &[rows, cols]).unwrap();
        assert_eq!(data.shape().as_slice(), [rows, cols]);
        for (block, values) in bytes.chunks(34).zip(data.bytes().chunks(32)) {
            assert_eq!(values, &block[2..]);
        }
        let device = crate::qwen3::test_device();
        if !burn_kquant::available(&device) {
            return;
        }
        let mut want = vec![0f32; rows * cols];
        burn_kquant::gguf::dequantize(GgmlType::Q8_0, &bytes, &mut want);
        let got = Tensor::<2>::from_data(data, &device).dequantize();
        let got = got
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} {w}");
        }
    }

    #[test]
    fn every_checkpoint_name_maps_there_and_back() {
        let names = [
            "thinker.model.embed_tokens.weight",
            "thinker.lm_head.weight",
            "thinker.model.norm.weight",
            "thinker.model.layers.27.input_layernorm.weight",
            "thinker.model.layers.3.self_attn.q_norm.weight",
            "thinker.model.layers.0.mlp.down_proj.weight",
            "thinker.audio_tower.conv2d1.bias",
            "thinker.audio_tower.conv_out.weight",
            "thinker.audio_tower.ln_post.weight",
            "thinker.audio_tower.proj2.bias",
            "thinker.audio_tower.layers.23.self_attn.out_proj.weight",
            "thinker.audio_tower.layers.0.final_layer_norm.bias",
            "thinker.audio_tower.layers.5.fc1.weight",
        ];
        for name in names {
            let gguf = gguf_name(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(checkpoint_name(&gguf).as_deref(), Some(name), "{gguf}");
        }
        assert_eq!(
            gguf_name("thinker.model.layers.2.mlp.up_proj.weight").unwrap(),
            "blk.2.ffn_up.weight"
        );
        assert_eq!(
            gguf_name("thinker.audio_tower.layers.4.fc2.bias").unwrap(),
            "a.blk.4.ffn_down.bias"
        );
        assert_eq!(
            gguf_name("thinker.audio_tower.conv2d3.weight").unwrap(),
            "a.conv2d.3.weight"
        );
        assert!(checkpoint_name("a.position_embd.weight").is_none());
    }
}
