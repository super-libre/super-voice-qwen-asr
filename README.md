# Super Voice — Qwen ASR backend

[![coverage](https://img.shields.io/endpoint?url=https://super-libre.github.io/super-voice-qwen-asr/coverage.json)](https://super-libre.github.io/super-voice-qwen-asr/)

Qwen's [Qwen3-ASR](https://huggingface.co/Qwen) speech recognition models as a
subprocess backend for [Super Voice](https://github.com/jorge-menjivar/super-voice).
Thirty languages, detected or named, on Linux and macOS, on the CPU or on any
GPU that CUDA, ROCm, Vulkan or Metal can drive. It hears your dictation
context: the vocabulary and prompt you set in Super Voice steer what it writes.

## What it is

The Super Voice daemon does not compile model inference in-tree. It discovers
backends on disk and drives each one over a `/v1` HTTP contract on a Unix
socket. This is one such backend: a single Rust binary that runs the models
through [Burn](https://github.com/tracel-ai/burn) and answers
`POST /v1/transcribe`.

## Weights

The daemon downloads each model's weights as llama.cpp GGUF files, pinned in
`backend.toml`: the text decoder quantized to Q4_K_M with an importance matrix
(mradermacher's), and the audio tower in BF16 (ggml-org's `mmproj`). The
configuration and tokenizer files come from Qwen's repositories. On a GPU the
decoder's Q4_K and Q6_K blocks stay on the device as the file stores them. The
CPU build dequantizes them as it reads them and computes in f32.

| model | download |
|---|---|
| `qwen3-asr-0.6b` | 0.86 GB |
| `qwen3-asr-1.7b` | 1.92 GB |

A model directory without `*.gguf` files is read from Qwen's safetensors
instead (`model.safetensors`, or the shards its index names), and quantized to
Q4_K_M as it loads.

## Environment variables

The backend reads these at load, for testing and comparison. Set them in the
backend's environment; leave them unset for the defaults.

| variable | values | effect |
|---|---|---|
| `QWEN_ASR_GGUF` | comma-separated paths | Loads these GGUF files (a Q4_K_M text model and its `mmproj`) instead of the model directory's weights. |
| `QWEN_ASR_WEIGHTS` | `blocks` (default), `dense`, a mix (`q4km`, `q4km+`, `q4k`, `q6k`), or `decoder=…,head=…` | On a GPU: `dense` dequantizes every weight into the compute type. A mix, or parts, sets how a safetensors checkpoint is quantized at load; GGUF files keep the file's own placement. The CPU build always runs dense. |
| `QWEN_ASR_PREFILL` | `matmul` (default), `unpack` | How the prompt runs through the decoder's blocks. `matmul` multiplies by the blocks directly; `unpack` first unpacks each projection into a dense matrix, the method used before. |
| `QWEN_ASR_MEMORY_REPORT` | set or not | Logs what the GPU memory pools hold, pool by pool, at a few points of a load and when a request makes them grow. |

Word scores carry a `scorer` id that names the weights they came from:
`gguf-q4km.token_min` from GGUF files (dense or not, they hold the file's
Q4_K_M values), and from safetensors `q4km.token_min` for blocks made at load,
or the compute type (for example `f16.token_min`) when every weight is dense.

## License

GPL-3.0-only. See `LICENSE`, and `NOTICE` for the third-party work this
derives from and the Apache-2.0 weights the daemon fetches at runtime.
