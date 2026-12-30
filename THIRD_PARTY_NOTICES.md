# Third-party notices

`rllm` is published under the [MIT license](LICENSE). Some of its files follow the code of other projects closely enough that their licenses apply to those parts too. This page names them. The full license texts are in [`licenses`](licenses).

## Code that follows other projects

| File | Follows | License |
| --- | --- | --- |
| `crates/rllm-text/src/chat.rs`, `crates/rllm-text/src/tokenizer.rs` | `encoding_qwen4.py` and `tokenization_qwen4.py` of the Qwen4-35B-A3B-FP8 checkpoint, by the Qwen team | [Apache-2.0](licenses/Apache-2.0.txt) |
| `crates/rllm-server/src/parser/qwen4.rs` | The `qwen4` parser and `tool_parsers/utils.py` of vLLM, by the vLLM contributors | [Apache-2.0](licenses/Apache-2.0.txt) |
| `crates/rllm-server/src/anthropic/convert.rs`, `crates/rllm-server/src/openai/logprobs.rs`, `crates/rllm-server/src/openai/responses/input.rs` | The request and answer code of the vLLM server | [Apache-2.0](licenses/Apache-2.0.txt) |
| `crates/rllm-text/src/scores.rs` | `penalties.py`, `logprob.py` and `sampler.py` of vLLM | [Apache-2.0](licenses/Apache-2.0.txt) |
| `crates/rllm-runtime/src/vision/tables.rs`, `smart_resize` in `crates/rllm-image/src/resize.rs` | Transformers, by the Hugging Face team | [Apache-2.0](licenses/Apache-2.0.txt) |
| The resize in `crates/rllm-image/src/resize.rs` | `UpSampleKernel.cpp` of PyTorch | [BSD-3-Clause](licenses/PyTorch.txt) |
| `crates/rllm-image/src/vp8l.rs` | `vp8l_dec.c` of libwebp, by Google | [BSD-3-Clause](licenses/libwebp-COPYING.txt), [patent grant](licenses/libwebp-PATENTS.txt) |
| `tools/api/responses_check.py` | `core/src/client.rs` and `codex-api/src/sse/responses.rs` of the Codex CLI, by OpenAI | [Apache-2.0](licenses/Apache-2.0.txt) |
| `gif.rs`, `png.rs`, `exif.rs` and the marker reading of `jpeg.rs`, in `crates/rllm-image/src` | `GifImagePlugin.py`, `GifDecode.c`, `PngImagePlugin.py`, `JpegImagePlugin.py`, `TiffImagePlugin.py` and `Image.py` of Pillow | [MIT-CMU](licenses/Pillow.txt) |

The tests also hold data of the Qwen checkpoint, under [Apache-2.0](licenses/Apache-2.0.txt): its configuration in `crates/rllm-checkpoint/tests/qwen4-35b-a3b.config.json`, and prompts rendered in its chat format in `crates/rllm-text/tests/data/template_golden.json`.

Apart from small tables of constants, these files are not copies. They were written in Rust for `rllm`, with changes to structure, limits and error handling. Some error messages of the server repeat those of vLLM and Transformers on purpose, so that clients see what they are used to.

## Libraries with C code

These are built from source and linked into the server:

| Library | Through | License |
| --- | --- | --- |
| libwebp | `libwebp-sys` 0.14.5 (MIT) | [BSD-3-Clause](licenses/libwebp-COPYING.txt), [patent grant](licenses/libwebp-PATENTS.txt) |
| mozjpeg | `mozjpeg-sys` 2.2.3 | [IJG and BSD-3-Clause](licenses/mozjpeg.txt). Its SIMD code, under Zlib, is not built |

This software is based in part on the work of the Independent JPEG Group.

## Rust crates

The direct dependencies are under MIT, or under MIT or Apache-2.0, except for `libloading` (ISC) and `miniz_oxide` (MIT, Zlib or Apache-2.0). `Cargo.lock` lists every crate and version, and each crate carries its own license.

## Not part of this repository

- **The model.** Qwen4-35B-A3B-FP8 is published by the Qwen team under its own license. Read it before you use the weights.
- **CUDA.** The CUDA libraries belong to NVIDIA. An image built with [`Dockerfile.runtime`](tools/target/Dockerfile.runtime) contains some of them, so read NVIDIA's terms before you pass such an image on.

If something of yours is missing here or credited wrongly, please open an issue.
