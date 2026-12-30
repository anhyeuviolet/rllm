# rllm

**English** · [Tiếng Việt](README.vi.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

`rllm` is an LLM inference server written in Rust and CUDA for a single workstation with two unequal GPUs. It serves [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), text and images, behind the OpenAI and Anthropic HTTP interfaces, so coding agents and SDKs work without changes.

Most runtimes split a model evenly across equal cards. If you pair a 48 GB card with a 16 GB one, they either leave the smaller card idle or slow down to its pace. `rllm` keeps the whole model on the larger card, the main card, and gives the second card work that suits it: reading the first layers of long prompts ahead of the main card, and encoding images.

> **Status: experimental.** One model, one reference machine, one main developer so far. It runs a daily service there, but expect rough edges anywhere else. Ideas, measurements on other hardware and pull requests are all welcome.

## What it does

- **Speaks the common APIs.** `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/messages`, with streaming, tool calls, reasoning, JSON schema output, `logprobs` and images.
- **Drafts tokens with the model's own MTP layer.** Up to three per round. A governor chooses the draft depth from the text and load. Answers are bit-identical whether it is on or off.
- **Holds long contexts.** 262,144 tokens per request by default, and up to 1,048,576 in an experimental 4-bit KV cache format.
- **Runs several sessions at once.** They share a pool of 2 MiB KV cache pages. Earlier prompt prefixes are kept in the prefix cache in host memory and restored bit for bit.
- **Survives losing the second card.** If the second card fails, text generation continues on the main card alone.
- **Checks itself.** At startup, the server compares its own answers with known-good ones and does not serve if they differ.

## How fast is it

Against vLLM on the same machine, over HTTP, both with MTP on, 27 December 2026:

| Case | rllm | vLLM | rllm / vLLM |
| --- | ---: | ---: | ---: |
| Writing code, one session, tok/s | 264.5 | 216.5 | 1.22 |
| Writing a story, one session, tok/s | 159.5 | 109.1 | 1.46 |
| Reading a prompt of about 88K tokens, tok/s | 17,963 | 13,429 | 1.34 |
| Four sessions with 86K prompts, seconds until all are done (lower is better) | 29.6 | 32.3 | 1.09 |
| Four coding agents with 16K prompts, slowest session, tok/s | 94.6 | 111.5 | **0.85** |
| Four sessions with 86K prompts, slowest session, tok/s | 43.2 | 48.5 | **0.89** |

A ratio above 1 means `rllm` is faster. It is not faster everywhere: with several long sessions, its slowest session generates more slowly than vLLM's. More cases, the setup, and the reasons for the losses are in [Performance](docs/en/performance.md).

## What you need

| | |
| --- | --- |
| Main card | An NVIDIA card with room for the model (about 36 GiB) and the KV cache. Tested: RTX PRO 5000 Blackwell 48 GB |
| Second card | Optional. Tested: RTX 5070 Ti 16 GB |
| Host memory | The reference machine has 64 GB. The model's n-gram table alone takes about 19 GiB of it |
| Software | Linux, an NVIDIA driver, and either Docker or Rust 1.88+ with CUDA Toolkit 12.8+ |
| Model | `Qwen/Qwen4-35B-A3B-FP8`. No other model works yet |

No matching card? The CPU tests run anywhere, and the server has a `--fake` mode for working on the HTTP side without a GPU.

## Quick start

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint

hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8

# Once per checkpoint: check it and plan where every tensor goes. Reads all of it.
mkdir -p ~/rllm-manifest
target/release/checkpoint-manifest --checkpoint /path/to/Qwen4-35B-A3B-FP8 --out ~/rllm-manifest \
  --text-only --verify-hashes --source tools/target/ref/qwen4-35b-a3b-fp8.source.json

target/release/rllm-server /path/to/Qwen4-35B-A3B-FP8 ~/rllm-manifest --mtp \
  --self-check tools/target/runtime/self-check.fp8.json
```

```bash
curl http://127.0.0.1:8082/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

[Getting started](docs/en/getting-started.md) covers the Docker setup, single-card setups, and common problems.

## Documentation

| | |
| --- | --- |
| [Getting started](docs/en/getting-started.md) | Build, prepare the checkpoint, start the server |
| [Server](docs/en/server.md) | HTTP interfaces, flags, images, operation |
| [Architecture](docs/en/architecture.md) | How the cards, the KV cache and the drafts work |
| [Performance](docs/en/performance.md) | Measurements against vLLM, and how to repeat them |
| [Contributing](docs/en/contributing.md) | Tests, rules, open questions |

The guides are available in four languages.

## Taking part

These are the questions we would most like to discuss:

- How to use a second, smaller card for KV cache capacity instead of speed.
- How to make rounds of 13 to 16 rows cheaper, where `rllm` still loses to vLLM.
- Which model to support next, and which parts of the code should be generalized for it.

Open an issue with a question, a measurement, or an idea. [Contributing](docs/en/contributing.md) explains how to submit a change.

## License

[MIT](LICENSE). Notices for the work that `rllm` builds on are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository and have a license of their own.
