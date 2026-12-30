# Getting started

[← README](../../README.md) · **English** · [Tiếng Việt](../vi/getting-started.md) · [简体中文](../zh-CN/getting-started.md) · [日本語](../ja/getting-started.md)

This page takes you from a clone to a running server. It assumes Linux and an NVIDIA card that can hold the whole model.

## Requirements

- **Main card:** the weights take about 36 GiB, and the KV cache and working memory add to that. The full model has only been run on an RTX PRO 5000 Blackwell (48 GB).
- **Second card:** optional. We test with an RTX 5070 Ti (16 GB).
- **Host memory:** the model's n-gram table is a mapped file of about 19 GiB that has to stay in memory. The prefix cache takes up to 16 GiB more by default (`--prefix-cache-gib`).
- **Toolchain:** Rust 1.88 or newer, a C compiler, and CUDA Toolkit 12.8 or newer. We run 13.0. The CUDA libraries are loaded when the program runs. Kernels are compiled with NVRTC on first startup. Building needs no CUDA.
- **Checkpoint:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) from Hugging Face, all files, at the revision below. It takes about 60 GB on disk.

Windows is fine for development and running tests, with a small NVIDIA card or none. The tests on a card look for the libraries of CUDA Toolkit 13.0 there. The full model has not been served on Windows.

## 1. Build

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint
```

## 2. Get the checkpoint and make the manifest

`checkpoint-manifest` checks the checkpoint and writes where every tensor goes. It runs on the CPU, and you only need to run it once per checkpoint.

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8
mkdir -p ~/rllm-manifest
target/release/checkpoint-manifest --checkpoint /path/to/Qwen4-35B-A3B-FP8 --out ~/rllm-manifest \
  --text-only --verify-hashes --source tools/target/ref/qwen4-35b-a3b-fp8.source.json
```

`--text-only` is required. MTP and images still work with this manifest. `--verify-hashes` reads the whole checkpoint; the repository's self-check file only matches a manifest built with this flag. `--source` compares every file with a recorded list, so a different revision may be rejected. The output directory must not contain files from an earlier run.

## 3. Start the server

```bash
target/release/rllm-server /path/to/Qwen4-35B-A3B-FP8 ~/rllm-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 \
  --self-check tools/target/runtime/self-check.fp8.json
```

`--kv-pages` and `--workspace-mib` are set for a 48 GB main card. If the memory does not fit, on another card or with other flags, the server stops with exit code 10, and the message names a number of pages that would fit. Without `--kv-pages`, the server takes as many pages as fit beside `--mtp`, and the log says how many.

The server listens on `127.0.0.1:8082`, loads the model, asks itself a few questions, and compares the answers against the self-check file. Until that is done, `/health` returns 503. On the reference machine this takes about a minute.

Useful variations:

| You want | Add |
| --- | --- |
| Use the main card only | `--single-gpu` |
| Choose the cards yourself | `--gpu UUID --front-gpu UUID`, with UUIDs from `nvidia-smi -L`. Without `--gpu`, the main card is the first one CUDA lists, which may not be the larger one |
| Fewer sessions or a shorter context, for less KV cache memory | `--sessions 2 --context 131072` |
| Disable the image encoder | `--no-vision` |
| Images without a second card | `--single-gpu --vision-on-main`, and `--kv-pages 3200` in place of 4110 (the encoder takes about 1.6 GiB of the main card) |
| Listen on the network | `--listen 0.0.0.0:8082`, with a key in the environment variable `NINFER_KEY` |

`rllm-server --help` lists every flag. [Server](server.md) explains the important ones.

A self-check file belongs to the files of one checkpoint and to one KV cache format. A fine-tuned checkpoint, or another `--kv-format`, needs its own file: generate one with `--write-self-check FILE`, inspect the text in it, and only then use it with `--self-check FILE`. A fine-tuned checkpoint also needs a list of its own files for the manifest:

```bash
python3 tools/target/ref/own_lock.py /path/to/your-checkpoint ~/your-files.json
mkdir -p ~/your-manifest
target/release/checkpoint-manifest --checkpoint /path/to/your-checkpoint --out ~/your-manifest \
  --text-only --verify-hashes --source ~/your-files.json
target/release/rllm-server /path/to/your-checkpoint ~/your-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 --write-self-check ~/your-self-check.json
```

## 4. Ask something

```bash
curl http://127.0.0.1:8082/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

With the OpenAI SDK for Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8082/v1", api_key="unused")
answer = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a haiku about VRAM."}],
)
print(answer.choices[0].message.content)
```

## With Docker

The repository includes the Dockerfiles of the images we use ourselves. The first image holds the toolchain; the second holds only the server.

```bash
export RLLM_SRC=$PWD
tools/target/run.sh build-image                      # CUDA toolkit and Rust: rllm-build:cuda13.0
tools/target/run.sh cpu cargo fetch --locked         # fills the volume of crates
docker pull ubuntu:24.04
tools/target/rllm-service.sh build                   # the server: tiny-rllm:local

export RLLM_CKPT=/path/to/Qwen4-35B-A3B-FP8 RLLM_MANIFEST=$HOME/rllm-manifest
RLLM_OUT=$RLLM_MANIFEST tools/target/manifest.sh --verify-hashes    # if you have none yet
export RLLM_GPU=GPU-... RLLM_PEER_GPU=GPU-...        # an empty RLLM_PEER_GPU: one card
export RLLM_VISION=on                                # leave out for text only
# images with one card: export RLLM_SERVER_FLAGS='--vision-on-main --kv-pages 3200 --min-capacity 1'
tools/target/rllm-service.sh up                      # port 18082
tools/target/rllm-service.sh status
tools/target/rllm-service.sh down
```

`up` generates a key and stores it in `~/rllm/service/up-key.env` until you run `down`. Clients have to send it. It refuses to start while another process is computing on either card.

These scripts were written for one machine. Their defaults, such as memory limits, sizes, and names, match the reference machine. Read the header of [`rllm-service.sh`](../../tools/target/rllm-service.sh) before using it elsewhere.

## Without a suitable GPU

```bash
cargo test --locked --workspace                                         # CPU tests
cargo run --release -p rllm-server -- /path/to/Qwen4-35B-A3B-FP8 --fake  # the HTTP side with a fixed answer
```

`--fake` reads only the small files of the checkpoint, such as the tokenizer and the configuration. You do not need the weights for it.

## When it does not start

| Exit code | Meaning | What to try |
| ---: | --- | --- |
| 10 | Wrong flags or settings, or a self-check file that is missing or built for another checkpoint or KV cache format | The last line usually says what is wrong. An unknown flag prints the full help text |
| 11 | No usable card | Check the driver, `CUDA_VISIBLE_DEVICES`, and the UUIDs |
| 12 | Not enough memory to load | Check if another program is on the card, or try fewer `--sessions` or a shorter `--context` |
| 13 | Checkpoint or manifest missing or invalid | Rebuild the manifest from this checkpoint |
| 14 | Wrong answer in the self-check | A real fault. Do not just switch the check off |
| 15 | Port in use | Use `--listen` to pick another port |
| 1 | Anything else, such as a model that broke while serving | Read the last lines of the log, then start it again |

If you are stuck, open an issue with the first lines the server printed, the output of `nvidia-smi`, and your command without the key.
