# 快速上手

[← README](../../README.zh-CN.md) · [English](../en/getting-started.md) · [Tiếng Việt](../vi/getting-started.md) · **简体中文** · [日本語](../ja/getting-started.md)

本文带你从克隆仓库一路走到服务跑起来。默认假设你使用 Linux，且有一张装得下完整模型的 NVIDIA 显卡。

## 环境要求

- **主卡：** 模型权重约占 36 GiB，另外还需要为 KV 缓存和工作显存留出空间。目前完整模型仅在 RTX PRO 5000 Blackwell（48 GB）上跑过。
- **副卡：** 可选。我们测试时使用的是 RTX 5070 Ti（16 GB）。
- **主机内存：** 模型的 n-gram 表是一个约 19 GiB 的内存映射文件，必须常驻内存。前缀缓存默认最多再占用 16 GiB（由 `--prefix-cache-gib` 控制）。
- **工具链：** Rust 1.88 或更高版本、C 编译器，以及 CUDA Toolkit 12.8 或更高版本（我们实际运行 13.0）。CUDA 库在程序运行时动态加载，核函数则在首次启动时通过 NVRTC 编译。构建程序本身不需要 CUDA。
- **检查点：** 从 Hugging Face 下载 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的全部文件，版本号见下文。约占 60 GB 磁盘空间。

在 Windows 上可以正常开发和跑测试，有一张小显存 NVIDIA 卡甚至没有显卡都行，其中显卡测试在 Windows 上只查找 CUDA Toolkit 13.0 的库；但尚未在 Windows 上部署过完整模型服务。

## 1. 编译构建

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint
```

## 2. 下载检查点并生成清单

`checkpoint-manifest` 会校验检查点文件，并规划每个张量的存放位置。它在 CPU 上运行，每个检查点只需执行一次。

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8
mkdir -p ~/rllm-manifest
target/release/checkpoint-manifest --checkpoint /path/to/Qwen4-35B-A3B-FP8 --out ~/rllm-manifest \
  --text-only --verify-hashes --source tools/target/ref/qwen4-35b-a3b-fp8.source.json
```

`--text-only` 是必选参数；用这份清单（manifest）时，MTP 和图像功能依然可以正常使用。`--verify-hashes` 会读取整个检查点以校验哈希，仓库自带的自检文件只匹配带此参数生成的清单。`--source` 会将每个文件与记录的列表逐一核对，因此换用其他版本可能会报错拒绝。输出目录中不能有之前运行产生的文件。

## 3. 启动服务

```bash
target/release/rllm-server /path/to/Qwen4-35B-A3B-FP8 ~/rllm-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 \
  --self-check tools/target/runtime/self-check.fp8.json
```

上面的 `--kv-pages` 和 `--workspace-mib` 适用于 48 GB 的主卡。换用其他显卡或参数后，如果显存不够，服务会以退出码 10 停止，并在提示中给出能放下的页数。如果不写 `--kv-pages`，服务会在为 `--mtp` 留出空间后，取能放下的最多页数，并把页数写入日志。

服务会监听 `127.0.0.1:8082`，加载模型后自己跑几个问题，并将输出与自检文件逐一比对。自检完成前，`/health` 会返回 503。在参考机器上，整个启动过程大约需要 1 分钟。

常用启动变体：

| 你的需求 | 附加参数 |
| --- | --- |
| 只使用主卡 | `--single-gpu` |
| 手动指定显卡 | `--gpu UUID --front-gpu UUID`，UUID 可通过 `nvidia-smi -L` 查看。如果不加 `--gpu`，默认会选 CUDA 列出的第一张卡，它未必是大卡 |
| 减少会话数或缩短上下文，以节省 KV 缓存显存 | `--sessions 2 --context 131072` |
| 关闭图像编码器 | `--no-vision` |
| 没有副卡但需要图像功能 | `--single-gpu --vision-on-main`，并用 `--kv-pages 3200` 代替 4110（图像编码器会占用主卡约 1.6 GiB 显存） |
| 监听外部网络 | `--listen 0.0.0.0:8082`，同时通过环境变量 `NINFER_KEY` 设置密钥 |

运行 `rllm-server --help` 可以查看全部参数，重要参数的详细说明见[服务端说明](server.md)。

每个自检文件只对应某一个检查点的文件和一种 KV 缓存格式。微调过的检查点，或使用其他 `--kv-format` 时，都需要单独的自检文件：先用 `--write-self-check FILE` 生成，检查其中的文本内容，确认无误后再通过 `--self-check FILE` 使用。微调过的检查点在生成清单时，还需要一份它自己的文件列表：

```bash
python3 tools/target/ref/own_lock.py /path/to/your-checkpoint ~/your-files.json
mkdir -p ~/your-manifest
target/release/checkpoint-manifest --checkpoint /path/to/your-checkpoint --out ~/your-manifest \
  --text-only --verify-hashes --source ~/your-files.json
target/release/rllm-server /path/to/your-checkpoint ~/your-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 --write-self-check ~/your-self-check.json
```

## 4. 发起一次请求

```bash
curl http://127.0.0.1:8082/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

使用 OpenAI Python SDK：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8082/v1", api_key="unused")
answer = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a haiku about VRAM."}],
)
print(answer.choices[0].message.content)
```

## 使用 Docker 部署

仓库自带我们自己使用的镜像构建脚本。第一个镜像包含完整工具链，第二个镜像只装服务端程序。

```bash
export RLLM_SRC=$PWD
tools/target/run.sh build-image                      # 包含 CUDA 工具链和 Rust：rllm-build:cuda13.0
tools/target/run.sh cpu cargo fetch --locked         # 拉取 crate 依赖，存入缓存卷
docker pull ubuntu:24.04
tools/target/rllm-service.sh build                   # 构建服务镜像：tiny-rllm:local

export RLLM_CKPT=/path/to/Qwen4-35B-A3B-FP8 RLLM_MANIFEST=$HOME/rllm-manifest
RLLM_OUT=$RLLM_MANIFEST tools/target/manifest.sh --verify-hashes    # 如果还没有清单，先生成一份
export RLLM_GPU=GPU-... RLLM_PEER_GPU=GPU-...        # RLLM_PEER_GPU 留空表示单卡运行
export RLLM_VISION=on                                # 仅用文本功能时可省略此行
# 单卡使用图像功能：export RLLM_SERVER_FLAGS='--vision-on-main --kv-pages 3200 --min-capacity 1'
tools/target/rllm-service.sh up                      # 监听 18082 端口
tools/target/rllm-service.sh status
tools/target/rllm-service.sh down
```

执行 `up` 时会自动生成一个密钥并保存在 `~/rllm/service/up-key.env`，直到执行 `down` 才失效，客户端请求时必须携带该密钥。如果任意一张显卡上已有其他计算进程在运行，脚本会拒绝启动。

这些脚本原本是为单台参考机器编写的，其中的内存上限、容量和命名等默认值都对应参考机器的配置。在其他机器上使用前，请先阅读 [`rllm-service.sh`](../../tools/target/rllm-service.sh) 的头部注释。

## 没有合适的 GPU 怎么办

```bash
cargo test --locked --workspace                                         # 运行 CPU 测试
cargo run --release -p rllm-server -- /path/to/Qwen4-35B-A3B-FP8 --fake  # 启动返回固定回复的 HTTP 服务
```

`--fake` 模式只会读取检查点里的分词器和配置文件等小文件，不需要下载模型权重。

## 启动失败排查

| 退出码 | 含义 | 排查建议 |
| ---: | --- | --- |
| 10 | 参数或配置有误，或自检文件缺失、与当前检查点或 KV 缓存格式不匹配 | 日志最后一行通常会说明具体原因；传入未知参数时会打印完整帮助信息 |
| 11 | 找不到可用显卡 | 检查显卡驱动、`CUDA_VISIBLE_DEVICES` 以及传入的 UUID |
| 12 | 内存或显存不足，无法加载 | 检查显卡上是否还有其他程序占用，或尝试调小 `--sessions`、缩短 `--context` |
| 13 | 检查点或清单缺失或无效 | 基于当前检查点重新生成清单 |
| 14 | 启动自检输出错误 | 这是真实故障，切勿直接关掉自检了事 |
| 15 | 端口已被占用 | 使用 `--listen` 换一个端口 |
| 1 | 其他任何错误，例如模型在服务过程中出错 | 查看日志的最后几行，然后重新启动 |

如果依然卡住，请提 Issue，并附上服务启动时打印的前几行日志、`nvidia-smi` 的输出，以及去掉密钥后的完整启动命令。
