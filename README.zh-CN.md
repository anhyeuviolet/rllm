<div align="center">

<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="rllm" src="docs/assets/banner-light.svg" width="760">
</picture>
</h1>

**一台工作站，两张不对等的 GPU。所有层都放在大卡上，小卡也有实事可做。**

<a href="LICENSE"><img alt="许可证: MIT" src="https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF%E8%AF%81-MIT-257de0?style=flat-square"></a> <img alt="Rust: 1.88+" src="https://img.shields.io/badge/Rust-1.88%2B-b7410e?style=flat-square&logo=rust&logoColor=white"> <img alt="CUDA: 12.8+" src="https://img.shields.io/badge/CUDA-12.8%2B-5a8f00?style=flat-square&logo=nvidia&logoColor=white"> <img alt="API: OpenAI + Anthropic" src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-6a4ce2?style=flat-square"> <img alt="状态: 实验性" src="https://img.shields.io/badge/%E7%8A%B6%E6%80%81-%E5%AE%9E%E9%AA%8C%E6%80%A7-c26a00?style=flat-square">

[快速上手](docs/zh-CN/getting-started.md) · [服务端说明](docs/zh-CN/server.md) · [架构设计](docs/zh-CN/architecture.md) · [性能测试](docs/zh-CN/performance.md) · [参与贡献](docs/zh-CN/contributing.md)

[English](README.md) · [Tiếng Việt](README.vi.md) · **简体中文** · [日本語](README.ja.md)

</div>

---

`rllm` 是一个用 Rust 和 CUDA 编写的大语言模型推理服务器，面向配备两张不对等 GPU 的单台工作站。它提供 [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的文本与图像推理服务，兼容 OpenAI 和 Anthropic 的 HTTP 接口，编程 Agent 和各类 SDK 无需修改即可直接接入。

大多数推理引擎会把模型均匀切分到多张规格相同的显卡上。如果你把一张 48 GB 显卡和一张 16 GB 显卡搭在一起，它们要么让小卡闲置，要么整体速度被小卡拖慢。`rllm` 的做法是将整个模型放在大卡（主卡）上，把适合小卡（副卡）的活分给它：提前于主卡读取长提示词的前若干层，以及处理图像编码。

> [!IMPORTANT]
> **状态：实验性。** 目前只适配了一个模型、一台参考机器，主要由一位开发者维护。它已经在这台机器上承担日常服务，但换到其他环境难免会遇到各种毛刺。欢迎提出想法、分享其他硬件上的实测数据，或者提交 Pull Request。

## 两张卡如何分工

```mermaid
flowchart LR
    A["你的 Agent 或 SDK"] --> S["HTTP 服务器"]
    S --> M["主卡<br/>全部 40 层、KV 缓存、MTP 草稿"]
    S --> P["副卡<br/>长提示词的前若干层、图像"]
    P --> M
    H["主机内存<br/>n-gram 表、前缀缓存"] <--> M
    classDef main stroke:#257de0,stroke-width:3px
    classDef second stroke:#f47230,stroke-width:3px
    class M main
    class P second
```

## 功能特性

<table>
<tr>
<td width="50%" valign="top">

**🔌 兼容常用 API**<br>支持 `/v1/chat/completions`、`/v1/completions`、`/v1/responses` 和 `/v1/messages`，提供流式输出、工具调用、思考过程、JSON Schema 输出、`logprobs` 和图像输入。

</td>
<td width="50%" valign="top">

**⚡ 利用模型自带的 MTP 层生成草稿 token**<br>每轮最多生成 3 个草稿 token。调节器会根据文本内容和当前负载动态决定草稿深度。无论是否开启，输出结果都逐位一致。

</td>
</tr>
<tr>
<td width="50%" valign="top">

**📚 支持超长上下文**<br>默认单次请求支持 262,144 个 token；在实验性的 4-bit KV 缓存格式下，最高可达 1,048,576 个 token。

</td>
<td width="50%" valign="top">

**👥 支持多会话并发**<br>多个会话共享一个 KV 缓存页池，每页 2 MiB。之前的提示词前缀会缓存在主机内存的前缀缓存中，恢复时逐位一致。

</td>
</tr>
<tr>
<td width="50%" valign="top">

**🛟 副卡掉线也能继续服务**<br>如果副卡发生故障，文本生成仍会在主卡上独立继续。

</td>
<td width="50%" valign="top">

**✅ 启动自检**<br>启动时，服务器会将自身输出与已知正确的基准结果做比对；一旦不一致，就会拒绝提供服务。

</td>
</tr>
</table>

## 性能表现

2026 年 12 月 27 日，在同一台机器上通过 HTTP 与 vLLM 实测对比，双方均开启 MTP：

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-zh-CN-dark.svg">
  <img alt="条形图：六种场景下 rllm 相对于 vLLM 的速度。具体数字见下方表格。" src="docs/assets/speed-zh-CN-light.svg" width="860">
</picture>

</div>

比值大于 1 表示 `rllm` 更快。它并非在所有场景下都领先：多会话长上下文并发时，最慢会话的生成速度仍然不如 vLLM。更多测试场景、环境配置以及落后的原因，请参阅[性能测试](docs/zh-CN/performance.md)。

<details>
<summary><b>以表格查看数据</b></summary>

| 测试场景 | rllm | vLLM | rllm / vLLM |
| --- | ---: | ---: | ---: |
| 编写代码，单会话，tok/s | 264.5 | 216.5 | 1.22 |
| 编写故事，单会话，tok/s | 159.5 | 109.1 | 1.46 |
| 读取约 88K token 的提示词，tok/s | 17,963 | 13,429 | 1.34 |
| 4 个会话各带 86K 提示词，全部完成耗时，秒（越低越好） | 29.6 | 32.3 | 1.09 |
| 4 个编程 Agent 各带 16K 提示词，最慢会话，tok/s | 94.6 | 111.5 | **0.85** |
| 4 个会话各带 86K 提示词，最慢会话，tok/s | 43.2 | 48.5 | **0.89** |

</details>

## 运行要求

| | |
| --- | --- |
| 主卡 | 能装下模型权重（约 36 GiB）和 KV 缓存的 NVIDIA 显卡。已测型号：RTX PRO 5000 Blackwell 48 GB |
| 副卡 | 可选。已测型号：RTX 5070 Ti 16 GB |
| 主机内存 | 参考机器配备 64 GB。仅模型的 n-gram 表就要占用约 19 GiB |
| 软件环境 | Linux、NVIDIA 驱动，以及 Docker 或 Rust 1.88+ 搭配 CUDA Toolkit 12.8+ |
| 模型 | `Qwen/Qwen4-35B-A3B-FP8`。暂不支持其他模型 |

手头没有合适的显卡？CPU 测试在任何机器上都能跑，服务器也提供了 `--fake` 模式，方便在没有 GPU 时调试 HTTP 接口。

## 快速开始

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint

hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8

# 每个检查点只需执行一次：校验文件并规划每个张量的存放位置。会读取整个检查点。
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

Docker 部署、单卡配置以及常见问题排查，请参阅[快速上手](docs/zh-CN/getting-started.md)。

## 文档导航

| | |
| --- | --- |
| [快速上手](docs/zh-CN/getting-started.md) | 编译构建、准备检查点、启动服务 |
| [服务端说明](docs/zh-CN/server.md) | HTTP 接口、启动参数、图像处理、日常运维 |
| [架构设计](docs/zh-CN/architecture.md) | 主副卡分工、KV 缓存与草稿生成的工作原理 |
| [性能测试](docs/zh-CN/performance.md) | 与 vLLM 的对比数据及复现方法 |
| [参与贡献](docs/zh-CN/contributing.md) | 测试方法、开发规范与待解问题 |

以上指南提供四种语言版本。

## 参与讨论

以下是我们最希望探讨的几个问题：

- 如何利用规格较小的副卡来扩展 KV 缓存容量，而不是用来提速。
- 如何降低每轮 13 到 16 行的计算开销，目前 `rllm` 在这个区间还落后于 vLLM。
- 下一步应该支持哪个模型，以及代码中哪些部分需要为此抽象通用化。

有任何疑问、实测数据或想法，欢迎直接提 Issue。提交代码的具体流程见[参与贡献](docs/zh-CN/contributing.md)。

## 许可证

采用 [MIT](LICENSE) 许可证。`rllm` 所依赖的第三方作品声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型权重不包含在本仓库内，需遵循其各自的许可证。
