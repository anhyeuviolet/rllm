# 服务端说明

[← README](../../README.zh-CN.md) · [English](../en/server.md) · [Tiếng Việt](../vi/server.md) · **简体中文** · [日本語](../ja/server.md)

`rllm-server` 的设计目标是无缝替换现有的 vLLM 服务，让客户端无感切换。在两者可能存在差异的地方，`rllm` 要么对齐 vLLM 的行为，要么直接返回 400 错误并明确指出问题字段。和 vLLM 一样，请求中的未知字段会被忽略，并计入监控指标。

## HTTP 接口

| 路径 | 说明 |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI 对话补全接口 |
| `POST /v1/completions` | OpenAI 文本补全接口 |
| `POST /v1/responses` | OpenAI Responses 接口；服务端不保存任何状态 |
| `POST /v1/messages` | Anthropic Messages 接口 |
| `POST /v1/messages/count_tokens` | 仅统计请求的 token 数，不执行推理 |
| `POST /tokenize` | 返回文本或对话对应的 token ID |
| `GET /v1/models` | 返回当前托管的单个模型信息 |
| `GET /health` | 就绪时返回 200，加载中或卡死时返回 503 |
| `GET /metrics` | Prometheus 指标：包含部分 vLLM 指标名，以及以 `rllm:` 开头的自有指标 |

如果设置了环境变量 `NINFER_KEY`，客户端必须在请求头中携带 `Authorization: Bearer KEY` 或 `x-api-key: KEY`。未设置该变量时，服务器只允许监听本机回环地址。`/health` 和 `/metrics` 在任何情况下都不需要鉴权。

### 支持的请求特性

| 特性 | 说明 |
| --- | --- |
| 流式输出 | 四个生成接口均支持 |
| 思考模式 | 默认开启。`reasoning_effort` 接受模型支持的四个档位：`none`、`low`、`high` 和 `xhigh`；传入 `medium` 会返回 400。`thinking_token_budget`（在 `/v1/messages` 上为 `budget_tokens`）用于限制思考 token 数量 |
| 工具调用 | 支持 `auto`、`none`、`required`，以及指定单个工具名 |
| JSON 输出 | 支持 `json_object` 和 `json_schema`（`/v1/messages` 除外）。如果 Schema 中包含不支持的特性，会返回 400 并指明该特性 |
| 采样参数 | `temperature`、`top_p`、`top_k`、`min_p`、`seed`、`presence_penalty`、`frequency_penalty`、`repetition_penalty`、`stop`（最多 4 个字符串） |
| `logprobs` | 每个 token 最多返回 20 个候选 |
| `n` | 最高不超过服务端配置的会话数 |
| 图像输入 | 支持 PNG、JPEG、WebP 和 GIF（仅取第一帧），需以 Data URL 传入，单次请求最多 8 张。不支持拉取远程 URL |

**JSON 输出与工具同时使用。** 模型先自由书写，直到调用工具或准备结束回答。若调用工具，这些文字作为调用之前的内容返回；若准备结束回答，这些文字作为思考内容返回（`reasoning_effort` 为 `none` 时也是如此），随后服务器向模型展示 Schema，由模型写出 JSON。这些文字和 Schema 计入思考 token，因此也计入 `max_tokens`；`thinking_token_budget` 和 `stop` 对它们不起作用。超过 1,000 个 token 或超过 `max_tokens` 四分之一的 Schema 仍会约束回答的格式，但不会展示给模型。

默认采样参数：temperature 1.0、`top_p` 0.95、`top_k` 20、`min_p` 0.05。

**不支持：** `echo`、`best_of`、单次请求传入多条提示词、视频、LoRA、Embedding。

如果对话或 Responses 请求没有限制输出长度，模型可能会用满剩余的全部上下文，`rllm` 也会据此一次性预留全部 KV 缓存显存。如果你的客户端习惯不传输出上限，请务必配置 `--max-tokens`，否则多个请求只能互相排队等待。

## 重要参数

运行 `rllm-server --help` 获取完整、最新的参数列表。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--listen ADDRESS` | `127.0.0.1:8082` | 监听非本机地址时必须设置 `NINFER_KEY` |
| `--model NAME` | `qwen4-35b-a3b` | 客户端请求时使用的模型名称 |
| `--sessions N` | 4 | 最大并发运行请求数 |
| `--queue N` | 64 | 最大排队请求数，超出后直接返回 429 |
| `--context N` | 262144 | 单次请求（提示词加回复）的最大长度，上限 1048576 |
| `--kv-format NAME` | `fp8` | `bf16` 显存占用翻倍；`fp4` 和 `fp4b` 占用为 0.58 倍，但精度误差更大 |
| `--kv-pages N` | 所有会话的完整上下文，或显存可容纳的数量 | 所有会话共享的 2 MiB KV 缓存页数量 |
| `--mtp` | 关闭 | 开启草稿 token 预测，输出结果保持一致 |
| `--prefix-cache-gib N` | 16 | 前缀缓存可用的主机内存上限 |
| `--read-order NAME` | `between` | 允许短提示词排到队列中长得多的提示词之前，也允许在一条长得多的提示词读取途中，于两个分块之间读取短提示词；`short` 只允许越过排队中的提示词；`arrival` 表示严格按到达顺序处理。其他提示词合计让一条长提示词多等的量约为其自身分块数的四分之一，最多约 16 个分块（每块 2,048 token）；`--between-answer-tokens` 的轮次另外计算，不包含在此上限内 |
| `--between-answer-tokens N` | 256 | 配合 `--read-order between` 使用：短提示词在一条较长提示词的两个分块之间读取后，其回答的前 N 个 token 也会先于后续分块生成，而不是每个分块只生成一轮。较长的提示词合计最多等待 128 个这样的轮次，不足 64 个分块时更少：按每轮 17 ms 计算，128 轮约为 2.2 s，多个回答同时生成时会更久。其他正在生成的请求也要等待这些轮次，它们的下一批 token 在此之后才会生成。另一条短提示词正在穿插读取时，不会安排这样的轮次。`0` 表示关闭 |
| `--drain SECONDS` | 30 | 停机时等待运行中请求完成的最长时间 |

如果连续三条提示词在另一条提示词的两个分块之间读取时失败，服务器会改为按 `--read-order short` 运行，直到重启：日志中会写明此事，`/metrics` 中的 `rllm:read_between_enabled` 也会从 1 变为 0，`rllm:between_answer_tokens` 变为 0。

单个请求可以通过携带请求头 `x-rllm-mtp: off` 临时关闭草稿预测，方便做效果对比。

### 参考服务的启动配置

```text
--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 --prefix-cache-gib 13
```

在 48 GB 显卡上，这组配置在放下模型权重和 MTP 层之后，还能以 FP8 格式容纳 786,432 个 token 的 KV 缓存，正好等于 3 个 262,144 token 的完整上下文。

### 百万级上下文

使用 `--context 1048576 --kv-format fp4b` 可以在 48 GB 显卡上为单个会话提供约 100 万 token 的上下文。这种 KV 缓存格式需要配套的专用自检文件（见[快速上手](getting-started.md)），并且应当设置 `--max-tokens`。该模式目前属于实验性功能，我们自己的日常服务并未开启：4-bit KV 缓存的误差比 FP8 更大，而且在读取百万级提示词期间，后到的短请求可能需要等待超过一分钟。默认的 `--read-order between` 只能照顾最先到的几条：大约八条 3K token 的提示词就会用完 16 个分块。之后的请求要等长提示词读完，需要超过 16 个分块或没有空余容量的请求也是如此。

## 日常运维

- **优雅停机。** 发送 `TERM` 信号后，服务器会最多等待 `--drain` 秒，让正在执行的请求跑完。
- **副卡故障。** 文本生成会继续在主卡上运行；图像请求在副卡恢复前会返回 503。
- **过载保护。** 队列排满时，新请求会收到 429 状态码以及 `Retry-After` 响应头。
- **隐私保护。** 日志对每个请求只记录一两行统计计数和耗时，绝不记录客户端发送的文本内容。
- **公网暴露。** 服务本身不支持 TLS，仅靠单一共享密钥鉴权，且 `/health` 和 `/metrics` 无鉴权保护。对外开放前，务必在前面加一层反向代理。

`/metrics` 中值得重点关注的指标：`vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc` 和 `rllm:mtp_faults_total`。`rllm:prompts_read_ahead_total` 统计越过排队提示词的提示词数量，`rllm:prompts_read_between_total` 统计在另一条提示词的两个分块之间读取的提示词数量，`rllm:prompt_held_up_seconds_max` 则是单条提示词因此被耽搁的最长时间。`rllm:between_answer_rounds_total` 统计穿插读取的提示词的回答先于下一个分块生成的轮次数，`rllm:between_answer_tokens` 是当前生效的 `--between-answer-tokens` 的 `N` 值。
