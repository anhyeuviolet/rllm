# Server

[← README](../../README.md) · **English** · [Tiếng Việt](../vi/server.md) · [简体中文](../zh-CN/server.md) · [日本語](../ja/server.md)

`rllm-server` was written to replace a vLLM service without clients noticing. Where the two could differ, `rllm` follows vLLM or rejects the request with a 400 error naming the field. Unknown fields are ignored, just as in vLLM, and counted in the metrics.

## HTTP interfaces

| Path | What it is |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat |
| `POST /v1/completions` | OpenAI text completion |
| `POST /v1/responses` | OpenAI responses. Nothing is stored on the server |
| `POST /v1/messages` | Anthropic messages |
| `POST /v1/messages/count_tokens` | Count tokens in a request without running it |
| `POST /tokenize` | Token IDs for text or a conversation |
| `GET /v1/models` | The single served model |
| `GET /health` | 200 when ready, 503 while loading or stuck |
| `GET /metrics` | Prometheus metrics: a few vLLM metric names, plus names starting with `rllm:` |

If the environment variable `NINFER_KEY` is set, clients must send it as `Authorization: Bearer KEY` or `x-api-key: KEY`. Without it, the server only listens on the local machine. `/health` and `/metrics` never require the key.

### Supported request features

| Feature | Notes |
| --- | --- |
| Streaming | On all four generation interfaces |
| Reasoning | On by default. `reasoning_effort` accepts `none`, `low`, `high`, and `xhigh`, the levels the model knows; `medium` returns a 400. `thinking_token_budget` (or `budget_tokens` on `/v1/messages`) limits reasoning tokens |
| Tool calls | `auto`, `none`, `required`, or one named tool |
| JSON output | `json_object` and `json_schema`, not on `/v1/messages`. A schema with an unsupported feature returns a 400 error naming it |
| Sampling | `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `stop` (at most 4 strings) |
| `logprobs` | Up to 20 per token |
| `n` | Up to the server's configured number of sessions |
| Images | PNG, JPEG, WebP, and GIF (first frame only) as data URLs, at most 8 per request. Remote URLs are not fetched |

**JSON output together with tools.** The model writes freely until it calls a tool or wants to end its answer. In the first case, its words are returned as content before the call. In the second, they are returned as reasoning, even with `reasoning_effort: none`; the server then shows the model the schema, and the model writes the JSON. Those words and the schema count as reasoning tokens, and so toward `max_tokens`. `thinking_token_budget` and `stop` do not apply to them. A schema of more than 1,000 tokens, or more than a quarter of `max_tokens`, still holds the answer to its form, but is not shown to the model.

Defaults: temperature 1.0, `top_p` 0.95, `top_k` 20, `min_p` 0.05.

**Not supported:** `echo`, `best_of`, multiple prompts in one request, video, LoRA, embeddings.

A chat or responses request that does not limit its output may use the rest of the context, and `rllm` reserves KV cache memory for all of it. If your clients omit this limit, set `--max-tokens`, or those requests will wait for one another.

## Important flags

Run `rllm-server --help` for the complete, up-to-date list.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--listen ADDRESS` | `127.0.0.1:8082` | Binding to another host requires `NINFER_KEY` |
| `--model NAME` | `qwen4-35b-a3b` | Model name clients request |
| `--sessions N` | 4 | Maximum requests running at once |
| `--queue N` | 64 | Maximum queued requests; requests beyond this return 429 |
| `--context N` | 262144 | Longest request, prompt and answer combined. At most 1048576 |
| `--kv-format NAME` | `fp8` | `bf16` uses twice the memory. `fp4` and `fp4b` use 0.58 times as much, with larger errors |
| `--kv-pages N` | full contexts for all sessions, or what fits on the card | Number of 2 MiB KV cache pages shared by all sessions |
| `--mtp` | off | Enable token drafts. Answers stay identical |
| `--prefix-cache-gib N` | 16 | Host memory for the prefix cache |
| `--read-order NAME` | `between` | Lets a short prompt go ahead of much longer queued prompts, and reads it between two chunks of a much longer prompt that is already being read. `short`: only ahead of queued prompts. `arrival`: first come, first served. All together, others can hold a long prompt up by about a quarter of its own chunks, and by about 16 chunks of 2,048 tokens at most; the rounds of `--between-answer-tokens` come on top |
| `--between-answer-tokens N` | 256 | With `--read-order between`: when a short prompt was read between two chunks of a longer one, the first N tokens of its answer go ahead of the next chunks too, instead of one round per chunk. The longer prompt waits for at most 128 such rounds in all, and for fewer if it has less than 64 chunks: at 17 ms a round, 128 rounds are about 2.2 s, and more when several answers draw. Every other request that is generating waits for these rounds too: its next tokens come after them. No such round comes while another short prompt is being read in between. `0` turns this off |
| `--drain SECONDS` | 30 | Time allowed for running requests to finish on shutdown |

If three prompts in a row fail while being read between two chunks of another, the server goes on as with `--read-order short` until it is restarted: it says so in its log, `rllm:read_between_enabled` in `/metrics` goes from 1 to 0, and `rllm:between_answer_tokens` goes to 0.

A single request can disable drafts with the `x-rllm-mtp: off` header. This is useful for comparisons.

### What the reference service uses

```text
--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 --prefix-cache-gib 13
```

On a 48 GB card, this holds 786,432 tokens of KV cache in FP8, exactly three full contexts of 262,144 tokens, alongside the model and the MTP layer.

### One million tokens

`--context 1048576 --kv-format fp4b` serves one session of up to about a million tokens on the 48 GB card. This KV cache format needs its own self-check file (see [Getting started](getting-started.md)), and `--max-tokens` should be set. It is experimental and turned off in our own service: 4-bit KV cache has larger errors than FP8, and while a prompt of this size is being read, a short request may wait for more than a minute. The default `--read-order between` spares only the first few that wait: about eight prompts of 3K tokens, which use up the 16 chunks. Later ones wait until the long prompt is read, and so does any request that needs more than 16 chunks or finds no room.

## Operation

- **Stopping.** Sending `TERM` lets running requests finish for up to `--drain` seconds.
- **Losing the second card.** Text generation continues on the main card. Image requests return 503 until the second card is back.
- **Overload.** When the queue is full, new requests receive a 429 with a `Retry-After` header.
- **Privacy.** Logs record a line or two per request with counts and timings, never the text the client sent.
- **Exposure.** There is no TLS, only one shared key, and `/health` and `/metrics` are unauthenticated. Put a reverse proxy in front of the server before exposing it to others.

Useful metrics to watch in `/metrics`: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, and `rllm:mtp_faults_total`. `rllm:prompts_read_ahead_total` counts the prompts that went ahead of queued ones, `rllm:prompts_read_between_total` those read between two chunks of another, and `rllm:prompt_held_up_seconds_max` is the longest that one prompt was held up by them. `rllm:between_answer_rounds_total` counts the rounds in which the answer to a prompt read in between went ahead of the next chunk, and `rllm:between_answer_tokens` is the `N` of `--between-answer-tokens` in use.
