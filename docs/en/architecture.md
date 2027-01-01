# Architecture

[← README](../../README.md) · **English** · [Tiếng Việt](../vi/architecture.md) · [简体中文](../zh-CN/architecture.md) · [日本語](../ja/architecture.md)

This page describes `rllm` as it runs today.

## The problem

Our reference machine has an RTX PRO 5000 Blackwell (48 GB) and an RTX 5070 Ti (16 GB). Three things make the pair awkward:

1. **Even splits waste the main card.** Tensor parallelism gives both cards the same share, so the second card sets both capacity and pace.
2. **The cards cannot talk directly.** The driver offers no peer-to-peer access between them, so all transfers cross host memory.
3. **The model is uneven too.** Qwen4-35B-A3B has a dense path that every token uses, a mixture of experts where each token uses 8 of 256 experts, and a large n-gram table where each token reads only a few rows.

So `rllm` does not split layers evenly. It places each part of the model where it fits how that part is used.

## Who does what

```mermaid
flowchart LR
    C[Clients] --> S[HTTP server<br/>queue, tokenizer, tool calls]
    S --> E[Engine thread]
    E --> M[Main card<br/>all 40 layers, KV pages, MTP layer]
    E --> P[Second card<br/>first layers of long prompts, image encoder]
    H[Host memory<br/>n-gram table, prefix cache] --> M
    P --> M
```

- **Main card:** all 40 layers with their experts, the KV cache pages for all sessions, and the MTP layer.
- **Second card (optional):** reads the first layers of a long prompt (10 by default) while the main card works on the previous chunk, like a two-stage pipeline. It also holds the image encoder.
- **Host memory:** the n-gram table as a mapped file, and the prefix cache.

If the second card fails, the main card reads prompts alone, and the answers do not change.

## A request, step by step

1. The server validates the request, applies the model's chat format, and tokenizes it.
2. The engine looks up the longest matching prefix in the prefix cache and restores it.
3. It reads the rest of the prompt in chunks. Between chunks, sessions that are already generating take their turn. A much shorter prompt can also be read there, unless `--read-order` says otherwise. The first tokens of its answer then get extra rounds before the next chunk (`--between-answer-tokens`).
4. It then generates in rounds. Every round takes one step for all running sessions together.
5. Tokens return to the server thread, which decodes them into text, reasoning, and tool calls, and streams them to the client.

## Layers and state

Of the 40 layers, 30 are recurrent (Gated DeltaNet) and 10 are sparse attention (QSA). This shapes everything about memory:

- **Recurrent layers** keep a fixed-size state of about 62 MiB per session, regardless of text length. It cannot be rolled back by dropping rows: to undo a step, you need the state from before it.
- **Attention layers** keep keys and values for every token: 10,960 bytes per token across all ten layers in FP8. An index picks the groups of tokens that matter, so a step reads only a small part of them.

## Paged KV cache

KV cache memory is a pool of 2 MiB pages shared by all sessions. Before a session starts, it reserves pages for its maximum possible length, so a running request never fails for lack of memory. A request that does not fit waits.

| Format | Memory | Status |
| --- | --- | --- |
| `bf16` | 2× | Reference for tests |
| `fp8` | 1× | Default |
| `fp4`, `fp4b` | 0.58× | Experimental |

## Prefix cache

Agents send the same long prefix again and again. `rllm` keeps the prompt KV cache in blocks of 2,048 tokens in host memory, together with the recurrent state at a few of the block boundaries. A restored prefix is bit-identical to one that was just read.

## Drafts with the MTP layer

The checkpoint has a multi-token prediction layer, a small extra layer that predicts upcoming tokens. In each round:

1. The MTP layer drafts 0 to 3 tokens for each session.
2. The model runs once over the last token and the drafts, up to 16 rows for all sessions together.
3. For each row, the model samples its own token, just as it would without drafts. A draft is accepted if it matches that token.
4. State and the KV cache advance by the accepted rows only.

Because step 3 uses the model's own sample, a draft can save time but cannot change the answer.

Drafts cost time too, and more so with several sessions. A **governor** weighs the measured round time against how often drafts are accepted, and chooses the draft depth for each session in each round.

## Kernels

Kernels are CUDA C++ compiled at runtime for the installed card. A round is recorded as a CUDA graph for its number of rows and range of context lengths, and then replayed. The 16 most recently used graphs are kept. KV cache and working memory are reserved beforehand, so only recording a new graph takes a few MiB more.

## Crates

| Crate | Role |
| --- | --- |
| `rllm-server` | HTTP interfaces, queue, tool calls, metrics |
| `rllm-runtime` | Model execution on the cards: loading, kernels, sessions, drafts, prefix cache |
| `rllm-text` | Tokenizer, chat format, sampling, grammars. CPU only |
| `rllm-image` | Decodes and prepares images. CPU only |
| `rllm-checkpoint` | Reads and checks the checkpoint, plans tensor placement. CPU only |
| `rllm-pool` | Page pool and placement planner, without CUDA |
| `rllm-cuda` | Memory ownership and device discovery |
| `rllm-bench-step0` | The hardware benchmark the project began with |

## How we know it is right

- Every block of the model is replayed against a reference implementation within fixed tolerances.
- Full answers are compared token by token against committed baselines.
- Changes intended only to improve speed must produce bit-identical tokens.
- Serving builds are also run under a mixed load for 24 hours.
