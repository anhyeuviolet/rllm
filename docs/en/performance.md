# Performance

[← README](../../README.md) · **English** · [Tiếng Việt](../vi/performance.md) · [简体中文](../zh-CN/performance.md) · [日本語](../ja/performance.md)

These numbers come from one machine and one model. Read them as "what we saw", not as a general ranking of the two servers.

## Setup

| | |
| --- | --- |
| Date | 27 December 2026 |
| Cards | RTX PRO 5000 Blackwell 48 GB (main card) and RTX 5070 Ti 16 GB (second card). vLLM uses the main card only |
| Model | Qwen4-35B-A3B in FP8, the same checkpoint for both |
| rllm | KV cache in FP8, MTP drafts of 0 to 3 tokens |
| vLLM | Image `vllm/vllm-openai:qwen4`, KV cache in NVFP4 (4-bit), MTP drafts of 3 tokens |
| Sampling | Temperature 1.0, `top_p` 0.95, `top_k` 20, `min_p` 0.05 |
| Method | Both over HTTP, in one run, in the order rllm, vLLM, vLLM, rllm, with a second build of rllm in between that is not shown here. Medians |

The KV cache formats differ because each server ran with its usual service settings. FP8 is more accurate and uses more memory.

A result counts as a win or a loss only if the difference is larger than the noise between runs. Otherwise it is "not decided". A large difference can be undecided too, when the runs of one server differ that much among themselves.

## One session

| Case | Measure | rllm | vLLM | Ratio | Result |
| --- | --- | ---: | ---: | ---: | --- |
| Code | tok/s generated | 264.5 | 216.5 | 1.22 | win |
| Explanation | tok/s generated | 216.3 | 163.2 | 1.33 | win |
| Story | tok/s generated | 159.5 | 109.1 | 1.46 | win |
| Prompt of 88K tokens | tok/s read | 17,963 | 13,429 | 1.34 | win |
| Prompt of 220K tokens | tok/s read | 17,135 | 12,961 | 1.32 | win |
| Prompt of 255K tokens | tok/s read | 16,979 | 12,830 | 1.32 | win |
| Agent edits a file, 16K prompt | tok/s generated | 255.3 | 256.9 | 0.99 | not decided |
| Agent edits a file, 64K prompt | tok/s generated | 292.3 | 237.5 | 1.23 | win |
| Agent edits a file, 64K prompt | seconds to the first token | 3.59 | 5.01 | 1.40 | win |

Ratios are oriented so that values above 1 mean `rllm` is better, including where fewer seconds is better.

Generation speeds after the three long prompts, and most other single-session agent cases, were not decided and are omitted here.

## Several sessions at once

"Slowest" is the generation speed of the slowest session. "All done" is the time until every session has generated its 1,000 tokens.

| Case | Slowest, tok/s: rllm / vLLM | Ratio | Result | All done, s: rllm / vLLM | Ratio | Result |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| 86K prompts, 2 sessions | 85.2 / 94.7 | 0.90 | **loss** | 17.19 / 19.57 | 1.14 | win |
| 86K prompts, 3 sessions | 57.5 / 64.9 | 0.89 | **loss** | 23.6 / 26.2 | 1.11 | win |
| 86K prompts, 4 sessions | 43.2 / 48.5 | 0.89 | **loss** | 29.6 / 32.3 | 1.09 | win |
| Agents, 16K prompts, 2 sessions | 164.4 / 169.5 | 0.97 | not decided | 7.75 / 8.27 | 1.07 | not decided |
| Agents, 16K prompts, 4 sessions | 94.6 / 111.5 | 0.85 | **loss** | 12.50 / 12.32 | 0.99 | not decided |
| Agents, 64K prompts, 2 sessions | 119.3 / 131.1 | 0.91 | not decided | 12.23 / 14.91 | 1.22 | win |
| Agents, 64K prompts, 4 sessions | 53.0 / 66.4 | 0.80 | not decided | 23.9 / 25.3 | 1.06 | win |

## Where rllm loses, and why

- **Prompt reading order.** `rllm` finishes reading one prompt before starting the next, unless that one is much shorter. The first session gets its first token early and then generates slowly while the other prompts are being read, which lowers its average speed. All sessions still finish sooner in the long-prompt cases. This is a choice, not a bug.
- **A short prompt behind a long one.** These runs used `--read-order short`, the default at the time, which does not interrupt a prompt already being read. A 3K-token prompt sent while a 220K-token prompt was being read received its first token after 11.76 s, compared to 1.27 s with vLLM. The default is now `between`, which reads the short prompt between two chunks of the long one. The start of its answer also goes ahead of the next chunks (`--between-answer-tokens`). Measured separately with the default of 256 tokens: a 3K-token prompt sent 1 s after a 220K-token one finished its 200-token answer after 1.3 to 1.5 s, instead of 8.6 s with `--between-answer-tokens 0`, and the 220K-token prompt received its first token no later than with 0. With a 1,500-token answer, the first token of the 220K-token prompt came 0.7 s later than when it ran alone. Three such prompts sent 0.4 s apart each finished their 200 tokens after 2.1 to 2.8 s, instead of 7.8 to 8.5 s with 0; the 220K-token prompt was then 1.4 to 1.8 s later than alone, instead of 0.7 s.
- **Rounds of many rows.** With four coding agents, a round has 13 to 16 rows, and those rounds take longer than they should. In a later run with 24 rounds per case, once all prompts were read, each session generated 123 tok/s against 134 with vLLM (16K prompts) and 129 against 141 (64K), or about 0.7 s more per 1,000 tokens. This is open, and we do not know how other cards behave.

## Memory

The service configuration holds 786,432 tokens of KV cache in FP8, along with the model, the MTP layer, and working memory on the main card, and must stay below 48,140 MiB at peak.

## Repeating it

[`tools/target/versus.sh`](../../tools/target/versus.sh) runs both servers one after the other on the same prompts, and [`versus.py`](../../tools/target/ref/versus.py) generates the report. Drafts must be enabled explicitly:

```bash
RLLM_SERVER_FLAGS='--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 --prefix-cache-gib 13' \
  tools/target/versus.sh GPU-UUID
```

The 11.76 s above was measured with `--read-order short`: add that to `RLLM_SERVER_FLAGS` to repeat it.

It needs Docker, both cards free, the vLLM image above, and two images built from this repository: `rllm-build:cuda13.0` and `rllm-ref:5.27.1` (see [`tools/target/ref/Dockerfile`](../../tools/target/ref/Dockerfile)). Set `RLLM_CKPT` and `RLLM_MANIFEST_DIR` to your checkpoint and manifest; the header of the script lists the other variables.

If you run this on other hardware, we would like to see the report, whoever wins. Please include the cards, the driver, the commit, and the vLLM version.
