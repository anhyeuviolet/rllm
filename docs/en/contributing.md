# Contributing

[← README](../../README.md) · **English** · [Tiếng Việt](../vi/contributing.md) · [简体中文](../zh-CN/contributing.md) · [日本語](../ja/contributing.md)

Questions, measurements, bug reports and code are all contributions. You can write in English, Vietnamese, Chinese or Japanese. English reaches the most readers.

## Reporting a problem

Please include:

- the commit, and the first lines the server printed;
- the cards and the driver (`nvidia-smi`);
- the command, without the key;
- a request that shows the problem, as small as you can make it.

Remove anything private from prompts and logs before you post them. If the problem lets someone access data or a machine they should not, do not open a public issue. Use "Report a vulnerability" in the Security tab of the repository.

## Setting up

The CPU tests need Rust and a C compiler:

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

GitHub runs these and the tests of `tools/` for every push and pull request.

With one NVIDIA card, on Linux or Windows:

```bash
cargo test --locked --workspace --release --features rllm-server/testing -- --ignored --test-threads=1 --skip gpu_pair --skip full_scale --skip gpu_time --skip gpu_vision
```

Some of these use 9 to 14 GB of card memory. The whole run took about two hours on an RTX PRO 5000.

The names of the GPU tests say what they need:

| Prefix | Needs |
| --- | --- |
| `gpu_` | One card |
| `gpu_pair_` | Two cards. `RLLM_TEST_PRIMARY_GPU` and `RLLM_TEST_PEER_GPU` hold their CUDA device indices, such as 0 and 1 |
| `full_scale_` | Both cards of the reference machine, free |
| `gpu_time_` | Measures timings without pass/fail checks. Run one at a time with `--nocapture` |

Some tests need the real checkpoint or recorded reference files that are too large for git, such as those for the image encoder. They are ignored by default and fail without these files. If you cannot run them, mention it in the pull request and we will run them.

Other tests look for files through these variables. The CPU tests that need the first three are skipped without them:

| Variable | Folder with |
| --- | --- |
| `RLLM_TOKENIZER` | `tiktoken.model` and `tokenizer_config.json`, for example the checkpoint |
| `RLLM_GATE` | Reference answers of vLLM, written by `tools/target/ref/run-second.sh` |
| `RLLM_CAPTURES` | Recorded requests of a coding agent, written by `tools/capture/run_claude.py` |
| `RLLM_VISION_KIT` | Images and reference data for the image encoder |

## Sending a change

1. For anything larger than a fix, open an issue first so nobody wastes effort.
2. Keep each pull request focused on one topic.
3. Add a test that fails without the change.
4. Say what you ran, and on which hardware. "Not tested on a GPU" is a fine answer.

By submitting a change, you agree to publish it under the [MIT license](../../LICENSE).

## Rules the code follows

- **Speed must not change tokens.** An optimization must produce bit-identical answers, or be a separate mode with its own quality measurement.
- **Claims come with measurements.** A speed-up counts when it is larger than the noise, against a baseline from the same run. Attempts that did not work are worth writing down too.
- **KV cache and working memory are never allocated while tokens are generated.** They are planned before a request starts.
- **Refuse clearly.** A request that cannot be served as requested returns an error naming the field, not a silent approximation.
- **Check third-party code.** State where it comes from and keep its license notice.

## Open questions

| Topic | Where it stands |
| --- | --- |
| Faster rounds of 13 to 16 rows | Open. About 8% less time per round would match vLLM with four coding agents (16K prompts). Measurements on other cards would help |
| Using the second card for KV cache capacity | Wanted, not yet designed. The cards have no peer-to-peer access |
| Mixed KV cache: FP8 for one part, 4-bit for the rest | Next in line when more capacity is needed |
| Short requests alongside million-token prompts | Open. With `--read-order between` the first few are read in between, about eight prompts of 3K tokens. Any others may wait for more than a minute |
| A second model | Open. Model sizes come from the configuration, but the kernels are written for Qwen4 |
| Other cards | Unknown. Reports are welcome |
