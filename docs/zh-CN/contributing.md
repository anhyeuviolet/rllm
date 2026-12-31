# 参与贡献

[← README](../../README.zh-CN.md) · [English](../en/contributing.md) · [Tiếng Việt](../vi/contributing.md) · **简体中文** · [日本語](../ja/contributing.md)

提问、实测数据、Bug 报告和代码提交都是宝贵的贡献。你可以用英语、越南语、中文或日语交流，不过使用英语能让最多人看懂。

## 报告问题

提交问题时请尽量附上：

- 对应的 commit，以及服务端启动时打印的前几行日志；
- 显卡型号与驱动信息（`nvidia-smi` 输出）；
- 去掉密钥后的完整启动命令；
- 能复现问题的最小请求样例。

发布前请务必清除提示词和日志中的隐私内容。如果该问题可能导致未授权的数据或机器访问，请勿公开提交 Issue，而是通过仓库 Security 标签页中的“Report a vulnerability”入口私下报告。

## 搭建测试环境

运行 CPU 测试只需要 Rust 和 C 编译器：

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

每次 push 和每个 pull request，GitHub 都会自动运行这些命令以及 `tools/` 的测试。

在配有一张 NVIDIA 显卡的 Linux 或 Windows 机器上：

```bash
cargo test --locked --workspace --release --features rllm-server/testing -- --ignored --test-threads=1 --skip gpu_pair --skip full_scale --skip gpu_time --skip gpu_vision
```

其中部分测试会占用 9 到 14 GB 显存。在 RTX PRO 5000 上全部跑完大约需要两小时。

GPU 测试的前缀标明了各自的运行条件：

| 前缀 | 所需环境 |
| --- | --- |
| `gpu_` | 单张显卡 |
| `gpu_pair_` | 两张显卡；通过 `RLLM_TEST_PRIMARY_GPU` 和 `RLLM_TEST_PEER_GPU` 指定两张卡的 CUDA 设备编号，例如 0 和 1 |
| `full_scale_` | 参考机器的两张显卡，且均处于空闲状态 |
| `gpu_time_` | 仅测量耗时，不做通过/失败断言；需搭配 `--nocapture` 逐个运行 |

部分测试依赖真实检查点或体积过大、未纳入 Git 的参考文件（例如图像编码器的测试文件）。这些测试默认处于忽略状态，缺少对应文件时会失败。如果你本地跑不了，在 Pull Request 中说明即可，我们会代为运行。

另有一些测试通过以下变量查找文件。需要前三个变量的 CPU 测试在变量未设置时会跳过：

| 变量 | 目录内容 |
| --- | --- |
| `RLLM_TOKENIZER` | `tiktoken.model` 和 `tokenizer_config.json`，例如检查点目录 |
| `RLLM_GATE` | vLLM 的参考回答，由 `tools/target/ref/run-second.sh` 生成 |
| `RLLM_CAPTURES` | 编程智能体的请求记录，由 `tools/capture/run_claude.py` 生成 |
| `RLLM_VISION_KIT` | 图像编码器所需的图像和参考数据 |

## 提交改动

1. 改动大于普通 Bug 修复时，请先提 Issue 讨论，避免白费力气。
2. 每个 Pull Request 聚焦一个主题。
3. 补上一个不加改动就会失败的测试用例。
4. 说明你跑了哪些测试以及所用硬件；“未在 GPU 上测试”也是完全可以接受的说明。

提交改动即表示你同意将其以 [MIT 许可证](../../LICENSE)发布。

## 代码开发规范

- **提速不得改变输出 token。** 性能优化必须产出逐位一致的答案，否则应做成独立模式并附带专门的质量评估。
- **性能声称必须有实测支撑。** 只有在与同一轮运行的基线对比中超过噪声波动，才算有效提速。未奏效的尝试同样值得记录下来。
- **生成期间绝不分配 KV 缓存和工作显存。** 它们均在请求开始前规划完毕。
- **无法满足时明确拒绝。** 不能按请求要求提供服务时，应直接报错并指出具体字段，绝不静默降级或近似处理。
- **核查第三方代码。** 注明代码来源并保留其许可证声明。

## 待解问题

| 主题 | 当前进展 |
| --- | --- |
| 优化 13 到 16 行的轮次速度 | 尚未解决；每轮耗时再降约 8% 即可在 4 编程 Agent 场景（16K 提示词）下追平 vLLM。欢迎提供其他显卡的测量结果 |
| 利用副卡扩展 KV 缓存容量 | 有此需求，尚未设计方案；两张卡之间没有点对点访问 |
| 混合 KV 缓存：一部分用 FP8，其余用 4-bit | 需要更大容量时的下一个方案 |
| 百万 token 提示词期间的短请求延迟 | 尚未解决。使用 `--read-order between` 时，最先到的几条会穿插读取，约八条 3K token 的提示词；其余请求可能需要等待超过一分钟 |
| 支持第二个模型 | 尚未确定；模型尺寸已从配置读取，但核函数仍是针对 Qwen4 编写的 |
| 其他显卡适配情况 | 未知，欢迎反馈实测报告 |
