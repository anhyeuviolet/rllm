# rllm

[English](README.md) · [Tiếng Việt](README.vi.md) · [简体中文](README.zh-CN.md) · **日本語**

`rllm` は、性能や容量の異なる 2 枚の GPU を積んだ 1 台のワークステーション向けに Rust と CUDA で書かれた LLM 推論サーバーです。[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) のテキストと画像を OpenAI・Anthropic 互換の HTTP インターフェースで配信できるため、コーディングエージェントや SDK をそのまま動かせます。

一般的なランタイムは、同仕様のカードにモデルを均等分割します。そのため、48 GB のカードと 16 GB のカードを組み合わせると、小さい側のカードが遊んでしまうか、小さい側のペースに全体が引きずられます。`rllm` はモデル全体を大きい方のカード（メインカード）に置き、サブカードには相性のよい処理だけを任せます。具体的には、長いプロンプトの先頭側の層を先に処理することと画像のエンコードです。

> **ステータス: 実験的。** 現時点では対象モデル 1 つ、リファレンス機 1 台、主な開発者 1 名体制です。その環境では日常運用していますが、別の環境ではまだ粗が残っている可能性があります。アイデアや別ハードウェアでの測定結果、プルリクエストを歓迎します。

## 主な機能

- **主要な API に対応。** `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages` を備え、ストリーミング、ツール呼び出し、推論（reasoning）、JSON スキーマ出力、`logprobs`、画像入力を扱えます。
- **モデル自身の MTP 層でドラフト（先読みトークン）を生成。** 1 ラウンドあたり最大 3 トークンを先読みします。ガバナー（深さを決める仕組み）がテキストと負荷に応じてドラフトの深さを選び、有効・無効のどちらでも出力はビット単位で一致します。
- **長文コンテキストを保持。** デフォルトで 1 リクエストあたり 262,144 トークン、実験的な 4-bit KV キャッシュ形式では最大 1,048,576 トークンまで扱えます。
- **複数セッションを同時実行。** 1 ページ 2 MiB の KV キャッシュページのプールを共有します。過去のプロンプトのプレフィックスはホストメモリ上のプレフィックスキャッシュに保持され、ビット単位で一致する形で復元されます。
- **サブカードが落ちても継続動作。** サブカードに障害が起きても、メインカードだけでテキスト生成を続けます。
- **起動時のセルフチェック。** 起動時に既知の正解と自身の出力を比較し、一致しなければ配信を開始しません。

## 性能

同一マシン上で HTTP 経由、双方とも MTP を有効にして vLLM と比較した結果です（2026年12月27日測定）。

| ケース | rllm | vLLM | rllm / vLLM |
| --- | ---: | ---: | ---: |
| コード生成（1 セッション、tok/s） | 264.5 | 216.5 | 1.22 |
| 物語の生成（1 セッション、tok/s） | 159.5 | 109.1 | 1.46 |
| 約 88K トークンのプロンプト読み込み（tok/s） | 17,963 | 13,429 | 1.34 |
| 86K プロンプト 4 セッション、全完了までの秒数（小さいほど速い） | 29.6 | 32.3 | 1.09 |
| 16K プロンプトのコーディングエージェント 4 セッション、最遅セッション（tok/s） | 94.6 | 111.5 | **0.85** |
| 86K プロンプト 4 セッション、最遅セッション（tok/s） | 43.2 | 48.5 | **0.89** |

比率が 1 より大きいほど `rllm` の方が高速です。すべての条件で勝っているわけではなく、長いセッションを複数同時に走らせると、最遅セッションの生成速度では vLLM に劣ります。その他のケース、測定環境、負けている理由は [性能](docs/ja/performance.md) にまとめています。

## 動作要件

| | |
| --- | --- |
| メインカード | モデル本体（約 36 GiB）と KV キャッシュが収まる NVIDIA カード。検証済み: RTX PRO 5000 Blackwell 48 GB |
| サブカード | 任意。検証済み: RTX 5070 Ti 16 GB |
| ホストメモリ | リファレンス機は 64 GB。モデルの n-gram テーブルだけで約 19 GiB を使用 |
| ソフトウェア | Linux、NVIDIA ドライバー、および Docker または Rust 1.88 以上 + CUDA Toolkit 12.8 以上 |
| モデル | `Qwen/Qwen4-35B-A3B-FP8`。現時点で他のモデルは未対応 |

該当する GPU が手元になくても、CPU テストはどの環境でも実行できます。GPU なしで HTTP 周りを開発・確認するための `--fake` モードも用意しています。

## クイックスタート

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint

hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8

# チェックポイントごとに 1 回だけ実行: 検証と各テンソルの配置計画を作成。全体を読み込む。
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

Docker を使った手順や単一カード構成、よくあるトラブルについては [はじめに](docs/ja/getting-started.md) を参照してください。

## ドキュメント

| | |
| --- | --- |
| [はじめに](docs/ja/getting-started.md) | ビルド、チェックポイントの準備、サーバー起動 |
| [サーバー](docs/ja/server.md) | HTTP インターフェース、フラグ、画像入力、運用 |
| [アーキテクチャ](docs/ja/architecture.md) | カード分担、KV キャッシュ、ドラフトの仕組み |
| [性能](docs/ja/performance.md) | vLLM との比較測定と再現手順 |
| [コントリビュート](docs/ja/contributing.md) | テスト、ルール、未解決の課題 |

これらのガイドは 4 言語で提供しています。

## 参加するには

特に議論したいテーマは次の 3 点です。

- 小さいサブカードを速度向上ではなく KV キャッシュ容量の拡張に使う方法
- `rllm` がまだ vLLM に負けている 13〜16 行のラウンドを軽くする方法
- 次に対応すべきモデルと、そのためにコードのどの部分を汎用化すべきか

質問、測定結果、アイデアがあれば Issue を立ててください。変更の提出方法は [コントリビュート](docs/ja/contributing.md) にまとめています。

## ライセンス

[MIT](LICENSE)。`rllm` が利用しているソフトウェアの権利表記は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にあります。モデルの重みはこのリポジトリに含まれておらず、独自のライセンスが適用されます。
