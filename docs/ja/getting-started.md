# はじめに

[← README](../../README.ja.md) · [English](../en/getting-started.md) · [Tiếng Việt](../vi/getting-started.md) · [简体中文](../zh-CN/getting-started.md) · **日本語**

リポジトリのクローンからサーバー起動までの手順を説明します。Linux 環境と、モデル全体が収まる NVIDIA カードがあることを前提としています。

## 動作要件

- **メインカード:** 重みだけで約 36 GiB を使用し、さらに KV キャッシュと作業領域が加わります。フルモデルの稼働実績は RTX PRO 5000 Blackwell（48 GB）のみです。
- **サブカード:** 任意。RTX 5070 Ti（16 GB）でテストしています。
- **ホストメモリ:** モデルの n-gram テーブルは約 19 GiB のメモリマップファイルで、メモリ上に常駐させる必要があります。さらにデフォルトではプレフィックスキャッシュが最大 16 GiB を使用します（`--prefix-cache-gib`）。
- **ツールチェーン:** Rust 1.88 以上、C コンパイラ、CUDA Toolkit 12.8 以上（検証環境は 13.0）。CUDA ライブラリは実行時にロードされ、カーネルは初回起動時に NVRTC でコンパイルされます。ビルド自体に CUDA は不要です。
- **チェックポイント:** Hugging Face の [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) の全ファイル（下記リビジョン）。ディスク容量は約 60 GB です。

開発やテスト実行だけであれば、小型の NVIDIA カードまたは GPU なしの Windows 環境でも問題ありません。カードを使うテストは、Windows では CUDA Toolkit 13.0 のライブラリを探します。フルモデルの配信は Windows では検証していません。

## 1. ビルド

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint
```

## 2. チェックポイントの取得とマニフェストの作成

`checkpoint-manifest` はチェックポイントを検証し、各テンソルの配置先を書き出します。CPU 上で動作し、チェックポイントごとに 1 回実行すれば十分です。

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8
mkdir -p ~/rllm-manifest
target/release/checkpoint-manifest --checkpoint /path/to/Qwen4-35B-A3B-FP8 --out ~/rllm-manifest \
  --text-only --verify-hashes --source tools/target/ref/qwen4-35b-a3b-fp8.source.json
```

`--text-only` は必須です。このマニフェストでも MTP と画像入力は動作します。`--verify-hashes` はチェックポイント全体を読み込んで検証します。リポジトリ同梱のセルフチェックファイルは、このフラグ付きで作成したマニフェストにのみ一致します。`--source` は記録済みのファイル一覧と全ファイルを照合するため、異なるリビジョンは拒否される場合があります。出力先ディレクトリには前回の出力ファイルが残っていない状態にしてください。

## 3. サーバーの起動

```bash
target/release/rllm-server /path/to/Qwen4-35B-A3B-FP8 ~/rllm-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 \
  --self-check tools/target/runtime/self-check.fp8.json
```

上の `--kv-pages` と `--workspace-mib` は、48 GB のメインカード向けの値です。別のカードや別のフラグでメモリが足りない場合、サーバーは終了コード 10 で停止し、収まるページ数をメッセージで示します。`--kv-pages` を省略すると、サーバーは `--mtp` に必要な空きを確保したうえで収まる最大のページ数を使い、その数をログに記録します。

サーバーは `127.0.0.1:8082` で待ち受け、モデルをロードしたあと自身にいくつか質問を投げ、セルフチェックファイルと回答を照合します。この処理が終わるまで `/health` は 503 を返します。リファレンス機では約 1 分かかります。

よく使うオプションの組み合わせ:

| 目的 | 追加するフラグ |
| --- | --- |
| メインカードのみを使う | `--single-gpu` |
| 使用するカードを明示指定する | `--gpu UUID --front-gpu UUID`（UUID は `nvidia-smi -L` で確認）。`--gpu` を省略すると CUDA が最初に列挙したカードがメインカードになるため、大きい方のカードが選ばれない場合があります |
| KV キャッシュの消費メモリを抑える（セッション数削減・コンテキスト短縮） | `--sessions 2 --context 131072` |
| 画像エンコーダを無効にする | `--no-vision` |
| サブカードなしで画像入力を使う | `--single-gpu --vision-on-main` と、4110 の代わりに `--kv-pages 3200`（画像エンコーダがメインカードを約 1.6 GiB 使用） |
| ネットワークからの接続を受け付ける | `--listen 0.0.0.0:8082` と環境変数 `NINFER_KEY` によるキー設定 |

全フラグの一覧は `rllm-server --help` で確認できます。主要なフラグの説明は [サーバー](server.md) を参照してください。

セルフチェックファイルは、1 つのチェックポイントのファイル群と 1 つの KV キャッシュ形式に対応します。ファインチューニングしたチェックポイントや別の `--kv-format` を使う場合は、専用のファイルが必要です。`--write-self-check FILE` で生成し、中のテキストを確認してから `--self-check FILE` で使ってください。ファインチューニングしたチェックポイントでは、マニフェストの作成にそのチェックポイント自身のファイル一覧も必要です。

```bash
python3 tools/target/ref/own_lock.py /path/to/your-checkpoint ~/your-files.json
mkdir -p ~/your-manifest
target/release/checkpoint-manifest --checkpoint /path/to/your-checkpoint --out ~/your-manifest \
  --text-only --verify-hashes --source ~/your-files.json
target/release/rllm-server /path/to/your-checkpoint ~/your-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 --write-self-check ~/your-self-check.json
```

## 4. リクエストを送る

```bash
curl http://127.0.0.1:8082/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Python の OpenAI SDK を使う場合:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8082/v1", api_key="unused")
answer = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a haiku about VRAM."}],
)
print(answer.choices[0].message.content)
```

## Docker で動かす

リポジトリには運用で使用しているイメージ定義が含まれています。1 つ目がツールチェーン入り、2 つ目がサーバーのみの構成です。

```bash
export RLLM_SRC=$PWD
tools/target/run.sh build-image                      # CUDA ツールキットと Rust: rllm-build:cuda13.0
tools/target/run.sh cpu cargo fetch --locked         # クレート用ボリュームに依存を取得
docker pull ubuntu:24.04
tools/target/rllm-service.sh build                   # サーバー本体: tiny-rllm:local

export RLLM_CKPT=/path/to/Qwen4-35B-A3B-FP8 RLLM_MANIFEST=$HOME/rllm-manifest
RLLM_OUT=$RLLM_MANIFEST tools/target/manifest.sh --verify-hashes    # マニフェスト未作成の場合
export RLLM_GPU=GPU-... RLLM_PEER_GPU=GPU-...        # RLLM_PEER_GPU を空にすると 1 枚構成
export RLLM_VISION=on                                # テキストのみなら省略
# 1 枚構成で画像を使う場合: export RLLM_SERVER_FLAGS='--vision-on-main --kv-pages 3200 --min-capacity 1'
tools/target/rllm-service.sh up                      # ポート 18082
tools/target/rllm-service.sh status
tools/target/rllm-service.sh down
```

`up` を実行すると認証キーが生成され、`down` を実行するまで `~/rllm/service/up-key.env` に保存されます。クライアントはこのキーを送信する必要があります。また、どちらかのカードで別プロセスが計算中の場合は起動を拒否します。

これらのスクリプトは特定の 1 台向けに書かれており、メモリ上限やサイズ、名称などのデフォルト値はリファレンス機に合わせてあります。別の環境で使う前に [`rllm-service.sh`](../../tools/target/rllm-service.sh) のヘッダーを確認してください。

## 対応 GPU がない場合

```bash
cargo test --locked --workspace                                         # CPU テスト
cargo run --release -p rllm-server -- /path/to/Qwen4-35B-A3B-FP8 --fake  # 固定応答を返す HTTP 側の動作確認
```

`--fake` が読み込むのはトークナイザーや設定ファイルなどチェックポイント内の小さなファイルだけです。モデルの重みは必要ありません。

## 起動しないとき

| 終了コード | 意味 | 対処 |
| ---: | --- | --- |
| 10 | フラグや設定の誤り、またはセルフチェックファイルの欠落・チェックポイントや KV キャッシュ形式の不一致 | 通常は最終行に原因が出ます。不明なフラグを指定するとヘルプ全文が表示されます |
| 11 | 使用可能なカードがない | ドライバー、`CUDA_VISIBLE_DEVICES`、UUID を確認してください |
| 12 | ロードに必要なメモリが不足 | カード上で別プログラムが動いていないか確認するか、`--sessions` を減らすか `--context` を短くしてください |
| 13 | チェックポイントまたはマニフェストの欠落・不正 | このチェックポイントからマニフェストを作り直してください |
| 14 | セルフチェックの回答が不一致 | 実際の不具合です。チェックを無効にして回避しないでください |
| 15 | ポートが使用中 | `--listen` で別のポートを指定してください |
| 1 | その他すべて。配信中にモデルが異常を起こした場合など | ログの最後の数行を確認してから、起動し直してください |

解決しない場合は、サーバーが出力した最初の数行、`nvidia-smi` の出力、キーを除いた実行コマンドを添えて Issue を立ててください。
