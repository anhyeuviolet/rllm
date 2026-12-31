# サーバー

[← README](../../README.ja.md) · [English](../en/server.md) · [Tiếng Việt](../vi/server.md) · [简体中文](../zh-CN/server.md) · **日本語**

`rllm-server` は、クライアントに気づかれずに vLLM サービスを置き換えられるよう設計されています。両者の挙動が分かれ得る箇所では、vLLM に合わせるか、該当フィールド名を明示した 400 エラーでリクエストを拒否します。未知のフィールドは vLLM と同様に無視され、メトリクスにカウントされます。

## HTTP インターフェース

| パス | 概要 |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI チャット |
| `POST /v1/completions` | OpenAI テキスト補完 |
| `POST /v1/responses` | OpenAI Responses（サーバー側に状態は保存しません） |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/messages/count_tokens` | リクエストを実行せずにトークン数を計測 |
| `POST /tokenize` | テキストまたは会話のトークン ID 列を取得 |
| `GET /v1/models` | 配信中の単一モデル情報 |
| `GET /health` | 準備完了時は 200、ロード中または応答停止時は 503 |
| `GET /metrics` | Prometheus メトリクス（一部の vLLM メトリクス名と `rllm:` で始まるメトリクス名） |

環境変数 `NINFER_KEY` を設定すると、クライアントは `Authorization: Bearer KEY` または `x-api-key: KEY` でそのキーを送る必要があります。未設定の場合、サーバーはローカルマシン上でのみ待ち受けます。`/health` と `/metrics` は常に認証不要です。

### 対応しているリクエスト機能

| 機能 | 備考 |
| --- | --- |
| ストリーミング | 4 つの生成インターフェースすべてに対応 |
| 推論（reasoning） | デフォルトで有効。`reasoning_effort` はモデルが認識する `none`、`low`、`high`、`xhigh` を受け付け、`medium` は 400 を返します。`thinking_token_budget`（`/v1/messages` では `budget_tokens`）で推論トークン数を制限できます |
| ツール呼び出し | `auto`、`none`、`required`、または 1 つのツール名指定 |
| JSON 出力 | `json_object` と `json_schema`（`/v1/messages` は非対応）。未対応の機能を含むスキーマは、その機能名を示した 400 エラーを返します |
| サンプリング | `temperature`、`top_p`、`top_k`、`min_p`、`seed`、`presence_penalty`、`frequency_penalty`、`repetition_penalty`、`stop`（最大 4 文字列） |
| `logprobs` | 1 トークンあたり最大 20 件 |
| `n` | サーバーに設定されたセッション数まで |
| 画像 | データ URL 形式の PNG、JPEG、WebP、GIF（最初のフレームのみ）、1 リクエストあたり最大 8 枚。リモート URL の取得は行いません |

**ツールと JSON 出力の併用。** モデルは、ツールを呼び出すか回答を終えようとするまで自由に文章を書きます。ツールを呼び出した場合、その文章は呼び出しの前のコンテンツとして返されます。回答を終えようとした場合、その文章は `reasoning_effort` が `none` でも推論として返され、続いてサーバーがスキーマをモデルに示し、モデルが JSON を書きます。この文章とスキーマは推論トークンとして数えられ、`max_tokens` にも含まれます。これらには `thinking_token_budget` と `stop` は適用されません。1,000 トークンまたは `max_tokens` の 4 分の 1 を超えるスキーマも回答の形式を制約しますが、モデルには示されません。

デフォルト値: temperature 1.0、`top_p` 0.95、`top_k` 20、`min_p` 0.05。

**非対応:** `echo`、`best_of`、1 リクエスト内の複数プロンプト、動画、LoRA、埋め込み（embeddings）。

出力上限を指定しないチャットや `/v1/responses` のリクエストは残りのコンテキスト全体を使う可能性があり、`rllm` はその全量分の KV キャッシュメモリを予約します。クライアントが出力上限を省略する場合は `--max-tokens` を設定してください。設定しないと、そうしたリクエスト同士が空き待ちになります。

## 主なフラグ

最新の全フラグ一覧は `rllm-server --help` で確認してください。

| フラグ | デフォルト | 意味 |
| --- | --- | --- |
| `--listen ADDRESS` | `127.0.0.1:8082` | 外部ホストにバインドする場合は `NINFER_KEY` が必要 |
| `--model NAME` | `qwen4-35b-a3b` | クライアントが指定するモデル名 |
| `--sessions N` | 4 | 同時実行するリクエストの最大数 |
| `--queue N` | 64 | キューに積めるリクエストの最大数。超過分は 429 を返す |
| `--context N` | 262144 | プロンプトと回答を合わせた最大長。上限は 1048576 |
| `--kv-format NAME` | `fp8` | `bf16` はメモリ使用量が 2 倍。`fp4` と `fp4b` は 0.58 倍だが誤差が大きくなる |
| `--kv-pages N` | 全セッションのフルコンテキスト分、またはカードに収まる分 | 全セッションで共有する 2 MiB KV キャッシュページの数 |
| `--mtp` | off | ドラフト（先読みトークン）を有効化。出力は変わらない |
| `--prefix-cache-gib N` | 16 | プレフィックスキャッシュに割り当てるホストメモリ量 |
| `--read-order NAME` | `short` | 短いプロンプトを、キュー内の大幅に長いプロンプトより先に処理する。`arrival` は先着順 |
| `--drain SECONDS` | 30 | シャットダウン時に実行中のリクエスト完了を待つ上限時間 |

個別リクエストで `x-rllm-mtp: off` ヘッダーを送ると、そのリクエストだけドラフトを無効にできます。動作比較に便利です。

### リファレンス環境の設定

```text
--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 --prefix-cache-gib 13
```

48 GB カード上で、モデル本体と MTP 層に加えて FP8 形式の KV キャッシュを 786,432 トークン分保持します。262,144 トークンのフルコンテキストちょうど 3 本分に相当します。

### 100 万トークン

`--context 1048576 --kv-format fp4b` を使うと、48 GB カード上で最大約 100 万トークンの 1 セッションを配信できます。この KV キャッシュ形式には専用のセルフチェックファイルが必要で（[はじめに](getting-started.md) を参照）、`--max-tokens` も指定してください。実験的な機能であり、リファレンス運用では無効にしています。4-bit KV キャッシュは FP8 より誤差が大きく、この規模のプロンプトを読み込んでいるあいだ、短いリクエストが 1 分以上待たされる場合があります。

## 運用

- **停止。** `TERM` シグナルを送ると、実行中のリクエストを最大 `--drain` 秒まで待ってから終了します。
- **サブカード障害時。** テキスト生成はメインカードで継続します。画像リクエストはサブカードが復旧するまで 503 を返します。
- **過負荷時。** キューが満杯になると、新規リクエストには `Retry-After` ヘッダー付きの 429 を返します。
- **プライバシー。** ログには 1 リクエストにつき 1〜2 行でトークン数や処理時間のみを記録し、クライアントが送ったテキストは記録しません。
- **外部公開。** TLS には対応しておらず、認証キーも 1 つだけです。また `/health` と `/metrics` は認証なしで見えます。外部へ公開する場合は手前にリバースプロキシを置いてください。

`/metrics` で監視すると有用なメトリクス: `vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc`、`rllm:mtp_faults_total`。
