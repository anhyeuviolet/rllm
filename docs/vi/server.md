# Máy chủ

[← README](../../README.vi.md) · [English](../en/server.md) · **Tiếng Việt** · [简体中文](../zh-CN/server.md) · [日本語](../ja/server.md)

`rllm-server` được viết để thay thế dịch vụ vLLM mà client không nhận ra sự khác biệt. Ở những chỗ hai bên có thể khác nhau, `rllm` làm theo vLLM hoặc từ chối yêu cầu với lỗi 400 nêu rõ tên trường. Các trường không xác định được bỏ qua giống như vLLM và được đếm trong metrics.

## Các giao diện HTTP

| Đường dẫn | Chức năng |
| --- | --- |
| `POST /v1/chat/completions` | Chat theo chuẩn OpenAI |
| `POST /v1/completions` | Sinh tiếp văn bản theo chuẩn OpenAI |
| `POST /v1/responses` | Responses theo chuẩn OpenAI. Máy chủ không lưu trạng thái nào |
| `POST /v1/messages` | Messages theo chuẩn Anthropic |
| `POST /v1/messages/count_tokens` | Đếm số token của yêu cầu mà không chạy suy luận |
| `POST /tokenize` | Trả về token ID cho văn bản hoặc hội thoại |
| `GET /v1/models` | Mô hình duy nhất đang phục vụ |
| `GET /health` | 200 khi sẵn sàng, 503 khi đang nạp hoặc bị treo |
| `GET /metrics` | Metrics chuẩn Prometheus: một vài tên metric của vLLM cùng các tên bắt đầu bằng `rllm:` |

Khi đặt biến môi trường `NINFER_KEY`, client phải gửi kèm `Authorization: Bearer KEY` hoặc `x-api-key: KEY`. Nếu không đặt, máy chủ chỉ lắng nghe trên máy cục bộ. `/health` và `/metrics` không bao giờ yêu cầu khóa.

### Tính năng yêu cầu được hỗ trợ

| Tính năng | Ghi chú |
| --- | --- |
| Streaming | Có trên cả bốn giao diện sinh văn bản |
| Reasoning | Bật mặc định. `reasoning_effort` nhận `none`, `low`, `high` và `xhigh`, là các mức mô hình hiểu; `medium` trả về lỗi 400. `thinking_token_budget` (hoặc `budget_tokens` trên `/v1/messages`) giới hạn số token reasoning |
| Tool call | `auto`, `none`, `required`, hoặc chỉ định một tool cụ thể |
| Xuất JSON | `json_object` và `json_schema`, không có trên `/v1/messages`. Schema chứa tính năng chưa hỗ trợ sẽ trả về lỗi 400 nêu rõ tên tính năng đó |
| Lấy mẫu (sampling) | `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `stop` (tối đa 4 chuỗi) |
| `logprobs` | Tối đa 20 cho mỗi token |
| `n` | Tối đa bằng số phiên đã cấu hình cho máy chủ |
| Ảnh | PNG, JPEG, WebP và GIF (chỉ khung hình đầu tiên) dưới dạng data URL, tối đa 8 ảnh mỗi yêu cầu. Không tải ảnh từ URL từ xa |

**Xuất JSON kèm công cụ.** Mô hình viết tự do cho tới khi gọi công cụ hoặc muốn kết thúc câu trả lời. Trường hợp đầu, phần chữ đó được trả về làm nội dung trước lời gọi. Trường hợp sau, phần chữ đó được trả về trong phần reasoning, kể cả khi `reasoning_effort` là `none`; sau đó server cho mô hình xem schema và mô hình viết JSON. Phần chữ này và schema được tính là token reasoning, nên cũng tính vào `max_tokens`. `thinking_token_budget` và `stop` không áp dụng cho chúng. Schema dài hơn 1.000 token hoặc hơn một phần tư `max_tokens` vẫn ràng buộc câu trả lời, nhưng không được đưa cho mô hình xem.

Giá trị mặc định: temperature 1,0, `top_p` 0,95, `top_k` 20, `min_p` 0,05.

**Không hỗ trợ:** `echo`, `best_of`, nhiều prompt trong một yêu cầu, video, LoRA, embeddings.

Một yêu cầu chat hoặc responses không giới hạn đầu ra có thể dùng hết phần ngữ cảnh còn lại, và `rllm` sẽ giữ chỗ bộ nhớ KV cache cho toàn bộ phần đó. Nếu client không gửi giới hạn này, hãy đặt `--max-tokens`, nếu không các yêu cầu sẽ phải chờ nhau.

## Các cờ quan trọng

Chạy `rllm-server --help` để xem danh sách đầy đủ và mới nhất.

| Cờ | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--listen ADDRESS` | `127.0.0.1:8082` | Lắng nghe trên địa chỉ ngoài yêu cầu có `NINFER_KEY` |
| `--model NAME` | `qwen4-35b-a3b` | Tên mô hình mà client gửi trong yêu cầu |
| `--sessions N` | 4 | Số yêu cầu tối đa chạy cùng lúc |
| `--queue N` | 64 | Số yêu cầu tối đa trong hàng đợi; vượt quá sẽ trả về 429 |
| `--context N` | 262144 | Độ dài yêu cầu tối đa, tính cả prompt và câu trả lời. Đặt được tới 1048576 |
| `--kv-format NAME` | `fp8` | `bf16` tốn gấp đôi bộ nhớ. `fp4` và `fp4b` tốn bằng 0,58 lần, nhưng sai số lớn hơn |
| `--kv-pages N` | đủ ngữ cảnh đầy cho mọi phiên, hoặc số trang vừa với card | Số trang KV cache 2 MiB dùng chung cho mọi phiên |
| `--mtp` | tắt | Bật đoán trước token. Câu trả lời giữ nguyên |
| `--prefix-cache-gib N` | 16 | RAM của máy dành cho kho tiền tố (prefix cache) |
| `--read-order NAME` | `between` | Cho phép prompt ngắn vượt lên trước các prompt dài hơn nhiều đang chờ, và đọc prompt ngắn vào giữa hai khối của một prompt dài hơn nhiều đang đọc dở. `short`: chỉ vượt các prompt đang chờ. `arrival`: đến trước xử lý trước. Tính tất cả, các prompt khác chỉ giữ một prompt dài lại khoảng một phần tư số khối của chính nó, và nhiều nhất khoảng 16 khối 2.048 token; các vòng của `--between-answer-tokens` tính thêm ngoài mức này |
| `--between-answer-tokens N` | 256 | Dùng với `--read-order between`: khi một prompt ngắn được đọc vào giữa hai khối của một prompt dài hơn, N token đầu của câu trả lời cũng được sinh trước các khối tiếp theo, thay vì mỗi khối chỉ một vòng. Prompt dài hơn chờ tổng cộng nhiều nhất 128 vòng như vậy, và ít hơn nếu nó có dưới 64 khối: với 17 ms mỗi vòng, 128 vòng là khoảng 2,2 s, và lâu hơn khi nhiều câu trả lời cùng sinh. Mọi yêu cầu khác đang sinh token cũng chờ các vòng này: token tiếp theo của chúng đến sau đó. Không có vòng nào như vậy trong lúc một prompt ngắn khác đang được đọc xen giữa. `0` là tắt |
| `--drain SECONDS` | 30 | Thời gian chờ các yêu cầu đang chạy hoàn tất khi tắt máy chủ |

Nếu ba prompt liên tiếp bị lỗi khi đang được đọc giữa hai khối của prompt khác, máy chủ chuyển sang chạy như với `--read-order short` cho tới khi khởi động lại: việc này được ghi vào log, `rllm:read_between_enabled` trong `/metrics` chuyển từ 1 về 0, và `rllm:between_answer_tokens` về 0.

Từng yêu cầu riêng lẻ có thể tắt đoán trước bằng header `x-rllm-mtp: off`, tiện khi cần so sánh.

### Cấu hình của dịch vụ tham chiếu

```text
--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 --prefix-cache-gib 13
```

Trên card 48 GB, cấu hình này chứa được 786.432 token KV cache ở FP8 (đúng bằng ba ngữ cảnh đầy 262.144 token) cùng với mô hình và tầng MTP.

### Một triệu token

`--context 1048576 --kv-format fp4b` phục vụ được một phiên tối đa khoảng một triệu token trên card 48 GB. Định dạng KV cache này cần tệp tự kiểm riêng (xem [Bắt đầu](getting-started.md)) và nên đặt thêm `--max-tokens`. Chế độ này còn ở mức thử nghiệm và đang tắt trên dịch vụ của dự án: KV cache 4-bit có sai số lớn hơn FP8, và trong lúc đọc một prompt cỡ này, yêu cầu ngắn có thể phải chờ hơn một phút. Mặc định `--read-order between` chỉ giúp được vài yêu cầu đầu tiên: khoảng tám prompt 3K token là dùng hết 16 khối. Các yêu cầu sau đó phải chờ đọc xong prompt dài, và yêu cầu cần hơn 16 khối hoặc không còn chỗ cũng vậy.

## Vận hành

- **Dừng máy chủ.** Gửi tín hiệu `TERM` để các yêu cầu đang chạy hoàn tất trong tối đa `--drain` giây.
- **Mất card phụ.** Việc sinh văn bản vẫn tiếp tục trên card chính. Các yêu cầu có ảnh sẽ trả về 503 cho đến khi card phụ hoạt động lại.
- **Quá tải.** Khi hàng đợi đầy, yêu cầu mới nhận mã 429 kèm header `Retry-After`.
- **Quyền riêng tư.** Log chỉ ghi một hai dòng mỗi yêu cầu với số liệu đếm và thời gian, không bao giờ ghi nội dung văn bản client gửi lên.
- **Mở ra mạng ngoài.** Máy chủ không có TLS, chỉ dùng một khóa chung, còn `/health` và `/metrics` không yêu cầu xác thực. Hãy đặt reverse proxy phía trước nếu muốn mở cho người khác dùng.

Các metric nên theo dõi trong `/metrics`: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` và `rllm:mtp_faults_total`. `rllm:prompts_read_ahead_total` đếm số prompt đã vượt lên trước các prompt đang chờ, `rllm:prompts_read_between_total` đếm số prompt được đọc giữa hai khối của prompt khác, còn `rllm:prompt_held_up_seconds_max` là thời gian dài nhất mà một prompt bị các prompt đó giữ lại. `rllm:between_answer_rounds_total` đếm số vòng mà câu trả lời của một prompt đọc xen giữa được sinh trước khối tiếp theo, còn `rllm:between_answer_tokens` là giá trị `N` của `--between-answer-tokens` đang dùng.
