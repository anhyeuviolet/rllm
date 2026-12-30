<div align="center">

<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="rllm" src="docs/assets/banner-light.svg" width="760">
</picture>
</h1>

**Một máy trạm. Hai GPU không đồng đều. Mọi tầng của mô hình nằm trên card lớn, card nhỏ vẫn có việc thật để làm.**

<a href="LICENSE"><img alt="giấy phép: MIT" src="https://img.shields.io/badge/gi%E1%BA%A5y%20ph%C3%A9p-MIT-257de0?style=flat-square"></a> <img alt="Rust: 1.88+" src="https://img.shields.io/badge/Rust-1.88%2B-b7410e?style=flat-square&logo=rust&logoColor=white"> <img alt="CUDA: 12.8+" src="https://img.shields.io/badge/CUDA-12.8%2B-5a8f00?style=flat-square&logo=nvidia&logoColor=white"> <img alt="API: OpenAI + Anthropic" src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-6a4ce2?style=flat-square"> <img alt="trạng thái: thử nghiệm" src="https://img.shields.io/badge/tr%E1%BA%A1ng%20th%C3%A1i-th%E1%BB%AD%20nghi%E1%BB%87m-c26a00?style=flat-square">

[Bắt đầu](docs/vi/getting-started.md) · [Máy chủ](docs/vi/server.md) · [Kiến trúc](docs/vi/architecture.md) · [Hiệu năng](docs/vi/performance.md) · [Đóng góp](docs/vi/contributing.md)

[English](README.md) · **Tiếng Việt** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

</div>

---

`rllm` là máy chủ suy luận LLM viết bằng Rust và CUDA, dành cho một máy trạm lắp hai GPU không đồng đều. Máy chủ phục vụ [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) cho cả văn bản lẫn ảnh qua giao diện HTTP chuẩn OpenAI và Anthropic, nên các coding agent và SDK hoạt động ngay mà không cần sửa đổi.

Hầu hết các runtime đều chia đều mô hình lên các card giống nhau. Khi ghép một card 48 GB với một card 16 GB, chúng hoặc bỏ không card nhỏ hoặc bị kéo chậm theo tốc độ của card nhỏ. `rllm` giữ toàn bộ mô hình trên card lớn hơn (card chính) và giao cho card phụ những việc vừa sức: đọc trước các tầng đầu của prompt dài cho card chính, và mã hóa ảnh.

> [!IMPORTANT]
> **Trạng thái: thử nghiệm.** Hiện mới có một mô hình, một máy tham chiếu và một người phát triển chính. Hệ thống đang chạy dịch vụ hằng ngày trên máy đó, nhưng trên máy khác, hãy lường trước là còn nhiều chỗ chưa hoàn thiện. Mọi ý tưởng, số đo trên phần cứng khác và pull request đều được hoan nghênh.

## Hai card chia việc thế nào

```mermaid
flowchart LR
    A["Agent hoặc SDK của bạn"] --> S["Máy chủ HTTP"]
    S --> M["Card chính<br/>cả 40 tầng, KV cache, đoán trước bằng MTP"]
    S --> P["Card phụ<br/>các tầng đầu của prompt dài, ảnh"]
    P --> M
    H["RAM của máy<br/>bảng n-gram, prefix cache"] <--> M
    classDef main stroke:#257de0,stroke-width:3px
    classDef second stroke:#f47230,stroke-width:3px
    class M main
    class P second
```

## Tính năng chính

<table>
<tr>
<td width="50%" valign="top">

**🔌 Hỗ trợ các API phổ biến**<br>`/v1/chat/completions`, `/v1/completions`, `/v1/responses` và `/v1/messages`, hỗ trợ streaming, tool call, reasoning, xuất theo JSON schema, `logprobs` và ảnh.

</td>
<td width="50%" valign="top">

**⚡ Đoán trước token bằng chính tầng MTP của mô hình**<br>Tối đa ba token mỗi vòng. Một bộ điều tiết sẽ chọn số token đoán trước dựa theo văn bản và tải hiện tại. Kết quả trả về trùng từng bit dù bật hay tắt.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**📚 Xử lý ngữ cảnh dài**<br>Mặc định 262.144 token mỗi yêu cầu, và tối đa 1.048.576 token ở định dạng KV cache 4-bit thử nghiệm.

</td>
<td width="50%" valign="top">

**👥 Chạy nhiều phiên cùng lúc**<br>Các phiên dùng chung một vùng gồm các trang KV cache 2 MiB. Phần tiền tố prompt đã đọc được lưu trong kho tiền tố (prefix cache) trên RAM của máy và khôi phục trùng từng bit.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**🛟 Vẫn chạy khi mất card phụ**<br>Nếu card phụ gặp lỗi, việc sinh văn bản vẫn tiếp tục trên riêng card chính.

</td>
<td width="50%" valign="top">

**✅ Tự kiểm khi khởi động**<br>Lúc khởi chạy, máy chủ tự so sánh câu trả lời của mình với bộ đáp án chuẩn và sẽ không nhận yêu cầu nếu có sai lệch.

</td>
</tr>
</table>

## Tốc độ thực tế

So với vLLM trên cùng một máy, qua HTTP, cả hai đều bật MTP, đo ngày 27 tháng 12 năm 2026:

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-vi-dark.svg">
  <img alt="Biểu đồ cột: tốc độ của rllm so với vLLM trong sáu trường hợp. Số liệu nằm ở bảng bên dưới." src="docs/assets/speed-vi-light.svg" width="860">
</picture>

</div>

Tỉ lệ lớn hơn 1 nghĩa là `rllm` nhanh hơn. Tuy nhiên không phải lúc nào cũng nhanh hơn: khi chạy nhiều phiên dài, phiên chậm nhất của `rllm` sinh token chậm hơn vLLM. Các trường hợp đo khác, cấu hình đo và lý do thua được ghi trong [Hiệu năng](docs/vi/performance.md).

<details>
<summary><b>Xem số liệu dạng bảng</b></summary>

| Trường hợp | rllm | vLLM | rllm / vLLM |
| --- | ---: | ---: | ---: |
| Viết mã, một phiên, tok/s | 264,5 | 216,5 | 1,22 |
| Viết truyện, một phiên, tok/s | 159,5 | 109,1 | 1,46 |
| Đọc prompt khoảng 88K token, tok/s | 17.963 | 13.429 | 1,34 |
| Bốn phiên với prompt 86K, số giây đến khi xong tất cả (thấp hơn là tốt hơn) | 29,6 | 32,3 | 1,09 |
| Bốn coding agent với prompt 16K, phiên chậm nhất, tok/s | 94,6 | 111,5 | **0,85** |
| Bốn phiên với prompt 86K, phiên chậm nhất, tok/s | 43,2 | 48,5 | **0,89** |

</details>

## Yêu cầu

| | |
| --- | --- |
| Card chính | Card NVIDIA đủ chỗ chứa mô hình (khoảng 36 GiB) và KV cache. Đã thử nghiệm: RTX PRO 5000 Blackwell 48 GB |
| Card phụ | Tùy chọn. Đã thử nghiệm: RTX 5070 Ti 16 GB |
| RAM của máy | Máy tham chiếu có 64 GB. Riêng bảng n-gram của mô hình đã chiếm khoảng 19 GiB |
| Phần mềm | Linux, driver NVIDIA, cùng Docker hoặc Rust 1.88+ kèm CUDA Toolkit 12.8+ |
| Mô hình | `Qwen/Qwen4-35B-A3B-FP8`. Chưa hỗ trợ mô hình nào khác |

Không có card phù hợp? Bộ kiểm thử CPU chạy được trên mọi máy, và máy chủ có chế độ `--fake` để làm việc với phần HTTP mà không cần GPU.

## Chạy nhanh

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint

hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8

# Chạy một lần cho mỗi checkpoint: kiểm tra tệp và lập kế hoạch phân bổ từng tensor. Đọc toàn bộ checkpoint.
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

[Bắt đầu](docs/vi/getting-started.md) hướng dẫn chi tiết cách chạy bằng Docker, cấu hình một card và các lỗi thường gặp.

## Tài liệu

| | |
| --- | --- |
| [Bắt đầu](docs/vi/getting-started.md) | Biên dịch, chuẩn bị checkpoint, khởi chạy máy chủ |
| [Máy chủ](docs/vi/server.md) | Giao diện HTTP, các cờ cấu hình, xử lý ảnh, vận hành |
| [Kiến trúc](docs/vi/architecture.md) | Cách vận hành hai card, KV cache và cơ chế đoán trước |
| [Hiệu năng](docs/vi/performance.md) | Số đo so với vLLM và cách đo lại |
| [Đóng góp](docs/vi/contributing.md) | Kiểm thử, nguyên tắc mã nguồn, các câu hỏi đang mở |

Tài liệu hướng dẫn có bốn ngôn ngữ.

## Tham gia đóng góp

Những vấn đề dự án muốn trao đổi nhất hiện tại:

- Cách tận dụng card phụ nhỏ hơn để mở rộng dung lượng KV cache thay vì để tăng tốc.
- Cách giảm chi phí cho các vòng 13 đến 16 hàng, nơi `rllm` vẫn đang thua vLLM.
- Nên hỗ trợ mô hình nào tiếp theo, và cần tổng quát hóa phần mã nào cho mô hình đó.

Hãy mở một issue nếu bạn có câu hỏi, số đo hoặc ý tưởng mới. [Đóng góp](docs/vi/contributing.md) hướng dẫn cách gửi thay đổi.

## Giấy phép

[MIT](LICENSE). Thông báo bản quyền cho các thành phần mà `rllm` sử dụng nằm trong [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Trọng số mô hình không thuộc kho mã này và có giấy phép riêng.
