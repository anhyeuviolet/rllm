# Bắt đầu

[← README](../../README.vi.md) · [English](../en/getting-started.md) · **Tiếng Việt** · [简体中文](../zh-CN/getting-started.md) · [日本語](../ja/getting-started.md)

Trang này hướng dẫn từ lúc clone kho mã đến khi máy chủ chạy xong, với giả định môi trường là Linux và có một card NVIDIA đủ chứa toàn bộ mô hình.

## Yêu cầu

- **Card chính:** phần trọng số chiếm khoảng 36 GiB, chưa tính KV cache và bộ nhớ làm việc. Toàn bộ mô hình mới chỉ được chạy trên RTX PRO 5000 Blackwell (48 GB).
- **Card phụ:** tùy chọn. Dự án kiểm thử bằng RTX 5070 Ti (16 GB).
- **RAM của máy:** bảng n-gram của mô hình là tệp ánh xạ bộ nhớ (mapped file) nặng khoảng 19 GiB và phải nằm thường trực trong RAM. Kho tiền tố (prefix cache) chiếm thêm tối đa 16 GiB theo mặc định (`--prefix-cache-gib`).
- **Bộ công cụ:** Rust 1.88 trở lên, trình biên dịch C và CUDA Toolkit 12.8 trở lên. Máy tham chiếu dùng 13.0. Thư viện CUDA được nạp lúc chương trình chạy, còn các kernel được biên dịch bằng NVRTC ở lần khởi động đầu tiên. Riêng bước biên dịch chương trình thì không cần CUDA.
- **Checkpoint:** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) trên Hugging Face, tải đủ toàn bộ tệp đúng revision bên dưới. Checkpoint chiếm khoảng 60 GB trên đĩa.

Trên Windows vẫn có thể phát triển và chạy kiểm thử, dùng card NVIDIA nhỏ hoặc không cần card. Bộ kiểm thử trên card ở Windows tìm thư viện của đúng CUDA Toolkit 13.0. Tuy nhiên mô hình đầy đủ chưa từng được phục vụ trên Windows.

## 1. Biên dịch

```bash
git clone https://github.com/anhyeuviolet/rllm.git
cd rllm
cargo build --release --locked -p rllm-server -p rllm-checkpoint
```

## 2. Tải checkpoint và tạo manifest

`checkpoint-manifest` kiểm tra checkpoint và ghi lại vị trí phân bổ của từng tensor. Công cụ này chạy trên CPU và chỉ cần chạy một lần cho mỗi checkpoint.

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
  --local-dir /path/to/Qwen4-35B-A3B-FP8
mkdir -p ~/rllm-manifest
target/release/checkpoint-manifest --checkpoint /path/to/Qwen4-35B-A3B-FP8 --out ~/rllm-manifest \
  --text-only --verify-hashes --source tools/target/ref/qwen4-35b-a3b-fp8.source.json
```

Bắt buộc phải có `--text-only`. MTP và xử lý ảnh vẫn hoạt động bình thường với manifest này. `--verify-hashes` đọc toàn bộ checkpoint; tệp tự kiểm trong kho mã chỉ khớp với manifest tạo bằng cờ này. `--source` đối chiếu mọi tệp với danh sách đã ghi nhận, nên revision khác có thể bị từ chối. Thư mục đầu ra không được chứa tệp từ lần chạy trước.

## 3. Khởi chạy máy chủ

```bash
target/release/rllm-server /path/to/Qwen4-35B-A3B-FP8 ~/rllm-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 \
  --self-check tools/target/runtime/self-check.fp8.json
```

`--kv-pages` và `--workspace-mib` ở trên dành cho card chính 48 GB. Nếu không đủ bộ nhớ, vì dùng card khác hay cờ khác, máy chủ dừng với mã thoát 10 và thông báo cho biết số trang vừa với card. Nếu bỏ `--kv-pages`, máy chủ tự lấy số trang nhiều nhất còn vừa cạnh `--mtp` và ghi con số đó vào nhật ký.

Máy chủ lắng nghe tại `127.0.0.1:8082`, nạp mô hình, tự hỏi một vài câu rồi so sánh kết quả với tệp tự kiểm. Trong lúc chưa xong, `/health` trả về 503. Trên máy tham chiếu, bước này mất khoảng một phút.

Các tùy chọn thường dùng:

| Nhu cầu | Thêm cờ |
| --- | --- |
| Chỉ dùng card chính | `--single-gpu` |
| Tự chỉ định card | `--gpu UUID --front-gpu UUID`, lấy UUID từ `nvidia-smi -L`. Nếu không có `--gpu`, card chính là card đầu tiên CUDA liệt kê, có thể không phải card lớn hơn |
| Ít phiên hơn hoặc ngữ cảnh ngắn hơn để giảm bộ nhớ KV cache | `--sessions 2 --context 131072` |
| Tắt bộ mã hóa ảnh | `--no-vision` |
| Xử lý ảnh không cần card phụ | `--single-gpu --vision-on-main`, và `--kv-pages 3200` thay cho 4110 (bộ mã hóa ảnh tốn khoảng 1,6 GiB trên card chính) |
| Lắng nghe qua mạng | `--listen 0.0.0.0:8082`, kèm khóa trong biến môi trường `NINFER_KEY` |

Chạy `rllm-server --help` để xem toàn bộ danh sách cờ. Trang [Máy chủ](server.md) giải thích chi tiết các cờ quan trọng.

Mỗi tệp tự kiểm gắn với các tệp của một checkpoint và một định dạng KV cache cụ thể. Checkpoint đã fine-tune hoặc định dạng `--kv-format` khác cần tệp tự kiểm riêng: tạo bằng `--write-self-check FILE`, kiểm tra nội dung văn bản trong đó, rồi mới đem dùng với `--self-check FILE`. Checkpoint đã fine-tune còn cần danh sách tệp của riêng nó để tạo manifest:

```bash
python3 tools/target/ref/own_lock.py /path/to/your-checkpoint ~/your-files.json
mkdir -p ~/your-manifest
target/release/checkpoint-manifest --checkpoint /path/to/your-checkpoint --out ~/your-manifest \
  --text-only --verify-hashes --source ~/your-files.json
target/release/rllm-server /path/to/your-checkpoint ~/your-manifest --mtp \
  --kv-pages 4110 --workspace-mib 512 --write-self-check ~/your-self-check.json
```

## 4. Thử gửi yêu cầu

```bash
curl http://127.0.0.1:8082/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Dùng OpenAI SDK cho Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8082/v1", api_key="unused")
answer = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a haiku about VRAM."}],
)
print(answer.choices[0].message.content)
```

## Chạy bằng Docker

Kho mã có sẵn Dockerfile của các image mà dự án đang dùng. Image thứ nhất chứa bộ công cụ biên dịch; image thứ hai chỉ chứa máy chủ.

```bash
export RLLM_SRC=$PWD
tools/target/run.sh build-image                      # CUDA toolkit và Rust: rllm-build:cuda13.0
tools/target/run.sh cpu cargo fetch --locked         # nạp sẵn các crate vào volume
docker pull ubuntu:24.04
tools/target/rllm-service.sh build                   # máy chủ: tiny-rllm:local

export RLLM_CKPT=/path/to/Qwen4-35B-A3B-FP8 RLLM_MANIFEST=$HOME/rllm-manifest
RLLM_OUT=$RLLM_MANIFEST tools/target/manifest.sh --verify-hashes    # nếu chưa có manifest
export RLLM_GPU=GPU-... RLLM_PEER_GPU=GPU-...        # để trống RLLM_PEER_GPU nếu chỉ dùng một card
export RLLM_VISION=on                                # bỏ dòng này nếu chỉ dùng văn bản
# xử lý ảnh với một card: export RLLM_SERVER_FLAGS='--vision-on-main --kv-pages 3200 --min-capacity 1'
tools/target/rllm-service.sh up                      # cổng 18082
tools/target/rllm-service.sh status
tools/target/rllm-service.sh down
```

Lệnh `up` tạo một khóa và lưu vào `~/rllm/service/up-key.env` cho đến khi chạy `down`. Client phải gửi kèm khóa này. Script sẽ từ chối khởi chạy nếu có tiến trình khác đang tính toán trên một trong hai card.

Các script này được viết riêng cho một máy. Giá trị mặc định như giới hạn bộ nhớ, kích thước và tên đều khớp với máy tham chiếu. Hãy đọc phần đầu tệp [`rllm-service.sh`](../../tools/target/rllm-service.sh) trước khi dùng trên máy khác.

## Khi không có GPU phù hợp

```bash
cargo test --locked --workspace                                         # kiểm thử CPU
cargo run --release -p rllm-server -- /path/to/Qwen4-35B-A3B-FP8 --fake  # phần HTTP với câu trả lời cố định
```

`--fake` chỉ đọc các tệp nhỏ của checkpoint như tokenizer và cấu hình, không cần tệp trọng số.

## Khi máy chủ không khởi chạy

| Mã thoát | Ý nghĩa | Cách xử lý |
| ---: | --- | --- |
| 10 | Sai cờ hoặc cấu hình, hoặc thiếu tệp tự kiểm / tệp tự kiểm tạo cho checkpoint hay định dạng KV cache khác | Dòng cuối thường ghi rõ lỗi. Cờ không hợp lệ sẽ in toàn bộ văn bản trợ giúp |
| 11 | Không tìm thấy card dùng được | Kiểm tra driver, `CUDA_VISIBLE_DEVICES` và các UUID |
| 12 | Không đủ bộ nhớ để nạp | Kiểm tra xem có chương trình khác đang dùng card không, hoặc thử giảm `--sessions` hay `--context` |
| 13 | Checkpoint hoặc manifest bị thiếu hay không hợp lệ | Tạo lại manifest từ checkpoint này |
| 14 | Câu trả lời sai trong bước tự kiểm | Đây là lỗi thật. Đừng tắt bước tự kiểm cho qua |
| 15 | Cổng đã có tiến trình khác dùng | Dùng `--listen` để chọn cổng khác |
| 1 | Mọi lỗi khác, chẳng hạn mô hình hỏng giữa chừng khi đang phục vụ | Đọc những dòng cuối của log rồi khởi động lại |

Nếu vẫn chưa xử lý được, hãy mở một issue kèm những dòng đầu tiên máy chủ in ra, kết quả `nvidia-smi` và câu lệnh bạn đã chạy (đã xóa khóa).
