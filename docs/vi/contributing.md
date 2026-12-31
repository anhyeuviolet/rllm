# Đóng góp

[← README](../../README.vi.md) · [English](../en/contributing.md) · **Tiếng Việt** · [简体中文](../zh-CN/contributing.md) · [日本語](../ja/contributing.md)

Câu hỏi, số đo, báo lỗi và mã nguồn đều là đóng góp. Bạn có thể viết bằng tiếng Anh, tiếng Việt, tiếng Trung hoặc tiếng Nhật. Tiếng Anh sẽ tiếp cận được nhiều người đọc nhất.

## Báo lỗi

Hãy gửi kèm các thông tin sau:

- commit đang dùng và những dòng đầu tiên máy chủ in ra;
- loại card và driver (`nvidia-smi`);
- câu lệnh đã chạy, đã xóa khóa;
- một yêu cầu tái hiện được lỗi, càng ngắn gọn càng tốt.

Xóa mọi thông tin riêng tư khỏi prompt và log trước khi đăng. Nếu lỗi cho phép truy cập trái phép vào dữ liệu hoặc máy của người khác, đừng mở issue công khai; hãy dùng mục "Report a vulnerability" trong tab Security của kho mã.

## Thiết lập môi trường

Bộ kiểm thử CPU cần Rust và một trình biên dịch C:

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

GitHub tự chạy các lệnh này cùng bộ kiểm thử của `tools/` cho mỗi lần push và mỗi pull request.

Với một card NVIDIA, trên Linux hoặc Windows:

```bash
cargo test --locked --workspace --release --features rllm-server/testing -- --ignored --test-threads=1 --skip gpu_pair --skip full_scale --skip gpu_time --skip gpu_vision
```

Một số bài kiểm thử trong đó dùng từ 9 đến 14 GB bộ nhớ card. Chạy hết mất khoảng hai giờ trên RTX PRO 5000.

Tên các bài kiểm thử GPU cho biết chúng cần gì:

| Tiền tố | Yêu cầu |
| --- | --- |
| `gpu_` | Một card |
| `gpu_pair_` | Hai card. `RLLM_TEST_PRIMARY_GPU` và `RLLM_TEST_PEER_GPU` chứa chỉ số thiết bị CUDA của chúng, ví dụ 0 và 1 |
| `full_scale_` | Cả hai card của máy tham chiếu đều đang rảnh |
| `gpu_time_` | Đo thời gian mà không kiểm tra đạt/không đạt. Chạy từng bài một với `--nocapture` |

Một vài bài kiểm thử cần checkpoint thật hoặc các tệp tham chiếu quá lớn để đưa vào git, chẳng hạn cho bộ mã hóa ảnh. Chúng được bỏ qua mặc định và sẽ lỗi nếu thiếu tệp. Nếu bạn không chạy được, cứ ghi chú trong pull request để chúng tôi chạy giúp.

Một số bài khác tìm tệp qua các biến dưới đây. Bài chạy trên CPU cần ba biến đầu sẽ được bỏ qua nếu biến chưa đặt:

| Biến | Thư mục chứa |
| --- | --- |
| `RLLM_TOKENIZER` | `tiktoken.model` và `tokenizer_config.json`, ví dụ thư mục checkpoint |
| `RLLM_GATE` | Câu trả lời tham chiếu của vLLM, do `tools/target/ref/run-second.sh` ghi ra |
| `RLLM_CAPTURES` | Yêu cầu ghi lại từ một coding agent, do `tools/capture/run_claude.py` ghi ra |
| `RLLM_VISION_KIT` | Ảnh và dữ liệu tham chiếu cho bộ mã hóa ảnh |

## Gửi thay đổi

1. Với thay đổi lớn hơn một bản sửa lỗi nhỏ, hãy mở issue trước để tránh tốn công vô ích.
2. Mỗi pull request chỉ nên tập trung vào một chủ đề.
3. Thêm một bài kiểm thử sẽ trượt nếu không có thay đổi của bạn.
4. Ghi rõ đã chạy những gì và trên phần cứng nào. "Chưa kiểm thử trên GPU" là câu trả lời hoàn toàn chấp nhận được.

Khi gửi thay đổi, bạn đồng ý phát hành phần đóng góp đó theo [giấy phép MIT](../../LICENSE).

## Các nguyên tắc của mã nguồn

- **Tăng tốc không được làm đổi token.** Mọi tối ưu phải cho ra câu trả lời trùng từng bit, hoặc tách thành chế độ riêng có đo chất lượng đi kèm.
- **Mọi tuyên bố phải có số đo.** Mức tăng tốc chỉ được tính khi lớn hơn nhiễu, so với mốc chuẩn trong cùng một đợt chạy. Những thử nghiệm không thành công cũng đáng ghi lại.
- **Không cấp phát KV cache và bộ nhớ làm việc khi đang sinh token.** Chúng được lập kế hoạch trước khi yêu cầu bắt đầu.
- **Từ chối rõ ràng.** Yêu cầu không thể phục vụ đúng như mô tả phải trả về lỗi nêu rõ tên trường, không xấp xỉ âm thầm.
- **Kiểm tra mã nguồn bên thứ ba.** Ghi rõ nguồn gốc và giữ nguyên thông báo bản quyền.

## Các câu hỏi đang mở

| Chủ đề | Tình trạng hiện tại |
| --- | --- |
| Tăng tốc các vòng 13 đến 16 hàng | Còn để ngỏ. Giảm khoảng 8% thời gian mỗi vòng sẽ ngang vLLM ở kịch bản bốn coding agent (prompt 16K). Rất cần số đo từ card khác |
| Dùng card phụ để tăng dung lượng KV cache | Mong muốn làm, chưa thiết kế. Hai card không có truy cập peer-to-peer |
| KV cache hỗn hợp: một phần FP8, phần còn lại 4-bit | Ưu tiên tiếp theo khi cần thêm dung lượng |
| Yêu cầu ngắn chạy cùng prompt một triệu token | Còn để ngỏ. Với `--read-order between`, vài yêu cầu đầu được đọc xen giữa, khoảng tám prompt 3K token. Các yêu cầu còn lại có thể phải chờ hơn một phút |
| Hỗ trợ mô hình thứ hai | Đang mở. Kích thước mô hình lấy từ cấu hình, nhưng các kernel hiện viết riêng cho Qwen4 |
| Các loại card khác | Chưa rõ. Rất hoan nghênh báo cáo từ cộng đồng |
