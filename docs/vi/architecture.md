# Kiến trúc

[← README](../../README.vi.md) · [English](../en/architecture.md) · **Tiếng Việt** · [简体中文](../zh-CN/architecture.md) · [日本語](../ja/architecture.md)

Trang này mô tả `rllm` đúng như cách nó đang vận hành hiện tại.

## Bài toán

Máy tham chiếu của dự án lắp một RTX PRO 5000 Blackwell (48 GB) và một RTX 5070 Ti (16 GB). Ba điểm khiến cặp card này khó phối hợp:

1. **Chia đều sẽ lãng phí card chính.** Tensor parallelism chia phần việc ngang nhau cho hai card, nên card phụ quyết định cả dung lượng lẫn tốc độ.
2. **Hai card không trao đổi trực tiếp được.** Driver không hỗ trợ truy cập peer-to-peer giữa chúng, nên mọi dữ liệu truyền qua lại đều phải đi qua RAM của máy.
3. **Bản thân mô hình cũng không đồng đều.** Qwen4-35B-A3B có nhánh dense mà mọi token đều đi qua, một khối mixture of experts trong đó mỗi token chỉ dùng 8 trên 256 expert, và một bảng n-gram lớn mà mỗi token chỉ đọc vài hàng.

Vì vậy `rllm` không chia đều các tầng. Nó đặt từng phần của mô hình vào nơi phù hợp với cách phần đó được sử dụng.

## Phần nào làm việc gì

```mermaid
flowchart LR
    C[Client] --> S[Máy chủ HTTP<br/>hàng đợi, tokenizer, tool call]
    S --> E[Luồng engine]
    E --> M[Card chính<br/>đủ 40 tầng, trang KV, tầng MTP]
    E --> P[Card phụ<br/>các tầng đầu của prompt dài, bộ mã hóa ảnh]
    H[RAM của máy<br/>bảng n-gram, kho tiền tố] --> M
    P --> M
```

- **Card chính:** toàn bộ 40 tầng cùng các expert, các trang KV cache của mọi phiên và tầng MTP.
- **Card phụ (tùy chọn):** đọc các tầng đầu của prompt dài (mặc định 10 tầng) trong khi card chính xử lý khối trước đó, giống một đường ống hai công đoạn. Card phụ cũng giữ bộ mã hóa ảnh.
- **RAM của máy:** bảng n-gram dưới dạng tệp ánh xạ bộ nhớ và kho tiền tố (prefix cache).

Nếu card phụ gặp lỗi, card chính tự đọc prompt một mình và câu trả lời không thay đổi.

## Luồng xử lý một yêu cầu

1. Máy chủ kiểm tra tính hợp lệ của yêu cầu, áp dụng định dạng chat của mô hình rồi tách token.
2. Engine tìm tiền tố khớp dài nhất trong kho tiền tố và khôi phục lại.
3. Engine đọc phần còn lại của prompt theo từng khối. Giữa các khối, những phiên đang sinh token được xen kẽ chạy lượt của mình. Một prompt ngắn hơn nhiều cũng có thể được đọc vào lúc đó, trừ khi `--read-order` chọn cách khác, và những token đầu của câu trả lời khi đó có thêm vòng sinh trước khối tiếp theo (`--between-answer-tokens`).
4. Tiếp theo là giai đoạn sinh token theo từng vòng. Mỗi vòng chạy một bước chung cho tất cả các phiên đang hoạt động.
5. Token trả về luồng máy chủ để giải mã thành văn bản, reasoning và tool call, rồi streaming về client.

## Các tầng và trạng thái

Trong 40 tầng, có 30 tầng hồi quy (Gated DeltaNet) và 10 tầng sparse attention (QSA). Điều này chi phối toàn bộ cách quản lý bộ nhớ:

- **Các tầng hồi quy** giữ một trạng thái kích thước cố định khoảng 62 MiB mỗi phiên, không phụ thuộc độ dài văn bản. Trạng thái này không thể quay lui bằng cách cắt bỏ hàng: muốn hoàn tác một bước, phải có bản sao trạng thái trước bước đó.
- **Các tầng attention** lưu key và value cho từng token: 10.960 byte mỗi token tính trên cả mười tầng ở FP8. Một bộ chỉ mục sẽ chọn ra các nhóm token quan trọng, nên mỗi bước chỉ đọc một phần nhỏ trong số đó.

## KV cache phân trang

Bộ nhớ KV cache là một vùng gồm các trang 2 MiB dùng chung cho mọi phiên. Trước khi bắt đầu, mỗi phiên đặt trước đủ số trang cho độ dài tối đa có thể đạt tới, nên yêu cầu đang chạy không bao giờ lỗi vì thiếu bộ nhớ. Yêu cầu chưa đủ chỗ sẽ nằm chờ.

| Định dạng | Bộ nhớ | Trạng thái |
| --- | --- | --- |
| `bf16` | 2× | Chuẩn đối chiếu cho kiểm thử |
| `fp8` | 1× | Mặc định |
| `fp4`, `fp4b` | 0,58× | Thử nghiệm |

## Kho tiền tố

Các agent thường gửi lặp đi lặp lại cùng một đoạn tiền tố dài. `rllm` lưu KV cache của prompt theo từng khối 2.048 token trên RAM của máy, kèm trạng thái hồi quy tại một vài ranh giới khối. Tiền tố sau khi khôi phục trùng từng bit với tiền tố vừa đọc trực tiếp.

## Đoán trước token bằng tầng MTP

Checkpoint có sẵn một tầng multi-token prediction, tức một tầng phụ nhỏ dự đoán các token sắp tới. Trong mỗi vòng:

1. Tầng MTP đoán trước từ 0 đến 3 token cho mỗi phiên.
2. Mô hình chạy một lượt qua token cuối cùng và các token đoán trước, tối đa 16 hàng cho tất cả các phiên gộp lại.
3. Với mỗi hàng, mô hình tự lấy mẫu token của mình như khi không đoán trước. Token đoán trước được chấp nhận nếu khớp với token đó.
4. Trạng thái và KV cache chỉ tiến lên theo các hàng được chấp nhận.

Vì bước 3 dùng chính mẫu do mô hình tự chọn, đoán trước giúp tiết kiệm thời gian nhưng không thể làm đổi câu trả lời.

Đoán trước cũng tốn thời gian, đặc biệt khi có nhiều phiên. Một **bộ điều tiết** cân đối thời gian thực tế của vòng chạy với tỉ lệ chấp nhận token đoán trước, rồi chọn số token đoán trước cho từng phiên trong mỗi vòng.

## Kernel

Các kernel viết bằng CUDA C++ và được biên dịch lúc chạy cho đúng card đang lắp. Mỗi vòng được ghi lại thành một CUDA graph theo số hàng và khoảng độ dài ngữ cảnh, sau đó phát lại. Hệ thống giữ lại 16 graph dùng gần nhất. KV cache và bộ nhớ làm việc đều được cấp phát trước, nên chỉ khi ghi graph mới thì mới tốn thêm vài MiB.

## Các crate

| Crate | Vai trò |
| --- | --- |
| `rllm-server` | Giao diện HTTP, hàng đợi, tool call, metrics |
| `rllm-runtime` | Thực thi mô hình trên card: nạp mô hình, kernel, phiên, đoán trước, kho tiền tố |
| `rllm-text` | Tokenizer, định dạng chat, lấy mẫu, grammar. Chỉ chạy CPU |
| `rllm-image` | Giải mã và chuẩn bị ảnh. Chỉ chạy CPU |
| `rllm-checkpoint` | Đọc và kiểm tra checkpoint, lập kế hoạch đặt tensor. Chỉ chạy CPU |
| `rllm-pool` | Vùng trang và bộ lập kế hoạch phân bổ, không dùng CUDA |
| `rllm-cuda` | Quản lý sở hữu bộ nhớ và phát hiện thiết bị |
| `rllm-bench-step0` | Công cụ đo phần cứng khởi đầu của dự án |

## Cách kiểm chứng tính đúng đắn

- Từng khối của mô hình được chạy đối chiếu với bản cài đặt chuẩn trong ngưỡng sai số cố định.
- Toàn bộ câu trả lời được so sánh từng token với các mốc chuẩn đã commit.
- Những thay đổi chỉ nhằm tăng tốc bắt buộc phải cho ra token trùng từng bit.
- Các bản build phục vụ thực tế còn phải chạy tải hỗn hợp liên tục trong 24 giờ.
