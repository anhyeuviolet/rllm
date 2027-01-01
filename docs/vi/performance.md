# Hiệu năng

[← README](../../README.vi.md) · [English](../en/performance.md) · **Tiếng Việt** · [简体中文](../zh-CN/performance.md) · [日本語](../ja/performance.md)

Các con số dưới đây đo trên một máy và một mô hình. Hãy xem đây là "những gì chúng tôi đo được", không phải bảng xếp hạng chung giữa hai máy chủ.

## Môi trường đo

| | |
| --- | --- |
| Ngày đo | 27 tháng 12 năm 2026 |
| Card | RTX PRO 5000 Blackwell 48 GB (card chính) và RTX 5070 Ti 16 GB (card phụ). vLLM chỉ dùng card chính |
| Mô hình | Qwen4-35B-A3B bản FP8, dùng chung một checkpoint cho cả hai |
| rllm | KV cache định dạng FP8, đoán trước MTP từ 0 đến 3 token |
| vLLM | Image `vllm/vllm-openai:qwen4`, KV cache định dạng NVFP4 (4-bit), đoán trước MTP 3 token |
| Lấy mẫu | Temperature 1,0, `top_p` 0,95, `top_k` 20, `min_p` 0,05 |
| Cách đo | Cả hai qua HTTP, trong một đợt chạy theo thứ tự rllm, vLLM, vLLM, rllm, có xen một bản build rllm thứ hai không trình bày ở đây. Lấy giá trị trung vị |

Định dạng KV cache khác nhau vì mỗi máy chủ chạy theo cấu hình dịch vụ thông thường của nó. FP8 chính xác hơn nhưng tốn bộ nhớ hơn.

Một kết quả chỉ tính là hơn hoặc thua khi chênh lệch lớn hơn mức nhiễu giữa các lần chạy. Ngược lại sẽ ghi là "chưa kết luận". Chênh lệch lớn vẫn có thể là chưa kết luận nếu các lần chạy của riêng một máy chủ dao động mạnh đến mức đó.

## Một phiên

| Trường hợp | Chỉ số | rllm | vLLM | Tỉ lệ | Kết quả |
| --- | --- | ---: | ---: | ---: | --- |
| Viết mã | tok/s sinh ra | 264,5 | 216,5 | 1,22 | hơn |
| Giải thích | tok/s sinh ra | 216,3 | 163,2 | 1,33 | hơn |
| Viết truyện | tok/s sinh ra | 159,5 | 109,1 | 1,46 | hơn |
| Prompt 88K token | tok/s đọc vào | 17.963 | 13.429 | 1,34 | hơn |
| Prompt 220K token | tok/s đọc vào | 17.135 | 12.961 | 1,32 | hơn |
| Prompt 255K token | tok/s đọc vào | 16.979 | 12.830 | 1,32 | hơn |
| Agent sửa tệp, prompt 16K | tok/s sinh ra | 255,3 | 256,9 | 0,99 | chưa kết luận |
| Agent sửa tệp, prompt 64K | tok/s sinh ra | 292,3 | 237,5 | 1,23 | hơn |
| Agent sửa tệp, prompt 64K | số giây tới token đầu tiên | 3,59 | 5,01 | 1,40 | hơn |

Tỉ lệ được quy ước sao cho lớn hơn 1 nghĩa là `rllm` tốt hơn, kể cả ở các mục ít giây hơn là tốt hơn.

Tốc độ sinh token sau ba prompt dài và phần lớn các kịch bản agent một phiên khác đều ở mức chưa kết luận nên được lược bỏ.

## Nhiều phiên chạy đồng thời

"Chậm nhất" là tốc độ sinh token của phiên chậm nhất. "Xong hết" là thời gian đến khi mọi phiên đều sinh đủ 1.000 token.

| Trường hợp | Chậm nhất, tok/s: rllm / vLLM | Tỉ lệ | Kết quả | Xong hết, s: rllm / vLLM | Tỉ lệ | Kết quả |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Prompt 86K, 2 phiên | 85,2 / 94,7 | 0,90 | **thua** | 17,19 / 19,57 | 1,14 | hơn |
| Prompt 86K, 3 phiên | 57,5 / 64,9 | 0,89 | **thua** | 23,6 / 26,2 | 1,11 | hơn |
| Prompt 86K, 4 phiên | 43,2 / 48,5 | 0,89 | **thua** | 29,6 / 32,3 | 1,09 | hơn |
| Agent, prompt 16K, 2 phiên | 164,4 / 169,5 | 0,97 | chưa kết luận | 7,75 / 8,27 | 1,07 | chưa kết luận |
| Agent, prompt 16K, 4 phiên | 94,6 / 111,5 | 0,85 | **thua** | 12,50 / 12,32 | 0,99 | chưa kết luận |
| Agent, prompt 64K, 2 phiên | 119,3 / 131,1 | 0,91 | chưa kết luận | 12,23 / 14,91 | 1,22 | hơn |
| Agent, prompt 64K, 4 phiên | 53,0 / 66,4 | 0,80 | chưa kết luận | 23,9 / 25,3 | 1,06 | hơn |

## Những chỗ rllm thua và lý do

- **Thứ tự đọc prompt.** `rllm` đọc xong một prompt rồi mới bắt đầu prompt kế tiếp, trừ khi prompt kế tiếp ngắn hơn nhiều. Phiên đầu tiên nhận token đầu sớm nhưng sau đó sinh chậm trong lúc các prompt khác đang được đọc, kéo tốc độ trung bình của nó xuống. Dù vậy, ở các kịch bản prompt dài, toàn bộ các phiên vẫn xong sớm hơn. Đây là lựa chọn thiết kế, không phải lỗi.
- **Prompt ngắn đứng sau prompt dài.** Các lượt đo này dùng `--read-order short`, mặc định lúc đó, vốn không ngắt ngang một prompt đang đọc dở. Một prompt 3K token gửi vào lúc prompt 220K token đang đọc phải chờ 11,76 s mới có token đầu tiên, so với 1,27 s của vLLM. Mặc định nay là `between`, đọc prompt ngắn vào giữa hai khối của prompt dài. Phần đầu câu trả lời của nó cũng được sinh trước các khối tiếp theo (`--between-answer-tokens`). Đo riêng với mặc định 256 token: một prompt 3K token gửi sau prompt 220K token 1 s sinh xong câu trả lời 200 token sau 1,3 đến 1,5 s, thay vì 8,6 s khi đặt `--between-answer-tokens 0`, và prompt 220K token có token đầu tiên không muộn hơn khi đặt 0. Với câu trả lời 1.500 token, token đầu tiên của prompt 220K token muộn hơn 0,7 s so với khi chạy một mình. Ba prompt như vậy gửi cách nhau 0,4 s đều sinh xong 200 token sau 2,1 đến 2,8 s, thay vì 7,8 đến 8,5 s khi đặt 0; khi đó prompt 220K token muộn hơn 1,4 đến 1,8 s so với khi chạy một mình, thay vì 0,7 s.
- **Các vòng có nhiều hàng.** Với bốn coding agent, mỗi vòng có từ 13 đến 16 hàng, và những vòng này hiện chạy lâu hơn mức đáng lẽ. Ở lần đo sau với 24 vòng mỗi ca, khi mọi prompt đã đọc xong, mỗi phiên sinh 123 tok/s so với 134 của vLLM (prompt 16K) và 129 so với 141 (64K), tức chậm hơn khoảng 0,7 giây cho mỗi 1.000 token. Việc này còn để ngỏ, và chưa biết các card khác ra sao.

## Bộ nhớ

Cấu hình dịch vụ chứa 786.432 token KV cache ở FP8 cùng mô hình, tầng MTP và bộ nhớ làm việc trên card chính, và mức đỉnh phải giữ dưới 48.140 MiB.

## Cách đo lại

[`tools/target/versus.sh`](../../tools/target/versus.sh) chạy lần lượt hai máy chủ trên cùng bộ prompt, còn [`versus.py`](../../tools/target/ref/versus.py) tạo báo cáo. Cần bật đoán trước tường minh:

```bash
RLLM_SERVER_FLAGS='--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 --prefix-cache-gib 13' \
  tools/target/versus.sh GPU-UUID
```

Con số 11,76 s ở trên được đo với `--read-order short`: hãy thêm cờ này vào `RLLM_SERVER_FLAGS` để đo lại.

Kịch bản đo cần Docker, cả hai card đang rảnh, image vLLM nêu trên và hai image dựng từ kho mã này: `rllm-build:cuda13.0` và `rllm-ref:5.27.1` (xem [`tools/target/ref/Dockerfile`](../../tools/target/ref/Dockerfile)). Hãy đặt `RLLM_CKPT` và `RLLM_MANIFEST_DIR` trỏ tới checkpoint và manifest của bạn; phần đầu script liệt kê các biến còn lại.

Nếu bạn chạy lại trên phần cứng khác, dự án rất muốn xem báo cáo dù bên nào thắng. Hãy ghi kèm loại card, driver, commit và phiên bản vLLM.
