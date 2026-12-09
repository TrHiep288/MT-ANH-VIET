# Phân tích kết quả Seq2seq LSTM + Bahdanau attention

## Thực nghiệm đã chốt

- Dữ liệu: IWSLT'15 Anh–Việt, 132.137 cặp train, 1.553 câu dev, 1.268 câu test.
- Mô hình: Seq2seq LSTM hai tầng với Bahdanau attention; 10.805.672 tham số.
- Huấn luyện: toàn bộ train, batch 16, AMP trên Tesla T4, seed 42. Dừng sớm ở epoch 18 sau bốn epoch không tăng dev BLEU.
- Checkpoint chọn trên dev: epoch 14; dev BLEU **19,3612** (Greedy, tối đa 150 token) và **20,9221** (Beam Search `k=4, α=0,6`, tối đa 149 token).
- Đánh giá cuối trên test (Tesla T4, `batch_size=32`, `FP32`, bật CUDA warm-up): corpus SacreBLEU **21,2894** (Greedy, `273,61` câu/giây) và **22,9964** (Beam4, `179,75` câu/giây), phân biệt hoa/thường, tokenizer 13a, exp smoothing. Các file selection từ dev đều đã được khóa trước khi chấm test.
- Bảng test dùng Beam4 cố định cho Seq2seq và Transformer để đối chiếu ở cùng `k=4` và `α=0,6`. Beam6 đạt dev BLEU cao nhất cho Seq2seq (**21,07** so với **20,92** của Beam4) và chỉ được chấm trên dev.
- Thời gian train ghi nhận: 20.095,3 giây (khoảng 5 giờ 35 phút) trên Tesla T4.

Chỉ có **một seed**, vì vậy chưa thể ước lượng độ lệch chuẩn giữa các lần train. Dev và test là hai tập khác nhau; test BLEU cao hơn dev BLEU không có nghĩa mô hình đã tiếp tục học sau epoch 14.

## Chất lượng theo độ dài câu nguồn

Độ dài ở đây là số từ tách bằng khoảng trắng trong file test đã xử lý, trước khi áp BPE. BLEU từng nhóm dưới đây tính trên bản dịch Greedy theo cùng cấu hình SacreBLEU trên **toàn bộ câu của nhóm**, không lấy trung bình BLEU từng câu (đối chiếu đầy đủ cả Greedy và Beam4 cùng Transformer xem tại [../error_analysis.md](../error_analysis.md)).

| Độ dài nguồn | Số câu | Corpus BLEU |
|---|---:|---:|
| 1–10 từ | 292 | 21,9816 |
| 11–20 từ | 445 | 23,3729 |
| 21–40 từ | 416 | 20,9862 |
| Trên 40 từ | 115 | 18,4876 |

Nhóm trên 40 từ có BLEU thấp nhất. Xu hướng này phù hợp với những lỗi lặp, bỏ ý và dịch sai thuật ngữ quan sát trong các ví dụ dài. Chênh lệch BLEU giữa các nhóm còn chịu ảnh hưởng của chủ đề và độ khó câu, nên không thể quy toàn bộ cho độ dài.

## Phân tích 20 câu

Để tránh chọn ví dụ theo ý muốn, script lấy ngẫu nhiên bằng seed 42 đúng **5 câu ở mỗi nhóm độ dài**. Số dòng dưới đây bắt đầu từ 1 trong tập test; toàn bộ câu nguồn, bản dịch chuẩn và bản dịch mô hình nằm trong [analysis_examples.csv](analysis_examples.csv). Đây là phân tích sau khi đã chấm test, không dùng để chọn lại checkpoint hoặc thay đổi mô hình.

| Nhóm | Dòng test | Nhận xét khi đọc nguồn, reference và dự đoán |
|---|---:|---|
| 1–10 | 81 | Diễn đạt được ý “giúp người Bắc Triều Tiên”; dùng “Bắc Hàn”, một biến thể tên gọi so với reference. |
| 1–10 | 288 | Dịch đúng chủ đề loài chim nhưng lặp số “10,000” hai lần. |
| 1–10 | 502 | Giữ được ý “trở nên thiêng liêng”; đổi đại từ “chúng tôi” thành “chúng ta”. |
| 1–10 | 571 | Câu “And I was scared.” được dịch trọn ý thành “Và tôi đã rất sợ.” |
| 1–10 | 654 | “Come with me” thành “đến với tôi”, mất nghĩa đi cùng. |
| 11–20 | 141 | “Disadvantages” thành “kẻ thù”; thuật ngữ “raveling” và quan hệ nguyên nhân bị diễn đạt sai. |
| 11–20 | 181 | Giữ được ý câu hỏi về người đàn ông đánh đập, nhưng thiếu đối tượng “her” ở cuối. |
| 11–20 | 942 | Tên Richard Turere bị biến thành “Thổ Nhĩ Kỳ”; reference cũng lược bỏ cụm mở đầu “In the trenches.” |
| 11–20 | 1035 | “Entrepreneurs” bị đổi thành “doanh nghiệp” (tổ chức) thay vì người kinh doanh; reference dùng “danh nhân”, cũng cần đọc thận trọng. |
| 11–20 | 1045 | Khung câu đúng, nhưng lặp lỗi thuật ngữ “entrepreneurs” → “doanh nghiệp” thay vì “doanh nhân”. |
| 21–40 | 38 | Mất thông tin “xin tị nạn ở đại sứ quán”; bản dịch sinh các từ sai nghĩa như “bệnh viện ngoại ô”. |
| 21–40 | 125 | Cấu trúc “don’t have to be normal” thành “sẽ không thể bình thường”, đảo nghĩa khả năng/bắt buộc. |
| 21–40 | 637 | Giữ được phần “Tổng thống nước Mỹ” nhưng cụm nghề nghiệp phức tạp ở sau trở nên rối và sai nghĩa. |
| 21–40 | 879 | Câu điều kiện đầu khá sát; “shovel” và hành động trồng cây ở cuối bị dịch sai thành cụm vô nghĩa. |
| 21–40 | 952 | Bắt đầu bằng ý đi tới địa điểm, nhưng địa danh và quan hệ giữa các vế bị biến dạng; có lặp từ. |
| Trên 40 | 87 | Giữ được hình ảnh “cầu nối” ở đầu câu; cần đọc từng vế phía sau vì câu dài có nhiều chi tiết. |
| Trên 40 | 172 | “Steel fibers” bị hiểu thành “người thép”, làm sai thuật ngữ kỹ thuật. |
| Trên 40 | 319 | “Getting poisoned” thành “bị bỏ rơi”; mô hình lặp cấu trúc “lý do” và “nuôi dưỡng”. |
| Trên 40 | 322 | “Vultures” và “feral dogs” bị dịch sai, khiến quan hệ nguyên nhân–hệ quả gần như mất. |
| Trên 40 | 773 | Giữ được ý thu thập nhiều dữ liệu, nhưng lặp “dữ liệu” và diễn đạt các điều kiện phía sau không rõ. |

Các lỗi lặp lại nhiều nhất trong mẫu là **tên riêng/thuật ngữ hiếm**, **câu nhiều vế** và **đại từ hoặc sắc thái ngữ nghĩa**. Một câu có thể truyền đạt đúng ý nhưng khác từ reference; ngược lại, các từ giống reference vẫn có thể che một lỗi phủ định hoặc quan hệ ý.

## Bản đồ attention

- [Dòng 571, câu ngắn](attention_test_0571.png): vùng sáng đi từ “And” → “Và”, “I” → “tôi”, “was” → “đã”, “scared” → “sợ”. Đây là một ví dụ căn chỉnh dễ hiểu và bản dịch đúng ý.
- [Dòng 141, câu trung bình](attention_test_0141.png): nhiều vùng sáng vẫn đi gần đường chéo theo thứ tự nguồn, nhưng các từ như “disadvantages” bị dịch sai. Có căn chỉnh không bảo đảm chọn từ đúng.
- [Dòng 319, câu dài](attention_test_0319.png): attention tập trung lặp lại vào một số vùng nguồn trong lúc đầu ra lặp/đổi nghĩa. Hình cho thấy trọng số mà decoder sử dụng; nó không tự chứng minh nguyên nhân duy nhất của lỗi.

Heatmap dùng **token BPE**, không phải từ hoàn chỉnh. Cột EOS của nguồn và hàng EOS của đích đã được ẩn để dễ đọc; trọng số của các cột còn lại không được chuẩn hóa lại.

SacreBLEU có thể cảnh báo rằng nhiều dòng kết thúc bằng dấu chấm được tách
thành token riêng. Đây là cảnh báo nhận diện hình thức văn bản của bộ dữ liệu
đã token hóa; các phép tính trong báo cáo giữ cùng reference và cấu hình 13a.
Tùy chọn `force=True` ở script phân tích chỉ ẩn cảnh báo, không thay đổi cách
tính BLEU.

## Giới hạn khi so sánh với Transformer

Khi ghép báo cáo nhóm, cần dùng kết quả Transformer trên cùng tập dữ liệu, reference, tokenizer 13a và quy trình chọn checkpoint bằng dev. Thời gian/tốc độ chỉ so trực tiếp khi hai mô hình được đo trên cùng thiết bị và cùng cách đo. Kết quả một seed của Seq2seq chưa cho biết độ biến thiên giữa các lần train.

Lệnh tái tạo bảng ví dụ, BLEU theo độ dài và ba heatmap:

```powershell
.\.venv\Scripts\python.exe scripts\analyze_seq2seq.py --device cpu
```
