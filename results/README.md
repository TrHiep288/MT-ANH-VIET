# Kết quả thực nghiệm

Seq2seq LSTM đã huấn luyện xong với seed 42. Dev BLEU = 19,36 và test BLEU =
21,28 (corpus SacreBLEU, greedy). Checkpoint gốc nằm trong
`runs/seq2seq_b16_seed42/` ở máy huấn luyện và được bàn giao riêng.
Bản sao predictions, config, bản ghi chấm điểm, bảng tổng hợp và phân tích
nằm trong `reports/seq2seq_b16_seed42/`. Chưa có kết quả Transformer để lập bảng so sánh
hai kiến trúc. Không dùng kết quả fixture unit test làm kết quả báo cáo.

Sau huấn luyện, làm theo [quy trình dev → freeze → test](../docs/data-and-evaluation.md).
`scripts/summarize_results.py` tạo `runs.csv` và `summary.md` từ file kết quả thật.
Hai mô hình cần cùng dữ liệu, BPE và giao thức chấm. Khi so thời gian/tốc độ,
cần cùng thiết bị và cách đo. Báo cáo số seed thực tế; không điền ba seed khi
chỉ chạy một seed.
