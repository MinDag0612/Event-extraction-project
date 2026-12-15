# Event Extraction

## Cấu trúc thư mục

- `data/` — Dữ liệu dùng để huấn luyện và đánh giá mô hình.
  - `raw/` — Dữ liệu gốc và các script tải dữ liệu.
  - `curated-v4/datasets/` — Các bộ dữ liệu đã được chuẩn hóa.
- `src/` — Mã nguồn dùng chung cho dự án.
  - `metrics/` — Các hàm chấm điểm và theo dõi kết quả khi huấn luyện.
- `result/` — Kết quả dự đoán của từng mô hình.
  - `baseline/` — Kết quả của OneIE-mBERT, OneIE-PhoBERT và Text2Event.
  - `phi-4-mini/`, `qwen2.5-7b/`, `Qwen3-4B/` — Kết quả của từng LLM.
  - `on-dev-set/` trong mỗi mô hình — Dự đoán và điểm trên tập dev theo epoch.
  - `on-test-set/` trong mỗi mô hình — Dự đoán và điểm trên tập test của checkpoint đã chọn.
- `notebook/` — Các notebook thực nghiệm và kết quả phân tích.
  - `train-and-predict/` — Huấn luyện mô hình và chạy dự đoán.
  - `result-visualize/` — Tính điểm và vẽ biểu đồ trên tập dev và test.
  - `dev_scores/` — Bảng điểm và biểu đồ theo epoch trên tập dev.
  - `test_scores/` — Bảng điểm và biểu đồ so sánh các mô hình trên tập test.
  - `analysis/` — Phân tích kết quả theo từng khía cạnh.
    - `dataset-level/` — Phân tích theo đặc điểm của từng bộ dữ liệu.
    - `metric-level/` — So sánh cách chấm theo span và theo text.
      - `outputs/` — Biểu đồ và bảng CSV của phân tích metric.
    - `structure-level/` — Phân tích theo cấu trúc sự kiện.
    - `task-level/` — Phân tích theo tác vụ phát hiện sự kiện và trích xuất tham số.
