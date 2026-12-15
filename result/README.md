# Quy ước lưu prediction

Mỗi model (`result/<model>/`) hoặc baseline (`result/baseline/<tên>/`) có hai thư mục ngang cấp. Ví dụ với Phi-4-mini trên GENEVA:

```text
phi-4-mini/
├── on-dev-set/
│   └── geneva/dev-epochs/
│       ├── epoch-01.jsonl
│       ├── ...
│       └── epoch-10.jsonl
└── on-test-set/test_predictions/
    ├── test_scores.json
    └── GENEVA/GENEVA-epoch-10-baseline.jsonl
```

- **Dev** — Lưu một file prediction cho mỗi epoch đã train, từ 01 đến epoch cuối, để vẽ đồ thị tuning. Text2Event dùng `.json`. File điểm số không thay thế prediction.
- **Test** — Với mỗi dataset đã train, chọn epoch tốt nhất trên dev rồi lưu prediction trên test theo mẫu `<DATASET>/<DATASET>-epoch-<N>-baseline.jsonl`. Dùng các file này để so sánh model. Nếu có `test_scores.json`, giữ `best_epoch` và `prediction_file` khớp với file thực tế.
- **Khi thêm kết quả** — Giữ tên dataset viết thường ở dev và viết hoa ở test. Có thể lưu thêm log, checkpoint và file khác. Nếu thiếu prediction, báo rõ model, dataset và epoch bị thiếu, không sao chép kết quả của epoch khác để điền vào.
