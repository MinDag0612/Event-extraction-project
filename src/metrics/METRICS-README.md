# Span-based và Text-based

Hai cách chấm khác nhau ở cách xác định trigger và argument có khớp với nhãn chuẩn (gold) hay không.

- **Span-based** (`Evaluator`) yêu cầu trùng cả vị trí bắt đầu và kết thúc của token `[start, end)`. Vị trí bắt đầu từ 0 và không bao gồm `end`. Hai span chỉ trùng một phần không được tính điểm.
- **Text-based** (`TextBasedEvaluator`) yêu cầu trường `text` giống hệt nhau, kể cả chữ hoa, chữ thường và khoảng trắng. Vị trí token không ảnh hưởng đến điểm.

Ví dụ với trigger gold `"bought"` có span `[1, 2]` trong câu `John bought a car`:

| Trigger dự đoán | Span dự đoán | Span-based | Text-based |
|---|---|---|---|
| `bought` | `[1, 2]` | Đúng | Đúng |
| `bought` | `[2, 3]` | Sai | Đúng |
| `Bought` | `[1, 2]` | Đúng | Sai |

Trong cùng một mẫu, các kết quả có cùng khóa so khớp chỉ được tính một lần. Vì vậy, nếu `bought` xuất hiện ở hai vị trí, Text-based chỉ đếm một trigger khi tính TI.

## Các chỉ số đánh giá sự kiện

| Chỉ số | Điều kiện khớp |
|---|---|
| TI | Trigger |
| TC | Trigger và loại sự kiện |
| AI | Argument, loại sự kiện và toàn bộ trigger của sự kiện |
| AC | Như AI và đúng vai trò của argument |

**Avg F1** là trung bình cộng F1 của TI, TC, AI và AC.

**Khi đọc biểu đồ**, `metric-level` dùng hai cách chấm trên cùng prediction test. Riêng `result-visualize` dùng `EarlyStoppingEvaluator` theo cấu hình lúc train. Cách này chấm theo span và bỏ điều kiện khớp trigger ở AI và AC.
