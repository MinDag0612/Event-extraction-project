### 1. Tính hợp lệ của Span-based Evaluation
- Span-based tương đương về nguyên tắc với Offset-based Evaluation được sử dụng trong các nghiên cứu EE như OneIE và Text2Event.
- Đánh giá cả khả năng trích xuất nội dung và định vị chính xác thông tin trong văn bản.
- Do đó, việc sử dụng Span-based cho Early Stopping, Best Checkpoint Selection và Final Evaluation có cơ sở học thuật và có thể bảo vệ được.
### 2. Hạn chế của LLM trong Span Localization
- Cả 11/11 kết quả LLM hiện có đều tăng điểm khi đánh giá bằng Text-based, với mức tăng từ 12,31 đến 22,11 điểm phần trăm.
- Điều này gợi ý rằng LLM có khả năng trích xuất nội dung tốt hơn khả năng xác định chính xác vị trí token.
- **Cần thống kê các trường hợp đúng text nhưng sai span để củng cố nhận định này.**
### 3. Sự khác biệt về cơ chế xác định Span
- OneIE: Xác định span thông qua sequence labeling.
- Text2Event: Sinh nội dung và khôi phục span thông qua thuật toán.
- LLM: Sinh trực tiếp cả text và span dưới dạng JSON.
Sự khác biệt về cơ chế xác định span có thể là một nguyên nhân khiến LLM gặp bất lợi khi đánh giá bằng Span-based. Tuy nhiên, **đây vẫn là giả thuyết cần kiểm chứng, có thể nói sơ hoặc bỏ qua khi trình bày**.
### 4. Sự khác biệt về độ nhạy đối với Evaluation Metric
- LLM cải thiện nhất quán khi chuyển sang Text-based.
- Baseline gần như không thay đổi trên BKEE và GENEVA, nhưng giảm đáng kể trên PHEE và VHE.
- Điều này cho thấy các nhóm mô hình có mức độ nhạy khác nhau đối với tiêu chí đánh giá.
### 5. Sự thay đổi về hiệu suất tương đối
- Span-based: Baseline vượt LLM trên cả bốn dataset.
- Text-based: Khoảng cách thu hẹp trên BKEE và GENEVA; LLM vượt baseline trên PHEE và VHE theo các kết quả hiện có.
Điều này gợi ý rằng LLM có thể có khả năng trích xuất nội dung cạnh tranh với baseline, mặc dù còn hạn chế về khả năng định vị chính xác.
### 6. Sự ảnh hưởng của đặc trưng Dataset
- Mức chênh lệch giữa hai metric không đồng nhất giữa các dataset.
- Đặc biệt, cả ba baseline trên VHE đều giảm khoảng 30-33 điểm phần trăm khi đánh giá bằng Text-based.
- **Cần kiểm tra tính nhất quán giữa text và span**, tokenization, annotation và post-processing trước khi kết luận về năng lực mô hình.
Insight này có thể liên kết với Dataset-level Analysis và Structure-level Analysis.
### 7. Giá trị của việc sử dụng nhiều góc nhìn đánh giá
- Span-based đo khả năng trích xuất và định vị chính xác.
- Text-based tập trung vào nội dung được trích xuất.
- Việc kết hợp hai góc nhìn giúp đánh giá toàn diện hơn năng lực và hạn chế của Small Language Models.
Không cần thay đổi quy trình thực nghiệm hay fine-tuning lại mô hình. Giữ Span-based làm Primary Evaluation và Text-based làm Supplementary Evaluation.
Research Questions


#### RQ1: How does the choice of evaluation metrics affect the observed performance of small language models in event extraction?
#### RQ2: To what extent does span localization contribute to the performance gap between small language models and conventional event extraction baselines?