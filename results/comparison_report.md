# So sánh phát hiện Botnet IoT thời gian thực

Báo cáo này được sinh từ mô phỏng stream traffic trên dataset.

| Model | Profile | Records | Botnet | Early detection (s) | Detection record | Throughput (rec/s) | Avg batch (s) | CPU avg (%) | RAM avg (%) | Peak RSS (MB) | Model size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost (xgboost_centralized) | centralized | 10000 | 560 | 0.037306 | 2 | 34497.25 | 0.010253 | 100.00 | 95.12 | 252.59 | 0.92 |
| XGBoost (xgboost_edge) | edge | 10000 | 499 | 0.038799 | 2 | 34559.78 | 0.010611 | 86.94 | 93.42 | 251.61 | 0.25 |
| BiLSTM + Attention (bilstm) | centralized | 9993 | 565 | 1.343649 | 91 | 4078.83 | 0.232537 | 52.01 | 93.11 | 515.51 | 0.76 |

## Ghi chú cho phần thảo luận học thuật

- Centralized detection dùng toàn bộ feature và phù hợp server hoặc cloud gateway.
- Edge detection dùng ít feature hơn và model nhỏ hơn để giảm chi phí CPU/RAM.
- Early detection time được đo từ lúc bắt đầu stream đến record đầu tiên được dự đoán là BOTNET.
- Throughput và RSS hỗ trợ phân tích khả năng chạy trên gateway IoT tài nguyên hạn chế.