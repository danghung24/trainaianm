# Phát hiện Botnet IoT thời gian thực

Dự án mô phỏng hệ thống giám sát mạng IoT và phát hiện thiết bị nhiễm botnet bằng phân tích lưu lượng, trích xuất đặc trưng thống kê và xử lý song song. Dataset hiện dùng là `dataset/Merged01.csv`, có dạng CICIoT/Bot-IoT feature CSV với các đặc trưng packet-based và flow-based như protocol, TTL, TCP flags, rate, IAT, packet-size statistics và `Label`.

Nếu chưa có thiết bị IoT thật để capture packet trực tiếp, mỗi dòng CSV được xem như một flow/traffic record đi vào hệ thống theo batch. Cách này vẫn phù hợp để đánh giá early detection time, throughput và mức tiêu thụ tài nguyên.

## Cấu trúc

```text
iot-botnet-realtime/
├── dataset/
│   └── Merged01.csv
├── models/
├── results/
├── src/
│   ├── benchmark_detection.py
│   ├── capture_traffic.py
│   ├── config.py
│   ├── live_capture.py
│   ├── multiprocessing_detection.py
│   ├── producer_consumer_pipeline.py
│   ├── realtime_simulation.py
│   ├── traffic_features.py
│   ├── train_bilstm_attention.py
│   ├── train_xgboost.py
│   └── utils.py
├── requirements.txt
└── requirements-dl.txt
```

## Cài đặt

```bash
pip install -r requirements.txt
```

Live capture cần Wireshark/TShark và `pyshark`. Sau khi cài Wireshark, kiểm tra:

```bash
tshark -v
python -c "import pyshark; print('pyshark ok')"
```

BiLSTM + Attention cần TensorFlow:

```bash
pip install -r requirements-dl.txt
```

Nếu TensorFlow chưa có wheel cho Python hiện tại, hãy dùng Python 3.11 hoặc 3.12 cho script deep learning.

## Luồng xử lý

1. `capture_traffic.py`: mô phỏng capture traffic từ file feature CSV hoặc gom raw packet CSV thành flow/window feature.
2. `traffic_features.py`: trích xuất feature thống kê packet-based và flow-based từ packet log thô.
3. `live_capture.py`: capture packet thật bằng pyshark/TShark và ghi raw packet CSV.
4. `producer_consumer_pipeline.py`: chạy kiến trúc Producer-Consumer gồm capture/read stream, feature extraction và AI inference.
5. `train_xgboost.py`: train hai profile XGBoost:
   - `centralized`: dùng toàn bộ feature số, phù hợp server/cloud gateway.
   - `edge`: dùng ít feature hơn và model nhỏ hơn, phù hợp gateway tài nguyên hạn chế.
6. `train_bilstm_attention.py`: train BiLSTM + Attention trên chuỗi traffic record.
7. `realtime_simulation.py`: mô phỏng phát hiện thời gian thực single process.
8. `multiprocessing_detection.py`: mô phỏng phát hiện thời gian thực với multiprocessing.
9. `benchmark_detection.py`: so sánh model/profile theo early detection time, throughput, CPU/RAM/RSS và model size.

## Nhãn sử dụng

Dataset gốc có nhiều loại tấn công. Project gom về 3 lớp:

| Nhãn gốc | Nhãn mới |
|---|---|
| `BENIGN` | `BENIGN` |
| Chứa `MIRAI` | `BOTNET` |
| Các tấn công còn lại | `OTHER_ATTACK` |

## Capture và trích xuất đặc trưng

Stream trực tiếp từ dataset đã có feature:

```bash
python src/capture_traffic.py --mode auto --max-rows 10000 --batch-size 1000
```

Nếu có packet log thô dạng CSV, dùng mode `packets`. Script nhận các cột phổ biến như `timestamp`, `src_ip`, `dst_ip`, `src_port`, `dst_port`, `protocol`, `length`, `ttl`, `tcp_flags`, `app_protocol`, `Label`.

```bash
python src/capture_traffic.py --input dataset/raw_packets.csv --mode packets --window-seconds 1
```

Output mặc định là `results/captured_features.csv`, có các feature tương thích pipeline train/inference.

Capture packet thật từ card mạng:

```bash
python src/live_capture.py --list-interfaces
python src/live_capture.py --interface "Wi-Fi" --packet-count 1000 --output dataset/live_packets.csv
```

Sau đó chuyển packet thật thành feature:

```bash
python src/capture_traffic.py --input dataset/live_packets.csv --mode packets --output results/live_features.csv --window-seconds 1
```

## Train XGBoost

Train cả hai profile:

```bash
python src/train_xgboost.py --profile both
```

Chạy nhanh với một phần dataset:

```bash
python src/train_xgboost.py --profile both --max-rows 100000
```

## Train BiLSTM + Attention

```bash
python src/train_bilstm_attention.py
```

Tùy chỉnh:

```bash
python src/train_bilstm_attention.py --max-rows 150000 --sequence-length 8 --epochs 12
```

Model này biến stream traffic thành chuỗi record liên tiếp, dùng BiLSTM để học ngữ cảnh hai chiều và attention để tập trung vào các thời điểm quan trọng trong chuỗi.

Mặc định script dùng balanced class weights để giảm ảnh hưởng mất cân bằng nhãn giữa `BENIGN`, `BOTNET` và `OTHER_ATTACK`. Nếu muốn tắt:

```bash
python src/train_bilstm_attention.py --no-class-weight
```

## Mô phỏng thời gian thực

Single process XGBoost:

```bash
python src/realtime_simulation.py --profile centralized --batch-size 1000
python src/realtime_simulation.py --profile edge --batch-size 1000 --delay 0
```

Multiprocessing XGBoost:

```bash
python src/multiprocessing_detection.py --profile centralized --workers 4
python src/multiprocessing_detection.py --profile edge --workers 2
```

Producer-Consumer pipeline với CSV/dataset:

```bash
python src/producer_consumer_pipeline.py --source csv --input dataset/Merged01.csv --profile edge --max-rows 10000 --batch-size 1000
```

Producer-Consumer pipeline với live capture:

```bash
python src/producer_consumer_pipeline.py --source live --interface "Wi-Fi" --profile edge --duration 60 --batch-size 100
```

Pipeline sinh các file `results/producer_consumer_events.csv`, `results/producer_consumer_resource.csv` và `results/producer_consumer_summary.txt`.

So sánh tổng hợp các model/profile đã train:

```bash
python src/benchmark_detection.py --max-rows 100000 --batch-size 1000
```

Nếu đã train BiLSTM và có TensorFlow, benchmark sẽ thêm BiLSTM. Nếu chưa, script tự bỏ qua và vẫn so sánh XGBoost.

## Cách chạy demo 

Mở PowerShell tại thư mục project:

```powershell
cd E:\trainai\iot-botnet-realtime
```

Kiểm tra môi trường Python 3.12 trong `.venv312`:

```powershell
.\.venv312\Scripts\python.exe --version
.\.venv312\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__)"
```

Nếu chỉ cần demo nhanh, nên dùng các tham số `--max-rows` nhỏ để không mất thời gian chờ train quá lâu.

### 1. Capture traffic và tạo feature stream

```powershell
.\.venv312\Scripts\python.exe src\capture_traffic.py --max-rows 5000 --batch-size 1000
```

Nội dung trình bày: dataset được đọc theo batch để mô phỏng traffic IoT đi vào hệ thống realtime. Output mặc định là `results/captured_features.csv`.

### 2. Train model nhanh để demo

Train XGBoost centralized và edge:

```powershell
.\.venv312\Scripts\python.exe src\train_xgboost.py --profile both --max-rows 100000
```

Train BiLSTM + Attention nhanh:

```powershell
.\.venv312\Scripts\python.exe src\train_bilstm_attention.py --max-rows 10000 --sequence-length 8 --epochs 3 --batch-size 256 --lstm-units 32
```

Nếu muốn train kỹ hơn trước buổi báo cáo:

```powershell
.\.venv312\Scripts\python.exe src\train_bilstm_attention.py --max-rows 150000 --sequence-length 8 --epochs 12 --batch-size 256
```

### 3. Demo phát hiện realtime single process

Centralized detection:

```powershell
.\.venv312\Scripts\python.exe src\realtime_simulation.py --profile centralized --max-rows 5000 --batch-size 1000 --delay 0
```

Edge detection:

```powershell
.\.venv312\Scripts\python.exe src\realtime_simulation.py --profile edge --max-rows 5000 --batch-size 1000 --delay 0
```

Nội dung trình bày: `centralized` dùng nhiều feature hơn và phù hợp server/gateway mạnh; `edge` dùng ít feature hơn, model nhỏ hơn và phù hợp thiết bị tài nguyên hạn chế.

### 4. Demo multiprocessing

```powershell
.\.venv312\Scripts\python.exe src\multiprocessing_detection.py --profile edge --max-rows 5000 --batch-size 1000 --workers 2
```

Nội dung trình bày: traffic được chia theo batch và xử lý song song bằng nhiều process để tăng khả năng đáp ứng realtime.

### 5. Demo Producer-Consumer

Chạy Producer-Consumer bằng dataset đã gán nhãn:

```powershell
.\.venv312\Scripts\python.exe src\producer_consumer_pipeline.py --source csv --input dataset\Merged01.csv --profile edge --max-rows 10000 --batch-size 1000
```

Nếu máy đã cài Wireshark/TShark, xem tên interface:

```powershell
.\.venv312\Scripts\python.exe src\live_capture.py --list-interfaces
```

Capture packet thật:

```powershell
.\.venv312\Scripts\python.exe src\live_capture.py --interface "Wi-Fi" --packet-count 1000 --output dataset\live_packets.csv
```

Chạy Producer-Consumer với live capture:

```powershell
.\.venv312\Scripts\python.exe src\producer_consumer_pipeline.py --source live --interface "Wi-Fi" --profile edge --duration 60 --batch-size 100
```

Nội dung trình bày: live capture dùng để chứng minh hệ thống nhận traffic realtime; benchmark phát hiện botnet vẫn dùng dataset có nhãn để đo accuracy, early detection time và resource consumption.

### 6. Benchmark tổng hợp

```powershell
.\.venv312\Scripts\python.exe src\benchmark_detection.py --models xgboost_centralized,xgboost_edge,bilstm --max-rows 10000 --batch-size 1000
```

Các file nên mở khi demo:

```text
results/model_comparison.csv
results/comparison_report.md
results/metrics_xgboost_centralized.txt
results/metrics_xgboost_edge.txt
results/metrics_bilstm_attention.txt
results/producer_consumer_events.csv
results/producer_consumer_resource.csv
results/producer_consumer_summary.txt
```

Kịch bản nói ngắn gọn: hệ thống mô phỏng stream traffic IoT, trích xuất/đọc feature flow-based và packet-based, đưa vào XGBoost centralized, XGBoost edge và BiLSTM + Attention, sau đó so sánh early detection time, throughput, CPU/RAM/RSS và model size để đánh giá realtime detection cũng như khả năng triển khai edge.

## Kết quả sinh ra

```text
models/
├── xgboost_model.pkl
├── scaler.pkl
├── label_encoder.pkl
├── feature_columns.pkl
├── xgboost_edge_model.pkl
├── xgboost_edge_scaler.pkl
├── xgboost_edge_label_encoder.pkl
├── xgboost_edge_feature_columns.pkl
└── bilstm_attention.keras

results/
├── captured_features.csv
├── metrics_xgboost_centralized.txt
├── metrics_xgboost_edge.txt
├── metrics_bilstm_attention.txt
├── resource_usage_single_centralized.csv
├── resource_usage_single_edge.csv
├── resource_usage_multiprocessing_centralized.csv
├── resource_usage_multiprocessing_edge.csv
├── producer_consumer_events.csv
├── producer_consumer_resource.csv
├── producer_consumer_summary.txt
├── benchmark_xgboost_centralized.csv
├── benchmark_xgboost_edge.csv
├── benchmark_bilstm.csv
├── model_comparison.csv
└── comparison_report.md
```

## Chỉ số đánh giá

- Accuracy, precision, recall, F1-score
- Confusion matrix
- Early detection time
- Prediction time và batch processing time
- Throughput records/second
- CPU, RAM hệ thống, RSS của process
- Kích thước model

## Đóng góp học thuật

- So sánh XGBoost truyền thống với BiLSTM + Attention trên dữ liệu traffic dạng chuỗi.
- Đo early detection time thay vì chỉ đánh giá accuracy tĩnh.
- So sánh centralized detection và edge detection bằng khác biệt về số feature, kích thước model, throughput, CPU/RAM và RSS.
- Phân tích khả năng triển khai trên thiết bị tài nguyên hạn chế thông qua profile `edge`.

## Gợi ý trình bày báo cáo

Phần capture traffic có thể trình bày là mô phỏng từ dataset IoT đã trích xuất đặc trưng. Nếu có packet log thật từ Wireshark/tcpdump/Scapy, dùng `capture_traffic.py --mode packets` để gom packet thành flow/window feature trước khi đưa vào model.

Phần phân tích edge nên nhấn mạnh trade-off: profile `edge` hy sinh một phần độ giàu feature để giảm model size và chi phí suy luận, còn `centralized` phù hợp khi gateway/server có tài nguyên lớn hơn.

## Gợi ý lab/demo thực tế

Hướng dẫn chi tiết từng bước triển khai VMware, chạy live capture và danh sách ảnh cần chụp cho báo cáo nằm ở:

```text
docs/vmware_lab_guide.md
```

Cấu hình tối thiểu:

- Máy chính chạy detector và Wireshark/TShark.
- Một máy ảo Ubuntu nhẹ đóng vai thiết bị IoT.
- Máy host hoặc máy ảo khác tạo traffic benign/traffic cường độ cao.

Traffic benign:

```bash
ping 8.8.8.8
curl http://example.com
```

Traffic cường độ cao để mô phỏng bất thường trong lab:

```bash
ping -f <detector_ip>
```

Khi báo cáo, nên nói rõ: live capture chứng minh khả năng nhận traffic thật theo thời gian thực; phần đánh giá accuracy/F1 dùng dataset CICIoT/Bot-IoT đã có nhãn.
