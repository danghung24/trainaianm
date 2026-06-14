# Huong dan trien khai VMware de kiem tra va chup hinh bao cao

Tai lieu nay huong dan cach dung VMware de tao traffic that tu mot may ao Ubuntu, capture packet tren Windows host, trich xuat feature, chay Producer-Consumer realtime pipeline va chup cac bang chung can dua vao bao cao.

## 1. Topology lab khuyen nghi

Dung mo hinh don gian:

```text
Windows Host
+-- Chay project detector Python
+-- Cai Wireshark/TShark de capture traffic
+-- VMware Workstation
    +-- Ubuntu VM dong vai thiet bi IoT
```

Cau hinh Ubuntu VM:

- Network Adapter: `NAT`
- RAM: toi thieu 2 GB
- CPU: 1-2 cores
- OS: Ubuntu Desktop hoac Ubuntu Server

Ly do dung NAT: Windows host co the capture traffic qua adapter VMware NAT, thuong la `VMware Network Adapter VMnet8`.

Anh nen chup:

- So do topology Windows Host + Ubuntu IoT VM + NAT/VMnet8.
- Man hinh VMware Network Adapter cua Ubuntu VM dang chon `NAT`.
- Man hinh VMware dang bat Ubuntu VM.

## 2. Chuan bi Windows host

Mo PowerShell tai thu muc project:

```powershell
cd E:\trainai\iot-botnet-realtime
```

Kiem tra Python va cac thu vien chinh:

```powershell
.\.venv312\Scripts\python.exe --version
.\.venv312\Scripts\python.exe -c "import pyshark; print('pyshark ok')"
.\.venv312\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__)"
```

Cai Wireshark/TShark:

1. Tai Wireshark ban Windows.
2. Khi cai, chon them `TShark`.
3. Dong va mo lai PowerShell.
4. Kiem tra:

```powershell
tshark -v
```

Kiem tra interface co the capture:

```powershell
.\.venv312\Scripts\python.exe src\live_capture.py --list-interfaces
```

Chon interface lien quan VMware, thuong la:

```text
VMware Network Adapter VMnet8
```

Neu muon bat traffic Wi-Fi that, co the chon:

```text
Wi-Fi
```

Anh nen chup:

- Ket qua `tshark -v`.
- Ket qua `live_capture.py --list-interfaces`.
- Dong interface `VMware Network Adapter VMnet8` hoac interface ban chon.

## 3. Chuan bi Ubuntu VM

Trong Ubuntu VM, kiem tra dia chi IP:

```bash
ip addr
```

Kiem tra ket noi Internet:

```bash
ping -c 4 8.8.8.8
curl http://example.com
```

Cai cong cu tao traffic nhe:

```bash
sudo apt update
sudo apt install -y curl iperf3
```

Anh nen chup:

- Ubuntu VM chay `ip addr`.
- Ubuntu VM chay `ping -c 4 8.8.8.8`.
- Ubuntu VM chay `curl http://example.com`.

## 4. Demo live capture packet that

Tren Windows host, chay capture packet tu VMware adapter. Thay `"VMware Network Adapter VMnet8"` bang dung ten interface cua may ban:

```powershell
.\.venv312\Scripts\python.exe src\live_capture.py --interface "VMware Network Adapter VMnet8" --packet-count 1000 --output dataset\live_packets.csv
```

Trong luc lenh capture dang chay, qua Ubuntu VM tao traffic:

```bash
ping -c 20 8.8.8.8
curl http://example.com
```

Sau khi capture xong, kiem tra file packet:

```powershell
Get-Content dataset\live_packets.csv -TotalCount 10
```

File `dataset/live_packets.csv` can co cac cot:

```text
timestamp,src_ip,dst_ip,src_port,dst_port,protocol,length,ttl,tcp_flags,app_protocol
```

Noi dung ghi bao cao:

> Packet that tu Ubuntu VM duoc capture bang TShark/pyshark tren Windows host va ghi thanh raw packet CSV de dua vao buoc trich xuat dac trung.

## 5. Trich xuat feature tu packet that

Chay:

```powershell
.\.venv312\Scripts\python.exe src\capture_traffic.py --input dataset\live_packets.csv --mode packets --output results\live_features.csv --window-seconds 1
```

Kiem tra output:

```powershell
Get-Content results\live_features.csv -TotalCount 10
```

File `results/live_features.csv` nen co cac feature nhu:

```text
Protocol Type,Rate,IAT,Tot size,syn_count,ack_count,AVG,Std,Variance
```


Noi dung ghi bao cao:

> Packet that duoc gom theo flow/window 1 giay, sau do tinh cac dac trung thong ke nhu protocol, rate, IAT, kich thuoc packet va so luong TCP flags.

## 6. Demo Producer-Consumer bang dataset co nhan

Day la demo quan trong nhat de chung minh realtime detection co alert BOTNET.

Chay:

```powershell
.\.venv312\Scripts\python.exe src\producer_consumer_pipeline.py --source csv --input dataset\Merged01.csv --profile edge --max-rows 10000 --batch-size 1000
```

Ket qua can thay:

```text
[ALERT] BOTNET detected ...
Total records: ...
Total botnet records: ...
Early detection time: ...
Events log: results\producer_consumer_events.csv
Resource log: results\producer_consumer_resource.csv
Summary: results\producer_consumer_summary.txt
```

Mo file summary:

```powershell
Get-Content results\producer_consumer_summary.txt
```

Mo file resource:

```powershell
Get-Content results\producer_consumer_resource.csv
```


Noi dung ghi bao cao:

> Dataset stream duoc dua qua kien truc Producer-Consumer gom Producer, Feature Extractor va AI Inference. He thong phat hien BOTNET trong stream va ghi nhan early detection time cung tai nguyen CPU/RAM/RSS.

## 7. Demo Producer-Consumer voi live capture

Chay tren Windows host:

```powershell
.\.venv312\Scripts\python.exe src\producer_consumer_pipeline.py --source live --interface "VMware Network Adapter VMnet8" --profile edge --duration 60 --batch-size 100
```

Trong Ubuntu VM tao traffic:

```bash
ping -c 50 8.8.8.8
curl http://example.com
```

Luu y quan trong:

- Live traffic that thuong khong co nhan `BOTNET`.
- Muc tieu cua buoc nay la chung minh pipeline nhan packet that realtime va chay inference.
- Phan accuracy, F1-score va confusion matrix van phai dung dataset da gan nhan.


Noi dung ghi bao cao:

> Live capture duoc dung de chung minh kha nang nhan va xu ly traffic that theo thoi gian thuc. Phan danh gia dinh luong ve do chinh xac duoc thuc hien tren dataset co nhan.

## 8. Benchmark Centralized vs Edge vs BiLSTM

Chay benchmark:

```powershell
.\.venv312\Scripts\python.exe src\benchmark_detection.py --models xgboost_centralized,xgboost_edge,bilstm --max-rows 10000 --batch-size 1000
```

Mo file ket qua:

```powershell
Get-Content results\model_comparison.csv
Get-Content results\comparison_report.md
```

Anh nen chup:

- Terminal benchmark co alert cua cac model.
- File `results/model_comparison.csv`.
- File `results/comparison_report.md`.

Cot can dua vao bang bao cao:

- `early_detection_time_seconds`
- `throughput_records_per_second`
- `avg_cpu_percent`
- `avg_ram_percent`
- `peak_process_rss_mb`
- `model_size_mb`

Huong phan tich:

- XGBoost edge: model nho, inference nhanh, phu hop gateway/edge.
- XGBoost centralized: dung nhieu feature hon, phu hop server/gateway manh.
- BiLSTM + Attention: nang hon, throughput thap hon, nhung hoc duoc chuoi traffic.



## 10. Cau trinh bay ngan khi bao ve

Co the noi:

> Em trien khai lab bang VMware, trong do Ubuntu VM dong vai thiet bi IoT tao traffic that. Windows host chay detector, dung TShark/pyshark de capture packet tren VMware adapter. Packet that duoc chuyen thanh feature flow-based va packet-based. Voi phan danh gia co nhan, em dung dataset CICIoT/Bot-IoT stream qua kien truc Producer-Consumer de do early detection time, CPU/RAM/RSS va throughput. Sau do em so sanh XGBoost centralized, XGBoost edge va BiLSTM + Attention de phan tich kha nang chay tren edge device va centralized server.

## 11. Xu ly loi thuong gap

### Loi: TShark was not found on PATH

Cach xu ly:

1. Cai Wireshark va chon thanh phan `TShark`.
2. Mo PowerShell moi.
3. Chay lai:

```powershell
tshark -v
```

Neu van loi, them thu muc cai Wireshark vao PATH, thuong la:

```text
C:\Program Files\Wireshark
```

### Loi: khong thay traffic tu VM

Cach xu ly:

- Dam bao VM dang dung `NAT`.
- Chon dung interface `VMware Network Adapter VMnet8`.
- Trong Ubuntu VM, tao traffic trong luc Windows dang capture.
- Thu capture tren interface `Wi-Fi` neu VM dung bridged mode.

### Producer-Consumer live khong co BOTNET alert

Day khong phai loi. Traffic that trong lab khong co nhan botnet va co the khong giong dataset attack. Dung live capture de chung minh realtime pipeline; dung dataset co nhan de do accuracy/F1 va early detection.
