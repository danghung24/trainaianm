from copy import deepcopy
from datetime import datetime
from pathlib import Path
import shutil

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "Bao_cao_IoT_Botnet_Detection.docx"
SOURCE_BACKUP = ROOT / "Bao_cao_IoT_Botnet_Detection_backup_20260604_104758.docx"


def set_cell(cell, text):
    cell.text = str(text)


def set_row(table, row_idx, values):
    row = table.rows[row_idx]
    for cell, value in zip(row.cells, values):
        set_cell(cell, value)


def fmt(value, digits=6):
    return f"{float(value):.{digits}f}"


def fmt2(value):
    return f"{float(value):.2f}"


def find_para(doc, startswith=None, contains=None):
    for p in doc.paragraphs:
        text = p.text.strip()
        if startswith and text.startswith(startswith):
            return p
        if contains and contains in text:
            return p
    return None


def replace_para_contains(doc, needle, new_text):
    for p in doc.paragraphs:
        if needle in p.text:
            p.text = new_text
            return True
    return False


def insert_paragraph_after(paragraph, text="", style=None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style:
        new_para.style = style
    if text:
        new_para.add_run(text)
    return new_para


def add_text_before(target, text, style=None):
    p = target.insert_paragraph_before(text)
    if style:
        p.style = style
    return p


def add_picture_before(target, image_path, width_inches=5.8):
    p = target.insert_paragraph_before("")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(image_path), width=Inches(width_inches))
    return p


def add_caption_before(target, caption):
    p = target.insert_paragraph_before(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def main():
    if not SOURCE_BACKUP.exists():
        raise FileNotFoundError(
            f"Source backup not found: {SOURCE_BACKUP}. "
            "Keep the backup created before editing the report."
        )

    preserve_current = ROOT / (
        "Bao_cao_IoT_Botnet_Detection_pre_rebuild_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    )
    if REPORT.exists():
        shutil.copy2(REPORT, preserve_current)

    model_df = pd.read_csv(ROOT / "results" / "model_comparison.csv")
    single_df = pd.read_csv(ROOT / "results" / "resource_usage_single_edge.csv")
    multi_df = pd.read_csv(ROOT / "results" / "resource_usage_multiprocessing_edge.csv")
    producer_resource_df = pd.read_csv(ROOT / "results" / "producer_consumer_resource.csv")
    live_packets_rows = len(pd.read_csv(ROOT / "dataset" / "live_packets.csv"))
    live_features_rows = len(pd.read_csv(ROOT / "results" / "live_features.csv"))

    producer_summary = {}
    summary_path = ROOT / "results" / "producer_consumer_summary.txt"
    for line in summary_path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            producer_summary[key.strip()] = value.strip()

    images = [
        ("Screenshot 2026-06-03 154210.png", "Hình 4.10. Ubuntu VM kiểm tra địa chỉ IP trong lab VMware"),
        ("Screenshot 2026-06-03 154301.png", "Hình 4.11. Ubuntu VM kiểm tra kết nối Internet bằng ping"),
        ("Screenshot 2026-06-03 154556.png", "Hình 4.12. Ubuntu VM tạo traffic HTTP bằng curl"),
        ("Screenshot 2026-06-03 154747.png", "Hình 4.13. Danh sách interface capture từ TShark/pyshark"),
        ("Screenshot 2026-06-04 095239.png", "Hình 4.14. Capture 1000 packet từ VMware Network Adapter VMnet8"),
        ("Screenshot 2026-06-04 095939.png", "Hình 4.15. Ubuntu VM tạo traffic ICMP và HTTP trong khi capture"),
        ("Screenshot 2026-06-04 100017.png", "Hình 4.16. Nội dung file live_packets.csv sau khi capture packet thật"),
        ("Screenshot 2026-06-04 100339.png", "Hình 4.17. Trích xuất feature từ live_packets.csv sang live_features.csv"),
        ("Screenshot 2026-06-04 101334.png", "Hình 4.18. Producer-Consumer phát hiện BOTNET trên dataset stream"),
        ("Screenshot 2026-06-04 102010.png", "Hình 4.19. Ubuntu VM tạo traffic trong lúc chạy live Producer-Consumer"),
        ("Screenshot 2026-06-04 102042.png", "Hình 4.20. Producer-Consumer với live capture trên VMnet8"),
    ]

    doc = Document(SOURCE_BACKUP)

    fig_anchor = find_para(doc, startswith="Hình 4.9.")
    if fig_anchor:
        current = fig_anchor
        for _, caption in images:
            current = insert_paragraph_after(current, caption)
        insert_paragraph_after(
            current,
            "Bảng 4.5. Kết quả live capture và Producer-Consumer trong lab VMware",
        )

    replace_para_contains(
        doc,
        "Báo cáo sử dụng dữ liệu kết quả train trong thư mục results",
        "Báo cáo sử dụng dữ liệu kết quả train và triển khai trong thư mục results, bao gồm captured_features.csv, live_packets.csv, live_features.csv, các báo cáo metrics của XGBoost centralized, XGBoost edge, BiLSTM + Attention, log benchmark thời gian thực, log Producer-Consumer và log resource usage. Ba hướng mô hình được so sánh gồm XGBoost centralized, XGBoost edge và BiLSTM + Attention; phần VMware được dùng để chứng minh khả năng capture traffic thật và xử lý realtime.",
    )
    replace_para_contains(
        doc,
        "Kết quả cho thấy XGBoost centralized đạt accuracy 99,065%",
        "Kết quả cho thấy XGBoost centralized đạt accuracy 99,065%, F1-score BOTNET 0,9978 và kích thước mô hình khoảng 0,9196 MB. XGBoost edge đạt accuracy 97,18%, giảm kích thước mô hình xuống khoảng 0,2546 MB và vẫn phát hiện BOTNET ở record thứ 2 trong benchmark online. BiLSTM + Attention sau khi train trên 149.995 dòng đạt accuracy 97,7899% và recall BOTNET 0,9923, nhưng throughput online thấp hơn XGBoost do chi phí xử lý chuỗi. Triển khai VMware đã capture 1.000 packet thật từ Ubuntu VM, trích xuất được 749 dòng feature và chạy được pipeline Producer-Consumer trên cả dataset lẫn live capture.",
    )
    replace_para_contains(
        doc,
        "Đối tượng nghiên cứu là lưu lượng mạng của thiết bị IoT",
        "Đối tượng nghiên cứu là lưu lượng mạng của thiết bị IoT trong các trạng thái bình thường, botnet và tấn công khác. Dữ liệu thực nghiệm gồm dataset CICIoT/Bot-IoT dạng feature CSV để đánh giá có nhãn, cùng dữ liệu live capture trong VMware để chứng minh khả năng nhận packet thật. Trong lab VMware, Ubuntu VM đóng vai thiết bị IoT, Windows host chạy detector và capture traffic qua VMware Network Adapter VMnet8.",
    )
    replace_para_contains(
        doc,
        "Kết quả báo cáo được lấy trực tiếp từ các file metrics_xgboost_centralized.txt",
        "Kết quả báo cáo được lấy trực tiếp từ các file metrics_xgboost_centralized.txt, metrics_xgboost_edge.txt, metrics_bilstm_attention.txt, model_comparison.csv, benchmark_*.csv, live_packets.csv, live_features.csv, producer_consumer_events.csv, producer_consumer_resource.csv và producer_consumer_summary.txt. Nhờ đó, phần đánh giá bám sát kết quả thực nghiệm đã chạy thay vì chỉ mô tả lý thuyết.",
    )
    replace_para_contains(
        doc,
        "Thành phần capture traffic chịu trách nhiệm nhận dữ liệu từ thiết bị IoT",
        "Thành phần capture traffic chịu trách nhiệm nhận dữ liệu từ thiết bị IoT, gateway, file dataset hoặc live interface. Trong triển khai mới, live_capture.py sử dụng pyshark/TShark để bắt packet thật trên VMware Network Adapter VMnet8 và ghi ra live_packets.csv với các trường timestamp, src_ip, dst_ip, protocol, length, ttl, tcp_flags và app_protocol. capture_traffic.py sau đó gom packet theo cửa sổ thời gian để sinh live_features.csv tương thích với pipeline inference.",
    )
    replace_para_contains(
        doc,
        "Cấu hình này đạt recall BOTNET 0,9821",
        "Cấu hình BiLSTM + Attention sau khi train trên 149.995 dòng và 149.988 sequence đạt accuracy 0,977899, recall BOTNET 0,9923 và F1-score BOTNET 0,9902. Kết quả này cho thấy mô hình tuần tự có khả năng nhận diện lớp BOTNET tốt khi được train với dữ liệu đủ lớn và dùng balanced class weights để giảm ảnh hưởng mất cân bằng nhãn.",
    )
    replace_para_contains(
        doc,
        "Trong benchmark online, BiLSTM + Attention có throughput 8.554 records/s",
        "Trong benchmark online 10.000 dòng, BiLSTM + Attention có throughput 4.078,83 records/s và early detection time 1,343649 giây, thấp hơn đáng kể so với XGBoost. Peak RSS đạt khoảng 515,51 MB, cao hơn XGBoost. Vì vậy, trong phạm vi đề tài, BiLSTM + Attention phù hợp hơn với vai trò phân tích chuyên sâu ở server hoặc gateway mạnh thay vì edge gateway tài nguyên hạn chế.",
    )
    replace_para_contains(
        doc,
        "Ở chế độ online, XGBoost edge đạt early detection time thấp nhất",
        "Ở chế độ online, XGBoost centralized và XGBoost edge đều phát hiện BOTNET ở record thứ 2 của batch đầu tiên. XGBoost centralized có early detection time 0,037306 giây, còn XGBoost edge là 0,038799 giây trong lần benchmark mới nhất. Sự khác biệt rất nhỏ này cho thấy cả hai mô hình XGBoost đều phản ứng sớm, trong khi edge vẫn giữ lợi thế về kích thước mô hình và số feature cần tính toán.",
    )
    replace_para_contains(
        doc,
        "BiLSTM + Attention phát hiện BOTNET ở record thứ 91",
        "BiLSTM + Attention phát hiện BOTNET ở record thứ 91 với early detection time 1,343649 giây. Mặc dù vẫn dưới vài giây, mô hình này chậm hơn XGBoost do phải tạo sequence, chuẩn hóa chuỗi và chạy mạng BiLSTM-Attention.",
    )
    replace_para_contains(
        doc,
        "Throughput là chỉ số cho thấy khả năng xử lý tải",
        "Throughput là chỉ số cho thấy khả năng xử lý tải. Trong benchmark mới nhất, XGBoost edge đạt 34.559,78 records/s, XGBoost centralized đạt 34.497,25 records/s và BiLSTM + Attention đạt 4.078,83 records/s. Với môi trường IoT gateway, throughput của hai mô hình XGBoost vẫn cao hơn nhiều so với tốc độ traffic thông thường của một nhóm thiết bị IoT nhỏ.",
    )
    replace_para_contains(
        doc,
        "Kích thước mô hình là một tiêu chí quan trọng với edge gateway",
        "Kích thước mô hình là một tiêu chí quan trọng với edge gateway. XGBoost centralized có kích thước khoảng 0,9196 MB, XGBoost edge khoảng 0,2546 MB và BiLSTM + Attention khoảng 0,7618 MB. Tuy nhiên, kích thước file model không phản ánh đầy đủ chi phí triển khai; cần đo thêm RSS khi chạy inference.",
    )
    replace_para_contains(
        doc,
        "Peak RSS của XGBoost centralized và edge đều quanh 253 MB",
        "Peak RSS trong benchmark online của XGBoost centralized và edge lần lượt khoảng 252,59 MB và 251,61 MB, trong khi BiLSTM + Attention đạt khoảng 515,51 MB. Với máy chủ, mức này không lớn, nhưng với gateway nhỏ thì khác biệt này đáng kể.",
    )
    replace_para_contains(
        doc,
        "Kết quả single process và multiprocessing edge cho thấy multiprocessing có avg predict time",
        "Kết quả single process và multiprocessing edge cho thấy single process edge có avg predict time 0,003701 giây, throughput trung bình 275.616 records/s và RSS khoảng 248,21 MB. Multiprocessing edge có avg predict time 0,004800 giây, throughput trung bình 215.982 records/s nhưng RSS tăng lên khoảng 566,75 MB. Trong thí nghiệm nhỏ, chi phí nhân bản worker lớn hơn lợi ích tốc độ, do đó edge gateway nên ưu tiên single process hoặc worker pool nhẹ.",
    )
    replace_para_contains(
        doc,
        "CPU trung bình trong model_comparison cho thấy XGBoost centralized đạt 100%",
        "CPU trung bình trong model_comparison cho thấy XGBoost centralized đạt 100%, XGBoost edge 86,94% và BiLSTM 52,01%. Chỉ số CPU cần được diễn giải cùng batch_time: mô hình XGBoost xử lý rất nhanh nhưng có thể chiếm CPU ngắn hạn cao; BiLSTM chạy chậm hơn và tiêu thụ bộ nhớ lớn hơn.",
    )
    replace_para_contains(
        doc,
        "Hạn chế đầu tiên là thực nghiệm dựa trên dữ liệu đã trích xuất đặc trưng, chưa capture trực tiếp",
        "Hạn chế đầu tiên là phần live capture trong VMware mới dùng traffic benign như ping/curl và chưa có nhãn ground truth BOTNET. Vì vậy, live capture chứng minh khả năng nhận packet thật và chạy inference realtime, còn accuracy, F1-score và confusion matrix vẫn phải đánh giá trên dataset đã gán nhãn.",
    )
    replace_para_contains(
        doc,
        "Hạn chế thứ hai là số batch trong benchmark online còn nhỏ",
        "Hạn chế thứ hai là số batch trong benchmark online và thời gian chạy live capture còn ngắn. model_comparison sử dụng 10 batch cho mỗi mô hình; Producer-Consumer live capture xử lý 104 feature records trong khoảng 80 giây. Kết quả đủ cho demo đồ án nhưng chưa đủ để đánh giá ổn định dài hạn, p95/p99 latency hoặc burst traffic lớn.",
    )
    replace_para_contains(
        doc,
        "Đề tài đã xây dựng được báo cáo và pipeline phát hiện Botnet IoT",
        "Đề tài đã xây dựng được báo cáo và pipeline phát hiện Botnet IoT dựa trên phân tích lưu lượng mạng, trích xuất đặc trưng thống kê, mô phỏng xử lý thời gian thực và kiểm thử live capture trong VMware. Hệ thống đã có các script train XGBoost centralized, XGBoost edge, BiLSTM + Attention, benchmark online, live packet capture bằng pyshark/TShark và Producer-Consumer pipeline bằng multiprocessing.Queue.",
    )
    replace_para_contains(
        doc,
        "Hạn chế chính của đề tài là chưa capture trực tiếp từ thiết bị IoT thật",
        "Hạn chế chính của đề tài là live capture mới chạy trong lab VMware với traffic benign và chưa có kịch bản botnet thật có nhãn trong máy ảo. Benchmark online còn ngắn và chưa đánh giá đầy đủ trong môi trường mạng nhiều nhiễu. Ngoài ra, mô hình BiLSTM + Attention cần tiếp tục tối ưu để giảm chi phí tài nguyên khi triển khai.",
    )
    replace_para_contains(
        doc,
        "Hướng phát triển trong tương lai gồm triển khai capture thật bằng tcpdump/Zeek",
        "Hướng phát triển trong tương lai gồm mở rộng lab VMware thành topology nhiều máy gồm attacker, IoT victim và server; bổ sung traffic botnet mô phỏng có kiểm soát; triển khai capture bằng Zeek/CICFlowMeter; bổ sung dashboard cảnh báo thời gian thực; đo p95/p99 latency trong thời gian dài; áp dụng feature selection tự động cho edge và thử thêm LightGBM/Random Forest/1D-CNN/Transformer nhẹ.",
    )

    set_row(doc.tables[1], 3, [
        "BiLSTM + Attention",
        "39 x sequence length 8",
        "BENIGN/BOTNET/OTHER_ATTACK",
        "149.995 dòng, 149.988 sequence",
        "Server/thiết bị mạnh",
        "Khai thác quan hệ thời gian",
    ])

    data_rows = [
        ["Thông tin", "Giá trị"],
        ["Dataset train XGBoost", "99.996 dòng sau làm sạch, 39 feature số"],
        ["Dataset train BiLSTM + Attention", "149.995 dòng, 149.988 sequence, sequence length = 8"],
        ["Benchmark online", "10.000 bản ghi, batch-size = 1000"],
        ["Live packet capture VMware", f"{live_packets_rows} packet thật từ Ubuntu VM qua VMnet8"],
        ["Feature từ live capture", f"{live_features_rows} dòng feature trong results/live_features.csv"],
        ["Producer-Consumer live", f"{producer_summary.get('Total records', '104')} records, {producer_summary.get('Total botnet records', '4')} dự đoán BOTNET, errors = {producer_summary.get('Errors', '0')}"],
    ]
    table = doc.tables[2]
    while len(table.rows) < len(data_rows):
        table.add_row()
    for i, row in enumerate(data_rows):
        set_row(table, i, row)

    set_row(doc.tables[3], 1, ["XGBoost centralized", "0,990650", "0,7974", "1,0000", "0,9950", "0,9978", "0,9949", "0,019127 s"])
    set_row(doc.tables[3], 2, ["XGBoost edge", "0,971800", "0,6961", "0,9033", "0,9832", "0,8593", "0,9847", "0,029489 s"])
    set_row(doc.tables[3], 3, ["BiLSTM + Attention", "0,977899", "0,5247", "0,9881", "0,9993", "0,9902", "0,9879", "0,772842 s"])

    for idx, model_name in enumerate(["xgboost_centralized", "xgboost_edge", "bilstm"], start=1):
        row = model_df[model_df["model"] == model_name].iloc[0]
        label = "XGBoost" if model_name.startswith("xgboost") else "BiLSTM + Attention"
        set_row(doc.tables[4], idx, [
            label,
            row["profile"],
            int(row["records"]),
            int(row["botnet_records"]),
            fmt(row["early_detection_time_seconds"], 6),
            int(row["early_detection_record"]),
            fmt2(row["throughput_records_per_second"]),
            fmt(row["avg_batch_time_seconds"], 6),
            fmt(row["avg_predict_time_seconds"], 6),
        ])

    set_row(doc.tables[5], 1, [
        "Single edge process",
        f"{len(single_df)} batch",
        fmt(single_df["predict_time"].mean(), 6),
        fmt2(single_df["throughput"].mean()),
        fmt2(single_df["cpu_percent"].mean()),
        fmt2(single_df["ram_percent"].mean()),
        fmt2(single_df["process_rss_mb"].mean()),
    ])
    set_row(doc.tables[5], 2, [
        "Multiprocessing edge",
        f"{len(multi_df)} batch",
        fmt(multi_df["predict_time"].mean(), 6),
        fmt2(multi_df["throughput"].mean()),
        fmt2(multi_df["cpu_percent"].mean()),
        fmt2(multi_df["ram_percent"].mean()),
        fmt2(multi_df["process_rss_mb"].mean()),
    ])

    limitations = find_para(doc, startswith="4.6. Phân tích hạn chế")
    if limitations:
        limitations.text = "4.7. Phân tích hạn chế"
        add_text_before(limitations, "4.6. Triển khai VMware và kiểm thử live capture", style="Heading 2")
        add_text_before(
            limitations,
            "Để kiểm chứng khả năng hoạt động ngoài dữ liệu CSV, nhóm triển khai lab VMware gồm Windows host chạy detector và một Ubuntu VM đóng vai thiết bị IoT. Ubuntu VM sử dụng NAT, traffic đi qua VMware Network Adapter VMnet8 và được capture bằng TShark/pyshark. Cách triển khai này cho phép quan sát packet thật nhưng vẫn giữ môi trường an toàn, dễ tái lập cho đồ án.",
        )
        add_text_before(
            limitations,
            "Trong thí nghiệm live capture, Ubuntu VM có địa chỉ 192.168.150.134 và tạo traffic ICMP/HTTP bằng ping, curl. Script live_capture.py đã capture 1.000 packet từ VMnet8, ghi ra dataset/live_packets.csv. Sau đó capture_traffic.py ở chế độ packets trích xuất được 749 dòng feature trong results/live_features.csv, gồm các đặc trưng như Protocol Type, Rate, IAT, Tot size, ICMP, TCP flags và thống kê kích thước gói.",
        )
        add_text_before(
            limitations,
            "Producer-Consumer pipeline được kiểm tra theo hai chế độ. Với dataset có nhãn, pipeline phát hiện BOTNET ở record thứ 2 và ghi log early detection, resource usage. Với live capture, pipeline xử lý 104 feature records trong khoảng 80 giây, dự đoán 4 record BOTNET và không phát sinh lỗi. Do live traffic không có nhãn tấn công thật, kết quả live capture chỉ dùng để chứng minh khả năng nhận traffic thật và chạy inference realtime; các chỉ số accuracy/F1 vẫn dựa trên dataset đã gán nhãn.",
        )
        add_text_before(limitations, "Bảng 4.5. Kết quả live capture và Producer-Consumer trong lab VMware")
        live_early = float(producer_summary.get("Early detection time seconds", "54.1325528"))
        live_lines = [
            f"- Live capture: {live_packets_rows} packet thật từ VMnet8, output dataset/live_packets.csv.",
            f"- Feature extraction: {live_features_rows} dòng feature, output results/live_features.csv.",
            f"- Producer-Consumer live: {producer_summary.get('Total records', '104')} records, {producer_summary.get('Total botnet records', '4')} dự đoán BOTNET, early detection {live_early:.6f} giây, errors = {producer_summary.get('Errors', '0')}.",
            f"- Resource live pipeline: CPU trung bình {producer_resource_df['cpu_percent'].mean():.2f}%, RAM trung bình {producer_resource_df['ram_percent'].mean():.2f}%, peak RSS {producer_resource_df['process_rss_mb'].max():.2f} MB.",
        ]
        for line in live_lines:
            add_text_before(limitations, line)
        for filename, caption in images:
            image_path = ROOT / "image" / filename
            if image_path.exists():
                add_picture_before(limitations, image_path)
                add_caption_before(limitations, caption)

    doc.save(REPORT)
    print(f"rebuilt={REPORT}")
    print(f"source_backup={SOURCE_BACKUP}")
    print(f"pre_rebuild_backup={preserve_current}")


if __name__ == "__main__":
    main()
