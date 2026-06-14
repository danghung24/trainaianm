import argparse
import csv
import shutil
import subprocess
import time
from pathlib import Path

from config import RESULTS_DIR


PACKET_COLUMNS = [
    "timestamp",
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "protocol",
    "length",
    "ttl",
    "tcp_flags",
    "app_protocol",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture live network packets to a raw packet CSV."
    )
    parser.add_argument(
        "--interface",
        help='Network interface name, for example "Wi-Fi" or "Ethernet".',
    )
    parser.add_argument(
        "--packet-count",
        type=int,
        default=1000,
        help="Number of packets to capture. Use 0 with --duration for time-based capture.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional capture duration in seconds.",
    )
    parser.add_argument(
        "--display-filter",
        default=None,
        help='Optional TShark display filter, for example "ip or arp".',
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "live_packets.csv",
    )
    parser.add_argument(
        "--list-interfaces",
        action="store_true",
        help="List TShark interfaces and exit.",
    )
    return parser.parse_args()


def import_pyshark():
    try:
        import pyshark
    except ImportError as exc:
        raise SystemExit(
            "pyshark is not installed. Install it with:\n"
            "  .\\.venv312\\Scripts\\python.exe -m pip install pyshark\n"
            "TShark/Wireshark must also be installed and available on PATH."
        ) from exc
    return pyshark


def list_tshark_interfaces():
    tshark_path = shutil.which("tshark")
    if not tshark_path:
        raise SystemExit(
            "TShark was not found on PATH. Install Wireshark/TShark first."
        )

    completed = subprocess.run(
        [tshark_path, "-D"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(completed.stderr.strip() or "Unable to list interfaces.")
    print(completed.stdout.strip())


def get_layer(packet, layer_name):
    try:
        return getattr(packet, layer_name)
    except AttributeError:
        return None


def get_field(layer, field_name, default=""):
    if layer is None:
        return default
    try:
        value = getattr(layer, field_name)
    except AttributeError:
        return default
    return "" if value is None else str(value)


def first_value(*values):
    for value in values:
        if value not in (None, ""):
            return value
    return ""


def packet_to_row(packet):
    ip_layer = get_layer(packet, "ip")
    ipv6_layer = get_layer(packet, "ipv6")
    arp_layer = get_layer(packet, "arp")
    tcp_layer = get_layer(packet, "tcp")
    udp_layer = get_layer(packet, "udp")
    frame_layer = get_layer(packet, "frame_info")

    protocol = first_value(
        getattr(packet, "transport_layer", None),
        getattr(packet, "highest_layer", None),
    )

    return {
        "timestamp": first_value(
            getattr(packet, "sniff_timestamp", None),
            get_field(frame_layer, "time_epoch"),
        ),
        "src_ip": first_value(
            get_field(ip_layer, "src"),
            get_field(ipv6_layer, "src"),
            get_field(arp_layer, "src_proto_ipv4"),
            get_field(arp_layer, "src_hw_mac"),
        ),
        "dst_ip": first_value(
            get_field(ip_layer, "dst"),
            get_field(ipv6_layer, "dst"),
            get_field(arp_layer, "dst_proto_ipv4"),
            get_field(arp_layer, "dst_hw_mac"),
        ),
        "src_port": first_value(
            get_field(tcp_layer, "srcport"),
            get_field(udp_layer, "srcport"),
        ),
        "dst_port": first_value(
            get_field(tcp_layer, "dstport"),
            get_field(udp_layer, "dstport"),
        ),
        "protocol": protocol,
        "length": first_value(
            getattr(packet, "length", None),
            get_field(frame_layer, "len"),
        ),
        "ttl": first_value(
            get_field(ip_layer, "ttl"),
            get_field(ipv6_layer, "hlim"),
        ),
        "tcp_flags": get_field(tcp_layer, "flags"),
        "app_protocol": getattr(packet, "highest_layer", ""),
    }


def iter_live_packet_rows(
    interface,
    packet_count=1000,
    duration=0.0,
    display_filter=None,
):
    if not interface:
        raise ValueError("An interface is required for live capture.")

    pyshark = import_pyshark()
    capture = pyshark.LiveCapture(
        interface=interface,
        display_filter=display_filter,
    )
    count_arg = packet_count if packet_count and packet_count > 0 else None
    start = time.perf_counter()

    try:
        for packet in capture.sniff_continuously(packet_count=count_arg):
            if duration and duration > 0 and time.perf_counter() - start > duration:
                break
            yield packet_to_row(packet)
    finally:
        capture.close()


def write_live_capture(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    start = time.perf_counter()

    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=PACKET_COLUMNS)
        writer.writeheader()
        for row in iter_live_packet_rows(
            interface=args.interface,
            packet_count=args.packet_count,
            duration=args.duration,
            display_filter=args.display_filter,
        ):
            writer.writerow(row)
            rows_written += 1
            if rows_written % 100 == 0:
                print(f"[CAPTURE] packets={rows_written}")

    elapsed = time.perf_counter() - start
    throughput = rows_written / elapsed if elapsed > 0 else 0.0
    print("\n[SUMMARY]")
    print(f"Packets captured: {rows_written}")
    print(f"Elapsed: {elapsed:.6f} seconds")
    print(f"Throughput: {throughput:.2f} packets/second")
    print(f"Output: {args.output}")


def main():
    args = parse_args()
    if args.list_interfaces:
        list_tshark_interfaces()
        return

    if not args.interface:
        raise SystemExit(
            "Missing --interface. Use --list-interfaces to see available names."
        )

    write_live_capture(args)


if __name__ == "__main__":
    main()
