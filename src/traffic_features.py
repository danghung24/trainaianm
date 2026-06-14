from collections import Counter

import numpy as np
import pandas as pd


DATASET_FEATURE_COLUMNS = [
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "HTTP",
    "HTTPS",
    "DNS",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "TCP",
    "UDP",
    "DHCP",
    "ARP",
    "ICMP",
    "IGMP",
    "IPv",
    "LLC",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Number",
    "Variance",
]

TIMESTAMP_ALIASES = [
    "timestamp",
    "time",
    "ts",
    "frame.time_epoch",
    "sniff_time",
]
SRC_IP_ALIASES = ["src_ip", "source", "ip.src", "src", "source_ip"]
DST_IP_ALIASES = ["dst_ip", "destination", "ip.dst", "dst", "destination_ip"]
SRC_PORT_ALIASES = ["src_port", "sport", "tcp.srcport", "udp.srcport"]
DST_PORT_ALIASES = ["dst_port", "dport", "tcp.dstport", "udp.dstport"]
PROTOCOL_ALIASES = ["protocol", "proto", "Protocol Type", "ip.proto"]
LENGTH_ALIASES = ["length", "len", "packet_length", "frame.len", "Tot size"]
HEADER_LENGTH_ALIASES = ["header_length", "Header_Length", "ip.hdr_len"]
TTL_ALIASES = ["ttl", "Time_To_Live", "ip.ttl"]
FLAGS_ALIASES = ["tcp_flags", "flags", "tcp.flags", "tcp.flags.str"]
APP_ALIASES = ["app_protocol", "application", "service", "highest_layer", "_ws.col.Protocol"]
LABEL_ALIASES = ["Label", "label", "target", "class"]

PROTOCOL_CODES = {
    "ICMP": 1,
    "IGMP": 2,
    "TCP": 6,
    "UDP": 17,
    "GRE": 47,
    "ARP": 2054,
}

PORT_SERVICES = {
    "HTTP": {80, 8080, 8000},
    "HTTPS": {443, 8443},
    "DNS": {53},
    "Telnet": {23},
    "SMTP": {25, 465, 587},
    "SSH": {22},
    "IRC": {194, 6667},
    "DHCP": {67, 68},
}

TCP_FLAG_BITS = {
    "fin": 0x01,
    "syn": 0x02,
    "rst": 0x04,
    "psh": 0x08,
    "ack": 0x10,
    "ece": 0x40,
    "cwr": 0x80,
}

TCP_FLAG_NAMES = {
    "FIN": "fin",
    "SYN": "syn",
    "RST": "rst",
    "PSH": "psh",
    "PUSH": "psh",
    "ACK": "ack",
    "ECE": "ece",
    "CWR": "cwr",
}

TCP_FLAG_CHARS = {
    "F": "fin",
    "S": "syn",
    "R": "rst",
    "P": "psh",
    "A": "ack",
    "E": "ece",
    "C": "cwr",
}


def _normalized_name(name):
    return str(name).strip().lower().replace(" ", "_")


def _find_column(df, aliases):
    normalized = {_normalized_name(column): column for column in df.columns}
    for alias in aliases:
        match = normalized.get(_normalized_name(alias))
        if match is not None:
            return match
    return None


def _numeric_series(df, aliases, default):
    column = _find_column(df, aliases)
    if column is None:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def _text_series(df, aliases, default=""):
    column = _find_column(df, aliases)
    if column is None:
        return pd.Series(default, index=df.index, dtype=object)
    return df[column].fillna(default).astype(str)


def _timestamp_seconds(df, packet_gap_seconds):
    column = _find_column(df, TIMESTAMP_ALIASES)
    if column is None:
        return pd.Series(
            np.arange(len(df), dtype=float) * packet_gap_seconds,
            index=df.index,
        )

    numeric = pd.to_numeric(df[column], errors="coerce")
    if numeric.notna().any():
        return numeric.interpolate().ffill().bfill().fillna(0.0)

    parsed = pd.to_datetime(df[column], errors="coerce", utc=True)
    seconds = pd.Series(np.nan, index=df.index, dtype=float)
    valid = parsed.notna()
    seconds.loc[valid] = parsed.loc[valid].astype("int64") / 1_000_000_000
    return seconds.interpolate().ffill().bfill().fillna(0.0)


def _protocol_code(value):
    if pd.isna(value):
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        text = str(value).strip().upper()
        return PROTOCOL_CODES.get(text, 0)


def _parse_tcp_flags(value):
    if pd.isna(value):
        return set()

    if isinstance(value, (int, np.integer, float, np.floating)):
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = 0
        return {
            name for name, bit in TCP_FLAG_BITS.items() if number & bit
        }

    text = str(value).strip()
    if not text:
        return set()

    try:
        number = int(text, 16) if text.lower().startswith("0x") else int(text)
    except ValueError:
        number = None

    if number is not None:
        return {
            name for name, bit in TCP_FLAG_BITS.items() if number & bit
        }

    upper = text.upper()
    flags = {
        flag for token, flag in TCP_FLAG_NAMES.items() if token in upper
    }
    if flags:
        return flags

    compact = "".join(character for character in upper if character.isalpha())
    if len(compact) <= 8:
        return {
            TCP_FLAG_CHARS[character]
            for character in compact
            if character in TCP_FLAG_CHARS
        }
    return set()


def _mode_or_default(values, default="UNKNOWN"):
    cleaned = [value for value in values if pd.notna(value)]
    if not cleaned:
        return default
    return Counter(cleaned).most_common(1)[0][0]


def _service_ratio(group, service):
    app_hits = group["app"].str.upper().str.contains(service.upper(), regex=False)
    ports = PORT_SERVICES[service]
    port_hits = group["src_port"].isin(ports) | group["dst_port"].isin(ports)
    return float((app_hits | port_hits).mean())


def looks_like_feature_frame(df):
    required = {
        "Header_Length",
        "Protocol Type",
        "Rate",
        "Tot size",
        "IAT",
        "Number",
    }
    return required.issubset(set(df.columns))


def extract_flow_features(
    packet_df,
    window_seconds=1.0,
    packet_gap_seconds=0.001,
    default_label=None,
):
    if packet_df.empty:
        columns = list(DATASET_FEATURE_COLUMNS)
        if default_label is not None:
            columns.append("Label")
        return pd.DataFrame(columns=columns)

    window_seconds = max(float(window_seconds), 1e-9)
    timestamps = _timestamp_seconds(packet_df, packet_gap_seconds)
    min_timestamp = float(timestamps.min())
    protocol = _text_series(packet_df, PROTOCOL_ALIASES, default="").map(
        _protocol_code
    )
    lengths = _numeric_series(packet_df, LENGTH_ALIASES, default=0.0)

    work = pd.DataFrame(
        {
            "timestamp": timestamps.astype(float),
            "window_id": np.floor(
                (timestamps.astype(float) - min_timestamp) / window_seconds
            ).astype(int),
            "src_ip": _text_series(packet_df, SRC_IP_ALIASES, default="src"),
            "dst_ip": _text_series(packet_df, DST_IP_ALIASES, default="dst"),
            "src_port": _numeric_series(packet_df, SRC_PORT_ALIASES, default=0).astype(int),
            "dst_port": _numeric_series(packet_df, DST_PORT_ALIASES, default=0).astype(int),
            "protocol": protocol.astype(int),
            "length": lengths.astype(float),
            "header_length": _numeric_series(
                packet_df,
                HEADER_LENGTH_ALIASES,
                default=0.0,
            ).astype(float),
            "ttl": _numeric_series(packet_df, TTL_ALIASES, default=0.0).astype(float),
            "flags": _text_series(packet_df, FLAGS_ALIASES, default=""),
            "app": _text_series(packet_df, APP_ALIASES, default=""),
        }
    )

    label_column = _find_column(packet_df, LABEL_ALIASES)
    if label_column is not None:
        work["Label"] = packet_df[label_column].fillna(default_label or "UNKNOWN")
    elif default_label is not None:
        work["Label"] = default_label

    group_columns = [
        "window_id",
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "protocol",
    ]
    rows = []

    for _, group in work.groupby(group_columns, sort=True, dropna=False):
        group = group.sort_values("timestamp")
        packet_count = len(group)
        packet_lengths = group["length"].to_numpy(dtype=float)
        protocol_code = int(group["protocol"].iloc[0])
        duration = float(group["timestamp"].max() - group["timestamp"].min())
        rate_duration = duration if duration > 0 else window_seconds
        flag_sets = group["flags"].map(_parse_tcp_flags)
        inter_arrival = group["timestamp"].diff().dropna()

        def flag_ratio(flag):
            return float(flag_sets.map(lambda values: flag in values).mean())

        def flag_count(flag):
            return int(flag_sets.map(lambda values: flag in values).sum())

        row = {
            "Header_Length": float(group["header_length"].mean()),
            "Protocol Type": protocol_code,
            "Time_To_Live": float(group["ttl"].mean()),
            "Rate": float(packet_count / max(rate_duration, 1e-9)),
            "fin_flag_number": flag_ratio("fin"),
            "syn_flag_number": flag_ratio("syn"),
            "rst_flag_number": flag_ratio("rst"),
            "psh_flag_number": flag_ratio("psh"),
            "ack_flag_number": flag_ratio("ack"),
            "ece_flag_number": flag_ratio("ece"),
            "cwr_flag_number": flag_ratio("cwr"),
            "ack_count": flag_count("ack"),
            "syn_count": flag_count("syn"),
            "fin_count": flag_count("fin"),
            "rst_count": flag_count("rst"),
            "HTTP": _service_ratio(group, "HTTP"),
            "HTTPS": _service_ratio(group, "HTTPS"),
            "DNS": _service_ratio(group, "DNS"),
            "Telnet": _service_ratio(group, "Telnet"),
            "SMTP": _service_ratio(group, "SMTP"),
            "SSH": _service_ratio(group, "SSH"),
            "IRC": _service_ratio(group, "IRC"),
            "TCP": float((group["protocol"] == PROTOCOL_CODES["TCP"]).mean()),
            "UDP": float((group["protocol"] == PROTOCOL_CODES["UDP"]).mean()),
            "DHCP": _service_ratio(group, "DHCP"),
            "ARP": float((group["protocol"] == PROTOCOL_CODES["ARP"]).mean()),
            "ICMP": float((group["protocol"] == PROTOCOL_CODES["ICMP"]).mean()),
            "IGMP": float((group["protocol"] == PROTOCOL_CODES["IGMP"]).mean()),
            "IPv": 1.0 if protocol_code != PROTOCOL_CODES["ARP"] else 0.0,
            "LLC": 1.0 if protocol_code == PROTOCOL_CODES["ARP"] else 0.0,
            "Tot sum": float(np.sum(packet_lengths)),
            "Min": float(np.min(packet_lengths)),
            "Max": float(np.max(packet_lengths)),
            "AVG": float(np.mean(packet_lengths)),
            "Std": float(np.std(packet_lengths, ddof=0)),
            "Tot size": float(np.mean(packet_lengths)),
            "IAT": float(inter_arrival.mean()) if not inter_arrival.empty else 0.0,
            "Number": int(packet_count),
            "Variance": float(np.var(packet_lengths, ddof=0)),
        }

        if "Label" in group.columns:
            row["Label"] = _mode_or_default(group["Label"], default_label or "UNKNOWN")

        rows.append(row)

    columns = list(DATASET_FEATURE_COLUMNS)
    if rows and "Label" in rows[0]:
        columns.append("Label")
    return pd.DataFrame(rows, columns=columns)
