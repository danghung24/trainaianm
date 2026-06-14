import argparse
import time
from pathlib import Path

import pandas as pd

from config import BATCH_SIZE, DATA_PATH, RESULTS_DIR
from traffic_features import (
    DATASET_FEATURE_COLUMNS,
    extract_flow_features,
    looks_like_feature_frame,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Capture an IoT traffic stream from an extracted-feature CSV or "
            "from a raw packet-log CSV."
        )
    )
    parser.add_argument("--input", type=Path, default=DATA_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "captured_features.csv",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "features", "packets"],
        default="auto",
        help=(
            "features streams an existing CICIoT/Bot-IoT feature file; "
            "packets aggregates raw packet rows into flow/window features."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=1.0,
        help="Aggregation window for packet-log mode.",
    )
    parser.add_argument(
        "--packet-gap-seconds",
        type=float,
        default=0.001,
        help="Synthetic timestamp gap if a raw packet log has no timestamp.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Sleep between batches to mimic traffic arrival.",
    )
    parser.add_argument(
        "--default-label",
        default=None,
        help="Optional label to attach when a packet log has no label column.",
    )
    return parser.parse_args()


def detect_mode(input_path, requested_mode):
    if requested_mode != "auto":
        return requested_mode

    sample = pd.read_csv(input_path, nrows=20)
    return "features" if looks_like_feature_frame(sample) else "packets"


def iter_limited_chunks(input_path, batch_size, max_rows):
    rows_seen = 0
    for chunk in pd.read_csv(input_path, chunksize=batch_size):
        if max_rows and max_rows > 0:
            remaining = max_rows - rows_seen
            if remaining <= 0:
                break
            chunk = chunk.head(remaining)

        if chunk.empty:
            break

        rows_seen += len(chunk)
        yield chunk

        if max_rows and max_rows > 0 and rows_seen >= max_rows:
            break


def append_output(frame, output_path, write_header):
    frame.to_csv(
        output_path,
        mode="w" if write_header else "a",
        header=write_header,
        index=False,
        encoding="utf-8-sig",
    )


def capture_feature_stream(args):
    feature_columns = list(DATASET_FEATURE_COLUMNS)
    rows_written = 0
    batches = 0
    write_header = True
    start = time.perf_counter()

    for chunk in iter_limited_chunks(args.input, args.batch_size, args.max_rows):
        output_columns = [
            column for column in feature_columns + ["Label"] if column in chunk.columns
        ]
        feature_chunk = chunk[output_columns].copy()
        append_output(feature_chunk, args.output, write_header)
        write_header = False
        rows_written += len(feature_chunk)
        batches += 1

        print(
            f"[CAPTURE] batch={batches} rows={len(feature_chunk)} "
            f"total={rows_written}"
        )
        if args.delay > 0:
            time.sleep(args.delay)

    elapsed = time.perf_counter() - start
    return {
        "mode": "features",
        "input_rows": rows_written,
        "feature_rows": rows_written,
        "batches": batches,
        "elapsed_seconds": elapsed,
    }


def capture_packet_stream(args):
    rows_seen = 0
    feature_rows = 0
    batches = 0
    write_header = True
    start = time.perf_counter()

    for chunk in iter_limited_chunks(args.input, args.batch_size, args.max_rows):
        features = extract_flow_features(
            chunk,
            window_seconds=args.window_seconds,
            packet_gap_seconds=args.packet_gap_seconds,
            default_label=args.default_label,
        )
        append_output(features, args.output, write_header)
        write_header = False
        rows_seen += len(chunk)
        feature_rows += len(features)
        batches += 1

        print(
            f"[CAPTURE] batch={batches} packets={len(chunk)} "
            f"flows={len(features)} total_flows={feature_rows}"
        )
        if args.delay > 0:
            time.sleep(args.delay)

    elapsed = time.perf_counter() - start
    return {
        "mode": "packets",
        "input_rows": rows_seen,
        "feature_rows": feature_rows,
        "batches": batches,
        "elapsed_seconds": elapsed,
    }


def main():
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = detect_mode(args.input, args.mode)
    print(f"[INFO] Capture mode: {mode}")
    print(f"[INFO] Input: {args.input}")
    print(f"[INFO] Output: {args.output}")

    if mode == "features":
        summary = capture_feature_stream(args)
    else:
        summary = capture_packet_stream(args)

    throughput = (
        summary["feature_rows"] / summary["elapsed_seconds"]
        if summary["elapsed_seconds"] > 0
        else 0.0
    )
    print("\n[SUMMARY]")
    print(f"Mode: {summary['mode']}")
    print(f"Input rows: {summary['input_rows']}")
    print(f"Feature rows: {summary['feature_rows']}")
    print(f"Batches: {summary['batches']}")
    print(f"Elapsed: {summary['elapsed_seconds']:.6f} seconds")
    print(f"Throughput: {throughput:.2f} feature rows/second")
    print(f"Captured feature file: {args.output}")


if __name__ == "__main__":
    main()
