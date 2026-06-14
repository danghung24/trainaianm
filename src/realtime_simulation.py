import argparse
import time

import pandas as pd

from config import BATCH_SIZE, DATA_PATH, RESULTS_DIR, STREAM_DELAY_SECONDS
from utils import (
    ensure_dataset_exists,
    get_resource_usage,
    load_xgboost_artifacts,
    predict_batch,
    save_resource_log,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-process real-time XGBoost traffic simulation."
    )
    parser.add_argument(
        "--profile",
        choices=["centralized", "edge"],
        default="centralized",
        help="XGBoost deployment profile to run.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--delay", type=float, default=STREAM_DELAY_SECONDS)
    return parser.parse_args()


def iter_limited_chunks(batch_size, max_rows):
    rows_seen = 0
    for chunk in pd.read_csv(DATA_PATH, chunksize=batch_size):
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


def main():
    args = parse_args()
    ensure_dataset_exists()
    RESULTS_DIR.mkdir(exist_ok=True)

    model, scaler, label_encoder, feature_columns = load_xgboost_artifacts(
        args.profile
    )

    print("[INFO] Starting single-process real-time traffic simulation...")
    print(f"[INFO] Profile: {args.profile}")
    print(f"[INFO] Batch size: {args.batch_size}")
    print(f"[INFO] Stream delay: {args.delay} seconds")

    total_records = 0
    total_botnet = 0
    first_botnet_detection_time = None
    first_botnet_detection_record = None
    first_botnet_detection_batch = None
    start_stream = time.perf_counter()
    resource_rows = []

    for batch_id, chunk in enumerate(
        iter_limited_chunks(args.batch_size, args.max_rows),
        start=1,
    ):
        elapsed_before = time.perf_counter() - start_stream
        result = predict_batch(
            chunk,
            model,
            scaler,
            label_encoder,
            feature_columns,
            return_labels=True,
        )
        resources = get_resource_usage()
        elapsed_after = time.perf_counter() - start_stream
        labels = result.pop("labels", [])

        records_before_batch = total_records
        total_records += result["records"]
        total_botnet += result["BOTNET"]

        if result["BOTNET"] > 0 and first_botnet_detection_time is None:
            first_botnet_detection_time = elapsed_after
            first_botnet_detection_batch = batch_id
            try:
                first_botnet_detection_record = (
                    records_before_batch + labels.index("BOTNET") + 1
                )
            except ValueError:
                first_botnet_detection_record = total_records

        row = {
            "profile": args.profile,
            "batch_id": batch_id,
            "elapsed_before": elapsed_before,
            "elapsed_after": elapsed_after,
            **result,
            **resources,
        }
        resource_rows.append(row)

        print("=" * 60)
        print(f"Batch ID: {batch_id}")
        print(f"Records processed: {result['records']}")
        print(f"BENIGN: {result['BENIGN']}")
        print(f"BOTNET: {result['BOTNET']}")
        print(f"OTHER_ATTACK: {result['OTHER_ATTACK']}")
        print(f"Prediction time: {result['predict_time']:.6f} seconds")
        print(f"Throughput: {result['throughput']:.2f} records/second")
        print(f"CPU usage: {resources['cpu_percent']}%")
        print(f"RAM usage: {resources['ram_percent']}%")
        print(f"Process RSS: {resources['process_rss_mb']:.2f} MB")

        if result["BOTNET"] > 0:
            print("[ALERT] Botnet traffic detected!")

        if args.delay > 0:
            time.sleep(args.delay)

    output_path = RESULTS_DIR / f"resource_usage_single_{args.profile}.csv"
    save_resource_log(resource_rows, output_path)
    if args.profile == "centralized":
        save_resource_log(resource_rows, RESULTS_DIR / "resource_usage_single.csv")

    print("\n[SUMMARY]")
    print("Total records processed:", total_records)
    print("Total botnet records detected:", total_botnet)

    if first_botnet_detection_time is not None:
        print(
            f"Early botnet detection time: "
            f"{first_botnet_detection_time:.6f} seconds"
        )
        print("Early botnet detection batch:", first_botnet_detection_batch)
        print("Early botnet detection record:", first_botnet_detection_record)
    else:
        print("No botnet detected.")

    print("Resource log saved to:", output_path)


if __name__ == "__main__":
    main()
