import argparse
import time
from multiprocessing import Pool, cpu_count

import pandas as pd

from config import BATCH_SIZE, DATA_PATH, RESULTS_DIR
from utils import ensure_dataset_exists, get_resource_usage, save_resource_log


_model = None
_scaler = None
_label_encoder = None
_feature_columns = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multiprocessing real-time XGBoost traffic simulation."
    )
    parser.add_argument(
        "--profile",
        choices=["centralized", "edge"],
        default="centralized",
        help="XGBoost deployment profile to run.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, cpu_count() - 1),
        help="Number of worker processes.",
    )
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


def init_worker(profile):
    """Load the selected model profile in each worker process."""
    global _model, _scaler, _label_encoder, _feature_columns

    # Import in the worker to avoid multiprocessing import issues on Windows.
    from utils import load_xgboost_artifacts

    _model, _scaler, _label_encoder, _feature_columns = load_xgboost_artifacts(
        profile
    )


def process_batch_worker(chunk):
    """Worker processes one traffic batch."""
    global _model, _scaler, _label_encoder, _feature_columns

    from utils import predict_batch

    return predict_batch(
        chunk,
        _model,
        _scaler,
        _label_encoder,
        _feature_columns,
    )


def main():
    args = parse_args()
    ensure_dataset_exists()
    RESULTS_DIR.mkdir(exist_ok=True)

    num_workers = max(1, args.workers)

    print("[INFO] Starting multiprocessing real-time traffic simulation...")
    print(f"[INFO] Profile: {args.profile}")
    print(f"[INFO] Batch size: {args.batch_size}")
    print(f"[INFO] Number of workers: {num_workers}")

    chunks = iter_limited_chunks(args.batch_size, args.max_rows)

    total_records = 0
    total_botnet = 0
    first_detection_time = None
    start_time = time.perf_counter()
    resource_rows = []

    with Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(args.profile,),
    ) as pool:
        for batch_id, result in enumerate(
            pool.imap(process_batch_worker, chunks),
            start=1,
        ):
            elapsed_time = time.perf_counter() - start_time
            resources = get_resource_usage(include_children=True)

            total_records += result["records"]
            total_botnet += result["BOTNET"]

            if result["BOTNET"] > 0 and first_detection_time is None:
                first_detection_time = elapsed_time

            row = {
                "profile": args.profile,
                "batch_id": batch_id,
                "elapsed_time": elapsed_time,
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
            print(f"Elapsed time: {elapsed_time:.6f} seconds")
            print(f"CPU usage: {resources['cpu_percent']}%")
            print(f"RAM usage: {resources['ram_percent']}%")
            print(f"Process RSS incl. workers: {resources['process_rss_mb']:.2f} MB")

            if result["BOTNET"] > 0:
                print("[ALERT] Botnet traffic detected!")

    output_path = RESULTS_DIR / f"resource_usage_multiprocessing_{args.profile}.csv"
    save_resource_log(resource_rows, output_path)
    if args.profile == "centralized":
        save_resource_log(
            resource_rows,
            RESULTS_DIR / "resource_usage_multiprocessing.csv",
        )

    print("\n[SUMMARY]")
    print("Total records processed:", total_records)
    print("Total botnet records detected:", total_botnet)

    if first_detection_time is not None:
        print(f"Early detection time: {first_detection_time:.6f} seconds")
    else:
        print("No botnet detected.")

    print("Resource log saved to:", output_path)


if __name__ == "__main__":
    main()
