import argparse
import time
from multiprocessing import Event, Process, Queue
from pathlib import Path
from queue import Empty

import pandas as pd

from config import BATCH_SIZE, DATA_PATH, RESULTS_DIR
from live_capture import iter_live_packet_rows
from traffic_features import (
    DATASET_FEATURE_COLUMNS,
    extract_flow_features,
    looks_like_feature_frame,
)
from utils import (
    get_resource_usage,
    load_xgboost_artifacts,
    predict_batch,
    save_resource_log,
)


SENTINEL = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Producer-Consumer real-time IoT botnet detection pipeline."
    )
    parser.add_argument(
        "--source",
        choices=["csv", "live"],
        default="csv",
        help="csv streams a feature/raw-packet CSV; live captures packets via TShark.",
    )
    parser.add_argument("--input", type=Path, default=DATA_PATH)
    parser.add_argument(
        "--interface",
        help='Live capture interface, for example "Wi-Fi" or "Ethernet".',
    )
    parser.add_argument(
        "--profile",
        choices=["centralized", "edge"],
        default="edge",
        help="XGBoost deployment profile for inference.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--packet-count", type=int, default=0)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--display-filter", default=None)
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--packet-gap-seconds", type=float, default=0.001)
    parser.add_argument("--queue-size", type=int, default=16)
    parser.add_argument("--delay", type=float, default=0.0)
    return parser.parse_args()


def iter_limited_csv_chunks(input_path, batch_size, max_rows):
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


def emit_error(event_queue, stage, exc):
    event_queue.put(
        {
            "event_type": "error",
            "stage": stage,
            "message": str(exc),
        }
    )


def csv_producer(args, raw_packet_queue, event_queue, stop_event):
    try:
        if not args.input.exists():
            raise FileNotFoundError(f"Input file not found: {args.input}")

        batches = 0
        rows = 0
        for chunk in iter_limited_csv_chunks(
            args.input,
            args.batch_size,
            args.max_rows,
        ):
            if stop_event.is_set():
                break
            raw_packet_queue.put(
                {
                    "kind": "csv_batch",
                    "batch_id": batches + 1,
                    "frame": chunk,
                }
            )
            batches += 1
            rows += len(chunk)
            if args.delay > 0:
                time.sleep(args.delay)

        event_queue.put(
            {
                "event_type": "stage_summary",
                "stage": "producer",
                "batches": batches,
                "rows": rows,
            }
        )
    except Exception as exc:
        emit_error(event_queue, "producer", exc)
        stop_event.set()
    finally:
        raw_packet_queue.put(SENTINEL)


def live_producer(args, raw_packet_queue, event_queue, stop_event):
    try:
        batch_rows = []
        batches = 0
        rows = 0
        for row in iter_live_packet_rows(
            interface=args.interface,
            packet_count=args.packet_count,
            duration=args.duration,
            display_filter=args.display_filter,
        ):
            if stop_event.is_set():
                break
            batch_rows.append(row)
            if len(batch_rows) >= args.batch_size:
                batches += 1
                rows += len(batch_rows)
                raw_packet_queue.put(
                    {
                        "kind": "live_packets",
                        "batch_id": batches,
                        "frame": pd.DataFrame(batch_rows),
                    }
                )
                batch_rows = []

        if batch_rows and not stop_event.is_set():
            batches += 1
            rows += len(batch_rows)
            raw_packet_queue.put(
                {
                    "kind": "live_packets",
                    "batch_id": batches,
                    "frame": pd.DataFrame(batch_rows),
                }
            )

        event_queue.put(
            {
                "event_type": "stage_summary",
                "stage": "producer",
                "batches": batches,
                "rows": rows,
            }
        )
    except Exception as exc:
        emit_error(event_queue, "producer", exc)
        stop_event.set()
    finally:
        raw_packet_queue.put(SENTINEL)


def feature_extractor_worker(args, raw_packet_queue, feature_queue, event_queue, stop_event):
    try:
        batches = 0
        input_rows = 0
        feature_rows = 0
        while not stop_event.is_set():
            item = raw_packet_queue.get()
            if item is SENTINEL:
                break

            frame = item["frame"]
            input_rows += len(frame)
            if looks_like_feature_frame(frame):
                output_columns = [
                    column
                    for column in DATASET_FEATURE_COLUMNS + ["Label"]
                    if column in frame.columns
                ]
                features = frame[output_columns].copy()
                mode = "features"
            else:
                features = extract_flow_features(
                    frame,
                    window_seconds=args.window_seconds,
                    packet_gap_seconds=args.packet_gap_seconds,
                )
                mode = "packets"

            batches += 1
            feature_rows += len(features)
            if not features.empty:
                feature_queue.put(
                    {
                        "batch_id": item["batch_id"],
                        "mode": mode,
                        "input_rows": len(frame),
                        "frame": features,
                    }
                )

        event_queue.put(
            {
                "event_type": "stage_summary",
                "stage": "feature_extractor",
                "batches": batches,
                "rows": input_rows,
                "feature_rows": feature_rows,
            }
        )
    except Exception as exc:
        emit_error(event_queue, "feature_extractor", exc)
        stop_event.set()
    finally:
        feature_queue.put(SENTINEL)


def inference_worker(args, feature_queue, event_queue, stop_event, ready_event):
    try:
        model, scaler, label_encoder, feature_columns = load_xgboost_artifacts(
            args.profile
        )
        ready_event.set()
        total_records = 0
        batches = 0
        while not stop_event.is_set():
            item = feature_queue.get()
            if item is SENTINEL:
                break

            result = predict_batch(
                item["frame"],
                model,
                scaler,
                label_encoder,
                feature_columns,
                return_labels=True,
            )
            labels = result.pop("labels", [])
            batches += 1
            records_before_batch = total_records
            total_records += result["records"]

            first_botnet_offset = None
            first_botnet_record = None
            try:
                first_botnet_offset = labels.index("BOTNET") + 1
                first_botnet_record = records_before_batch + first_botnet_offset
            except ValueError:
                pass

            event_queue.put(
                {
                    "event_type": "prediction",
                    "profile": args.profile,
                    "batch_id": item["batch_id"],
                    "feature_mode": item["mode"],
                    "input_rows": item["input_rows"],
                    "feature_rows": len(item["frame"]),
                    "first_botnet_offset": first_botnet_offset,
                    "first_botnet_record": first_botnet_record,
                    **result,
                }
            )

        event_queue.put(
            {
                "event_type": "stage_summary",
                "stage": "inference",
                "batches": batches,
                "records": total_records,
            }
        )
    except Exception as exc:
        emit_error(event_queue, "inference", exc)
        stop_event.set()
        ready_event.set()
    finally:
        event_queue.put(SENTINEL)


def write_summary(summary_path, summary):
    lines = [
        "Producer-Consumer IoT Botnet Detection Summary",
        "=" * 60,
        f"Source: {summary['source']}",
        f"Profile: {summary['profile']}",
        f"Total records: {summary['total_records']}",
        f"Total botnet records: {summary['total_botnet']}",
        f"Total time seconds: {summary['total_time_seconds']:.6f}",
        f"Throughput records/second: {summary['throughput_records_per_second']:.2f}",
        f"Early detection time seconds: {summary['early_detection_time_seconds']}",
        f"Early detection batch: {summary['early_detection_batch']}",
        f"Early detection record: {summary['early_detection_record']}",
        f"Prediction events: {summary['prediction_events']}",
        f"Errors: {summary['errors']}",
        f"Events CSV: {summary['events_path']}",
        f"Resource CSV: {summary['resource_path']}",
    ]
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(args):
    RESULTS_DIR.mkdir(exist_ok=True)

    raw_packet_queue = Queue(maxsize=args.queue_size)
    feature_queue = Queue(maxsize=args.queue_size)
    event_queue = Queue()
    stop_event = Event()
    ready_event = Event()

    producer_target = live_producer if args.source == "live" else csv_producer
    producer_process = Process(
        target=producer_target,
        args=(args, raw_packet_queue, event_queue, stop_event),
        name="producer",
    )
    feature_process = Process(
        target=feature_extractor_worker,
        args=(args, raw_packet_queue, feature_queue, event_queue, stop_event),
        name="feature_extractor",
    )
    inference_process = Process(
        target=inference_worker,
        args=(args, feature_queue, event_queue, stop_event, ready_event),
        name="inference",
    )

    feature_process.start()
    inference_process.start()
    if not ready_event.wait(timeout=60):
        stop_event.set()
        feature_queue.put(SENTINEL)
        raise SystemExit("Inference worker did not become ready in 60 seconds.")
    if stop_event.is_set():
        raise SystemExit("Pipeline failed before producer start. See events log.")

    start_time = time.perf_counter()
    producer_process.start()
    processes = [producer_process, feature_process, inference_process]

    event_rows = []
    resource_rows = []
    stage_rows = []
    error_rows = []
    total_records = 0
    total_botnet = 0
    prediction_events = 0
    early_detection_time = None
    early_detection_batch = None
    early_detection_record = None
    inference_done = False

    try:
        while not inference_done:
            try:
                event = event_queue.get(timeout=0.5)
            except Empty:
                if not any(process.is_alive() for process in processes):
                    break
                continue

            if event is SENTINEL:
                inference_done = True
                continue

            elapsed = time.perf_counter() - start_time
            resources = get_resource_usage(include_children=True)
            event["elapsed_time"] = elapsed
            event_rows.append(event)

            resource_rows.append(
                {
                    "elapsed_time": elapsed,
                    "event_type": event.get("event_type"),
                    "batch_id": event.get("batch_id"),
                    **resources,
                }
            )

            if event.get("event_type") == "prediction":
                prediction_events += 1
                total_records += event["records"]
                total_botnet += event["BOTNET"]
                if event["BOTNET"] > 0 and early_detection_time is None:
                    early_detection_time = elapsed
                    early_detection_batch = event["batch_id"]
                    early_detection_record = event["first_botnet_record"]
                    print(
                        "[ALERT] BOTNET detected "
                        f"batch={early_detection_batch} "
                        f"record={early_detection_record} "
                        f"elapsed={early_detection_time:.6f}s"
                    )
                else:
                    print(
                        f"[BATCH] id={event['batch_id']} "
                        f"records={event['records']} botnet={event['BOTNET']}"
                    )
            elif event.get("event_type") == "stage_summary":
                stage_rows.append(event)
                print(
                    f"[STAGE] {event.get('stage')} "
                    f"batches={event.get('batches')} "
                    f"rows={event.get('rows', event.get('records'))}"
                )
            elif event.get("event_type") == "error":
                error_rows.append(event)
                stop_event.set()
                print(
                    f"[ERROR] {event.get('stage')}: {event.get('message')}"
                )
    finally:
        stop_event.set()
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    events_path = RESULTS_DIR / "producer_consumer_events.csv"
    resource_path = RESULTS_DIR / "producer_consumer_resource.csv"
    summary_path = RESULTS_DIR / "producer_consumer_summary.txt"
    pd.DataFrame(event_rows).to_csv(events_path, index=False, encoding="utf-8-sig")
    save_resource_log(resource_rows, resource_path)

    total_time = time.perf_counter() - start_time
    summary = {
        "source": args.source,
        "profile": args.profile,
        "total_records": total_records,
        "total_botnet": total_botnet,
        "total_time_seconds": total_time,
        "throughput_records_per_second": (
            total_records / total_time if total_time > 0 else 0.0
        ),
        "early_detection_time_seconds": early_detection_time,
        "early_detection_batch": early_detection_batch,
        "early_detection_record": early_detection_record,
        "prediction_events": prediction_events,
        "errors": len(error_rows),
        "events_path": events_path,
        "resource_path": resource_path,
    }
    write_summary(summary_path, summary)

    print("\n[SUMMARY]")
    print(f"Total records: {total_records}")
    print(f"Total botnet records: {total_botnet}")
    print(f"Total time: {total_time:.6f} seconds")
    print(
        "Throughput: "
        f"{summary['throughput_records_per_second']:.2f} records/second"
    )
    if early_detection_time is not None:
        print(f"Early detection time: {early_detection_time:.6f} seconds")
        print(f"Early detection record: {early_detection_record}")
    else:
        print("No botnet detected.")
    print("Events log:", events_path)
    print("Resource log:", resource_path)
    print("Summary:", summary_path)

    if error_rows:
        raise SystemExit("Pipeline completed with errors. See events log.")


def main():
    args = parse_args()
    if args.source == "live" and not args.interface:
        raise SystemExit("Live source requires --interface.")
    run_pipeline(args)


if __name__ == "__main__":
    main()
