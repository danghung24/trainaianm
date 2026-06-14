import argparse
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import (
    BATCH_SIZE,
    BENCHMARK_MAX_ROWS,
    BILSTM_ARTIFACTS,
    DATA_PATH,
    RESULTS_DIR,
    XGB_ARTIFACTS,
)
from utils import (
    artifact_size_mb,
    ensure_dataset_exists,
    get_resource_usage,
    load_xgboost_artifacts,
    make_sequences,
    predict_batch,
    prepare_features,
    save_resource_log,
    summarize_labels,
)


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(RESULTS_DIR / "matplotlib-cache"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark real-time IoT botnet detection profiles."
    )
    parser.add_argument(
        "--models",
        default="xgboost_centralized,xgboost_edge,bilstm",
        help=(
            "Comma-separated models: xgboost_centralized, xgboost_edge, "
            "bilstm."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-rows", type=int, default=BENCHMARK_MAX_ROWS)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional sleep between batches to mimic network arrival time.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every batch. CSV logs are always written.",
    )
    return parser.parse_args()


class XGBoostRuntime:
    def __init__(self, profile):
        self.model_type = "XGBoost"
        self.profile = profile
        self.name = f"xgboost_{profile}"
        (
            self.model,
            self.scaler,
            self.label_encoder,
            self.feature_columns,
        ) = load_xgboost_artifacts(profile)

    @staticmethod
    def is_available(profile):
        paths = XGB_ARTIFACTS[profile]
        return all(
            paths[name].exists()
            for name in ["model", "scaler", "label_encoder", "feature_columns"]
        )

    def predict(self, chunk):
        return predict_batch(
            chunk,
            self.model,
            self.scaler,
            self.label_encoder,
            self.feature_columns,
            return_labels=True,
        )

    def model_size_mb(self):
        paths = XGB_ARTIFACTS[self.profile]
        return artifact_size_mb(paths.values())


def import_tensorflow_for_inference():
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        return None, None, None
    return tf, keras, layers


def make_temporal_attention_layer(tf, keras, layers):
    @keras.utils.register_keras_serializable(package="IotBotnet")
    class TemporalAttention(layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.score = layers.Dense(1)

        def build(self, input_shape):
            self.score.build(input_shape)
            super().build(input_shape)

        def call(self, inputs):
            scores = self.score(inputs)
            weights = tf.nn.softmax(scores, axis=1)
            return tf.reduce_sum(inputs * weights, axis=1)

        def get_config(self):
            return super().get_config()

    return TemporalAttention


class BiLSTMRuntime:
    def __init__(self):
        tf, keras, layers = import_tensorflow_for_inference()
        if keras is None:
            raise RuntimeError("TensorFlow is not installed.")

        TemporalAttention = make_temporal_attention_layer(tf, keras, layers)
        self.model_type = "BiLSTM + Attention"
        self.profile = "centralized"
        self.name = "bilstm"
        self.scaler = joblib.load(BILSTM_ARTIFACTS["scaler"])
        self.label_encoder = joblib.load(BILSTM_ARTIFACTS["label_encoder"])
        self.feature_columns = joblib.load(BILSTM_ARTIFACTS["feature_columns"])
        metadata = {}
        if BILSTM_ARTIFACTS["metadata"].exists():
            metadata = joblib.load(BILSTM_ARTIFACTS["metadata"])
        self.sequence_length = int(metadata.get("sequence_length", 8))
        self.batch_size = int(metadata.get("batch_size", 256))
        self.model = keras.models.load_model(
            BILSTM_ARTIFACTS["model"],
            custom_objects={
                "TemporalAttention": TemporalAttention,
                "IotBotnet>TemporalAttention": TemporalAttention,
            },
        )
        self._feature_buffer = None

    @staticmethod
    def is_available():
        return all(
            BILSTM_ARTIFACTS[name].exists()
            for name in ["model", "scaler", "label_encoder", "feature_columns"]
        )

    def predict(self, chunk):
        chunk, X = prepare_features(chunk, self.feature_columns)
        if X is None or chunk.empty:
            return {
                "records": 0,
                "BENIGN": 0,
                "BOTNET": 0,
                "OTHER_ATTACK": 0,
                "predict_time": 0.0,
                "throughput": 0.0,
                "labels": [],
            }

        current = X.reset_index(drop=True)
        if self._feature_buffer is not None and not self._feature_buffer.empty:
            combined = pd.concat(
                [self._feature_buffer, current],
                ignore_index=True,
            )
        else:
            combined = current

        scaled = self.scaler.transform(combined).astype(np.float32)
        sequences = make_sequences(
            scaled,
            sequence_length=self.sequence_length,
        )
        self._feature_buffer = combined.tail(self.sequence_length - 1).copy()

        if len(sequences) == 0:
            return {
                "records": 0,
                "BENIGN": 0,
                "BOTNET": 0,
                "OTHER_ATTACK": 0,
                "predict_time": 0.0,
                "throughput": 0.0,
                "labels": [],
            }

        start = time.perf_counter()
        probabilities = self.model.predict(
            sequences,
            batch_size=self.batch_size,
            verbose=0,
        )
        predict_time = time.perf_counter() - start
        predictions = np.argmax(probabilities, axis=1)
        labels = self.label_encoder.inverse_transform(predictions)
        records = len(labels)
        throughput = records / predict_time if predict_time > 0 else 0.0

        return {
            "records": records,
            **summarize_labels(labels),
            "predict_time": float(predict_time),
            "throughput": float(throughput),
            "labels": labels.tolist(),
        }

    def model_size_mb(self):
        return artifact_size_mb(BILSTM_ARTIFACTS.values())


def iter_stream_chunks(batch_size, max_rows):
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


def create_runtime(name):
    if name == "xgboost_centralized":
        if not XGBoostRuntime.is_available("centralized"):
            return None, "missing artifacts"
        return XGBoostRuntime("centralized"), None

    if name == "xgboost_edge":
        if not XGBoostRuntime.is_available("edge"):
            return None, "missing artifacts"
        return XGBoostRuntime("edge"), None

    if name == "bilstm":
        if not BiLSTMRuntime.is_available():
            return None, "missing artifacts"
        try:
            return BiLSTMRuntime(), None
        except RuntimeError as exc:
            return None, str(exc)

    return None, "unknown model name"


def run_runtime(runtime, args):
    rows = []
    total_records = 0
    total_botnet = 0
    first_detection_time = None
    first_detection_batch = None
    first_detection_record = None

    get_resource_usage()
    start_stream = time.perf_counter()

    for batch_id, chunk in enumerate(
        iter_stream_chunks(args.batch_size, args.max_rows),
        start=1,
    ):
        batch_start = time.perf_counter()
        result = runtime.predict(chunk)
        batch_time = time.perf_counter() - batch_start
        elapsed = time.perf_counter() - start_stream
        resources = get_resource_usage()
        labels = result.get("labels", [])

        records_before_batch = total_records
        total_records += result["records"]
        total_botnet += result["BOTNET"]

        detected_first_botnet = result["BOTNET"] > 0 and first_detection_time is None
        if detected_first_botnet:
            first_detection_time = elapsed
            first_detection_batch = batch_id
            try:
                first_detection_record = records_before_batch + labels.index("BOTNET") + 1
            except ValueError:
                first_detection_record = total_records

        row = {
            "model": runtime.name,
            "model_type": runtime.model_type,
            "profile": runtime.profile,
            "batch_id": batch_id,
            "elapsed_time": elapsed,
            "batch_time": batch_time,
            "model_size_mb": runtime.model_size_mb(),
            **{key: value for key, value in result.items() if key != "labels"},
            **resources,
        }
        rows.append(row)

        if args.verbose:
            print(
                f"[{runtime.name}] batch={batch_id} "
                f"records={result['records']} botnet={result['BOTNET']} "
                f"batch_time={batch_time:.4f}s"
            )
        elif detected_first_botnet:
            print(
                f"[ALERT] {runtime.name}: first botnet detection at "
                f"batch {batch_id}, record {first_detection_record}"
            )

        if args.delay > 0:
            time.sleep(args.delay)

    output_path = RESULTS_DIR / f"benchmark_{runtime.name}.csv"
    save_resource_log(rows, output_path)

    if not rows:
        return {
            "model": runtime.name,
            "model_type": runtime.model_type,
            "profile": runtime.profile,
            "records": 0,
            "botnet_records": 0,
            "batches": 0,
            "total_time_seconds": 0.0,
            "avg_batch_time_seconds": 0.0,
            "avg_predict_time_seconds": 0.0,
            "throughput_records_per_second": 0.0,
            "early_detection_time_seconds": None,
            "early_detection_batch": None,
            "early_detection_record": None,
            "avg_cpu_percent": 0.0,
            "avg_ram_percent": 0.0,
            "peak_process_rss_mb": 0.0,
            "model_size_mb": runtime.model_size_mb(),
            "batch_log": output_path,
        }

    total_time = rows[-1]["elapsed_time"]
    return {
        "model": runtime.name,
        "model_type": runtime.model_type,
        "profile": runtime.profile,
        "records": total_records,
        "botnet_records": total_botnet,
        "batches": len(rows),
        "total_time_seconds": total_time,
        "avg_batch_time_seconds": float(np.mean([row["batch_time"] for row in rows])),
        "avg_predict_time_seconds": float(
            np.mean([row["predict_time"] for row in rows])
        ),
        "throughput_records_per_second": (
            total_records / total_time if total_time > 0 else 0.0
        ),
        "early_detection_time_seconds": first_detection_time,
        "early_detection_batch": first_detection_batch,
        "early_detection_record": first_detection_record,
        "avg_cpu_percent": float(np.mean([row["cpu_percent"] for row in rows])),
        "avg_ram_percent": float(np.mean([row["ram_percent"] for row in rows])),
        "peak_process_rss_mb": float(
            np.max([row["process_rss_mb"] for row in rows])
        ),
        "model_size_mb": runtime.model_size_mb(),
        "batch_log": output_path,
    }


def format_seconds(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"{value:.6f}"


def write_markdown_report(summary_df, output_path):
    lines = [
        "# So sánh phát hiện Botnet IoT thời gian thực",
        "",
        "Báo cáo này được sinh từ mô phỏng stream traffic trên dataset.",
        "",
        "| Model | Profile | Records | Botnet | Early detection (s) | "
        "Detection record | Throughput (rec/s) | Avg batch (s) | "
        "CPU avg (%) | RAM avg (%) | Peak RSS (MB) | Model size (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in summary_df.to_dict(orient="records"):
        lines.append(
            "| "
            f"{row['model_type']} ({row['model']}) | "
            f"{row['profile']} | "
            f"{int(row['records'])} | "
            f"{int(row['botnet_records'])} | "
            f"{format_seconds(row['early_detection_time_seconds'])} | "
            f"{int(row['early_detection_record']) if pd.notna(row['early_detection_record']) else 'N/A'} | "
            f"{row['throughput_records_per_second']:.2f} | "
            f"{row['avg_batch_time_seconds']:.6f} | "
            f"{row['avg_cpu_percent']:.2f} | "
            f"{row['avg_ram_percent']:.2f} | "
            f"{row['peak_process_rss_mb']:.2f} | "
            f"{row['model_size_mb']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Ghi chú cho phần thảo luận học thuật",
            "",
            "- Centralized detection dùng toàn bộ feature và phù hợp server hoặc cloud gateway.",
            "- Edge detection dùng ít feature hơn và model nhỏ hơn để giảm chi phí CPU/RAM.",
            "- Early detection time được đo từ lúc bắt đầu stream đến record đầu tiên được dự đoán là BOTNET.",
            "- Throughput và RSS hỗ trợ phân tích khả năng chạy trên gateway IoT tài nguyên hạn chế.",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    ensure_dataset_exists()
    RESULTS_DIR.mkdir(exist_ok=True)

    requested = [name.strip() for name in args.models.split(",") if name.strip()]
    summaries = []
    for name in requested:
        runtime, reason = create_runtime(name)
        if runtime is None:
            print(f"[WARN] Skipping {name}: {reason}")
            continue

        print(f"\n[INFO] Benchmarking {runtime.name}")
        summaries.append(run_runtime(runtime, args))

    if not summaries:
        raise SystemExit(
            "No model artifacts were available. Run:\n"
            "  python src/train_xgboost.py --profile both\n"
            "Optionally train BiLSTM after installing TensorFlow:\n"
            "  python src/train_bilstm_attention.py"
        )

    summary_df = pd.DataFrame(summaries)
    summary_path = RESULTS_DIR / "model_comparison.csv"
    report_path = RESULTS_DIR / "comparison_report.md"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    write_markdown_report(summary_df, report_path)

    print("\n[SUMMARY]")
    print(summary_df)
    print("[INFO] Summary saved to:", summary_path)
    print("[INFO] Report saved to:", report_path)


if __name__ == "__main__":
    main()
