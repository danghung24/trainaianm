import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil

from config import (
    DATA_PATH,
    FEATURE_COLUMNS_PATH,
    LABEL_ENCODER_PATH,
    MODEL_PATH,
    SCALER_PATH,
    XGB_ARTIFACTS,
)


LABEL_COLUMN = "Label"
TARGET_COLUMN = "Target"


def ensure_dataset_exists():
    if not Path(DATA_PATH).exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place Merged01.csv in the dataset/ directory."
        )


def convert_label(label):
    label = str(label).upper().strip()

    if label == "BENIGN":
        return "BENIGN"
    if "MIRAI" in label:
        return "BOTNET"
    return "OTHER_ATTACK"


def clean_dataframe(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna()


def add_target_column(df):
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Dataset must contain a {LABEL_COLUMN!r} column.")

    df = df.copy()
    df[TARGET_COLUMN] = df[LABEL_COLUMN].apply(convert_label)
    return df


def numeric_feature_frame(df):
    drop_columns = [col for col in [LABEL_COLUMN, TARGET_COLUMN] if col in df.columns]
    features = df.drop(columns=drop_columns)
    return features.select_dtypes(include=[np.number])


def load_training_frame(max_rows=None):
    ensure_dataset_exists()
    read_kwargs = {}
    if max_rows and max_rows > 0:
        read_kwargs["nrows"] = max_rows

    df = pd.read_csv(DATA_PATH, **read_kwargs)
    df = clean_dataframe(df)
    df = add_target_column(df)
    return df


def select_edge_features(all_features, candidates, limit):
    selected = [feature for feature in candidates if feature in all_features]
    if limit and limit > 0:
        selected = selected[:limit]
    if not selected:
        selected = list(all_features[: min(16, len(all_features))])
    return selected


def get_xgb_artifact_paths(profile="centralized"):
    if profile not in XGB_ARTIFACTS:
        valid = ", ".join(sorted(XGB_ARTIFACTS))
        raise ValueError(f"Unknown XGBoost profile {profile!r}. Valid: {valid}")
    return XGB_ARTIFACTS[profile]


def load_xgboost_artifacts(profile="centralized"):
    paths = get_xgb_artifact_paths(profile)
    missing = [name for name, path in paths.items() if name != "metadata" and not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing XGBoost {profile} artifact(s): {missing}. "
            "Run: python src/train_xgboost.py --profile both"
        )

    return (
        joblib.load(paths["model"]),
        joblib.load(paths["scaler"]),
        joblib.load(paths["label_encoder"]),
        joblib.load(paths["feature_columns"]),
    )


def load_artifacts():
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            "Model not found. Run first: python src/train_xgboost.py"
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    return model, scaler, label_encoder, feature_columns


def prepare_features(chunk, feature_columns):
    chunk = clean_dataframe(chunk)

    if chunk.empty:
        return chunk, None

    missing_cols = [col for col in feature_columns if col not in chunk.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing feature columns: {missing_cols}")

    X = chunk[feature_columns]
    return chunk, X


def summarize_labels(labels):
    labels = np.asarray(labels)
    return {
        "BENIGN": int(np.sum(labels == "BENIGN")),
        "BOTNET": int(np.sum(labels == "BOTNET")),
        "OTHER_ATTACK": int(np.sum(labels == "OTHER_ATTACK")),
    }


def predict_batch(
    chunk,
    model,
    scaler,
    label_encoder,
    feature_columns,
    return_labels=False,
):
    chunk, X = prepare_features(chunk, feature_columns)

    if X is None or chunk.empty:
        result = {
            "records": 0,
            "BENIGN": 0,
            "BOTNET": 0,
            "OTHER_ATTACK": 0,
            "predict_time": 0.0,
            "throughput": 0.0,
        }
        if return_labels:
            result["labels"] = []
        return result

    X_scaled = scaler.transform(X)

    start = time.perf_counter()
    predictions = model.predict(X_scaled)
    predict_time = time.perf_counter() - start

    labels = label_encoder.inverse_transform(predictions)
    records = len(labels)
    throughput = records / predict_time if predict_time > 0 else 0.0

    result = {
        "records": records,
        **summarize_labels(labels),
        "predict_time": float(predict_time),
        "throughput": float(throughput),
    }
    if return_labels:
        result["labels"] = labels.tolist()
    return result


def make_sequences(X, y=None, sequence_length=8):
    if len(X) < sequence_length:
        empty_shape = (0, sequence_length, X.shape[1])
        X_seq = np.empty(empty_shape, dtype=np.float32)
        if y is None:
            return X_seq
        return X_seq, np.empty((0,), dtype=np.asarray(y).dtype)

    X = np.asarray(X, dtype=np.float32)
    n_sequences = len(X) - sequence_length + 1
    X_seq = np.empty((n_sequences, sequence_length, X.shape[1]), dtype=np.float32)
    for offset in range(sequence_length):
        X_seq[:, offset, :] = X[offset : offset + n_sequences]

    if y is None:
        return X_seq

    y = np.asarray(y)
    return X_seq, y[sequence_length - 1 :]


def get_resource_usage(include_children=False):
    process = psutil.Process()
    rss_bytes = process.memory_info().rss
    if include_children:
        for child in process.children(recursive=True):
            try:
                rss_bytes += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_percent": psutil.virtual_memory().percent,
        "process_rss_mb": rss_bytes / (1024 * 1024),
    }


def save_resource_log(rows, output_path):
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def artifact_size_mb(paths):
    total = 0
    for path in paths:
        path = Path(path)
        if path.exists():
            total += path.stat().st_size
    return total / (1024 * 1024)
