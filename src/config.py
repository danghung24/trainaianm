import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "dataset" / "Merged01.csv"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Backward-compatible centralized XGBoost artifact names.
MODEL_PATH = MODEL_DIR / "xgboost_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"

XGB_ARTIFACTS = {
    "centralized": {
        "model": MODEL_PATH,
        "scaler": SCALER_PATH,
        "label_encoder": LABEL_ENCODER_PATH,
        "feature_columns": FEATURE_COLUMNS_PATH,
        "metadata": MODEL_DIR / "xgboost_centralized_metadata.pkl",
    },
    "edge": {
        "model": MODEL_DIR / "xgboost_edge_model.pkl",
        "scaler": MODEL_DIR / "xgboost_edge_scaler.pkl",
        "label_encoder": MODEL_DIR / "xgboost_edge_label_encoder.pkl",
        "feature_columns": MODEL_DIR / "xgboost_edge_feature_columns.pkl",
        "metadata": MODEL_DIR / "xgboost_edge_metadata.pkl",
    },
}

BILSTM_ARTIFACTS = {
    "model": MODEL_DIR / "bilstm_attention.keras",
    "scaler": MODEL_DIR / "bilstm_scaler.pkl",
    "label_encoder": MODEL_DIR / "bilstm_label_encoder.pkl",
    "feature_columns": MODEL_DIR / "bilstm_feature_columns.pkl",
    "metadata": MODEL_DIR / "bilstm_metadata.pkl",
}

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "1000"))
STREAM_DELAY_SECONDS = float(os.getenv("STREAM_DELAY_SECONDS", "0.2"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))

BENCHMARK_MAX_ROWS = int(os.getenv("BENCHMARK_MAX_ROWS", "100000"))
BILSTM_MAX_ROWS = int(os.getenv("BILSTM_MAX_ROWS", "150000"))
BILSTM_SEQUENCE_LENGTH = int(os.getenv("BILSTM_SEQUENCE_LENGTH", "8"))
BILSTM_EPOCHS = int(os.getenv("BILSTM_EPOCHS", "12"))
BILSTM_BATCH_SIZE = int(os.getenv("BILSTM_BATCH_SIZE", "256"))

# Features that are relatively cheap to compute close to an IoT gateway.
# The trainer keeps the intersection with the dataset columns.
EDGE_FEATURE_CANDIDATES = [
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "TCP",
    "UDP",
    "ICMP",
    "Tot size",
    "IAT",
    "Number",
]
EDGE_FEATURE_LIMIT = int(os.getenv("EDGE_FEATURE_LIMIT", "16"))
