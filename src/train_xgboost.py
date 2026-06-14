import argparse
import time

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from config import (
    EDGE_FEATURE_CANDIDATES,
    EDGE_FEATURE_LIMIT,
    MODEL_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
    XGB_ARTIFACTS,
)
from utils import (
    load_training_frame,
    numeric_feature_frame,
    select_edge_features,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train centralized and edge XGBoost botnet detectors."
    )
    parser.add_argument(
        "--profile",
        choices=["centralized", "edge", "both"],
        default="both",
        help="Which XGBoost profile to train.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional row cap for quick experiments. 0 means full dataset.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Holdout test ratio.",
    )
    return parser.parse_args()


def build_model(profile):
    if profile == "edge":
        return XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.12,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softmax",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    return XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.95,
        colsample_bytree=0.95,
        objective="multi:softmax",
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def profile_features(profile, all_features):
    if profile == "edge":
        return select_edge_features(
            all_features,
            EDGE_FEATURE_CANDIDATES,
            EDGE_FEATURE_LIMIT,
        )
    return list(all_features)


def train_profile(df, profile, test_size):
    paths = XGB_ARTIFACTS[profile]
    all_X = numeric_feature_frame(df)
    if all_X.empty:
        raise ValueError("No numeric feature columns found for training.")

    feature_columns = profile_features(profile, list(all_X.columns))
    X = all_X[feature_columns]
    y = df["Target"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y_encoded,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    model = build_model(profile)
    start_train = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_train

    start_pred = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start_pred

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        digits=4,
    )
    matrix = confusion_matrix(y_test, y_pred)

    joblib.dump(model, paths["model"])
    joblib.dump(scaler, paths["scaler"])
    joblib.dump(label_encoder, paths["label_encoder"])
    joblib.dump(feature_columns, paths["feature_columns"])
    joblib.dump(
        {
            "model_type": "xgboost",
            "profile": profile,
            "features": len(feature_columns),
            "classes": list(label_encoder.classes_),
            "training_time_seconds": training_time,
            "test_prediction_time_seconds": prediction_time,
            "accuracy": accuracy,
            "rows": len(df),
        },
        paths["metadata"],
    )

    metrics_path = RESULTS_DIR / f"metrics_xgboost_{profile}.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"IoT Botnet Detection - XGBoost {profile}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Rows after cleaning: {len(df)}\n")
        f.write(f"Features: {len(feature_columns)}\n")
        f.write(f"Feature columns: {feature_columns}\n")
        f.write(f"Classes: {list(label_encoder.classes_)}\n")
        f.write(f"Accuracy: {accuracy:.6f}\n")
        f.write(f"Training time: {training_time:.6f} seconds\n")
        f.write(f"Test prediction time: {prediction_time:.6f} seconds\n\n")
        f.write("Classification report:\n")
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(str(matrix))

    if profile == "centralized":
        legacy_path = RESULTS_DIR / "metrics_report.txt"
        legacy_path.write_text(metrics_path.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "profile": profile,
        "accuracy": accuracy,
        "training_time": training_time,
        "prediction_time": prediction_time,
        "features": len(feature_columns),
        "metrics_path": metrics_path,
    }


def main():
    args = parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    max_rows = args.max_rows if args.max_rows > 0 else None
    print("[INFO] Loading dataset...")
    df = load_training_frame(max_rows=max_rows)
    print(f"[INFO] Dataset shape after cleaning: {df.shape}")
    print("[INFO] Target distribution:")
    print(df["Target"].value_counts())

    profiles = ["centralized", "edge"] if args.profile == "both" else [args.profile]
    results = []
    for profile in profiles:
        print(f"\n[INFO] Training XGBoost profile: {profile}")
        result = train_profile(df, profile, args.test_size)
        results.append(result)
        print(
            "[RESULT] "
            f"{profile}: accuracy={result['accuracy']:.4f}, "
            f"features={result['features']}, "
            f"train_time={result['training_time']:.2f}s, "
            f"test_predict_time={result['prediction_time']:.4f}s"
        )
        print(f"[INFO] Metrics saved to: {result['metrics_path']}")

    print("\n[INFO] Saved model artifacts to:", MODEL_DIR)


if __name__ == "__main__":
    main()
