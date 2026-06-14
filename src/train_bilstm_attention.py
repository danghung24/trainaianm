import argparse
import os
import time

import joblib
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import (
    BILSTM_ARTIFACTS,
    BILSTM_BATCH_SIZE,
    BILSTM_EPOCHS,
    BILSTM_MAX_ROWS,
    BILSTM_SEQUENCE_LENGTH,
    MODEL_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
)
from utils import load_training_frame, make_sequences, numeric_feature_frame


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(RESULTS_DIR / "matplotlib-cache"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a BiLSTM + temporal attention botnet detector."
    )
    parser.add_argument("--max-rows", type=int, default=BILSTM_MAX_ROWS)
    parser.add_argument("--sequence-length", type=int, default=BILSTM_SEQUENCE_LENGTH)
    parser.add_argument("--epochs", type=int, default=BILSTM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BILSTM_BATCH_SIZE)
    parser.add_argument("--lstm-units", type=int, default=64)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument(
        "--no-class-weight",
        action="store_true",
        help="Disable balanced class weights for imbalanced traffic labels.",
    )
    return parser.parse_args()


def import_tensorflow():
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is not installed in this environment.\n"
            "Install a TensorFlow-compatible Python environment, then run:\n"
            "  pip install tensorflow\n"
            "  python src/train_bilstm_attention.py\n"
            "If Python 3.14 has no TensorFlow wheel on your machine, create a "
            "Python 3.11/3.12 virtual environment for this script."
        ) from exc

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


def build_model(tf, keras, layers, input_shape, num_classes, lstm_units):
    TemporalAttention = make_temporal_attention_layer(tf, keras, layers)

    inputs = keras.Input(shape=input_shape)
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True),
        name="bilstm",
    )(inputs)
    x = layers.Dropout(0.25)(x)
    x = TemporalAttention(name="temporal_attention")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="bilstm_attention")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, TemporalAttention


def main():
    args = parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    tf, keras, layers = import_tensorflow()

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    max_rows = args.max_rows if args.max_rows > 0 else None
    print("[INFO] Loading dataset for BiLSTM...")
    df = load_training_frame(max_rows=max_rows)
    print(f"[INFO] Dataset shape after cleaning: {df.shape}")

    X = numeric_feature_frame(df)
    if X.empty:
        raise ValueError("No numeric feature columns found for BiLSTM training.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Target"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    X_seq, y_seq = make_sequences(
        X_scaled,
        y,
        sequence_length=args.sequence_length,
    )
    if len(X_seq) == 0:
        raise ValueError(
            "Not enough rows to build sequences. Reduce --sequence-length."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_seq,
        y_seq,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=y_seq,
    )
    class_weight = None
    class_weight_metadata = None
    if not args.no_class_weight:
        classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train,
        )
        class_weight = {
            int(class_id): float(weight)
            for class_id, weight in zip(classes, weights)
        }
        class_weight_metadata = {
            str(label_encoder.inverse_transform([class_id])[0]): weight
            for class_id, weight in class_weight.items()
        }

    print("[INFO] Sequence tensor:", X_seq.shape)
    if class_weight_metadata is not None:
        print("[INFO] Class weights:", class_weight_metadata)
    print("[INFO] Training BiLSTM + Attention...")
    model, TemporalAttention = build_model(
        tf,
        keras,
        layers,
        input_shape=(args.sequence_length, X.shape[1]),
        num_classes=len(label_encoder.classes_),
        lstm_units=args.lstm_units,
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ]

    start_train = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
    )
    training_time = time.perf_counter() - start_train

    start_pred = time.perf_counter()
    probabilities = model.predict(X_test, batch_size=args.batch_size, verbose=0)
    prediction_time = time.perf_counter() - start_pred
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        digits=4,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, y_pred)

    model.save(BILSTM_ARTIFACTS["model"])
    joblib.dump(scaler, BILSTM_ARTIFACTS["scaler"])
    joblib.dump(label_encoder, BILSTM_ARTIFACTS["label_encoder"])
    joblib.dump(list(X.columns), BILSTM_ARTIFACTS["feature_columns"])
    joblib.dump(
        {
            "model_type": "bilstm_attention",
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "lstm_units": args.lstm_units,
            "features": len(X.columns),
            "classes": list(label_encoder.classes_),
            "rows": len(df),
            "sequences": len(X_seq),
            "epochs_requested": args.epochs,
            "epochs_ran": len(history.history.get("loss", [])),
            "class_weight": class_weight_metadata,
            "training_time_seconds": training_time,
            "test_prediction_time_seconds": prediction_time,
            "accuracy": accuracy,
        },
        BILSTM_ARTIFACTS["metadata"],
    )

    metrics_path = RESULTS_DIR / "metrics_bilstm_attention.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("IoT Botnet Detection - BiLSTM + Attention\n")
        f.write("=" * 60 + "\n")
        f.write(f"Rows after cleaning: {len(df)}\n")
        f.write(f"Sequences: {len(X_seq)}\n")
        f.write(f"Sequence length: {args.sequence_length}\n")
        f.write(f"Features: {len(X.columns)}\n")
        f.write(f"Classes: {list(label_encoder.classes_)}\n")
        f.write(f"Class weights: {class_weight_metadata}\n")
        f.write(f"Accuracy: {accuracy:.6f}\n")
        f.write(f"Training time: {training_time:.6f} seconds\n")
        f.write(f"Test prediction time: {prediction_time:.6f} seconds\n\n")
        f.write("Classification report:\n")
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(str(matrix))

    print(f"[RESULT] Accuracy: {accuracy:.4f}")
    print(f"[RESULT] Training time: {training_time:.2f}s")
    print(f"[RESULT] Test prediction time: {prediction_time:.4f}s")
    print("[INFO] Saved BiLSTM model to:", BILSTM_ARTIFACTS["model"])
    print("[INFO] Saved metrics to:", metrics_path)


if __name__ == "__main__":
    main()
