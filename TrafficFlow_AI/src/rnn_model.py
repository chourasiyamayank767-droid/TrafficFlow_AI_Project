from pathlib import Path
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

def build_rnn(input_shape):
    model = Sequential([
        tf.keras.Input(shape=input_shape),
        SimpleRNN(64, activation="tanh", return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )
    return model

def train_rnn(X_train, y_train, X_test, y_test, scaler_X, scaler_y):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    model = build_rnn((X_train.shape[1], X_train.shape[2]))

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=30,
        batch_size=64,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=1
    )

    # Predict in scaled space, then convert predictions back to vehicle counts.
    predictions_scaled = model.predict(X_test, verbose=0)
    predictions = scaler_y.inverse_transform(predictions_scaled).ravel()

    model.save(MODEL_DIR / "traffic_rnn.keras")
    with open(MODEL_DIR / "scaler_X.pkl", "wb") as f:
        pickle.dump(scaler_X, f)
    with open(MODEL_DIR / "scaler_y.pkl", "wb") as f:
        pickle.dump(scaler_y, f)

    print(f"RNN model and scalers saved in: {MODEL_DIR}")
    return model, predictions, history
