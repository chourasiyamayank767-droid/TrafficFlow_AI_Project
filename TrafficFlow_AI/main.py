from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_dataset
from src.preprocessing import preprocess_data
from src.feature_engineering import create_features
from src.split_data import chronological_split
from src.baseline import evaluate_baseline
from src.rnn_model import train_rnn

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def evaluate_model(name, actual, predicted):
    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted)
    }

def main():
    print("=" * 60)
    print("TRAFFICFLOW AI — TRAFFIC VOLUME FORECASTING")
    print("=" * 60)

    raw_data = load_dataset()
    clean_data = preprocess_data(raw_data)
    featured_data = create_features(clean_data)

    split = chronological_split(
        featured_data,
        train_ratio=0.80,
        sequence_length=24
    )

    baseline_result = evaluate_baseline(
        split["y_test_actual"],
        split["baseline_predictions"]
    )

    model, rnn_predictions, history = train_rnn(
        split["X_train"],
        split["y_train"],
        split["X_test"],
        split["y_test"],
        split["scaler_X"],
        split["scaler_y"]
    )

    rnn_result = evaluate_model(
        "SimpleRNN",
        split["y_test_actual"],
        rnn_predictions
    )

    metrics = pd.DataFrame([baseline_result, rnn_result])
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    predictions_df = pd.DataFrame({
        "date_time": split["test_dates"],
        "actual_traffic_volume": split["y_test_actual"],
        "baseline_prediction": split["baseline_predictions"],
        "rnn_prediction": rnn_predictions
    })
    predictions_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    # Plot a readable sample of the first 300 test observations.
    sample = predictions_df.head(300)
    plt.figure(figsize=(14, 6))
    plt.plot(sample["date_time"], sample["actual_traffic_volume"], label="Actual", linewidth=2)
    plt.plot(sample["date_time"], sample["baseline_prediction"], label="Baseline")
    plt.plot(sample["date_time"], sample["rnn_prediction"], label="RNN")
    plt.title("Traffic Volume: Actual vs Predicted")
    plt.xlabel("Date and Time")
    plt.ylabel("Traffic Volume (vehicles/hour)")
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("RNN Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_loss.png", dpi=150)
    plt.close()

    print("\nMODEL COMPARISON")
    print(metrics.to_string(index=False))
    print("\nAll outputs saved in the 'outputs' folder.")
    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
