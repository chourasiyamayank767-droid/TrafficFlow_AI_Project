import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS_BASE = [
    "traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
    "month_sin", "month_cos", "is_weekend", "is_holiday"
]

def chronological_split(data, train_ratio=0.80, sequence_length=24):
    df = data.sort_values("date_time").reset_index(drop=True).copy()

    weather_columns = [
        c for c in df.columns
        if c.startswith("weather_")
        and c != "weather_description"
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    feature_columns = FEATURE_COLUMNS_BASE + weather_columns

    split_index = int(len(df) * train_ratio)
    if split_index <= sequence_length or len(df) - split_index < 1:
        raise ValueError("Not enough observations for the selected split and sequence length.")

    # Fit scalers only on the training timeline to prevent data leakage.
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    train_feature_values = df.loc[:split_index - 1, feature_columns].astype(float)
    scaler_X.fit(train_feature_values)

    train_target_values = df.loc[:split_index - 1, ["traffic_volume"]].astype(float)
    scaler_y.fit(train_target_values)

    all_X_scaled = scaler_X.transform(df[feature_columns].astype(float))
    all_y_scaled = scaler_y.transform(df[["traffic_volume"]].astype(float)).ravel()

    X_sequences, y_values, target_indices = [], [], []

    # Use the previous 24 rows to predict the next row's traffic volume.
    for target_idx in range(sequence_length, len(df)):
        X_sequences.append(all_X_scaled[target_idx - sequence_length:target_idx])
        y_values.append(all_y_scaled[target_idx])
        target_indices.append(target_idx)

    X_sequences = np.asarray(X_sequences, dtype=np.float32)
    y_values = np.asarray(y_values, dtype=np.float32)
    target_indices = np.asarray(target_indices)

    train_mask = target_indices < split_index
    test_mask = target_indices >= split_index

    X_train, y_train = X_sequences[train_mask], y_values[train_mask]
    X_test, y_test = X_sequences[test_mask], y_values[test_mask]

    # Original target values and previous-hour persistence predictions.
    test_target_indices = target_indices[test_mask]
    y_test_actual = df.loc[test_target_indices, "traffic_volume"].to_numpy()
    baseline_predictions = df.loc[test_target_indices - 1, "traffic_volume"].to_numpy()
    test_dates = df.loc[test_target_indices, "date_time"].to_numpy()

    print("\nChronological split completed.")
    print(f"Training sequences: {len(X_train)}")
    print(f"Testing sequences:  {len(X_test)}")
    print(f"Sequence length:    {sequence_length} hours")
    print(f"Split timestamp:    {df.loc[split_index, 'date_time']}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "y_test_actual": y_test_actual,
        "baseline_predictions": baseline_predictions,
        "test_dates": test_dates,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "feature_columns": feature_columns,
    }
