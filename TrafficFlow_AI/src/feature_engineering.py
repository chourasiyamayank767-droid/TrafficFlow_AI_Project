import numpy as np
import pandas as pd

def create_features(data):
    df = data.copy()
    dt = df["date_time"]

    # Cyclical encoding keeps time values continuous around cycle boundaries.
    df["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)
    df["day_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
    df["day_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)
    df["month_sin"] = np.sin(2 * np.pi * (dt.dt.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (dt.dt.month - 1) / 12)
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    # One-hot encode weather category. drop_first avoids a redundant reference column.
    df = pd.get_dummies(df, columns=["weather_main"], prefix="weather", dtype=int)

    # Holiday is included when present in the source dataset.
    if "holiday" in df.columns:
        df["is_holiday"] = (df["holiday"].fillna("None") != "None").astype(int)
    else:
        df["is_holiday"] = 0

    return df
