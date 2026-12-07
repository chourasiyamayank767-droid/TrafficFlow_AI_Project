import numpy as np
import pandas as pd

def preprocess_data(df):
    data = df.copy()

    required_columns = [
        "date_time", "traffic_volume", "temp", "rain_1h",
        "snow_1h", "clouds_all", "weather_main"
    ]
    missing = [col for col in required_columns if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Convert date/time and numeric columns to correct data types.
    data["date_time"] = pd.to_datetime(data["date_time"], errors="coerce")
    numeric_columns = [
        "traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all"
    ]
    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["date_time", "traffic_volume"])
    data = data.sort_values("date_time")
    data = data.drop_duplicates(subset=["date_time"], keep="last")

    # Replace sensor glitches (e.g. 0 K temperatures or extreme rain outliers)
    # before forward-filling so scaling is not distorted.
    data.loc[data["temp"] <= 0, "temp"] = np.nan
    data.loc[(data["rain_1h"] < 0) | (data["rain_1h"] > 500), "rain_1h"] = np.nan

    # Forward-fill sensor/weather readings so later observations are not used
    # to fill earlier timestamps. Remaining leading missing values become 0.
    data = data.set_index("date_time")
    for col in ["temp", "rain_1h", "snow_1h", "clouds_all"]:
        data[col] = data[col].ffill().fillna(0)

    data["weather_main"] = data["weather_main"].fillna("Unknown").astype(str)
    if "holiday" in data.columns:
        data["holiday"] = data["holiday"].fillna("None").astype(str)
    data = data.reset_index()

    print("\nPreprocessing completed.")
    print("Missing values after preprocessing:")
    print(data.isnull().sum())
    return data
