import os
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", os.path.join(tempfile.gettempdir(), "trafficflow_keras"))

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_dataset
from src.preprocessing import preprocess_data
from src.feature_engineering import create_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

WEATHER_CATEGORIES = [
    "Clear", "Clouds", "Drizzle", "Fog", "Haze",
    "Mist", "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"
]


def classify_congestion(volume: float) -> dict:
    """Map hourly traffic volume to an operational congestion tier."""
    if volume < 1500:
        return {
            "level": "Free Flow",
            "color": "#10b981",
            "summary": "Light highway density; smooth cruising speeds expected."
        }
    if volume < 3500:
        return {
            "level": "Moderate",
            "color": "#06b6d4",
            "summary": "Steady commuter flow with normal lane utilization."
        }
    if volume < 5200:
        return {
            "level": "Heavy",
            "color": "#f59e0b",
            "summary": "High corridor demand; localized slowdowns likely near merges."
        }
    return {
        "level": "Severe",
        "color": "#f43f5e",
        "summary": "Peak saturation; expect bottlenecks and stop-and-go conditions."
    }


class TrafficFlowService:
    """Loads pipeline outputs, preprocessed data, and the trained SimpleRNN for serving."""

    def __init__(self):
        self._model = None
        self._scaler_X = None
        self._scaler_y = None
        self._feature_columns = None

        self.metrics_df = self._load_metrics()
        self.predictions_df = self._load_predictions()
        self.clean_df = self._load_clean_dataset()
        self._date_to_idx = {
            ts: idx for idx, ts in enumerate(self.clean_df["date_time"])
        }
        self._hourly_baselines = self._compute_hourly_baselines()
        self._overview_cache = None

    def _load_metrics(self) -> pd.DataFrame:
        path = OUTPUT_DIR / "model_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing metrics file: {path}. Run main.py first.")
        return pd.read_csv(path)

    def _load_predictions(self) -> pd.DataFrame:
        path = OUTPUT_DIR / "predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing predictions file: {path}. Run main.py first.")
        df = pd.read_csv(path)
        df["date_time"] = pd.to_datetime(df["date_time"])
        df["rnn_error"] = df["rnn_prediction"] - df["actual_traffic_volume"]
        df["rnn_abs_error"] = df["rnn_error"].abs()
        df["baseline_abs_error"] = (
            df["baseline_prediction"] - df["actual_traffic_volume"]
        ).abs()
        return df

    def _load_clean_dataset(self) -> pd.DataFrame:
        raw_df = load_dataset()
        clean_df = preprocess_data(raw_df)
        clean_df = clean_df.sort_values("date_time").reset_index(drop=True)
        return clean_df

    def _compute_hourly_baselines(self) -> dict:
        """Compute average hourly profiles split by weekday vs weekend for realistic simulation."""
        dt = self.clean_df["date_time"]
        tmp = pd.DataFrame({
            "hour": dt.dt.hour,
            "is_weekend": (dt.dt.dayofweek >= 5).astype(int),
            "traffic_volume": self.clean_df["traffic_volume"]
        })
        grouped = tmp.groupby(["is_weekend", "hour"])["traffic_volume"].mean()
        profiles = {}
        for weekend_flag in (0, 1):
            profiles[weekend_flag] = [
                float(grouped.get((weekend_flag, h), 3000.0)) for h in range(24)
            ]
        return profiles

    def _ensure_model_loaded(self):
        if self._model is not None:
            return
        import tensorflow as tf

        model_path = MODEL_DIR / "traffic_rnn.keras"
        sx_path = MODEL_DIR / "scaler_X.pkl"
        sy_path = MODEL_DIR / "scaler_y.pkl"

        if not (model_path.exists() and sx_path.exists() and sy_path.exists()):
            raise FileNotFoundError("Model or scaler artifacts are missing in models/.")

        self._model = tf.keras.models.load_model(model_path)
        with open(sx_path, "rb") as f:
            self._scaler_X = pickle.load(f)
        with open(sy_path, "rb") as f:
            self._scaler_y = pickle.load(f)

        self._feature_columns = list(self._scaler_X.feature_names_in_)

    def get_overview(self) -> dict:
        if self._overview_cache is not None:
            return self._overview_cache

        metrics_records = []
        for _, row in self.metrics_df.iterrows():
            metrics_records.append({
                "model": str(row["Model"]),
                "mae": round(float(row["MAE"]), 2),
                "rmse": round(float(row["RMSE"]), 2),
                "r2": round(float(row["R2"]), 4),
            })

        baseline_row = next(
            (m for m in metrics_records if "baseline" in m["model"].lower()), None
        )
        rnn_row = next(
            (m for m in metrics_records if "rnn" in m["model"].lower()), None
        )

        improvements = {}
        if baseline_row and rnn_row:
            improvements = {
                "mae_reduction_pct": round(
                    (baseline_row["mae"] - rnn_row["mae"]) / baseline_row["mae"] * 100, 1
                ),
                "rmse_reduction_pct": round(
                    (baseline_row["rmse"] - rnn_row["rmse"]) / baseline_row["rmse"] * 100, 1
                ),
                "r2_gain": round(rnn_row["r2"] - baseline_row["r2"], 4),
            }

        # Join predictions with clean_df metadata for rich weather/hourly breakdowns
        merged = pd.merge(
            self.predictions_df,
            self.clean_df[["date_time", "temp", "weather_main", "clouds_all", "rain_1h", "snow_1h"]],
            on="date_time",
            how="left",
        )
        merged["hour"] = merged["date_time"].dt.hour
        merged["dayofweek"] = merged["date_time"].dt.dayofweek

        hourly_grp = merged.groupby("hour").agg(
            actual=("actual_traffic_volume", "mean"),
            rnn=("rnn_prediction", "mean"),
            baseline=("baseline_prediction", "mean"),
            mae=("rnn_abs_error", "mean"),
        ).reindex(range(24)).fillna(0)

        hourly_profile = [
            {
                "hour": int(h),
                "label": f"{int(h):02d}:00",
                "actual": round(float(row["actual"]), 1),
                "rnn": round(float(row["rnn"]), 1),
                "baseline": round(float(row["baseline"]), 1),
                "mae": round(float(row["mae"]), 1),
            }
            for h, row in hourly_grp.iterrows()
        ]

        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_grp = merged.groupby("dayofweek").agg(
            actual=("actual_traffic_volume", "mean"),
            rnn=("rnn_prediction", "mean"),
            mae=("rnn_abs_error", "mean"),
        ).reindex(range(7)).fillna(0)

        weekday_profile = [
            {
                "day": day_names[int(d)],
                "actual": round(float(row["actual"]), 1),
                "rnn": round(float(row["rnn"]), 1),
                "mae": round(float(row["mae"]), 1),
            }
            for d, row in dow_grp.iterrows()
        ]

        weather_grp = (
            merged.groupby("weather_main")
            .agg(
                count=("actual_traffic_volume", "count"),
                avg_volume=("actual_traffic_volume", "mean"),
                avg_rnn=("rnn_prediction", "mean"),
                mae=("rnn_abs_error", "mean"),
            )
            .sort_values("count", ascending=False)
        )
        weather_breakdown = [
            {
                "weather": str(w),
                "count": int(row["count"]),
                "avg_volume": round(float(row["avg_volume"]), 1),
                "avg_rnn": round(float(row["avg_rnn"]), 1),
                "mae": round(float(row["mae"]), 1),
            }
            for w, row in weather_grp.iterrows()
        ]

        # Residual histogram bins (-1500 to +1500 in 150 veh/hr bins)
        bin_edges = np.linspace(-1500, 1500, 21)
        rnn_err = self.predictions_df["rnn_error"].to_numpy()
        base_err = (
            self.predictions_df["baseline_prediction"]
            - self.predictions_df["actual_traffic_volume"]
        ).to_numpy()
        rnn_hist, _ = np.histogram(np.clip(rnn_err, -1500, 1499.9), bins=bin_edges)
        base_hist, _ = np.histogram(np.clip(base_err, -1500, 1499.9), bins=bin_edges)
        error_distribution = [
            {
                "bin_start": int(bin_edges[i]),
                "bin_end": int(bin_edges[i + 1]),
                "label": f"{int(bin_edges[i])}..{int(bin_edges[i + 1])}",
                "rnn_count": int(rnn_hist[i]),
                "baseline_count": int(base_hist[i]),
            }
            for i in range(len(rnn_hist))
        ]

        self._overview_cache = {
            "metrics": metrics_records,
            "improvements": improvements,
            "dataset": {
                "clean_rows": int(len(self.clean_df)),
                "test_rows": int(len(self.predictions_df)),
                "train_rows": int(len(self.clean_df) - len(self.predictions_df) - 24),
                "sequence_length_hours": 24,
                "feature_count": 24,
                "full_start": self.clean_df["date_time"].min().strftime("%Y-%m-%d %H:%M"),
                "full_end": self.clean_df["date_time"].max().strftime("%Y-%m-%d %H:%M"),
                "test_start": self.predictions_df["date_time"].min().strftime("%Y-%m-%d %H:%M"),
                "test_end": self.predictions_df["date_time"].max().strftime("%Y-%m-%d %H:%M"),
                "min_volume": int(self.clean_df["traffic_volume"].min()),
                "max_volume": int(self.clean_df["traffic_volume"].max()),
                "mean_volume": round(float(self.clean_df["traffic_volume"].mean()), 1),
            },
            "weather_categories": WEATHER_CATEGORIES,
            "hourly_profile": hourly_profile,
            "weekday_profile": weekday_profile,
            "weather_breakdown": weather_breakdown,
            "error_distribution": error_distribution,
            "architecture": {
                "sequence_length": 24,
                "layers": [
                    {"name": "Input Sequence", "detail": "24 timesteps × 24 engineered features"},
                    {"name": "SimpleRNN", "detail": "64 units, tanh activation"},
                    {"name": "Dropout", "detail": "rate = 0.20"},
                    {"name": "Dense", "detail": "32 units, ReLU activation"},
                    {"name": "Output Dense", "detail": "1 unit (scaled next-hour volume)"},
                ],
                "training": {
                    "optimizer": "Adam (lr=0.001)",
                    "loss": "MSE",
                    "split": "80% train (15% val) / 20% chronological test",
                    "early_stopping": "patience=5 on val_loss",
                },
            },
        }
        return self._overview_cache

    def get_predictions(
        self,
        start: str = None,
        end: str = None,
        limit: int = 240,
        offset: int = 0,
        min_abs_error: float = None,
        max_abs_error: float = None,
        sort_by: str = "date_asc",
    ) -> dict:
        df = self.predictions_df

        if start:
            start_dt = pd.to_datetime(start, errors="coerce")
            if pd.notna(start_dt):
                df = df[df["date_time"] >= start_dt]

        if end:
            end_dt = pd.to_datetime(end, errors="coerce")
            if pd.notna(end_dt):
                # Include entire end day if only YYYY-MM-DD was provided
                if len(end.strip()) == 10:
                    end_dt = end_dt + pd.Timedelta(hours=23, minutes=59, seconds=59)
                df = df[df["date_time"] <= end_dt]

        if min_abs_error is not None:
            df = df[df["rnn_abs_error"] >= min_abs_error]
        if max_abs_error is not None:
            df = df[df["rnn_abs_error"] <= max_abs_error]

        total_filtered = int(len(df))

        # Compute summary metrics on the filtered window before sorting/paginating
        if total_filtered > 0:
            actual = df["actual_traffic_volume"].to_numpy()
            rnn_pred = df["rnn_prediction"].to_numpy()
            base_pred = df["baseline_prediction"].to_numpy()
            window_metrics = {
                "count": total_filtered,
                "rnn_mae": round(float(mean_absolute_error(actual, rnn_pred)), 2),
                "rnn_rmse": round(float(np.sqrt(mean_squared_error(actual, rnn_pred))), 2),
                "rnn_r2": round(float(r2_score(actual, rnn_pred)), 4) if total_filtered > 1 else None,
                "baseline_mae": round(float(mean_absolute_error(actual, base_pred)), 2),
                "avg_actual": round(float(actual.mean()), 1),
                "peak_actual": int(actual.max()),
            }
        else:
            window_metrics = {
                "count": 0,
                "rnn_mae": None,
                "rnn_rmse": None,
                "rnn_r2": None,
                "baseline_mae": None,
                "avg_actual": None,
                "peak_actual": None,
            }

        if sort_by == "error_desc":
            df = df.sort_values("rnn_abs_error", ascending=False)
        elif sort_by == "error_asc":
            df = df.sort_values("rnn_abs_error", ascending=True)
        elif sort_by == "date_desc":
            df = df.sort_values("date_time", ascending=False)
        else:
            df = df.sort_values("date_time", ascending=True)

        limit = max(1, min(int(limit), 2000))
        offset = max(0, int(offset))
        sliced = df.iloc[offset : offset + limit]

        records = [
            {
                "date_time": row["date_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "actual": int(round(row["actual_traffic_volume"])),
                "baseline": round(float(row["baseline_prediction"]), 1),
                "rnn": round(float(row["rnn_prediction"]), 1),
                "rnn_error": round(float(row["rnn_error"]), 1),
                "rnn_abs_error": round(float(row["rnn_abs_error"]), 1),
            }
            for _, row in sliced.iterrows()
        ]

        return {
            "total": total_filtered,
            "offset": offset,
            "limit": limit,
            "window_metrics": window_metrics,
            "records": records,
        }

    def get_sample_window(self, timestamp: str = None) -> dict:
        """Retrieve a real 24-hour historical sequence + actual target from the test set."""
        if timestamp:
            target_ts = pd.to_datetime(timestamp, errors="coerce")
            if pd.isna(target_ts) or target_ts not in self._date_to_idx:
                raise ValueError(f"Timestamp not found in dataset: {timestamp}")
        else:
            # Default to a clear weekday morning rush sample from the test set
            target_ts = self.predictions_df.iloc[14]["date_time"]

        target_idx = self._date_to_idx[target_ts]
        if target_idx < 24:
            raise ValueError("Selected timestamp does not have 24 prior observations.")

        window = self.clean_df.iloc[target_idx - 24 : target_idx]
        target_row = self.clean_df.iloc[target_idx]

        pred_match = self.predictions_df[self.predictions_df["date_time"] == target_ts]
        saved_rnn = float(pred_match.iloc[0]["rnn_prediction"]) if len(pred_match) else None

        sequence = [
            {
                "date_time": r["date_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "traffic_volume": int(round(r["traffic_volume"])),
                "temp_c": round(float(r["temp"]) - 273.15, 1),
                "rain_1h": round(float(r["rain_1h"]), 2),
                "snow_1h": round(float(r["snow_1h"]), 2),
                "clouds_all": int(round(r["clouds_all"])),
                "weather_main": str(r["weather_main"]),
                "holiday": str(r.get("holiday", "None")),
            }
            for _, r in window.iterrows()
        ]

        return {
            "target_timestamp": target_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "actual_next_hour": int(round(target_row["traffic_volume"])),
            "saved_rnn_prediction": round(saved_rnn, 1) if saved_rnn is not None else None,
            "target_conditions": {
                "temp_c": round(float(target_row["temp"]) - 273.15, 1),
                "rain_1h": round(float(target_row["rain_1h"]), 2),
                "snow_1h": round(float(target_row["snow_1h"]), 2),
                "clouds_all": int(round(target_row["clouds_all"])),
                "weather_main": str(target_row["weather_main"]),
                "holiday": str(target_row.get("holiday", "None")),
            },
            "sequence": sequence,
        }

    def _build_synthetic_sequence(self, params: dict) -> list:
        """Construct a realistic 24-hour sequence ending just before the target hour."""
        target_hour = int(params.get("target_hour", 8)) % 24
        target_dow = int(params.get("target_dayofweek", 2)) % 7
        target_month = int(params.get("target_month", 10))
        last_volume = float(params.get("last_hour_volume", 2800))
        temp_c = float(params.get("temp_c", 12.0))
        rain_1h = float(params.get("rain_1h", 0.0))
        snow_1h = float(params.get("snow_1h", 0.0))
        clouds_all = float(params.get("clouds_all", 20))
        weather_main = str(params.get("weather_main", "Clear"))
        is_holiday = bool(params.get("is_holiday", False))

        if weather_main not in WEATHER_CATEGORIES:
            weather_main = "Clear"

        # Pick a clean reference calendar anchor matching target_dow & target_month
        # 2018-01-01 is a Monday (dayofweek=0)
        base_year = 2018
        anchor = pd.Timestamp(year=base_year, month=max(1, min(12, target_month)), day=1, hour=target_hour)
        delta_days = (target_dow - anchor.dayofweek) % 7
        target_dt = anchor + pd.Timedelta(days=delta_days)

        prev_dt = target_dt - pd.Timedelta(hours=1)
        prev_weekend = 1 if prev_dt.dayofweek >= 5 else 0
        expected_prev = max(150.0, self._hourly_baselines[prev_weekend][prev_dt.hour])
        scale_factor = last_volume / expected_prev

        rows = []
        for offset in range(24, 0, -1):
            ts = target_dt - pd.Timedelta(hours=offset)
            wknd = 1 if ts.dayofweek >= 5 else 0
            base_vol = self._hourly_baselines[wknd][ts.hour]
            # Blend smoothly toward user-specified last_volume in the final 6 hours
            recency_weight = max(0.0, (7 - offset) / 6.0)
            blended_scale = (1.0 - recency_weight) * 1.0 + recency_weight * scale_factor
            vol = base_vol * blended_scale
            if offset == 1:
                vol = last_volume
            if is_holiday:
                vol *= 0.72

            rows.append({
                "date_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "traffic_volume": int(round(max(100.0, min(7400.0, vol)))),
                "temp_c": round(temp_c, 1),
                "rain_1h": round(max(0.0, rain_1h), 2),
                "snow_1h": round(max(0.0, snow_1h), 2),
                "clouds_all": int(max(0, min(100, round(clouds_all)))),
                "weather_main": weather_main,
                "holiday": "National Holiday" if is_holiday else "None",
            })
        return rows

    def _encode_sequence(self, seq_rows: list) -> np.ndarray:
        """Convert 24 raw observation dicts into a (1, 24, 24) scaled tensor matching training."""
        self._ensure_model_loaded()
        df = pd.DataFrame(seq_rows)
        df["date_time"] = pd.to_datetime(df["date_time"])
        df["temp"] = pd.to_numeric(df["temp_c"], errors="coerce").fillna(15.0) + 273.15
        df["rain_1h"] = pd.to_numeric(df["rain_1h"], errors="coerce").fillna(0.0)
        df["snow_1h"] = pd.to_numeric(df["snow_1h"], errors="coerce").fillna(0.0)
        df["clouds_all"] = pd.to_numeric(df["clouds_all"], errors="coerce").fillna(0.0)
        df["traffic_volume"] = pd.to_numeric(df["traffic_volume"], errors="coerce").fillna(0.0)
        df["weather_main"] = df["weather_main"].fillna("Clear").astype(str)
        df["holiday"] = df.get("holiday", pd.Series(["None"] * len(df))).fillna("None").astype(str)

        featured = create_features(df)
        aligned = featured.reindex(columns=self._feature_columns, fill_value=0).astype(float)
        scaled = self._scaler_X.transform(aligned)
        return np.expand_dims(scaled.astype(np.float32), axis=0)

    def predict(self, payload: dict) -> dict:
        """Run live SimpleRNN inference (plus 6-hour autoregressive trajectory)."""
        self._ensure_model_loaded()

        sequence = payload.get("sequence")
        if not sequence or len(sequence) != 24:
            sequence = self._build_synthetic_sequence(payload)

        horizon = max(1, min(int(payload.get("horizon", 6)), 12))

        working_seq = [dict(row) for row in sequence]
        forecasts = []
        last_dt = pd.to_datetime(working_seq[-1]["date_time"])

        # Future weather / holiday overrides (or carry forward last hour's conditions)
        future_weather = payload.get("weather_main", working_seq[-1]["weather_main"])
        if future_weather not in WEATHER_CATEGORIES:
            future_weather = working_seq[-1]["weather_main"]
        future_temp_c = float(payload.get("temp_c", working_seq[-1]["temp_c"]))
        future_rain = float(payload.get("rain_1h", working_seq[-1]["rain_1h"]))
        future_snow = float(payload.get("snow_1h", working_seq[-1]["snow_1h"]))
        future_clouds = float(payload.get("clouds_all", working_seq[-1]["clouds_all"]))
        future_holiday = (
            "National Holiday"
            if payload.get("is_holiday", working_seq[-1].get("holiday", "None") != "None")
            else "None"
        )

        for step in range(horizon):
            X_tensor = self._encode_sequence(working_seq[-24:])
            pred_scaled = self._model.predict(X_tensor, verbose=0)
            pred_volume = float(self._scaler_y.inverse_transform(pred_scaled).ravel()[0])
            pred_volume = max(0.0, pred_volume)

            next_dt = last_dt + pd.Timedelta(hours=step + 1)
            forecasts.append({
                "step": step + 1,
                "date_time": next_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "hour_label": next_dt.strftime("%H:%M"),
                "predicted_volume": round(pred_volume, 1),
                "congestion": classify_congestion(pred_volume),
            })

            working_seq.append({
                "date_time": next_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "traffic_volume": pred_volume,
                "temp_c": future_temp_c,
                "rain_1h": future_rain,
                "snow_1h": future_snow,
                "clouds_all": future_clouds,
                "weather_main": future_weather,
                "holiday": future_holiday,
            })

        next_hour_pred = forecasts[0]["predicted_volume"]
        baseline_pred = float(sequence[-1]["traffic_volume"])
        delta = next_hour_pred - baseline_pred

        result = {
            "rnn_prediction": next_hour_pred,
            "baseline_prediction": round(baseline_pred, 1),
            "delta_from_last_hour": round(delta, 1),
            "delta_pct": round((delta / baseline_pred * 100) if baseline_pred > 0 else 0.0, 1),
            "congestion": classify_congestion(next_hour_pred),
            "target_timestamp": forecasts[0]["date_time"],
            "sequence_used": sequence,
            "multi_step_forecast": forecasts,
        }

        # Attach actual value if target_timestamp exists in the real dataset
        target_ts = pd.to_datetime(result["target_timestamp"])
        if target_ts in self._date_to_idx:
            actual_val = float(self.clean_df.iloc[self._date_to_idx[target_ts]]["traffic_volume"])
            result["actual_volume"] = round(actual_val, 1)
            result["abs_error"] = round(abs(next_hour_pred - actual_val), 1)

        return result
