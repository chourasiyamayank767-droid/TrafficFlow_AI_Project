# TrafficFlow AI — Traffic Volume Forecasting

A medium-level time-series deep learning project. It downloads the Metro Interstate Traffic Volume dataset, preprocesses it, creates time features, uses a chronological train/test split, and compares a persistence baseline with a SimpleRNN model.

## Forecasting setup
- Input: previous 24 hourly observations
- Target: traffic volume in the next hour
- Split: first 80% of the timeline for training, final 20% for testing
- Baseline: next hour = most recent observed traffic volume
- Deep learning model: Keras SimpleRNN

## 1. Open in Antigravity
Extract this ZIP and open the `TrafficFlow_AI` folder in Antigravity.

## 2. Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
```

## 3. Install dependencies
```powershell
pip install -r requirements.txt
```

If TensorFlow installation fails, use Python 3.10 or 3.11 in a 64-bit environment and retry.

## 4. Run the complete pipeline
```powershell
python main.py
```

The first run downloads the dataset automatically. Internet access is required.

## 5. Run the Interactive Web Frontend
```powershell
python app.py
```
Then open `http://127.0.0.1:5000` in your browser to explore model analytics, test-set predictions, and run live `SimpleRNN` forecasts.

## 6. Output files
- `data/Metro_Interstate_Traffic_Volume.csv` — downloaded dataset
- `models/traffic_rnn.keras` — trained RNN
- `models/scaler_X.pkl` and `models/scaler_y.pkl` — fitted scalers
- `outputs/model_metrics.csv` — baseline and RNN metrics
- `outputs/predictions.csv` — actual, baseline and RNN predictions
- `outputs/actual_vs_predicted.png` — prediction comparison plot
- `outputs/training_loss.png` — RNN training/validation loss

## Important
The code preserves chronological order. Scalers are fitted only on the training period to avoid data leakage. The test sequences can use the final 24 observations from the training period as historical context, which is valid for time-series forecasting.
