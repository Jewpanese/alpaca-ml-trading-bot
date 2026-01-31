# debug_retrained_tft.py - Debug retrained TFT model predictions
import os
import sys
import pandas as pd
import numpy as np
import torch
import joblib
import warnings

warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from scripts.train_tft_4h import TemporalFusionTransformer_4H, create_4h_features

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load retrained 4hr model
print("Loading retrained 4hr TFT model...")
model = TemporalFusionTransformer_4H(input_dim=20, hidden_dim=64).to(DEVICE)
model.load_state_dict(torch.load('../models/tft_4h_best.pth'))
model.eval()

scaler = joblib.load('../models/tft_4h_scaler.pkl')
features = joblib.load('../models/tft_4h_features.pkl')

# Load 4hr data
df = pd.read_csv('../data/raw/BTCUSD_4h.csv', parse_dates=['timestamp'])
df = create_4h_features(df)
df = df.dropna().reset_index(drop=True)

X = df[features].values
X_scaled = scaler.transform(X)

# Make predictions on last 100 bars
print("\nPredictions on last 100 bars:")
print("=" * 80)

data_window = []
for i in range(75):
    data_window.append(X_scaled[i])

predictions = []
for i in range(75, min(175, len(df))):
    bar = df.iloc[i]
    data_window.append(X_scaled[i])

    seq = np.array(data_window[-75:])
    seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(seq_tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        pred = np.argmax(probs)

    signal_strength_buy = probs[1] - probs[0]
    signal_strength_sell = probs[2] - probs[0]

    predictions.append({
        'timestamp': bar['timestamp'],
        'close': bar['close'],
        'pred': pred,
        'prob_hold': probs[0],
        'prob_buy': probs[1],
        'prob_sell': probs[2],
        'signal_buy': signal_strength_buy,
        'signal_sell': signal_strength_sell
    })

pred_df = pd.DataFrame(predictions)

print(f"\nPrediction distribution:")
print(f"  HOLD: {(pred_df['pred'] == 0).sum()} ({(pred_df['pred'] == 0).sum() / len(pred_df) * 100:.1f}%)")
print(f"  BUY:  {(pred_df['pred'] == 1).sum()} ({(pred_df['pred'] == 1).sum() / len(pred_df) * 100:.1f}%)")
print(f"  SELL: {(pred_df['pred'] == 2).sum()} ({(pred_df['pred'] == 2).sum() / len(pred_df) * 100:.1f}%)")

print(f"\nSignal strength statistics:")
print(f"  BUY signal range: {pred_df['signal_buy'].min():.4f} to {pred_df['signal_buy'].max():.4f}")
print(f"  BUY signal mean: {pred_df['signal_buy'].mean():.4f}")
print(f"  SELL signal range: {pred_df['signal_sell'].min():.4f} to {pred_df['signal_sell'].max():.4f}")
print(f"  SELL signal mean: {pred_df['signal_sell'].mean():.4f}")

print(f"\nSignals above threshold 0.15:")
print(f"  BUY: {(pred_df['signal_buy'] >= 0.15).sum()}")
print(f"  SELL: {(pred_df['signal_sell'] >= 0.15).sum()}")

print(f"\nSignals above threshold 0.10:")
print(f"  BUY: {(pred_df['signal_buy'] >= 0.10).sum()}")
print(f"  SELL: {(pred_df['signal_sell'] >= 0.10).sum()}")

print(f"\nSignals above threshold 0.05:")
print(f"  BUY: {(pred_df['signal_buy'] >= 0.05).sum()}")
print(f"  SELL: {(pred_df['signal_sell'] >= 0.05).sum()}")

print(f"\nTop 10 strongest BUY signals:")
print(pred_df.nlargest(10, 'signal_buy')[['timestamp', 'close', 'pred', 'signal_buy']])

print(f"\nTop 10 strongest SELL signals:")
print(pred_df.nlargest(10, 'signal_sell')[['timestamp', 'close', 'pred', 'signal_sell']])
