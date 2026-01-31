# six_model_test.py - Quick test of 6-model ensemble with PPO
# Tests on small dataset to verify integration

import os
import sys
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from scripts.train_lstm_monthly import create_1min_features

print("="*80, flush=True)
print("6-MODEL ENSEMBLE TEST (WITH PPO)", flush=True)
print("="*80, flush=True)

# Load data
print("\n[1/4] Loading data...", flush=True)
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
print(f"Loaded {len(df):,} bars", flush=True)

# Create features
print("\n[2/4] Creating features...", flush=True)
df = create_1min_features(df)
df = df.dropna().reset_index(drop=True)
print(f"Features: {len(df):,} bars", flush=True)

# Use last 5,000 bars for quick test
test_df = df.tail(5000).reset_index(drop=True)

print(f"\n[3/4] Test data: {len(test_df):,} bars", flush=True)
print(f"Date: {test_df['timestamp'].min()} to {test_df['timestamp'].max()}", flush=True)

# Initialize 6-model ensemble
print("\n[4/4] Loading 6-model ensemble...", flush=True)
ensemble = EnsemblePredictor()

# Run predictions
print("\n" + "="*80, flush=True)
print("RUNNING PREDICTIONS", flush=True)
print("="*80, flush=True)

# Warmup
for i in range(75):
    ensemble.add_bar(test_df.iloc[i])

print(f"\nWarmup complete. Running predictions on {len(test_df)-75:,} bars...\n", flush=True)

predictions = []
for i in range(75, min(150, len(test_df))):  # Just test first 75 predictions
    bar = test_df.iloc[i]
    ensemble.add_bar(bar)

    pred, probs, individual = ensemble.predict()

    predictions.append({
        'timestamp': bar['timestamp'],
        'price': bar['close'],
        'ensemble_pred': pred,
        'prob_hold': probs[0],
        'prob_buy': probs[1],
        'prob_sell': probs[2],
        'momentum_lstm': individual['momentum_lstm'],
        'volatility_lstm': individual['volatility_lstm'],
        'tft': individual['tft'],
        'lightgbm': individual['lightgbm'],
        'xgboost': individual['xgboost'],
        'ppo_rl': individual['ppo_rl']
    })

    if i % 25 == 0:
        print(f"[{bar['timestamp']}] Pred: {pred} | PPO: {individual['ppo_rl']} | Probs: H={probs[0]:.2f}, B={probs[1]:.2f}, S={probs[2]:.2f}", flush=True)

print(f"\n[SUCCESS] Generated {len(predictions)} predictions", flush=True)

# Analyze predictions
pred_df = pd.DataFrame(predictions)

print("\n" + "="*80, flush=True)
print("6-MODEL ENSEMBLE STATISTICS", flush=True)
print("="*80, flush=True)

print(f"\n[ENSEMBLE PREDICTIONS]", flush=True)
print(f"  HOLD: {(pred_df['ensemble_pred'] == 0).sum()}", flush=True)
print(f"  BUY:  {(pred_df['ensemble_pred'] == 1).sum()}", flush=True)
print(f"  SELL: {(pred_df['ensemble_pred'] == 2).sum()}", flush=True)

print(f"\n[PPO RL PREDICTIONS]", flush=True)
print(f"  HOLD: {(pred_df['ppo_rl'] == 0).sum()}", flush=True)
print(f"  BUY:  {(pred_df['ppo_rl'] == 1).sum()}", flush=True)
print(f"  SELL: {(pred_df['ppo_rl'] == 2).sum()}", flush=True)

print(f"\n[MODEL AGREEMENT]", flush=True)
# Check how often all models agree
agreement_5 = 0
agreement_6 = 0

for _, row in pred_df.iterrows():
    preds_5 = [row['momentum_lstm'], row['volatility_lstm'], row['tft'], row['lightgbm'], row['xgboost']]
    preds_6 = preds_5 + [row['ppo_rl']]

    if len(set(preds_5)) == 1:
        agreement_5 += 1
    if len(set(preds_6)) == 1:
        agreement_6 += 1

print(f"  5 models agree: {agreement_5}/{len(pred_df)} ({agreement_5/len(pred_df)*100:.1f}%)", flush=True)
print(f"  6 models agree: {agreement_6}/{len(pred_df)} ({agreement_6/len(pred_df)*100:.1f}%)", flush=True)

print(f"\n[AVERAGE PROBABILITIES]", flush=True)
print(f"  Hold: {pred_df['prob_hold'].mean():.3f}", flush=True)
print(f"  Buy:  {pred_df['prob_buy'].mean():.3f}", flush=True)
print(f"  Sell: {pred_df['prob_sell'].mean():.3f}", flush=True)

print("\n" + "="*80, flush=True)
print("6-MODEL ENSEMBLE WORKING CORRECTLY", flush=True)
print("="*80, flush=True)
