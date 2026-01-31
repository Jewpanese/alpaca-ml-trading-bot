# optimize_weights.py - Test different weight combinations to find optimal settings
# Tests various configurations and reports performance

import os
import sys
import pandas as pd
import numpy as np
import warnings
from itertools import product

warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from scripts.train_lstm_monthly import create_1min_features

print("="*80, flush=True)
print("ENSEMBLE WEIGHT OPTIMIZATION", flush=True)
print("="*80, flush=True)

# Load data once
print("\n[1/3] Loading data...", flush=True)
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
df = create_1min_features(df)
df = df.dropna().reset_index(drop=True)

# Use last 5,000 bars
test_df = df.tail(5000).reset_index(drop=True)
print(f"Test: {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})", flush=True)

# Define weight configurations to test
# Format: (tree_weight_pct, neural_weight_pct, description)
# Tighter range: 85% trees down to 65% trees in 5% increments
weight_configs = [
    (0.85, 0.15, "85% Trees, 15% Neural"),
    (0.80, 0.20, "80% Trees, 20% Neural"),
    (0.75, 0.25, "75% Trees, 25% Neural"),
    (0.70, 0.30, "70% Trees, 30% Neural"),
    (0.65, 0.35, "65% Trees, 35% Neural"),
]

threshold = 0.150  # Higher threshold for quality trades (targeting 70% win rate)

print(f"\n[2/3] Testing {len(weight_configs)} weight configurations...", flush=True)
print(f"Threshold: {threshold}", flush=True)

results = []

for tree_pct, neural_pct, desc in weight_configs:
    print(f"\n{'='*80}", flush=True)
    print(f"Testing: {desc}", flush=True)
    print(f"{'='*80}", flush=True)

    # Calculate individual weights
    # Trees: split equally between LightGBM and XGBoost
    lgb_weight = tree_pct / 2
    xgb_weight = tree_pct / 2

    # Neural: split among 3 models (weighted by original performance)
    # Momentum LSTM: 40%, TFT: 40%, Volatility LSTM: 20%
    momentum_weight = neural_pct * 0.40
    tft_weight = neural_pct * 0.40
    volatility_weight = neural_pct * 0.20

    weights = {
        'momentum_lstm': momentum_weight,
        'volatility_lstm': volatility_weight,
        'tft': tft_weight,
        'lightgbm': lgb_weight,
        'xgboost': xgb_weight
    }

    print(f"Weights: LGB={lgb_weight:.3f}, XGB={xgb_weight:.3f}, Mom={momentum_weight:.3f}, TFT={tft_weight:.3f}, Vol={volatility_weight:.3f}", flush=True)

    # Initialize ensemble with these weights
    ensemble = EnsemblePredictor()
    ensemble.update_weights(weights)

    # Run backtest
    trades = []
    position = None
    equity = 100000

    # Warmup
    for i in range(75):
        ensemble.add_bar(test_df.iloc[i])

    # Trade
    for i in range(75, len(test_df)):
        bar = test_df.iloc[i]
        ensemble.add_bar(bar)

        pred, probs, individual = ensemble.predict()
        price = bar['close']

        # Signal strength (confidence above hold)
        if pred == 1:
            signal_strength = probs[1] - probs[0]
        elif pred == 2:
            signal_strength = probs[2] - probs[0]
        else:
            signal_strength = 0.0

        # Position management
        if position is None:
            if pred == 1 and signal_strength >= threshold:
                position = {'type': 'LONG', 'entry': price}
            elif pred == 2 and signal_strength >= threshold:
                position = {'type': 'SHORT', 'entry': price}
        else:
            exit_signal = (position['type'] == 'LONG' and pred == 2 and signal_strength >= threshold) or \
                         (position['type'] == 'SHORT' and pred == 1 and signal_strength >= threshold)

            if exit_signal:
                pnl = (price - position['entry']) if position['type'] == 'LONG' else (position['entry'] - price)
                commission = equity * 0.0006
                pnl_net = pnl - commission
                equity += pnl_net

                trades.append({'pnl': pnl_net})
                position = None

    # Calculate metrics
    if len(trades) > 0:
        trades_df = pd.DataFrame(trades)
        total_trades = len(trades_df)
        winning = (trades_df['pnl'] > 0).sum()
        win_rate = winning / total_trades
        total_pnl = trades_df['pnl'].sum()

        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if winning > 0 else 0
        gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if (total_trades - winning) > 0 else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        result_return = (equity - 100000) / 100000

        results.append({
            'config': desc,
            'tree_pct': tree_pct,
            'neural_pct': neural_pct,
            'trades': total_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'return_pct': result_return * 100,
            'profit_factor': profit_factor,
            'final_equity': equity
        })

        print(f"  Trades: {total_trades}", flush=True)
        print(f"  Win Rate: {win_rate*100:.1f}%", flush=True)
        print(f"  P&L: ${total_pnl:,.2f}", flush=True)
        print(f"  Return: {result_return*100:+.2f}%", flush=True)
        print(f"  Profit Factor: {profit_factor:.2f}", flush=True)
    else:
        print(f"  No trades (threshold too high)", flush=True)
        results.append({
            'config': desc,
            'tree_pct': tree_pct,
            'neural_pct': neural_pct,
            'trades': 0,
            'win_rate': 0,
            'total_pnl': 0,
            'return_pct': 0,
            'profit_factor': 0,
            'final_equity': 100000
        })

# Sort and display results
print(f"\n{'='*80}", flush=True)
print("OPTIMIZATION RESULTS (sorted by return)", flush=True)
print(f"{'='*80}", flush=True)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('return_pct', ascending=False)

print(f"\n{'Configuration':<40} {'Trades':<8} {'Win%':<8} {'Return':<10} {'PF':<6}", flush=True)
print(f"{'-'*40} {'-'*8} {'-'*8} {'-'*10} {'-'*6}", flush=True)

for _, row in results_df.iterrows():
    print(f"{row['config']:<40} {row['trades']:<8} {row['win_rate']*100:<7.1f}% {row['return_pct']:>+8.2f}% {row['profit_factor']:<6.2f}", flush=True)

# Best config
best = results_df.iloc[0]
print(f"\n{'='*80}", flush=True)
print(f"BEST CONFIGURATION", flush=True)
print(f"{'='*80}", flush=True)
print(f"  Config: {best['config']}", flush=True)
print(f"  Tree Weight: {best['tree_pct']*100:.0f}%", flush=True)
print(f"  Neural Weight: {best['neural_pct']*100:.0f}%", flush=True)
print(f"  Return: {best['return_pct']:+.2f}%", flush=True)
print(f"  Trades: {best['trades']}", flush=True)
print(f"  Win Rate: {best['win_rate']*100:.1f}%", flush=True)
print(f"  Profit Factor: {best['profit_factor']:.2f}", flush=True)

print(f"\n{'='*80}", flush=True)
