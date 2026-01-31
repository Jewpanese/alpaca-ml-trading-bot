# optimize_tft_1hr.py - Optimize TFT-heavy config on 1hr timeframe
# Goal: Push win rate to 70% and RR to 1.5:1
# Test different TFT weights and thresholds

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
print("TFT-HEAVY OPTIMIZATION - 1HR TIMEFRAME", flush=True)
print("="*80, flush=True)

# Load 1hr data
df = pd.read_csv('../data/raw/BTCUSD_1h.csv', parse_dates=['timestamp'])
df = create_1min_features(df)
df = df.dropna().reset_index(drop=True)

# Use last 2,000 bars
test_df = df.tail(2000).reset_index(drop=True)
print(f"\nTesting {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})", flush=True)

# Test configurations - varying TFT weight and threshold
configs = [
    # Higher thresholds for better win rate
    {'tft': 0.60, 'mom': 0.25, 'vol': 0.15, 'threshold': 0.20, 'name': 'TFT60-T0.20'},
    {'tft': 0.60, 'mom': 0.25, 'vol': 0.15, 'threshold': 0.25, 'name': 'TFT60-T0.25'},
    {'tft': 0.60, 'mom': 0.25, 'vol': 0.15, 'threshold': 0.30, 'name': 'TFT60-T0.30'},

    # Ultra TFT-heavy
    {'tft': 0.70, 'mom': 0.20, 'vol': 0.10, 'threshold': 0.20, 'name': 'TFT70-T0.20'},
    {'tft': 0.70, 'mom': 0.20, 'vol': 0.10, 'threshold': 0.25, 'name': 'TFT70-T0.25'},

    # Super TFT-heavy
    {'tft': 0.80, 'mom': 0.15, 'vol': 0.05, 'threshold': 0.20, 'name': 'TFT80-T0.20'},
    {'tft': 0.80, 'mom': 0.15, 'vol': 0.05, 'threshold': 0.25, 'name': 'TFT80-T0.25'},

    # TFT-only
    {'tft': 1.00, 'mom': 0.00, 'vol': 0.00, 'threshold': 0.20, 'name': 'TFT100-T0.20'},
    {'tft': 1.00, 'mom': 0.00, 'vol': 0.00, 'threshold': 0.25, 'name': 'TFT100-T0.25'},
]

print(f"\nTesting {len(configs)} configurations...\n", flush=True)

results = []

for config in configs:
    weights = {
        'momentum_lstm': config['mom'],
        'volatility_lstm': config['vol'],
        'tft': config['tft'],
        'lightgbm': 0.0,
        'xgboost': 0.0
    }

    print(f"Testing: {config['name']}", flush=True)

    # Initialize ensemble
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

        # Signal strength
        if pred == 1:
            signal_strength = probs[1] - probs[0]
        elif pred == 2:
            signal_strength = probs[2] - probs[0]
        else:
            signal_strength = 0.0

        # Position management
        if position is None:
            if pred == 1 and signal_strength >= config['threshold']:
                position = {'type': 'LONG', 'entry': price}
            elif pred == 2 and signal_strength >= config['threshold']:
                position = {'type': 'SHORT', 'entry': price}
        else:
            exit_signal = (position['type'] == 'LONG' and pred == 2 and signal_strength >= config['threshold']) or \
                         (position['type'] == 'SHORT' and pred == 1 and signal_strength >= config['threshold'])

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

        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning > 0 else 0
        avg_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].mean()) if (total_trades - winning) > 0 else 1
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        total_pnl = trades_df['pnl'].sum()
        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if winning > 0 else 0
        gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if (total_trades - winning) > 0 else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        result_return = (equity - 100000) / 100000

        results.append({
            'config': config['name'],
            'tft_pct': config['tft'] * 100,
            'threshold': config['threshold'],
            'trades': total_trades,
            'win_rate': win_rate,
            'rr_ratio': rr_ratio,
            'return_pct': result_return * 100,
            'profit_factor': profit_factor
        })

        print(f"  {total_trades} trades | {win_rate*100:.1f}% WR | {rr_ratio:.2f}:1 RR | {result_return*100:+.2f}% | PF: {profit_factor:.2f}", flush=True)
    else:
        print(f"  No trades", flush=True)

# Display results
print(f"\n{'='*80}", flush=True)
print("OPTIMIZATION RESULTS (sorted by return)", flush=True)
print(f"{'='*80}", flush=True)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('return_pct', ascending=False)

print(f"\n{'Config':<15} {'TFT%':<6} {'Thr':<6} {'Trades':<8} {'Win%':<8} {'RR':<8} {'Return':<10} {'PF':<6}", flush=True)
print(f"{'-'*15} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*6}", flush=True)

for _, row in results_df.iterrows():
    print(f"{row['config']:<15} {row['tft_pct']:<6.0f} {row['threshold']:<6.2f} {row['trades']:<8} {row['win_rate']*100:<7.1f}% {row['rr_ratio']:<7.2f} {row['return_pct']:>+8.2f}% {row['profit_factor']:<6.2f}", flush=True)

# Best result
if len(results_df) > 0:
    best = results_df.iloc[0]
    print(f"\n{'='*80}", flush=True)
    print(f"BEST CONFIGURATION", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Config: {best['config']}", flush=True)
    print(f"  TFT Weight: {best['tft_pct']:.0f}%", flush=True)
    print(f"  Threshold: {best['threshold']}", flush=True)
    print(f"  Trades: {best['trades']}", flush=True)
    print(f"  Win Rate: {best['win_rate']*100:.1f}%", flush=True)
    print(f"  RR Ratio: {best['rr_ratio']:.2f}:1", flush=True)
    print(f"  Return: {best['return_pct']:+.2f}%", flush=True)
    print(f"  Profit Factor: {best['profit_factor']:.2f}", flush=True)

    # Goal check
    print(f"\n{'='*80}", flush=True)
    print(f"GOAL PROGRESS", flush=True)
    print(f"{'='*80}", flush=True)
    win_status = "ACHIEVED" if best['win_rate'] >= 0.70 else f"MISSING BY {(0.70 - best['win_rate'])*100:.1f}%"
    rr_status = "ACHIEVED" if best['rr_ratio'] >= 1.5 else "MISSING"
    profit_status = "PROFITABLE" if best['return_pct'] > 0 else "LOSING"

    print(f"  Win Rate 70%: {best['win_rate']*100:.1f}% | {win_status}", flush=True)
    print(f"  RR 1.5:1: {best['rr_ratio']:.2f}:1 | {rr_status}", flush=True)
    print(f"  Profitable: {best['return_pct']:+.2f}% | {profit_status}", flush=True)

print(f"\n{'='*80}", flush=True)
