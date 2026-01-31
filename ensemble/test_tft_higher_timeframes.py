# test_tft_higher_timeframes.py - Test TFT-ONLY on 2hr, 3hr, 4hr
# Goal: Find optimal timeframe for 70% win rate + 1.5:1 RR
# Pure TFT Transformer architecture (no LSTMs, no trees)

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
print("TFT-ONLY TESTING - HIGHER TIMEFRAMES (2hr, 3hr, 4hr)", flush=True)
print("="*80, flush=True)

# Timeframes to test
timeframes = {
    '2h': '../data/raw/BTCUSD_2h.csv',
    '3h': '../data/raw/BTCUSD_3h.csv',
    '4h': '../data/raw/BTCUSD_4h.csv'
}

# TFT-only configurations with varying thresholds
configs = [
    {'threshold': 0.15, 'name': 'T0.15'},
    {'threshold': 0.20, 'name': 'T0.20'},
    {'threshold': 0.25, 'name': 'T0.25'},
    {'threshold': 0.30, 'name': 'T0.30'},
]

# TFT-only weights (100% TFT)
tft_only_weights = {
    'momentum_lstm': 0.0,
    'volatility_lstm': 0.0,
    'tft': 1.0,
    'lightgbm': 0.0,
    'xgboost': 0.0
}

print(f"\nWeights: TFT=100% (pure Transformer)", flush=True)
print(f"Testing {len(timeframes)} timeframes × {len(configs)} thresholds = {len(timeframes)*len(configs)} combinations\n", flush=True)

all_results = []

for tf_name, csv_path in timeframes.items():
    print(f"\n{'='*80}", flush=True)
    print(f"TIMEFRAME: {tf_name}", flush=True)
    print(f"{'='*80}", flush=True)

    # Load data
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = create_1min_features(df)
    df = df.dropna().reset_index(drop=True)

    # Use last 2,000 bars (enough history)
    if len(df) > 2000:
        test_df = df.tail(2000).reset_index(drop=True)
    else:
        test_df = df

    print(f"Testing {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})", flush=True)

    for config in configs:
        print(f"\n  Config: {config['name']}", flush=True)

        # Initialize ensemble with TFT-only
        ensemble = EnsemblePredictor()
        ensemble.update_weights(tft_only_weights)

        # Run backtest
        trades = []
        position = None
        equity = 100000

        # Warmup
        warmup_bars = min(75, len(test_df) - 100)
        for i in range(warmup_bars):
            ensemble.add_bar(test_df.iloc[i])

        # Trade
        for i in range(warmup_bars, len(test_df)):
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
                    position = {'type': 'LONG', 'entry': price, 'entry_time': bar['timestamp']}
                elif pred == 2 and signal_strength >= config['threshold']:
                    position = {'type': 'SHORT', 'entry': price, 'entry_time': bar['timestamp']}
            else:
                exit_signal = (position['type'] == 'LONG' and pred == 2 and signal_strength >= config['threshold']) or \
                             (position['type'] == 'SHORT' and pred == 1 and signal_strength >= config['threshold'])

                if exit_signal:
                    pnl = (price - position['entry']) if position['type'] == 'LONG' else (position['entry'] - price)
                    commission = equity * 0.0006
                    pnl_net = pnl - commission
                    equity += pnl_net

                    # Calculate duration in hours
                    duration_hours = (bar['timestamp'] - position['entry_time']).total_seconds() / 3600

                    trades.append({
                        'pnl': pnl_net,
                        'duration_hours': duration_hours
                    })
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

            avg_duration = trades_df['duration_hours'].mean()

            total_pnl = trades_df['pnl'].sum()
            gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if winning > 0 else 0
            gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if (total_trades - winning) > 0 else 1
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

            result_return = (equity - 100000) / 100000

            all_results.append({
                'timeframe': tf_name,
                'threshold': config['threshold'],
                'trades': total_trades,
                'win_rate': win_rate,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'rr_ratio': rr_ratio,
                'avg_duration_hrs': avg_duration,
                'return_pct': result_return * 100,
                'profit_factor': profit_factor
            })

            print(f"    {total_trades} trades | {win_rate*100:.1f}% WR | {rr_ratio:.2f}:1 RR | {result_return*100:+.2f}% | PF: {profit_factor:.2f} | Avg: {avg_duration:.1f}hrs", flush=True)
        else:
            print(f"    No trades (threshold too high)", flush=True)
            all_results.append({
                'timeframe': tf_name,
                'threshold': config['threshold'],
                'trades': 0,
                'win_rate': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'rr_ratio': 0,
                'avg_duration_hrs': 0,
                'return_pct': 0,
                'profit_factor': 0
            })

# Display results
print(f"\n{'='*80}", flush=True)
print("TFT-ONLY RESULTS - HIGHER TIMEFRAMES", flush=True)
print(f"{'='*80}", flush=True)

results_df = pd.DataFrame(all_results)
results_df = results_df[results_df['trades'] > 0]  # Filter out no-trade configs
results_df = results_df.sort_values('return_pct', ascending=False)

print(f"\n{'TF':<6} {'Thr':<6} {'Trades':<8} {'Win%':<8} {'RR':<8} {'AvgDur':<10} {'Return':<10} {'PF':<6}", flush=True)
print(f"{'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*6}", flush=True)

for _, row in results_df.iterrows():
    dur_str = f"{row['avg_duration_hrs']:.1f}h"
    print(f"{row['timeframe']:<6} {row['threshold']:<6.2f} {row['trades']:<8} {row['win_rate']*100:<7.1f}% {row['rr_ratio']:<7.2f} {dur_str:<10} {row['return_pct']:>+8.2f}% {row['profit_factor']:<6.2f}", flush=True)

# Best result
if len(results_df) > 0:
    best = results_df.iloc[0]
    print(f"\n{'='*80}", flush=True)
    print(f"BEST TFT-ONLY CONFIGURATION", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Timeframe: {best['timeframe']}", flush=True)
    print(f"  Threshold: {best['threshold']}", flush=True)
    print(f"  Trades: {best['trades']}", flush=True)
    print(f"  Win Rate: {best['win_rate']*100:.1f}%", flush=True)
    print(f"  Avg Win: ${best['avg_win']:,.2f}", flush=True)
    print(f"  Avg Loss: ${best['avg_loss']:,.2f}", flush=True)
    print(f"  RR Ratio: {best['rr_ratio']:.2f}:1", flush=True)
    print(f"  Avg Trade Duration: {best['avg_duration_hrs']:.1f} hours", flush=True)
    print(f"  Return: {best['return_pct']:+.2f}%", flush=True)
    print(f"  Profit Factor: {best['profit_factor']:.2f}", flush=True)

    # Goal analysis
    print(f"\n{'='*80}", flush=True)
    print(f"GOAL PROGRESS", flush=True)
    print(f"{'='*80}", flush=True)

    win_status = "ACHIEVED ✅" if best['win_rate'] >= 0.70 else f"MISSING BY {(0.70 - best['win_rate'])*100:.1f}%"
    rr_status = "ACHIEVED ✅" if best['rr_ratio'] >= 1.5 else f"MISSING (at {best['rr_ratio']:.2f}:1)"
    profit_status = "PROFITABLE ✅" if best['return_pct'] > 0 else "LOSING ❌"

    print(f"  Win Rate 70%: {best['win_rate']*100:.1f}% | {win_status}", flush=True)
    print(f"  RR 1.5:1: {best['rr_ratio']:.2f}:1 | {rr_status}", flush=True)
    print(f"  Profitable: {best['return_pct']:+.2f}% | {profit_status}", flush=True)

    # Check if BOTH goals achieved
    if best['win_rate'] >= 0.70 and best['rr_ratio'] >= 1.5:
        print(f"\n{'='*80}", flush=True)
        print(f"🎯 GOALS ACHIEVED! BOTH 70% WIN RATE AND 1.5:1 RR!", flush=True)
        print(f"{'='*80}", flush=True)
    elif best['win_rate'] >= 0.70:
        print(f"\n  ✅ Win rate goal achieved! Need to improve RR to 1.5:1", flush=True)
    elif best['rr_ratio'] >= 1.5:
        print(f"\n  ✅ RR goal achieved! Need to improve win rate to 70%", flush=True)

print(f"\n{'='*80}", flush=True)
