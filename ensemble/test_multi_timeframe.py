# test_multi_timeframe.py - Test ensemble on multiple timeframes
# Goal: Find timeframe that achieves 70% win rate and 1.5:1 RR
# Tests: 1m, 5m, 15m, 30m, 1h, 4h with optimal 75/25 weights and 0.25 threshold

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
print("MULTI-TIMEFRAME TESTING - 75/25 WEIGHTS, 0.25 THRESHOLD", flush=True)
print("="*80, flush=True)

# Optimal configuration from previous tests
optimal_weights = {
    'momentum_lstm': 0.10,
    'volatility_lstm': 0.05,
    'tft': 0.10,
    'lightgbm': 0.375,
    'xgboost': 0.375
}
threshold = 0.25

# Timeframes to test
timeframes = {
    '1m': '../data/raw/BTCUSD_1m.csv',
    '5m': '../data/raw/BTCUSD_5m.csv',
    '15m': '../data/raw/BTCUSD_15m.csv',
    '30m': '../data/raw/BTCUSD_30m.csv',
    '1h': '../data/raw/BTCUSD_1h.csv',
    '4h': '../data/raw/BTCUSD_4h.csv'
}

print(f"\nConfiguration:", flush=True)
print(f"  Weights: {optimal_weights}", flush=True)
print(f"  Threshold: {threshold}", flush=True)
print(f"\nTesting {len(timeframes)} timeframes...", flush=True)

results = []

for tf_name, csv_path in timeframes.items():
    print(f"\n{'='*80}", flush=True)
    print(f"Testing Timeframe: {tf_name}", flush=True)
    print(f"{'='*80}", flush=True)

    # Load data
    print(f"Loading {csv_path}...", flush=True)
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    print(f"Total bars: {len(df):,}", flush=True)

    # Create features
    df = create_1min_features(df)
    df = df.dropna().reset_index(drop=True)

    # Use last 5,000 bars for consistency
    if len(df) > 5000:
        test_df = df.tail(5000).reset_index(drop=True)
        print(f"Testing on last 5,000 bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})", flush=True)
    else:
        test_df = df
        print(f"Testing on all {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})", flush=True)

    # Initialize ensemble
    ensemble = EnsemblePredictor()
    ensemble.update_weights(optimal_weights)

    # Run backtest
    trades = []
    position = None
    equity = 100000

    # Warmup (75 bars)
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
            if pred == 1 and signal_strength >= threshold:
                position = {'type': 'LONG', 'entry': price, 'entry_time': bar['timestamp']}
            elif pred == 2 and signal_strength >= threshold:
                position = {'type': 'SHORT', 'entry': price, 'entry_time': bar['timestamp']}
        else:
            exit_signal = (position['type'] == 'LONG' and pred == 2 and signal_strength >= threshold) or \
                         (position['type'] == 'SHORT' and pred == 1 and signal_strength >= threshold)

            if exit_signal:
                pnl = (price - position['entry']) if position['type'] == 'LONG' else (position['entry'] - price)
                commission = equity * 0.0006
                pnl_net = pnl - commission
                equity += pnl_net

                trades.append({
                    'pnl': pnl_net,
                    'type': position['type'],
                    'entry': position['entry'],
                    'exit': price,
                    'entry_time': position['entry_time'],
                    'exit_time': bar['timestamp']
                })
                position = None

    # Calculate metrics
    if len(trades) > 0:
        trades_df = pd.DataFrame(trades)
        total_trades = len(trades_df)
        winning_trades = trades_df[trades_df['pnl'] > 0]
        losing_trades = trades_df[trades_df['pnl'] < 0]

        num_winners = len(winning_trades)
        num_losers = len(losing_trades)
        win_rate = num_winners / total_trades

        avg_win = winning_trades['pnl'].mean() if num_winners > 0 else 0
        avg_loss = abs(losing_trades['pnl'].mean()) if num_losers > 0 else 1

        rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        total_pnl = trades_df['pnl'].sum()
        gross_profit = winning_trades['pnl'].sum() if num_winners > 0 else 0
        gross_loss = abs(losing_trades['pnl'].sum()) if num_losers > 0 else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        result_return = (equity - 100000) / 100000

        # Calculate trade duration
        trades_df['duration'] = (trades_df['exit_time'] - trades_df['entry_time']).dt.total_seconds() / 60
        avg_duration = trades_df['duration'].mean()

        results.append({
            'timeframe': tf_name,
            'trades': total_trades,
            'winners': num_winners,
            'losers': num_losers,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'rr_ratio': rr_ratio,
            'total_pnl': total_pnl,
            'return_pct': result_return * 100,
            'profit_factor': profit_factor,
            'avg_duration_min': avg_duration,
            'final_equity': equity
        })

        print(f"  Trades: {total_trades} ({num_winners}W / {num_losers}L)", flush=True)
        print(f"  Win Rate: {win_rate*100:.1f}%", flush=True)
        print(f"  Avg Win: ${avg_win:,.2f}", flush=True)
        print(f"  Avg Loss: ${avg_loss:,.2f}", flush=True)
        print(f"  Risk:Reward: {rr_ratio:.2f}:1", flush=True)
        print(f"  Avg Trade Duration: {avg_duration:.1f} min", flush=True)
        print(f"  P&L: ${total_pnl:,.2f}", flush=True)
        print(f"  Return: {result_return*100:+.2f}%", flush=True)
        print(f"  Profit Factor: {profit_factor:.2f}", flush=True)
    else:
        print(f"  No trades (threshold too high for this timeframe)", flush=True)
        results.append({
            'timeframe': tf_name,
            'trades': 0,
            'winners': 0,
            'losers': 0,
            'win_rate': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'rr_ratio': 0,
            'total_pnl': 0,
            'return_pct': 0,
            'profit_factor': 0,
            'avg_duration_min': 0,
            'final_equity': 100000
        })

# Sort and display results
print(f"\n{'='*80}", flush=True)
print("MULTI-TIMEFRAME COMPARISON", flush=True)
print(f"{'='*80}", flush=True)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('return_pct', ascending=False)

print(f"\n{'TF':<6} {'Trades':<8} {'Win%':<8} {'RR':<8} {'Avg Dur':<12} {'Return':<10} {'PF':<6}", flush=True)
print(f"{'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*12} {'-'*10} {'-'*6}", flush=True)

for _, row in results_df.iterrows():
    duration_str = f"{row['avg_duration_min']:.0f}m" if row['avg_duration_min'] > 0 else "N/A"
    print(f"{row['timeframe']:<6} {row['trades']:<8} {row['win_rate']*100:<7.1f}% {row['rr_ratio']:<7.2f} {duration_str:<12} {row['return_pct']:>+8.2f}% {row['profit_factor']:<6.2f}", flush=True)

# Best timeframe
if len(results_df) > 0:
    best = results_df.iloc[0]

    if best['trades'] > 0:
        print(f"\n{'='*80}", flush=True)
        print(f"BEST TIMEFRAME: {best['timeframe']}", flush=True)
        print(f"{'='*80}", flush=True)
        print(f"  Trades: {best['trades']} ({best['winners']}W / {best['losers']}L)", flush=True)
        print(f"  Win Rate: {best['win_rate']*100:.1f}%", flush=True)
        print(f"  Avg Win: ${best['avg_win']:,.2f}", flush=True)
        print(f"  Avg Loss: ${best['avg_loss']:,.2f}", flush=True)
        print(f"  Risk:Reward Ratio: {best['rr_ratio']:.2f}:1", flush=True)
        print(f"  Avg Trade Duration: {best['avg_duration_min']:.1f} minutes", flush=True)
        print(f"  Return: {best['return_pct']:+.2f}%", flush=True)
        print(f"  Profit Factor: {best['profit_factor']:.2f}", flush=True)

        # Goal analysis
        print(f"\n{'='*80}", flush=True)
        print(f"GOAL ANALYSIS - BEST TIMEFRAME", flush=True)
        print(f"{'='*80}", flush=True)

        win_rate_status = "ACHIEVED" if best['win_rate'] >= 0.70 else f"MISSING BY {(0.70 - best['win_rate'])*100:.1f}%"
        rr_status = "ACHIEVED" if best['rr_ratio'] >= 1.5 else "MISSING"
        profit_status = "PROFITABLE" if best['return_pct'] > 0 else "LOSING"

        print(f"  Target Win Rate: 70% | Actual: {best['win_rate']*100:.1f}% | {win_rate_status}", flush=True)
        print(f"  Target RR: 1.5:1 | Actual: {best['rr_ratio']:.2f}:1 | {rr_status}", flush=True)
        print(f"  Target: Profitable | Actual: {best['return_pct']:+.2f}% | {profit_status}", flush=True)

print(f"\n{'='*80}", flush=True)
