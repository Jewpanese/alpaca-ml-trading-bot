# test_thresholds.py - Test multiple thresholds with optimal 75/25 weights
# Goal: Find threshold that achieves 70% win rate and 1.5:1 RR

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
print("THRESHOLD TESTING - OPTIMAL 75/25 WEIGHTS", flush=True)
print("="*80, flush=True)

# Load data once
print("\n[1/3] Loading data...", flush=True)
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
df = create_1min_features(df)
df = df.dropna().reset_index(drop=True)

# Use last 5,000 bars
test_df = df.tail(5000).reset_index(drop=True)
print(f"Test: {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})", flush=True)

# Optimal weights (75% trees, 25% neural)
optimal_weights = {
    'momentum_lstm': 0.10,
    'volatility_lstm': 0.05,
    'tft': 0.10,
    'lightgbm': 0.375,
    'xgboost': 0.375
}

# Thresholds to test
thresholds = [0.20, 0.25, 0.30]

print(f"\n[2/3] Testing {len(thresholds)} thresholds with 75% Trees, 25% Neural...", flush=True)
print(f"Weights: {optimal_weights}", flush=True)

results = []

for threshold in thresholds:
    print(f"\n{'='*80}", flush=True)
    print(f"Testing Threshold: {threshold}", flush=True)
    print(f"{'='*80}", flush=True)

    # Initialize ensemble with optimal weights
    ensemble = EnsemblePredictor()
    ensemble.update_weights(optimal_weights)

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

        # Risk:Reward ratio (avg win / avg loss)
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        total_pnl = trades_df['pnl'].sum()
        gross_profit = winning_trades['pnl'].sum() if num_winners > 0 else 0
        gross_loss = abs(losing_trades['pnl'].sum()) if num_losers > 0 else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        result_return = (equity - 100000) / 100000

        results.append({
            'threshold': threshold,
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
            'final_equity': equity
        })

        print(f"  Trades: {total_trades} ({num_winners}W / {num_losers}L)", flush=True)
        print(f"  Win Rate: {win_rate*100:.1f}%", flush=True)
        print(f"  Avg Win: ${avg_win:,.2f}", flush=True)
        print(f"  Avg Loss: ${avg_loss:,.2f}", flush=True)
        print(f"  Risk:Reward: {rr_ratio:.2f}:1", flush=True)
        print(f"  P&L: ${total_pnl:,.2f}", flush=True)
        print(f"  Return: {result_return*100:+.2f}%", flush=True)
        print(f"  Profit Factor: {profit_factor:.2f}", flush=True)
    else:
        print(f"  No trades (threshold too high)", flush=True)
        results.append({
            'threshold': threshold,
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
            'final_equity': 100000
        })

# Sort and display results
print(f"\n{'='*80}", flush=True)
print("THRESHOLD COMPARISON RESULTS", flush=True)
print(f"{'='*80}", flush=True)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('return_pct', ascending=False)

print(f"\n{'Threshold':<12} {'Trades':<8} {'Win%':<8} {'RR':<8} {'Return':<10} {'PF':<6}", flush=True)
print(f"{'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*6}", flush=True)

for _, row in results_df.iterrows():
    print(f"{row['threshold']:<12.2f} {row['trades']:<8} {row['win_rate']*100:<7.1f}% {row['rr_ratio']:<7.2f} {row['return_pct']:>+8.2f}% {row['profit_factor']:<6.2f}", flush=True)

# Best config
if len(results_df) > 0 and results_df.iloc[0]['trades'] > 0:
    best = results_df.iloc[0]
    print(f"\n{'='*80}", flush=True)
    print(f"BEST THRESHOLD", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Threshold: {best['threshold']}", flush=True)
    print(f"  Trades: {best['trades']} ({best['winners']}W / {best['losers']}L)", flush=True)
    print(f"  Win Rate: {best['win_rate']*100:.1f}%", flush=True)
    print(f"  Avg Win: ${best['avg_win']:,.2f}", flush=True)
    print(f"  Avg Loss: ${best['avg_loss']:,.2f}", flush=True)
    print(f"  Risk:Reward Ratio: {best['rr_ratio']:.2f}:1", flush=True)
    print(f"  Return: {best['return_pct']:+.2f}%", flush=True)
    print(f"  Profit Factor: {best['profit_factor']:.2f}", flush=True)

    # Goal analysis
    print(f"\n{'='*80}", flush=True)
    print(f"GOAL ANALYSIS", flush=True)
    print(f"{'='*80}", flush=True)

    win_rate_status = "ACHIEVED" if best['win_rate'] >= 0.70 else f"MISSING BY {(0.70 - best['win_rate'])*100:.1f}%"
    rr_status = "ACHIEVED" if best['rr_ratio'] >= 1.5 else "MISSING"
    profit_status = "PROFITABLE" if best['return_pct'] > 0 else "LOSING"

    print(f"  Target Win Rate: 70% | Actual: {best['win_rate']*100:.1f}% | {win_rate_status}", flush=True)
    print(f"  Target RR: 1.5:1 | Actual: {best['rr_ratio']:.2f}:1 | {rr_status}", flush=True)
    print(f"  Target: Profitable | Actual: {best['return_pct']:+.2f}% | {profit_status}", flush=True)

print(f"\n{'='*80}", flush=True)
