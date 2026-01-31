# simple_backtest.py - Simple backtest that loads models ONCE
# Reports progress weekly but doesn't reload models

import os
import sys
import pandas as pd
import numpy as np
import torch
import warnings
import gc

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from ensemble.atr_protection import ATRProtection
from scripts.train_lstm_monthly import create_1min_features

print("="*80, flush=True)
print("SIMPLE ENSEMBLE BACKTEST", flush=True)
print("="*80, flush=True)

# Load data
print("\n[1/5] Loading data...", flush=True)
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
print(f"Loaded {len(df):,} bars", flush=True)

# Create features
print("\n[2/5] Creating features...", flush=True)
df = create_1min_features(df)
print(f"Features: {len(df):,} bars", flush=True)

# Calculate ATR
from ta.volatility import AverageTrueRange
atr = AverageTrueRange(df['high'], df['low'], df['close'], window=14)
df['atr'] = atr.average_true_range()
df = df.dropna().reset_index(drop=True)

# Use last 20,000 bars (about 2 weeks)
test_df = df.tail(20000).reset_index(drop=True)

print(f"\n[3/5] Test data: {len(test_df):,} bars", flush=True)
print(f"Date: {test_df['timestamp'].min()} to {test_df['timestamp'].max()}", flush=True)

# Initialize ONCE
print("\n[4/5] Loading ensemble...", flush=True)
ensemble = EnsemblePredictor()

protection = ATRProtection(
    atr_period=14,
    stop_loss_atr_mult=2.0,
    take_profit_atr_mult=3.0,
    trailing_stop_atr_mult=1.5
)

# Trading state
trades = []
current_position = None
equity = 100000
commission = 0.0003

print("\n[5/5] Running backtest...", flush=True)
print("="*80, flush=True)

# Warmup
for i in range(75):
    ensemble.add_bar(test_df.iloc[i])

print(f"Warmup complete. Processing {len(test_df)-75:,} bars...\n", flush=True)

# Process with progress updates
for i in range(75, len(test_df)):
    bar = test_df.iloc[i]
    ensemble.add_bar(bar)

    timestamp = bar['timestamp']
    price = bar['close']
    atr_val = bar['atr']

    # Get prediction
    pred, probs, individual = ensemble.predict()

    # Position management
    if current_position is None:
        if pred == 1:  # BUY
            levels = protection.set_protection_levels(price, atr_val, 'LONG')
            current_position = {
                'type': 'LONG',
                'entry_time': timestamp,
                'entry_price': price,
                'entry_index': i,
                'entry_equity': equity
            }
        elif pred == 2:  # SELL
            levels = protection.set_protection_levels(price, atr_val, 'SHORT')
            current_position = {
                'type': 'SHORT',
                'entry_time': timestamp,
                'entry_price': price,
                'entry_index': i,
                'entry_equity': equity
            }
    else:
        protection.update_trailing_stop(price, atr_val)
        should_exit, exit_reason = protection.check_exit(price)

        opposite = (current_position['type'] == 'LONG' and pred == 2) or \
                  (current_position['type'] == 'SHORT' and pred == 1)

        if should_exit or opposite:
            pnl_pct = protection.get_position_pnl(price)
            pnl_dollars = current_position['entry_equity'] * pnl_pct
            commission_cost = current_position['entry_equity'] * commission * 2
            pnl_dollars -= commission_cost

            equity += pnl_dollars

            trades.append({
                'entry_time': current_position['entry_time'],
                'exit_time': timestamp,
                'type': current_position['type'],
                'entry_price': current_position['entry_price'],
                'exit_price': price,
                'pnl_pct': pnl_pct * 100,
                'pnl_dollars': pnl_dollars,
                'exit_reason': exit_reason if should_exit else 'OPPOSITE_SIGNAL'
            })

            protection.close_position()
            current_position = None

    # Progress every 2000 bars
    if i % 2000 == 0:
        progress = ((i-75) / (len(test_df)-75)) * 100
        print(f"[{timestamp}] Progress: {progress:.1f}% | Equity: ${equity:,.2f} | Trades: {len(trades)}", flush=True)

print(f"\nComplete! Processed {len(test_df)-75:,} bars\n", flush=True)

# Results
print("="*80, flush=True)
print("RESULTS", flush=True)
print("="*80, flush=True)

if len(trades) == 0:
    print("\nNo trades", flush=True)
    sys.exit(0)

trades_df = pd.DataFrame(trades)

total_trades = len(trades_df)
winning = (trades_df['pnl_dollars'] > 0).sum()
losing = (trades_df['pnl_dollars'] < 0).sum()
win_rate = winning / total_trades

total_pnl = trades_df['pnl_dollars'].sum()
avg_win = trades_df[trades_df['pnl_dollars'] > 0]['pnl_dollars'].mean() if winning > 0 else 0
avg_loss = trades_df[trades_df['pnl_dollars'] < 0]['pnl_dollars'].mean() if losing > 0 else 0

gross_profit = trades_df[trades_df['pnl_dollars'] > 0]['pnl_dollars'].sum()
gross_loss = abs(trades_df[trades_df['pnl_dollars'] < 0]['pnl_dollars'].sum())
profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999

total_return = (equity - 100000) / 100000

print(f"\n[CAPITAL]", flush=True)
print(f"  Initial:  $100,000.00", flush=True)
print(f"  Final:    ${equity:,.2f}", flush=True)
print(f"  P&L:      ${total_pnl:,.2f}", flush=True)
print(f"  Return:   {total_return*100:+.2f}%", flush=True)

print(f"\n[TRADES]", flush=True)
print(f"  Total:    {total_trades}", flush=True)
print(f"  Winning:  {winning} ({win_rate*100:.1f}%)", flush=True)
print(f"  Losing:   {losing}", flush=True)
print(f"  Avg Win:  ${avg_win:,.2f}", flush=True)
print(f"  Avg Loss: ${avg_loss:,.2f}", flush=True)

print(f"\n[PERFORMANCE]", flush=True)
print(f"  Profit Factor: {profit_factor:.2f}", flush=True)

print(f"\n[EXIT REASONS]", flush=True)
for reason, count in trades_df['exit_reason'].value_counts().items():
    pct = count / total_trades * 100
    print(f"  {reason:<20} {count:>5} ({pct:>5.1f}%)", flush=True)

# Save
trades_df.to_csv('ensemble/simple_backtest_trades.csv', index=False)
print(f"\n[SAVED] ensemble/simple_backtest_trades.csv", flush=True)
