# threshold_backtest.py - Quality-filtered trades with dynamic thresholds
# Implements session-based threshold filtering like the ES bot

import os
import sys
import pandas as pd
import numpy as np
import torch
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from scripts.train_lstm_monthly import create_1min_features

print("="*80, flush=True)
print("THRESHOLD-FILTERED ENSEMBLE BACKTEST", flush=True)
print("="*80, flush=True)

# Configuration (adapted from ES bot)
CONFIG = {
    'base_threshold': 0.100,        # Minimum confidence to take trade (raised to 0.10)
    'pre_market_threshold': 0.105,  # 6am-9:30am ET (higher threshold)
    'ny_open_threshold': 0.110,     # 9:30-10am ET (highest threshold)
    'end_of_day_threshold': 0.110,  # Last 30 min (avoid late entries)

    # Range detection
    'enable_range_detection': True,
    'adx_range_threshold': 12,      # ADX < 12 = ranging
    'range_threshold_mult': 1.5,    # 50% higher threshold in range

    # Position sizing
    'initial_capital': 100000,
    'position_size_pct': 0.02,      # Risk 2% per trade
    'commission': 0.0003,           # 0.03%
}

# Load data
print("\n[1/5] Loading data...", flush=True)
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
print(f"Loaded {len(df):,} bars", flush=True)

# Create features
print("\n[2/5] Creating features...", flush=True)
df = create_1min_features(df)
print(f"Features: {len(df):,} bars", flush=True)

# Calculate ATR and ADX
print("\n[3/5] Calculating ATR and ADX...", flush=True)
from ta.volatility import AverageTrueRange
from ta.trend import ADXIndicator

atr = AverageTrueRange(df['high'], df['low'], df['close'], window=14)
df['atr'] = atr.average_true_range()

adx_indicator = ADXIndicator(df['high'], df['low'], df['close'], window=14)
df['adx'] = adx_indicator.adx()

df = df.dropna().reset_index(drop=True)

# Use last 5,000 bars (reduced to prevent crashes)
test_df = df.tail(5000).reset_index(drop=True)

print(f"Test data: {len(test_df):,} bars", flush=True)
print(f"Date: {test_df['timestamp'].min()} to {test_df['timestamp'].max()}", flush=True)

# Initialize ensemble
print("\n[4/5] Loading ensemble...", flush=True)
ensemble = EnsemblePredictor()

def get_session_threshold(timestamp, adx_value):
    """
    Get dynamic threshold based on time of day and market conditions
    Adapted from ES bot's session-based logic
    """
    hour = timestamp.hour
    minute = timestamp.minute

    # Convert UTC to ET (crypto trades 24/7, but we can still use ET patterns)
    et_hour = (hour - 5) % 24

    # Pre-market protection (6am-9:30am ET)
    if (et_hour >= 6 and et_hour < 9) or (et_hour == 9 and minute < 30):
        base = CONFIG['pre_market_threshold']
    # NY Open protection (9:30-10am ET)
    elif et_hour == 9 and minute >= 30:
        base = CONFIG['ny_open_threshold']
    # End of day protection (last 30 min of traditional hours)
    elif et_hour == 15 and minute >= 30:
        base = CONFIG['end_of_day_threshold']
    else:
        base = CONFIG['base_threshold']

    # Range detection: increase threshold if ADX indicates ranging market
    if CONFIG['enable_range_detection'] and adx_value < CONFIG['adx_range_threshold']:
        base *= CONFIG['range_threshold_mult']

    return base

# Trading state
trades = []
current_position = None
equity = CONFIG['initial_capital']

print("\n[5/5] Running threshold-filtered backtest...", flush=True)
print("="*80, flush=True)

# Warmup
for i in range(75):
    ensemble.add_bar(test_df.iloc[i])

print(f"Warmup complete. Processing {len(test_df)-75:,} bars with quality filtering...\n", flush=True)

signals_total = 0
signals_filtered = 0

# Process
for i in range(75, len(test_df)):
    bar = test_df.iloc[i]
    ensemble.add_bar(bar)

    timestamp = bar['timestamp']
    price = bar['close']
    adx_val = bar['adx']

    # Get prediction with probabilities
    pred, probs, individual = ensemble.predict()

    # Calculate signal strength (how confident is the ensemble?)
    # For BUY: prob[1] - prob[0] (buy prob minus hold prob)
    # For SELL: prob[2] - prob[0] (sell prob minus hold prob)
    if pred == 1:  # BUY signal
        signal_strength = probs[1] - probs[0]
        signals_total += 1
    elif pred == 2:  # SELL signal
        signal_strength = probs[2] - probs[0]
        signals_total += 1
    else:
        signal_strength = 0.0

    # Get dynamic threshold
    threshold = get_session_threshold(timestamp, adx_val)

    # Position management
    if current_position is None:
        # No position - check for HIGH-QUALITY entry
        if pred == 1 and signal_strength >= threshold:  # Quality BUY
            current_position = {
                'type': 'LONG',
                'entry_time': timestamp,
                'entry_price': price,
                'entry_equity': equity,
                'signal_strength': signal_strength,
                'threshold': threshold
            }
        elif pred == 2 and signal_strength >= threshold:  # Quality SELL
            current_position = {
                'type': 'SHORT',
                'entry_time': timestamp,
                'entry_price': price,
                'entry_equity': equity,
                'signal_strength': signal_strength,
                'threshold': threshold
            }
        else:
            # Signal too weak - filtered out
            if pred != 0:
                signals_filtered += 1

    else:
        # Has position - check for exit (opposite signal with sufficient strength)
        should_exit = False

        if current_position['type'] == 'LONG' and pred == 2 and signal_strength >= threshold:
            should_exit = True
        elif current_position['type'] == 'SHORT' and pred == 1 and signal_strength >= threshold:
            should_exit = True

        if should_exit:
            # Calculate P&L
            if current_position['type'] == 'LONG':
                pnl_dollars = price - current_position['entry_price']
            else:  # SHORT
                pnl_dollars = current_position['entry_price'] - price

            commission_cost = current_position['entry_equity'] * CONFIG['commission'] * 2
            pnl_net = pnl_dollars - commission_cost

            equity += pnl_net

            trades.append({
                'entry_time': current_position['entry_time'],
                'exit_time': timestamp,
                'type': current_position['type'],
                'entry_price': current_position['entry_price'],
                'exit_price': price,
                'pnl_net': pnl_net,
                'entry_signal_strength': current_position['signal_strength'],
                'entry_threshold': current_position['threshold'],
                'exit_signal_strength': signal_strength
            })

            current_position = None

    # Progress every 2000 bars
    if i % 2000 == 0:
        progress = ((i-75) / (len(test_df)-75)) * 100
        filter_rate = (signals_filtered / signals_total * 100) if signals_total > 0 else 0
        print(f"[{timestamp}] Progress: {progress:.1f}% | Equity: ${equity:,.2f} | Trades: {len(trades)} | Filtered: {filter_rate:.1f}%", flush=True)

print(f"\nComplete! Processed {len(test_df)-75:,} bars\n", flush=True)

# Results
print("="*80, flush=True)
print("THRESHOLD-FILTERED RESULTS", flush=True)
print("="*80, flush=True)

print(f"\n[SIGNAL FILTERING]", flush=True)
print(f"  Total Signals:     {signals_total}", flush=True)
print(f"  Signals Filtered:  {signals_filtered} ({signals_filtered/signals_total*100:.1f}%)", flush=True)
print(f"  Trades Taken:      {len(trades)} ({len(trades)/signals_total*100:.1f}%)", flush=True)

if len(trades) == 0:
    print("\nNo trades passed quality filter", flush=True)
    sys.exit(0)

trades_df = pd.DataFrame(trades)

total_trades = len(trades_df)
winning = (trades_df['pnl_net'] > 0).sum()
losing = (trades_df['pnl_net'] < 0).sum()
win_rate = winning / total_trades

total_pnl = trades_df['pnl_net'].sum()
avg_win = trades_df[trades_df['pnl_net'] > 0]['pnl_net'].mean() if winning > 0 else 0
avg_loss = trades_df[trades_df['pnl_net'] < 0]['pnl_net'].mean() if losing > 0 else 0

gross_profit = trades_df[trades_df['pnl_net'] > 0]['pnl_net'].sum()
gross_loss = abs(trades_df[trades_df['pnl_net'] < 0]['pnl_net'].sum())
profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999

total_return = (equity - CONFIG['initial_capital']) / CONFIG['initial_capital']

print(f"\n[CAPITAL]", flush=True)
print(f"  Initial:  ${CONFIG['initial_capital']:,.2f}", flush=True)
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
print(f"  Avg Signal Strength: {trades_df['entry_signal_strength'].mean():.4f}", flush=True)
print(f"  Avg Threshold: {trades_df['entry_threshold'].mean():.4f}", flush=True)

# Save
trades_df.to_csv('ensemble/threshold_backtest_trades.csv', index=False)
print(f"\n[SAVED] ensemble/threshold_backtest_trades.csv", flush=True)

print("\n" + "="*80, flush=True)
print("THRESHOLD BACKTEST COMPLETE", flush=True)
print("="*80, flush=True)
