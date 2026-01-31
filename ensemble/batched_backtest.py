# batched_backtest.py - Memory-safe backtest with batch processing
# Processes data in daily batches to avoid memory crashes

import os
import sys
import pandas as pd
import numpy as np
import torch
from datetime import datetime
import warnings
import gc

warnings.filterwarnings('ignore')

# Add parent directory
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from ensemble.atr_protection import ATRProtection
from scripts.train_lstm_monthly import create_1min_features

print("="*80)
print("MEMORY-SAFE ENSEMBLE BACKTEST (BATCHED PROCESSING)")
print("="*80)

# Load data
print("\n[1/4] Loading data...")
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
print(f"Loaded {len(df):,} 1-minute bars")

# Create features
print("\n[2/4] Creating features...")
df = create_1min_features(df)
print(f"Features created, {len(df):,} bars remaining")

# Calculate ATR
from ta.volatility import AverageTrueRange
atr = AverageTrueRange(df['high'], df['low'], df['close'], window=14)
df['atr'] = atr.average_true_range()
df = df.dropna().reset_index(drop=True)

# Use last 3 months for testing (manageable size)
test_size = min(int(len(df) * 0.3), 130000)  # Cap at 130K bars (~3 months)
test_df = df.tail(test_size).reset_index(drop=True)

print(f"\n[3/4] Preparing backtest...")
print(f"Test bars: {len(test_df):,}")
print(f"Date range: {test_df['timestamp'].min()} to {test_df['timestamp'].max()}")

# Initialize ensemble with DEFAULT weights
print("\n[4/4] Initializing ensemble...")
ensemble = EnsemblePredictor()

# Initialize ATR protection
protection = ATRProtection(
    atr_period=14,
    stop_loss_atr_mult=2.0,
    take_profit_atr_mult=3.0,
    trailing_stop_atr_mult=1.5
)

# Trading state
trades = []
equity_curve = []
current_position = None
equity = 100000
commission = 0.0003

# Warmup
print("\n" + "="*80)
print("RUNNING BACKTEST")
print("="*80)

for i in range(75):
    ensemble.add_bar(test_df.iloc[i])

print(f"\n[WARMUP] Fed 75 bars to fill rolling windows")
print(f"[TRADING] Processing {len(test_df) - 75:,} bars in batches...\n")

# Process in daily batches (1440 bars = 1 day)
BATCH_SIZE = 1440
total_bars = len(test_df) - 75
bars_processed = 0

for batch_start in range(75, len(test_df), BATCH_SIZE):
    batch_end = min(batch_start + BATCH_SIZE, len(test_df))
    batch_df = test_df.iloc[batch_start:batch_end]

    print(f"[BATCH] Processing bars {batch_start:,} to {batch_end:,} ({batch_df['timestamp'].iloc[0]} to {batch_df['timestamp'].iloc[-1]})")

    for idx, row in batch_df.iterrows():
        bar = row
        ensemble.add_bar(bar)

        timestamp = bar['timestamp']
        price = bar['close']
        atr_val = bar['atr']

        # Get ensemble prediction
        pred, probs, individual = ensemble.predict()

        # Position management
        if current_position is None:
            # No position - check for entry
            if pred == 1:  # BUY
                levels = protection.set_protection_levels(price, atr_val, 'LONG')
                current_position = {
                    'type': 'LONG',
                    'entry_time': timestamp,
                    'entry_price': price,
                    'entry_index': idx,
                    'entry_equity': equity
                }

            elif pred == 2:  # SELL
                levels = protection.set_protection_levels(price, atr_val, 'SHORT')
                current_position = {
                    'type': 'SHORT',
                    'entry_time': timestamp,
                    'entry_price': price,
                    'entry_index': idx,
                    'entry_equity': equity
                }

        else:
            # Has position - update and check exit
            protection.update_trailing_stop(price, atr_val)
            should_exit, exit_reason = protection.check_exit(price)

            # Check for opposite signal
            opposite = (current_position['type'] == 'LONG' and pred == 2) or \
                      (current_position['type'] == 'SHORT' and pred == 1)

            if should_exit or opposite:
                pnl_pct = protection.get_position_pnl(price)
                pnl_dollars = current_position['entry_equity'] * pnl_pct

                # Apply commission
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
                    'exit_reason': exit_reason if should_exit else 'OPPOSITE_SIGNAL',
                    'bars_held': idx - current_position['entry_index']
                })

                protection.close_position()
                current_position = None

        # Track equity
        equity_curve.append({
            'timestamp': timestamp,
            'equity': equity,
            'position': current_position['type'] if current_position else 'FLAT'
        })

        bars_processed += 1

    # Clear CUDA cache after each batch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    progress_pct = (bars_processed / total_bars) * 100
    print(f"  Progress: {bars_processed:,}/{total_bars:,} ({progress_pct:.1f}%) | Equity: ${equity:,.2f} | Trades: {len(trades)}")

print(f"\n[COMPLETE] Processed {bars_processed:,} bars")

# Calculate metrics
print("\n" + "="*80)
print("BACKTEST RESULTS")
print("="*80)

if len(trades) == 0:
    print("\nNo trades executed")
    sys.exit(0)

trades_df = pd.DataFrame(trades)
equity_df = pd.DataFrame(equity_curve)

# Basic metrics
total_trades = len(trades_df)
winning_trades = (trades_df['pnl_dollars'] > 0).sum()
losing_trades = (trades_df['pnl_dollars'] < 0).sum()
win_rate = winning_trades / total_trades if total_trades > 0 else 0

# P&L metrics
total_pnl = trades_df['pnl_dollars'].sum()
avg_win = trades_df[trades_df['pnl_dollars'] > 0]['pnl_dollars'].mean() if winning_trades > 0 else 0
avg_loss = trades_df[trades_df['pnl_dollars'] < 0]['pnl_dollars'].mean() if losing_trades > 0 else 0

# Profit factor
gross_profit = trades_df[trades_df['pnl_dollars'] > 0]['pnl_dollars'].sum()
gross_loss = abs(trades_df[trades_df['pnl_dollars'] < 0]['pnl_dollars'].sum())
profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

# Max drawdown
equity_df['peak'] = equity_df['equity'].cummax()
equity_df['drawdown'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak']
max_drawdown = abs(equity_df['drawdown'].min())

# Returns
initial_capital = 100000
final_equity = equity_df['equity'].iloc[-1]
total_return = (final_equity - initial_capital) / initial_capital

# Sharpe ratio
equity_df['returns'] = equity_df['equity'].pct_change()
sharpe = (equity_df['returns'].mean() / equity_df['returns'].std()) * np.sqrt(525600) if equity_df['returns'].std() > 0 else 0

print(f"\n[CAPITAL]")
print(f"  Initial:        ${initial_capital:,.2f}")
print(f"  Final:          ${final_equity:,.2f}")
print(f"  Total P&L:      ${total_pnl:,.2f}")
print(f"  Total Return:   {total_return*100:+.2f}%")

print(f"\n[TRADES]")
print(f"  Total:          {total_trades}")
print(f"  Winning:        {winning_trades} ({win_rate*100:.1f}%)")
print(f"  Losing:         {losing_trades}")
print(f"  Avg Win:        ${avg_win:,.2f}")
print(f"  Avg Loss:       ${avg_loss:,.2f}")

print(f"\n[PERFORMANCE]")
print(f"  Profit Factor:  {profit_factor:.2f}")
print(f"  Max Drawdown:   {max_drawdown*100:.2f}%")
print(f"  Sharpe Ratio:   {sharpe:.2f}")

print(f"\n[EXIT REASONS]")
exit_summary = trades_df['exit_reason'].value_counts()
for reason, count in exit_summary.items():
    pct = count / total_trades * 100
    print(f"  {reason:<20} {count:>5} ({pct:>5.1f}%)")

# Show sample trades
print(f"\n[TOP 5 WINNING TRADES]")
top_trades = trades_df.nlargest(5, 'pnl_dollars')[['entry_time', 'type', 'pnl_dollars', 'pnl_pct', 'exit_reason']]
for _, trade in top_trades.iterrows():
    print(f"  {trade['entry_time']} | {trade['type']:<6} | ${trade['pnl_dollars']:>8,.2f} ({trade['pnl_pct']:>+6.2f}%) | {trade['exit_reason']}")

print(f"\n[TOP 5 LOSING TRADES]")
bottom_trades = trades_df.nsmallest(5, 'pnl_dollars')[['entry_time', 'type', 'pnl_dollars', 'pnl_pct', 'exit_reason']]
for _, trade in bottom_trades.iterrows():
    print(f"  {trade['entry_time']} | {trade['type']:<6} | ${trade['pnl_dollars']:>8,.2f} ({trade['pnl_pct']:>+6.2f}%) | {trade['exit_reason']}")

# Save results
trades_df.to_csv('ensemble/backtest_trades.csv', index=False)
equity_df.to_csv('ensemble/backtest_equity.csv', index=False)
print("\n[SAVED] Results saved to backtest_trades.csv and backtest_equity.csv")
