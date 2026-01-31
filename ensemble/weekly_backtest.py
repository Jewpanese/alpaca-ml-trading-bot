# weekly_backtest.py - Process 1 week at a time to avoid crashes
# Runs multiple 1-week backtests and aggregates results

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
print("WEEKLY ENSEMBLE BACKTEST (1 WEEK PER TEST)")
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

print(f"\n[3/4] Splitting into weekly chunks...")
# Add week column
df['week'] = df['timestamp'].dt.to_period('W')
weeks = df['week'].unique()

print(f"Found {len(weeks)} weeks of data")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# Use last 12 weeks for testing (about 3 months)
test_weeks = weeks[-12:]
print(f"\n[4/4] Testing on last {len(test_weeks)} weeks")

# Aggregate results across all weeks
all_trades = []
all_equity_points = []

initial_capital = 100000
total_equity = initial_capital
commission = 0.0003

week_results = []

print("\n" + "="*80)
print("RUNNING WEEKLY BACKTESTS")
print("="*80)

for week_num, week in enumerate(test_weeks, 1):
    week_df = df[df['week'] == week].copy().reset_index(drop=True)

    # Skip if too small
    if len(week_df) < 1000:
        print(f"\n[WEEK {week_num}/{len(test_weeks)}] {week} - SKIPPED (only {len(week_df)} bars)")
        continue

    print(f"\n[WEEK {week_num}/{len(test_weeks)}] {week}")
    print(f"  Bars: {len(week_df):,} | {week_df['timestamp'].min()} to {week_df['timestamp'].max()}")

    # Initialize fresh ensemble for each week
    ensemble = EnsemblePredictor()
    protection = ATRProtection(
        atr_period=14,
        stop_loss_atr_mult=2.0,
        take_profit_atr_mult=3.0,
        trailing_stop_atr_mult=1.5
    )

    # Trading state for this week
    week_trades = []
    current_position = None
    week_equity = total_equity  # Start week with previous week's ending equity

    # Warmup (75 bars)
    for i in range(min(75, len(week_df))):
        ensemble.add_bar(week_df.iloc[i])

    # Process week
    for i in range(75, len(week_df)):
        bar = week_df.iloc[i]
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
                    'entry_equity': week_equity
                }
            elif pred == 2:  # SELL
                levels = protection.set_protection_levels(price, atr_val, 'SHORT')
                current_position = {
                    'type': 'SHORT',
                    'entry_time': timestamp,
                    'entry_price': price,
                    'entry_index': i,
                    'entry_equity': week_equity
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

                week_equity += pnl_dollars

                week_trades.append({
                    'week': str(week),
                    'entry_time': current_position['entry_time'],
                    'exit_time': timestamp,
                    'type': current_position['type'],
                    'entry_price': current_position['entry_price'],
                    'exit_price': price,
                    'pnl_pct': pnl_pct * 100,
                    'pnl_dollars': pnl_dollars,
                    'exit_reason': exit_reason if should_exit else 'OPPOSITE_SIGNAL',
                    'bars_held': i - current_position['entry_index']
                })

                protection.close_position()
                current_position = None

    # Week summary
    week_pnl = week_equity - total_equity
    total_equity = week_equity

    num_trades = len(week_trades)
    week_result = {
        'week': str(week),
        'bars': len(week_df),
        'trades': num_trades,
        'pnl': week_pnl,
        'equity': total_equity
    }
    week_results.append(week_result)

    all_trades.extend(week_trades)

    print(f"  Trades: {num_trades} | P&L: ${week_pnl:+,.2f} | Equity: ${total_equity:,.2f}")

    # Clear memory
    del ensemble
    del protection
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

# Calculate overall metrics
print("\n" + "="*80)
print("OVERALL BACKTEST RESULTS")
print("="*80)

if len(all_trades) == 0:
    print("\nNo trades executed")
    sys.exit(0)

trades_df = pd.DataFrame(all_trades)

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

# Max drawdown (from week results)
week_results_df = pd.DataFrame(week_results)
week_results_df['peak'] = week_results_df['equity'].cummax()
week_results_df['drawdown'] = (week_results_df['equity'] - week_results_df['peak']) / week_results_df['peak']
max_drawdown = abs(week_results_df['drawdown'].min())

# Returns
final_equity = total_equity
total_return = (final_equity - initial_capital) / initial_capital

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

print(f"\n[EXIT REASONS]")
exit_summary = trades_df['exit_reason'].value_counts()
for reason, count in exit_summary.items():
    pct = count / total_trades * 100
    print(f"  {reason:<20} {count:>5} ({pct:>5.1f}%)")

print(f"\n[WEEKLY BREAKDOWN]")
for result in week_results:
    print(f"  {result['week']}: {result['trades']:>3} trades | ${result['pnl']:>+8,.2f} | Equity: ${result['equity']:>10,.2f}")

# Show sample trades
print(f"\n[TOP 5 WINNING TRADES]")
top_trades = trades_df.nlargest(5, 'pnl_dollars')[['week', 'entry_time', 'type', 'pnl_dollars', 'exit_reason']]
for _, trade in top_trades.iterrows():
    print(f"  {trade['week']} | {trade['entry_time']} | {trade['type']:<6} | ${trade['pnl_dollars']:>8,.2f} | {trade['exit_reason']}")

print(f"\n[TOP 5 LOSING TRADES]")
bottom_trades = trades_df.nsmallest(5, 'pnl_dollars')[['week', 'entry_time', 'type', 'pnl_dollars', 'exit_reason']]
for _, trade in bottom_trades.iterrows():
    print(f"  {trade['week']} | {trade['entry_time']} | {trade['type']:<6} | ${trade['pnl_dollars']:>8,.2f} | {trade['exit_reason']}")

# Save results
trades_df.to_csv('ensemble/weekly_backtest_trades.csv', index=False)
week_results_df.to_csv('ensemble/weekly_backtest_summary.csv', index=False)
print("\n[SAVED] Results saved to weekly_backtest_trades.csv and weekly_backtest_summary.csv")

print("\n" + "="*80)
print("BACKTEST COMPLETE")
print("="*80)
