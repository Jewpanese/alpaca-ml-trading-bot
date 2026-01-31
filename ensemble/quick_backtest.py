# quick_backtest.py - Quick backtest WITHOUT weight optimization
# Use default weights to get results faster

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Add parent directory
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from ensemble.atr_protection import ATRProtection
from scripts.train_lstm_monthly import create_1min_features

print("="*80)
print("QUICK ENSEMBLE BACKTEST (NO WEIGHT OPTIMIZATION)")
print("="*80)

# Load data
print("\n[1/3] Loading data...")
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
print(f"Loaded {len(df):,} 1-minute bars")

# Create features
print("\n[2/3] Creating features...")
df = create_1min_features(df)
print(f"Features created, {len(df):,} bars remaining")

# Calculate ATR
from ta.volatility import AverageTrueRange
atr = AverageTrueRange(df['high'], df['low'], df['close'], window=14)
df['atr'] = atr.average_true_range()
df = df.dropna().reset_index(drop=True)

# Use last 30% for testing (faster)
test_size = int(len(df) * 0.3)
test_df = df.tail(test_size).reset_index(drop=True)

print(f"\n[3/3] Running backtest on {len(test_df):,} bars...")
print(f"Date range: {test_df['timestamp'].min()} to {test_df['timestamp'].max()}")

# Initialize ensemble with DEFAULT weights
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
for i in range(75):
    ensemble.add_bar(test_df.iloc[i])

print(f"\n[WARMUP] Fed {75} bars")
print(f"[TRADING] Starting...\n")

# Main trading loop
for i in range(75, len(test_df)):
    bar = test_df.iloc[i]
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
                'bars_held': i - current_position['entry_index']
            })

            protection.close_position()
            current_position = None

    # Track equity
    equity_curve.append({
        'timestamp': timestamp,
        'equity': equity,
        'position': current_position['type'] if current_position else 'FLAT'
    })

    # Progress update
    if i % 10000 == 0:
        print(f"[{timestamp}] Bars: {i}/{len(test_df)} | Equity: ${equity:,.2f} | Trades: {len(trades)}")

print(f"\n[COMPLETE] Processed {len(test_df) - 75:,} bars")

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

# Save results
trades_df.to_csv('ensemble/quick_backtest_trades.csv', index=False)
equity_df.to_csv('ensemble/quick_backtest_equity.csv', index=False)
print("\n[SAVED] Results saved to quick_backtest_trades.csv and quick_backtest_equity.csv")
