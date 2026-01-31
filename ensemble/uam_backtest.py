# uam_backtest.py - Backtest with UAM Risk Management
# Uses UAM (Unified ATR-ADX Stop Model) for dynamic risk management

import os
import sys
import pandas as pd
import numpy as np
import torch
import warnings
import gc
import time

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from scripts.train_lstm_monthly import create_1min_features

print("="*80, flush=True)
print("ENSEMBLE BACKTEST WITH UAM RISK MANAGEMENT", flush=True)
print("="*80, flush=True)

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

# ATR percentile calculation (rolling 100 bars)
df['atr_percentile'] = df['atr'].rolling(100).apply(
    lambda x: (x.iloc[-1] > x).sum() / len(x) * 100 if len(x) > 0 else 50
)
df = df.dropna().reset_index(drop=True)

# Use last 20,000 bars (about 2 weeks)
test_df = df.tail(20000).reset_index(drop=True)

print(f"Test data: {len(test_df):,} bars", flush=True)
print(f"Date: {test_df['timestamp'].min()} to {test_df['timestamp'].max()}", flush=True)

# Initialize ensemble
print("\n[4/5] Loading ensemble...", flush=True)
ensemble = EnsemblePredictor()

# UAM parameters (BTC in dollars)
TICK_VALUE = 1.0  # $1 per dollar move
TICKS_PER_POINT = 1.0  # 1 tick = 1 dollar
CONTRACTS = 1
ACTIVATION_DELAY = 120  # 2 minutes in seconds
COMMISSION = 0.0003

# UAM helper functions
def get_volatility_factor(atr_percentile):
    if atr_percentile < 20:
        return 0.75
    elif atr_percentile < 40:
        return 0.90
    elif atr_percentile < 60:
        return 1.00
    elif atr_percentile < 80:
        return 1.14
    else:
        return 1.30

def get_trend_factor(adx):
    if adx < 20:
        return 1.0
    elif adx < 25:
        return 1.10
    elif adx < 30:
        return 1.20
    elif adx < 35:
        return 1.30
    elif adx < 40:
        return 1.40
    else:
        return 1.50

def calculate_uam_stop(atr_value, atr_percentile, adx_value):
    """Calculate UAM stop in dollars"""
    vol_factor = get_volatility_factor(atr_percentile)
    trend_factor = get_trend_factor(adx_value)

    # UAM Stop = (ATR × volatility_factor) / trend_factor
    uam_stop = (atr_value * vol_factor) / trend_factor

    return uam_stop

# Trading state
trades = []
current_position = None
equity = 100000

print("\n[5/5] Running backtest with UAM...", flush=True)
print("="*80, flush=True)

# Warmup
for i in range(75):
    ensemble.add_bar(test_df.iloc[i])

print(f"Warmup complete. Processing {len(test_df)-75:,} bars with UAM protection...\n", flush=True)

# Process
for i in range(75, len(test_df)):
    bar = test_df.iloc[i]
    ensemble.add_bar(bar)

    timestamp = bar['timestamp']
    price = bar['close']
    atr_val = bar['atr']
    adx_val = bar['adx']
    atr_pct = bar['atr_percentile']

    # Get prediction
    pred, probs, individual = ensemble.predict()

    # Position management
    if current_position is None:
        # No position - check for entry
        if pred == 1:  # BUY
            uam_stop = calculate_uam_stop(atr_val, atr_pct, adx_val)
            current_position = {
                'type': 'LONG',
                'entry_time': timestamp,
                'entry_time_unix': time.time(),
                'entry_price': price,
                'entry_equity': equity,
                'uam_stop_amount': uam_stop,
                'peak_pnl': 0.0
            }
        elif pred == 2:  # SELL
            uam_stop = calculate_uam_stop(atr_val, atr_pct, adx_val)
            current_position = {
                'type': 'SHORT',
                'entry_time': timestamp,
                'entry_time_unix': time.time(),
                'entry_price': price,
                'entry_equity': equity,
                'uam_stop_amount': uam_stop,
                'peak_pnl': 0.0
            }
    else:
        # Has position - check UAM exit
        should_exit = False
        exit_reason = None

        # Calculate current P&L
        if current_position['type'] == 'LONG':
            pnl_dollars = (price - current_position['entry_price']) * CONTRACTS
        else:  # SHORT
            pnl_dollars = (current_position['entry_price'] - price) * CONTRACTS

        # Update peak P&L
        if pnl_dollars > current_position['peak_pnl']:
            current_position['peak_pnl'] = pnl_dollars

        # Check 2-minute activation delay
        position_duration = (i - 75) * 60  # Approximate seconds (1 bar = 1 minute)

        if position_duration >= ACTIVATION_DELAY:
            # UAM MECHANISM 1: Giveback Protection
            if current_position['peak_pnl'] > 0:
                giveback = current_position['peak_pnl'] - pnl_dollars
                if giveback > current_position['uam_stop_amount']:
                    should_exit = True
                    exit_reason = 'UAM_GIVEBACK'

            # UAM MECHANISM 2: Loss Protection
            elif current_position['peak_pnl'] <= 0:
                current_loss = abs(pnl_dollars)
                if current_loss > current_position['uam_stop_amount']:
                    should_exit = True
                    exit_reason = 'UAM_LOSS'

        # Also check for opposite signal
        opposite = (current_position['type'] == 'LONG' and pred == 2) or \
                  (current_position['type'] == 'SHORT' and pred == 1)

        if opposite and not should_exit:
            should_exit = True
            exit_reason = 'OPPOSITE_SIGNAL'

        # Exit if triggered
        if should_exit:
            pnl_pct = pnl_dollars / current_position['entry_equity']
            commission_cost = current_position['entry_equity'] * COMMISSION * 2
            pnl_net = pnl_dollars - commission_cost

            equity += pnl_net

            trades.append({
                'entry_time': current_position['entry_time'],
                'exit_time': timestamp,
                'type': current_position['type'],
                'entry_price': current_position['entry_price'],
                'exit_price': price,
                'pnl_gross': pnl_dollars,
                'pnl_net': pnl_net,
                'pnl_pct': pnl_pct * 100,
                'exit_reason': exit_reason,
                'uam_stop': current_position['uam_stop_amount'],
                'peak_pnl': current_position['peak_pnl']
            })

            current_position = None

    # Progress every 2000 bars
    if i % 2000 == 0:
        progress = ((i-75) / (len(test_df)-75)) * 100
        print(f"[{timestamp}] Progress: {progress:.1f}% | Equity: ${equity:,.2f} | Trades: {len(trades)}", flush=True)

print(f"\nComplete! Processed {len(test_df)-75:,} bars\n", flush=True)

# Results
print("="*80, flush=True)
print("RESULTS WITH UAM PROTECTION", flush=True)
print("="*80, flush=True)

if len(trades) == 0:
    print("\nNo trades", flush=True)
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

# Max drawdown
equity_curve = [100000]
for pnl in trades_df['pnl_net']:
    equity_curve.append(equity_curve[-1] + pnl)
equity_series = pd.Series(equity_curve)
peak = equity_series.cummax()
drawdown = (equity_series - peak) / peak
max_dd = abs(drawdown.min())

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
print(f"  Max Drawdown:  {max_dd*100:.2f}%", flush=True)

print(f"\n[EXIT REASONS]", flush=True)
for reason, count in trades_df['exit_reason'].value_counts().items():
    pct = count / total_trades * 100
    print(f"  {reason:<20} {count:>5} ({pct:>5.1f}%)", flush=True)

print(f"\n[UAM STATISTICS]", flush=True)
uam_exits = trades_df[trades_df['exit_reason'].str.contains('UAM')]
if len(uam_exits) > 0:
    print(f"  UAM Exits:     {len(uam_exits)} ({len(uam_exits)/total_trades*100:.1f}%)", flush=True)
    print(f"  Avg UAM Stop:  ${uam_exits['uam_stop'].mean():.2f}", flush=True)
    print(f"  UAM Saved:     ${abs(uam_exits['pnl_net'].sum()):,.2f} in losses", flush=True)

# Save
trades_df.to_csv('ensemble/uam_backtest_trades.csv', index=False)
print(f"\n[SAVED] ensemble/uam_backtest_trades.csv", flush=True)

print("\n" + "="*80, flush=True)
print("UAM BACKTEST COMPLETE", flush=True)
print("="*80, flush=True)
