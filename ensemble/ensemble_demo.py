# ensemble_demo.py - Demonstration of Ensemble System
# Shows how to use the dual-pipeline ensemble with weight optimization and ATR protection

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Add parent directory
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor, get_action_name
from ensemble.atr_protection import ATRProtection

# Import feature engineering
from scripts.train_lstm_monthly import create_1min_features


def demo_ensemble_prediction():
    """Demonstrate ensemble prediction on historical data"""

    print("="*80)
    print("ENSEMBLE SYSTEM DEMONSTRATION")
    print("="*80)

    # Load historical data
    print("\n[1/4] Loading historical data...")
    df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} 1-minute bars")

    # Create features
    print("\n[2/4] Creating features...")
    df = create_1min_features(df)
    print(f"Features created, {len(df):,} bars remaining")

    # Initialize ensemble
    print("\n[3/4] Initializing ensemble...")
    ensemble = EnsemblePredictor()

    # Initialize ATR protection
    atr_protection = ATRProtection(
        atr_period=14,
        stop_loss_atr_mult=2.0,
        take_profit_atr_mult=3.0,
        trailing_stop_atr_mult=1.5
    )

    # Calculate ATR for the entire dataset
    df['atr'] = atr_protection.calculate_atr(df['high'], df['low'], df['close'])

    # Use last 1000 bars for demo
    test_df = df.tail(1000).reset_index(drop=True)

    print("\n[4/4] Running ensemble predictions...")
    print("="*80)

    # Feed first 75 bars to fill the long window
    for i in range(75):
        ensemble.add_bar(test_df.iloc[i])

    print(f"\n[WARM-UP] Fed {i+1} bars to fill 75-min window")
    print(f"[READY] Starting predictions...\n")

    # Track predictions and performance
    predictions = []
    positions = []
    current_position = None

    # Run predictions on remaining bars
    for i in range(75, len(test_df)):
        bar = test_df.iloc[i]
        ensemble.add_bar(bar)

        # Get ensemble prediction
        pred, probs, individual = ensemble.predict()

        timestamp = bar['timestamp']
        price = bar['close']
        atr_val = bar['atr']

        # Store prediction
        predictions.append({
            'timestamp': timestamp,
            'price': price,
            'prediction': pred,
            'prob_hold': probs[0],
            'prob_buy': probs[1],
            'prob_sell': probs[2],
            'momentum_lstm': individual['momentum_lstm'],
            'volatility_lstm': individual['volatility_lstm'],
            'tft': individual['tft'],
            'lightgbm': individual['lightgbm'],
            'xgboost': individual['xgboost']
        })

        # Position management with ATR protection
        if current_position is None:
            # No position - check for entry signals
            if pred == 1:  # BUY signal
                levels = atr_protection.set_protection_levels(price, atr_val, 'LONG')
                current_position = {
                    'type': 'LONG',
                    'entry_time': timestamp,
                    'entry_price': price,
                    'entry_index': i
                }
                print(f"\n[{timestamp}] 🟢 LONG ENTRY @ ${price:,.2f}")
                print(f"  Stop Loss:     ${levels.stop_loss:,.2f}")
                print(f"  Take Profit:   ${levels.take_profit:,.2f}")
                print(f"  Trailing Stop: ${levels.trailing_stop:,.2f}")

            elif pred == 2:  # SELL signal
                levels = atr_protection.set_protection_levels(price, atr_val, 'SHORT')
                current_position = {
                    'type': 'SHORT',
                    'entry_time': timestamp,
                    'entry_price': price,
                    'entry_index': i
                }
                print(f"\n[{timestamp}] 🔴 SHORT ENTRY @ ${price:,.2f}")
                print(f"  Stop Loss:     ${levels.stop_loss:,.2f}")
                print(f"  Take Profit:   ${levels.take_profit:,.2f}")
                print(f"  Trailing Stop: ${levels.trailing_stop:,.2f}")

        else:
            # Has position - update trailing stop and check exit
            atr_protection.update_trailing_stop(price, atr_val)
            should_exit, exit_reason = atr_protection.check_exit(price)

            # Also check for opposite signal
            opposite_signal = (current_position['type'] == 'LONG' and pred == 2) or \
                            (current_position['type'] == 'SHORT' and pred == 1)

            if should_exit or opposite_signal:
                pnl = atr_protection.get_position_pnl(price)
                exit_type = exit_reason if should_exit else 'OPPOSITE_SIGNAL'

                positions.append({
                    'entry_time': current_position['entry_time'],
                    'exit_time': timestamp,
                    'type': current_position['type'],
                    'entry_price': current_position['entry_price'],
                    'exit_price': price,
                    'pnl_pct': pnl * 100,
                    'exit_reason': exit_type,
                    'bars_held': i - current_position['entry_index']
                })

                emoji = '✅' if pnl > 0 else '❌'
                print(f"\n[{timestamp}] {emoji} {current_position['type']} EXIT @ ${price:,.2f}")
                print(f"  Reason: {exit_type}")
                print(f"  P&L: {pnl*100:+.2f}%")
                print(f"  Bars Held: {i - current_position['entry_index']}")

                atr_protection.close_position()
                current_position = None

        # Print status every 100 bars
        if i % 100 == 0:
            print(f"\n[{timestamp}] Price: ${price:,.2f} | Pred: {get_action_name(pred)} | Probs: H={probs[0]:.2f}, B={probs[1]:.2f}, S={probs[2]:.2f}")

    # Summary
    print("\n" + "="*80)
    print("DEMONSTRATION SUMMARY")
    print("="*80)

    if len(positions) > 0:
        pos_df = pd.DataFrame(positions)

        total_trades = len(pos_df)
        winning_trades = (pos_df['pnl_pct'] > 0).sum()
        losing_trades = (pos_df['pnl_pct'] < 0).sum()
        win_rate = winning_trades / total_trades

        avg_win = pos_df[pos_df['pnl_pct'] > 0]['pnl_pct'].mean()
        avg_loss = pos_df[pos_df['pnl_pct'] < 0]['pnl_pct'].mean()

        total_pnl = pos_df['pnl_pct'].sum()

        print(f"\nTotal Trades:     {total_trades}")
        print(f"Winning Trades:   {winning_trades} ({win_rate*100:.1f}%)")
        print(f"Losing Trades:    {losing_trades}")
        print(f"Average Win:      {avg_win:.2f}%")
        print(f"Average Loss:     {avg_loss:.2f}%")
        print(f"Total P&L:        {total_pnl:+.2f}%")

        print("\n[EXIT REASONS]")
        exit_summary = pos_df['exit_reason'].value_counts()
        for reason, count in exit_summary.items():
            print(f"  {reason}: {count}")

        # Show last 5 trades
        print("\n[LAST 5 TRADES]")
        print(pos_df[['entry_time', 'type', 'entry_price', 'exit_price', 'pnl_pct', 'exit_reason']].tail())

    else:
        print("\nNo trades executed during demonstration period")

    print("\n[INFO] Full ensemble system ready for live trading!")
    print("[INFO] Next steps:")
    print("  1. Run weight optimization on historical data (weight_optimizer.py)")
    print("  2. Backtest with optimized weights")
    print("  3. Deploy to live Alpaca bot")


if __name__ == "__main__":
    demo_ensemble_prediction()
