# risk_managed_bot.py - BTC Trading Bot with Risk Management Spine
# Simple trend + volatility strategy with full risk controls

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from scripts.train_tft_multi_timeframe import create_higher_tf_features
from trading.risk_management import RiskManager, calculate_adx, add_atr_ma

print("="*80)
print("RISK-MANAGED BTC BOT")
print("="*80)
print("Strategy: Simple trend following + volatility breakout")
print("Edge: ATR + ADX + MEP risk management")
print("="*80)


class RiskManagedBot:
    """
    Trading bot with professional risk management.

    Strategy is deliberately simple:
    - Entry: Trend + volatility expansion
    - Exit: MEP, stops, targets

    The edge comes from risk shaping, not prediction.
    """

    def __init__(self, risk_manager):
        self.risk_mgr = risk_manager
        self.position = None
        self.trades = []

        print(f"\n[BOT] Initialized with risk management spine")

    def generate_signal(self, row):
        """
        Simple signal generation:
        - Trend: Price above/below EMA
        - Volatility: ATR expanding
        - Strength: ADX confirms trend

        Returns: (signal, confidence)
        """
        # Require minimum data
        if pd.isna(row['ema_50']) or pd.isna(row['atr_ma']) or pd.isna(row['adx']):
            return "HOLD", 0.0

        # Trend detection
        price = row['close']
        ema = row['ema_50']

        # Volatility expansion
        atr_ratio = row['atr'] / row['atr_ma'] if row['atr_ma'] > 0 else 1.0
        volatility_expanding = atr_ratio > 1.1

        # ADX trend strength
        adx = row['adx']
        trend_strong = adx >= 20

        # Momentum (simple rate of change)
        if 'close_shift_5' in row:
            roc = (price - row['close_shift_5']) / row['close_shift_5']
        else:
            roc = 0

        # Generate signal
        bullish = price > ema and roc > 0.01 and volatility_expanding
        bearish = price < ema and roc < -0.01 and volatility_expanding

        # Confidence based on ADX
        confidence = min(adx / 40.0, 1.0) if trend_strong else 0.5

        if bullish:
            return "BUY", confidence
        elif bearish:
            return "SELL", confidence
        else:
            return "HOLD", 0.0

    def can_trade_bar(self, bar):
        """
        Check if bar is tradeable (has volume)

        Zero-volume bars are NORMAL for crypto (53% on 5m)
        but represent untradeable periods.
        """
        volume = bar.get('volume', 0)

        if volume == 0:
            return False, "Zero volume (no liquidity)"

        if volume < 0.001:  # Less than 0.001 BTC
            return False, "Volume too low"

        return True, "OK"

    def backtest(self, df):
        """Run backtest with full risk management"""
        print(f"\n[BACKTEST] Starting risk-managed backtest...")
        print(f"           Data points: {len(df)}")
        print(f"           Risk per trade: {self.risk_mgr.max_risk_per_trade*100}%")
        print(f"           ADX minimum: {self.risk_mgr.adx_minimum}")
        print(f"           MEP giveback: {self.risk_mgr.mep_giveback_atr}x ATR\n")

        # Add features needed for strategy
        df = self.add_strategy_features(df)
        df = df.dropna().reset_index(drop=True)

        warmup = 60

        # Track zero-volume stats
        zero_volume_count = 0

        for i in range(warmup, len(df)):
            row = df.iloc[i]
            price = row['close']
            timestamp = row['timestamp']
            atr = row['atr']

            # Check if bar is tradeable (zero-volume filter)
            can_trade, liquidity_reason = self.can_trade_bar(row)
            if not can_trade:
                zero_volume_count += 1
                # Still manage open positions during zero-volume bars
                if self.position is None:
                    continue

            # Daily reset for risk manager
            self.risk_mgr.reset_daily(timestamp)

            # Check if position management needed
            if self.position is not None:
                # Check MEP exit
                should_exit, reason = self.risk_mgr.check_mep_exit(self.position, price, atr)
                if should_exit:
                    self.close_position(price, timestamp, reason)
                    continue

                # Check stops and targets
                if self.position['type'] == 'LONG':
                    if price <= self.position['stop_loss']:
                        self.close_position(price, timestamp, "Stop Loss")
                        continue
                    if price >= self.position['take_profit']:
                        self.close_position(price, timestamp, "Take Profit")
                        continue
                else:  # SHORT
                    if price >= self.position['stop_loss']:
                        self.close_position(price, timestamp, "Stop Loss")
                        continue
                    if price <= self.position['take_profit']:
                        self.close_position(price, timestamp, "Take Profit")
                        continue

            # Check if trading is allowed
            allowed, reason = self.risk_mgr.check_trading_allowed(row, timestamp)

            if not allowed:
                if (i - warmup) % 100 == 0:
                    print(f"[BLOCKED] Bar {i} | {reason}")
                continue

            # Generate signal
            signal, confidence = self.generate_signal(row)

            # Entry logic
            if self.position is None:
                if signal in ["BUY", "SELL"]:
                    direction = "LONG" if signal == "BUY" else "SHORT"
                    self.open_position(direction, price, timestamp, row, confidence)

            # Exit on opposite signal
            else:
                exit_signal = (
                    (self.position['type'] == 'LONG' and signal == 'SELL') or
                    (self.position['type'] == 'SHORT' and signal == 'BUY')
                )
                if exit_signal:
                    self.close_position(price, timestamp, "Opposite Signal")

            # Progress
            if (i - warmup) % 100 == 0:
                progress = (i - warmup) / (len(df) - warmup) * 100
                stats = self.risk_mgr.get_statistics()
                print(f"[PROGRESS] {progress:.1f}% | Equity: ${stats['equity']:,.2f} | Trades: {len(self.trades)} | Losses: {stats['consecutive_losses']}")

        # Close final position
        if self.position is not None:
            self.close_position(df.iloc[-1]['close'], df.iloc[-1]['timestamp'], "End of Data")

        print(f"\n[COMPLETE] Backtest finished")
        print(f"[LIQUIDITY] Zero-volume bars: {zero_volume_count} ({zero_volume_count/(len(df)-warmup)*100:.1f}%)")
        self.print_results()

    def add_strategy_features(self, df):
        """Add features needed for strategy"""
        # Calculate ATR (Average True Range)
        if 'atr' not in df.columns:
            df['h-l'] = df['high'] - df['low']
            df['h-pc'] = abs(df['high'] - df['close'].shift(1))
            df['l-pc'] = abs(df['low'] - df['close'].shift(1))
            df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
            df['atr'] = df['tr'].rolling(14).mean()
            df.drop(['h-l', 'h-pc', 'l-pc', 'tr'], axis=1, inplace=True)

        # ADX
        df = calculate_adx(df, period=14)

        # ATR MA
        df = add_atr_ma(df, atr_ma_period=20)

        # EMA 50
        if 'ema_50' not in df.columns:
            df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()

        # Lagged close for ROC
        df['close_shift_5'] = df['close'].shift(5)

        return df

    def open_position(self, direction, entry_price, timestamp, current_bar, ml_confidence):
        """Open position with risk management"""
        atr = current_bar['atr']

        # Get stop and target from risk manager
        stop_loss, take_profit = self.risk_mgr.get_stop_and_target(entry_price, direction, atr)

        # Calculate position size
        position_size = self.risk_mgr.calculate_position_size(
            entry_price, stop_loss, current_bar, ml_confidence
        )

        if position_size <= 0:
            return

        self.position = {
            'type': direction,
            'entry_price': entry_price,
            'entry_time': timestamp,
            'qty': position_size,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'atr_entry': atr,
            'peak_pnl': 0
        }

        print(f"\n[OPEN] {direction} @ ${entry_price:,.2f} | Size: {position_size:.4f} BTC")
        print(f"       SL: ${stop_loss:,.2f} | TP: ${take_profit:,.2f} | ATR: ${atr:,.2f}")
        print(f"       ADX: {current_bar['adx']:.1f} | Confidence: {ml_confidence:.2f}")

    def close_position(self, exit_price, timestamp, reason):
        """Close position and update risk manager"""
        if self.position is None:
            return

        # Calculate P&L
        if self.position['type'] == 'LONG':
            pnl = (exit_price - self.position['entry_price']) * self.position['qty']
        else:
            pnl = (self.position['entry_price'] - exit_price) * self.position['qty']

        # Commission (0.06% per trade, both sides)
        commission = (self.position['entry_price'] * self.position['qty'] +
                     exit_price * self.position['qty']) * 0.0006
        pnl_net = pnl - commission

        # Update risk manager
        self.risk_mgr.update_equity(pnl_net)

        # Duration
        duration_hours = (timestamp - self.position['entry_time']).total_seconds() / 3600

        # R-multiple (how many ATRs did we make/lose?)
        r_multiple = pnl_net / (self.position['atr_entry'] * self.position['qty'])

        # Record trade
        self.trades.append({
            'type': self.position['type'],
            'entry_price': self.position['entry_price'],
            'exit_price': exit_price,
            'entry_time': self.position['entry_time'],
            'exit_time': timestamp,
            'pnl': pnl_net,
            'duration_hours': duration_hours,
            'exit_reason': reason,
            'r_multiple': r_multiple
        })

        print(f"\n[CLOSE] {self.position['type']} @ ${exit_price:,.2f} | {reason}")
        print(f"        P&L: ${pnl_net:+,.2f} | R: {r_multiple:+.2f} | Duration: {duration_hours:.1f}h")

        self.position = None

    def print_results(self):
        """Print comprehensive backtest results"""
        print(f"\n{'='*80}")
        print("RISK-MANAGED BOT RESULTS")
        print(f"{'='*80}")

        if len(self.trades) == 0:
            print("No trades executed")
            return

        trades_df = pd.DataFrame(self.trades)

        # Basic stats
        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl'] > 0).sum()
        losing_trades = (trades_df['pnl'] <= 0).sum()
        win_rate = winning_trades / total_trades

        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].mean()) if losing_trades > 0 else 1
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        # R-multiples (critical metric)
        avg_r_winner = trades_df[trades_df['pnl'] > 0]['r_multiple'].mean() if winning_trades > 0 else 0
        avg_r_loser = trades_df[trades_df['pnl'] < 0]['r_multiple'].mean() if losing_trades > 0 else 0
        expectancy = win_rate * avg_r_winner + (1 - win_rate) * avg_r_loser

        # Equity stats
        stats = self.risk_mgr.get_statistics()
        total_pnl = trades_df['pnl'].sum()
        final_return = stats['total_return']

        # Trade duration
        avg_duration = trades_df['duration_hours'].mean()

        # Exit reason breakdown
        print(f"\nExit Reasons:")
        for reason in trades_df['exit_reason'].unique():
            count = (trades_df['exit_reason'] == reason).sum()
            pct = count / total_trades * 100
            avg_pnl = trades_df[trades_df['exit_reason'] == reason]['pnl'].mean()
            print(f"  {reason}: {count} ({pct:.1f}%) | Avg P&L: ${avg_pnl:+,.2f}")

        print(f"\nPerformance:")
        print(f"  Total Trades: {total_trades}")
        print(f"  Winning: {winning_trades} ({win_rate*100:.1f}%)")
        print(f"  Losing: {losing_trades} ({(1-win_rate)*100:.1f}%)")
        print(f"  Win Rate: {win_rate*100:.1f}%")

        print(f"\nRisk/Reward:")
        print(f"  Avg Win: ${avg_win:,.2f} ({avg_r_winner:+.2f}R)")
        print(f"  Avg Loss: ${avg_loss:,.2f} ({avg_r_loser:+.2f}R)")
        print(f"  RR Ratio: {rr_ratio:.2f}:1")
        print(f"  Expectancy: {expectancy:+.2f}R per trade")

        print(f"\nReturns:")
        print(f"  Starting Equity: ${self.risk_mgr.starting_equity:,.2f}")
        print(f"  Final Equity: ${stats['equity']:,.2f}")
        print(f"  Total P&L: ${total_pnl:+,.2f}")
        print(f"  Return: {final_return*100:+.2f}%")

        print(f"\nTrade Duration:")
        print(f"  Average: {avg_duration:.1f} hours ({avg_duration/24:.1f} days)")
        print(f"  Min: {trades_df['duration_hours'].min():.1f} hours")
        print(f"  Max: {trades_df['duration_hours'].max():.1f} hours")

        print(f"\n{'='*80}")
        print("RISK MANAGEMENT IMPACT")
        print(f"{'='*80}")

        # Count MEP exits
        mep_exits = (trades_df['exit_reason'].str.contains('MEP')).sum()
        stop_exits = (trades_df['exit_reason'] == 'Stop Loss').sum()
        target_exits = (trades_df['exit_reason'] == 'Take Profit').sum()

        print(f"  MEP Exits: {mep_exits} ({mep_exits/total_trades*100:.1f}%)")
        print(f"  Stop Loss: {stop_exits} ({stop_exits/total_trades*100:.1f}%)")
        print(f"  Take Profit: {target_exits} ({target_exits/total_trades*100:.1f}%)")
        print(f"  Expectancy: {expectancy:+.2f}R (positive = edge)")

        print(f"\n{'='*80}")
        print("GOAL COMPARISON")
        print(f"{'='*80}")

        # Realistic goals
        win_status = "GOOD" if win_rate >= 0.50 else f"BELOW TARGET"
        rr_status = "GOOD" if rr_ratio >= 1.2 else f"BELOW TARGET"
        exp_status = "POSITIVE EDGE" if expectancy > 0 else "NO EDGE"

        print(f"  Win Rate >=50%: {win_rate*100:.1f}% | {win_status}")
        print(f"  RR >=1.2:1: {rr_ratio:.2f}:1 | {rr_status}")
        print(f"  Expectancy >0: {expectancy:+.2f}R | {exp_status}")
        print(f"  Profitable: {final_return*100:+.2f}% | {'YES' if final_return > 0 else 'NO'}")
        print(f"{'='*80}\n")


def main():
    """Main entry point"""
    # Load 15m VALIDATION data (Phase 2 - validation)
    # Train showed +0.36R expectancy on 15m
    # Now validating on out-of-sample data (Jun - Aug 2025)
    data_path = Path(__file__).parent.parent / 'data' / 'processed' / 'btc_15m_val.csv'

    print(f"\n[DATA] Loading 15m VALIDATION data from {data_path}...")
    df = pd.read_csv(data_path, parse_dates=['timestamp'])

    print(f"[OK] Loaded {len(df)} bars")
    print(f"     Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"     This is the VALIDATION set - 20% of total data (OUT-OF-SAMPLE)")
    print(f"     Zero-volume bars will be filtered during backtest")
    print(f"     NOTE: Training set showed +0.36R expectancy")

    # Create risk manager (tuned for 15m swing trading)
    risk_mgr = RiskManager(
        account_equity=100000,
        max_risk_per_trade=0.02,        # 2% risk per trade (standard for swing)
        atr_stop_multiplier=1.0,        # 1.0 ATR stop (wider for 15m)
        atr_target_multiplier=1.5,      # 1.5 ATR target (more room to run)
        atr_trail_activation=0.5,       # Trail after 0.5 ATR profit
        mep_giveback_atr=0.5,           # Exit if giveback > 0.5 ATR (wider)
        adx_minimum=15,                 # Minimum ADX to trade (looser for 15m)
        adx_full_size=20,               # Full size at ADX 20+
        max_consecutive_losses=3,       # Kill switch at 3 losses
        max_daily_loss_pct=0.05,        # 5% daily loss limit
        volatility_spike_threshold=2.0  # Reduce size if ATR > 2x normal
    )

    # Create bot
    bot = RiskManagedBot(risk_mgr)

    # Run backtest
    bot.backtest(df)

    # Final risk status
    risk_mgr.print_status()


if __name__ == "__main__":
    main()
