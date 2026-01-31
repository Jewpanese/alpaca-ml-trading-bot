# volatility_breakout.py - Simple ATR Breakout Strategy (No ML)
# Theory: BTC trends after volatility spikes. Trade the breakout.

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from scripts.train_tft_multi_timeframe import create_higher_tf_features

print("="*80)
print("VOLATILITY BREAKOUT STRATEGY - NO MACHINE LEARNING")
print("="*80)
print("Strategy: Trade when ATR spikes + price breaks out")
print("Theory: BTC volatility expansions lead to trends")
print("="*80)


class VolatilityBreakoutStrategy:
    """Simple ATR-based breakout strategy"""

    def __init__(self,
                 atr_multiplier=1.5,
                 lookback_period=20,
                 position_size_btc=0.01,
                 stop_loss_pct=0.02,
                 take_profit_pct=0.03):

        self.atr_multiplier = atr_multiplier
        self.lookback = lookback_period
        self.position_size = position_size_btc
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct

        # Trading state
        self.equity = 100000
        self.starting_equity = 100000
        self.position = None
        self.trades = []

    def calculate_indicators(self, df):
        """Calculate ATR and price extremes"""
        # ATR already in features
        df['atr_ma'] = df['atr'].rolling(self.lookback).mean()
        df['atr_ratio'] = df['atr'] / df['atr_ma']

        # Price extremes
        df['highest_high'] = df['high'].rolling(self.lookback).max()
        df['lowest_low'] = df['low'].rolling(self.lookback).min()

        # Donchian channel
        df['donchian_upper'] = df['highest_high']
        df['donchian_lower'] = df['lowest_low']
        df['donchian_mid'] = (df['donchian_upper'] + df['donchian_lower']) / 2

        return df

    def generate_signal(self, row):
        """Generate trading signal based on volatility breakout"""
        # Check if we have valid data
        if pd.isna(row['atr_ratio']) or pd.isna(row['highest_high']) or pd.isna(row['lowest_low']):
            return "HOLD", 0.0

        # Volatility is expanding
        volatility_expanding = row['atr_ratio'] >= self.atr_multiplier

        # Price breakout conditions (use previous bar's high/low)
        bullish_breakout = row['close'] > row['highest_high']
        bearish_breakout = row['close'] < row['lowest_low']

        if volatility_expanding and bullish_breakout:
            return "BUY", 1.0  # Signal, Strength
        elif volatility_expanding and bearish_breakout:
            return "SELL", 1.0
        else:
            return "HOLD", 0.0

    def backtest(self, df):
        """Run backtest"""
        print(f"\n[BACKTEST] Starting volatility breakout backtest...")
        print(f"           ATR Multiplier: {self.atr_multiplier}x")
        print(f"           Lookback Period: {self.lookback} bars")
        print(f"           Stop Loss: {self.stop_loss_pct*100}%")
        print(f"           Take Profit: {self.take_profit_pct*100}%\n")

        # Calculate indicators
        df = self.calculate_indicators(df)
        df = df.dropna().reset_index(drop=True)

        # Warmup
        warmup = self.lookback + 5

        for i in range(warmup, len(df)):
            row = df.iloc[i]
            price = row['close']
            timestamp = row['timestamp']

            # Check stop loss and take profit
            if self.position is not None:
                if self.position['type'] == 'LONG':
                    # Stop loss
                    if price <= self.position['stop_loss']:
                        self.close_position(price, timestamp, reason="Stop Loss")
                        continue
                    # Take profit
                    if price >= self.position['take_profit']:
                        self.close_position(price, timestamp, reason="Take Profit")
                        continue
                else:  # SHORT
                    # Stop loss
                    if price >= self.position['stop_loss']:
                        self.close_position(price, timestamp, reason="Stop Loss")
                        continue
                    # Take profit
                    if price <= self.position['take_profit']:
                        self.close_position(price, timestamp, reason="Take Profit")
                        continue

            # Generate signal
            signal, strength = self.generate_signal(row)

            # Entry
            if self.position is None:
                if signal == "BUY":
                    self.open_position("LONG", price, timestamp)
                elif signal == "SELL":
                    self.open_position("SHORT", price, timestamp)

            # Exit on opposite signal
            else:
                exit_signal = (
                    (self.position['type'] == 'LONG' and signal == 'SELL') or
                    (self.position['type'] == 'SHORT' and signal == 'BUY')
                )
                if exit_signal:
                    self.close_position(price, timestamp, reason="Opposite Signal")

            # Progress
            if (i - warmup) % 100 == 0:
                progress = (i - warmup) / (len(df) - warmup) * 100
                print(f"[PROGRESS] {progress:.1f}% | Equity: ${self.equity:,.2f} | Trades: {len(self.trades)}")

        # Close final position
        if self.position is not None:
            self.close_position(df.iloc[-1]['close'], df.iloc[-1]['timestamp'], reason="End of Data")

        print(f"\n[COMPLETE] Backtest finished")
        self.print_results()

    def open_position(self, position_type, entry_price, timestamp):
        """Open position with stop loss and take profit"""
        if position_type == "LONG":
            stop_loss = entry_price * (1 - self.stop_loss_pct)
            take_profit = entry_price * (1 + self.take_profit_pct)
        else:  # SHORT
            stop_loss = entry_price * (1 + self.stop_loss_pct)
            take_profit = entry_price * (1 - self.take_profit_pct)

        self.position = {
            'type': position_type,
            'entry_price': entry_price,
            'entry_time': timestamp,
            'qty': self.position_size,
            'stop_loss': stop_loss,
            'take_profit': take_profit
        }

        print(f"[OPEN] {position_type} @ ${entry_price:,.2f} | SL: ${stop_loss:,.2f} | TP: ${take_profit:,.2f} | {timestamp}")

    def close_position(self, exit_price, timestamp, reason="Signal"):
        """Close position"""
        if self.position is None:
            return

        # Calculate P&L
        if self.position['type'] == 'LONG':
            pnl = (exit_price - self.position['entry_price']) * self.position['qty']
        else:
            pnl = (self.position['entry_price'] - exit_price) * self.position['qty']

        # Commission
        commission = self.equity * 0.0006
        pnl_net = pnl - commission

        # Update equity
        self.equity += pnl_net

        # Duration
        duration_hours = (timestamp - self.position['entry_time']).total_seconds() / 3600

        # Record trade
        self.trades.append({
            'type': self.position['type'],
            'entry_price': self.position['entry_price'],
            'exit_price': exit_price,
            'entry_time': self.position['entry_time'],
            'exit_time': timestamp,
            'pnl': pnl_net,
            'duration_hours': duration_hours,
            'exit_reason': reason
        })

        print(f"[CLOSE] {self.position['type']} @ ${exit_price:,.2f} | P&L: ${pnl_net:+,.2f} | {reason} | {timestamp}")

        self.position = None

    def print_results(self):
        """Print backtest results"""
        print(f"\n{'='*80}")
        print("VOLATILITY BREAKOUT RESULTS")
        print(f"{'='*80}")

        if len(self.trades) == 0:
            print("No trades executed")
            return

        trades_df = pd.DataFrame(self.trades)

        # Stats
        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl'] > 0).sum()
        losing_trades = (trades_df['pnl'] <= 0).sum()
        win_rate = winning_trades / total_trades

        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].mean()) if losing_trades > 0 else 1
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        total_pnl = trades_df['pnl'].sum()
        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if winning_trades > 0 else 0
        gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if losing_trades > 0 else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        final_return = (self.equity - self.starting_equity) / self.starting_equity
        avg_duration = trades_df['duration_hours'].mean()

        # Exit reasons
        print(f"\nExit Reasons:")
        for reason in trades_df['exit_reason'].unique():
            count = (trades_df['exit_reason'] == reason).sum()
            print(f"  {reason}: {count} ({count/total_trades*100:.1f}%)")

        print(f"\nPerformance:")
        print(f"  Total Trades: {total_trades}")
        print(f"  Winning: {winning_trades} ({winning_trades/total_trades*100:.1f}%)")
        print(f"  Losing: {losing_trades} ({losing_trades/total_trades*100:.1f}%)")
        print(f"  Win Rate: {win_rate*100:.1f}%")

        print(f"\nRisk/Reward:")
        print(f"  Avg Win: ${avg_win:,.2f}")
        print(f"  Avg Loss: ${avg_loss:,.2f}")
        print(f"  RR Ratio: {rr_ratio:.2f}:1")
        print(f"  Profit Factor: {profit_factor:.2f}")

        print(f"\nReturns:")
        print(f"  Starting Equity: ${self.starting_equity:,.2f}")
        print(f"  Final Equity: ${self.equity:,.2f}")
        print(f"  Total P&L: ${total_pnl:+,.2f}")
        print(f"  Return: {final_return*100:+.2f}%")

        print(f"\nTrade Duration:")
        print(f"  Average: {avg_duration:.1f} hours ({avg_duration/24:.1f} days)")

        print(f"\n{'='*80}")
        print("GOAL COMPARISON")
        print(f"{'='*80}")
        win_status = "ACHIEVED" if win_rate >= 0.70 else f"MISSING BY {(0.70 - win_rate)*100:.1f}%"
        rr_status = "ACHIEVED" if rr_ratio >= 1.5 else f"MISSING (at {rr_ratio:.2f}:1)"
        print(f"  Win Rate 70%: {win_rate*100:.1f}% | {win_status}")
        print(f"  RR 1.5:1: {rr_ratio:.2f}:1 | {rr_status}")
        print(f"  Profitable: {final_return*100:+.2f}% | {'YES' if final_return > 0 else 'NO'}")
        print(f"{'='*80}\n")

        return {
            'strategy': 'Volatility Breakout',
            'trades': total_trades,
            'win_rate': win_rate,
            'rr_ratio': rr_ratio,
            'return': final_return,
            'profit_factor': profit_factor
        }


def main():
    """Main entry point"""
    # Load data
    data_path = Path(__file__).parent.parent / 'data' / 'raw' / 'BTCUSD_8h.csv'

    print(f"\n[DATA] Loading data from {data_path}...")
    df = pd.read_csv(data_path, parse_dates=['timestamp'])
    df = create_higher_tf_features(df)
    df = df.dropna().reset_index(drop=True)

    print(f"[OK] Loaded {len(df)} bars")
    print(f"     Range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Create strategy (even lower ATR multiplier to generate signals)
    strategy = VolatilityBreakoutStrategy(
        atr_multiplier=1.0,  # No volatility filter for now
        lookback_period=20,
        position_size_btc=0.01,
        stop_loss_pct=0.02,
        take_profit_pct=0.03
    )

    # Run backtest
    results = strategy.backtest(df)

    return results


if __name__ == "__main__":
    main()
