# backtest_streaming.py - Backtest the streaming setup with historical data
# Simulates WebSocket stream with historical bars

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import torch
import joblib
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from scripts.train_tft_multi_timeframe import TemporalFusionTransformer_Multi, create_higher_tf_features

# Load environment
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

print("="*80)
print("BACKTEST - STREAMING SIMULATION")
print("="*80)
print("Simulates WebSocket streaming with historical 8hr data")
print("Tests: Multi-TF TFT model with 0.15 threshold")
print("="*80)


class StreamingBacktest:
    """Backtest that simulates streaming data"""

    def __init__(self, threshold=0.15, position_size_btc=0.01):
        self.threshold = threshold
        self.position_size_btc = position_size_btc

        # Load model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n[MODEL] Loading Multi-TF TFT model on {self.device}...")

        model_path = Path(__file__).parent.parent / 'models' / 'tft_multi_tf_best.pth'
        scaler_path = Path(__file__).parent.parent / 'models' / 'tft_multi_tf_scaler.pkl'
        features_path = Path(__file__).parent.parent / 'models' / 'tft_multi_tf_features.pkl'

        self.model = TemporalFusionTransformer_Multi(input_dim=20, hidden_dim=64).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        self.scaler = joblib.load(scaler_path)
        self.features = joblib.load(features_path)

        print(f"[OK] Model loaded successfully")

        # Trading state
        self.equity = 100000
        self.starting_equity = 100000
        self.position = None
        self.trades = []

    def load_data(self, csv_path):
        """Load historical 8hr data"""
        print(f"\n[DATA] Loading data from {csv_path}...")

        df = pd.read_csv(csv_path, parse_dates=['timestamp'])
        df = create_higher_tf_features(df)
        df = df.dropna().reset_index(drop=True)

        print(f"[OK] Loaded {len(df)} bars")
        print(f"     Range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        return df

    def predict(self, df_window):
        """Make prediction with last 75 bars"""
        if len(df_window) < 75:
            return "HOLD", 0.0

        # Get latest 75 bars
        X = df_window[self.features].values[-75:]
        X_scaled = self.scaler.transform(X)

        # Create tensor
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            output = self.model(X_tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            pred = np.argmax(probs)

        # Calculate signal strength
        if pred == 1:  # BUY
            signal_strength = probs[1] - probs[0]
            prediction = "BUY"
        elif pred == 2:  # SELL
            signal_strength = probs[2] - probs[0]
            prediction = "SELL"
        else:  # HOLD
            signal_strength = 0.0
            prediction = "HOLD"

        return prediction, signal_strength

    def run(self, df):
        """Run backtest simulating streaming bars"""
        print(f"\n[BACKTEST] Starting streaming simulation...")
        print(f"           Threshold: {self.threshold}")
        print(f"           Position Size: {self.position_size_btc} BTC")
        print(f"           Starting Equity: ${self.starting_equity:,.2f}\n")

        # Warmup period (first 75 bars)
        warmup_bars = 75

        for i in range(warmup_bars, len(df)):
            # Get data window (simulate streaming)
            df_window = df.iloc[:i+1].copy()
            current_bar = df.iloc[i]

            # Make prediction
            prediction, signal_strength = self.predict(df_window)

            # Get current price
            price = current_bar['close']
            timestamp = current_bar['timestamp']

            # Trading logic
            if self.position is None:
                # Entry
                if signal_strength >= self.threshold:
                    if prediction == "BUY":
                        self.open_position("LONG", price, timestamp)
                    elif prediction == "SELL":
                        self.open_position("SHORT", price, timestamp)

            else:
                # Exit
                exit_signal = (
                    (self.position['type'] == 'LONG' and prediction == 'SELL' and signal_strength >= self.threshold) or
                    (self.position['type'] == 'SHORT' and prediction == 'BUY' and signal_strength >= self.threshold)
                )

                if exit_signal:
                    self.close_position(price, timestamp)

            # Progress
            if (i - warmup_bars) % 50 == 0:
                progress = (i - warmup_bars) / (len(df) - warmup_bars) * 100
                print(f"[PROGRESS] {progress:.1f}% | Bar {i}/{len(df)} | Equity: ${self.equity:,.2f} | Trades: {len(self.trades)}")

        # Close any open position
        if self.position is not None:
            self.close_position(df.iloc[-1]['close'], df.iloc[-1]['timestamp'])

        print(f"\n[COMPLETE] Backtest finished")
        self.print_results()

    def open_position(self, position_type, entry_price, timestamp):
        """Open position"""
        self.position = {
            'type': position_type,
            'entry_price': entry_price,
            'entry_time': timestamp,
            'qty': self.position_size_btc
        }

        print(f"[OPEN] {position_type} @ ${entry_price:,.2f} | {timestamp}")

    def close_position(self, exit_price, timestamp):
        """Close position"""
        if self.position is None:
            return

        # Calculate P&L
        if self.position['type'] == 'LONG':
            pnl = (exit_price - self.position['entry_price']) * self.position['qty']
        else:
            pnl = (self.position['entry_price'] - exit_price) * self.position['qty']

        # Commission (0.06%)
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
            'duration_hours': duration_hours
        })

        print(f"[CLOSE] {self.position['type']} @ ${exit_price:,.2f} | P&L: ${pnl_net:+,.2f} | {timestamp}")

        self.position = None

    def print_results(self):
        """Print backtest results"""
        print(f"\n{'='*80}")
        print("BACKTEST RESULTS")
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

        print(f"\nTrading Period:")
        print(f"  Start: {trades_df.iloc[0]['entry_time']}")
        print(f"  End: {trades_df.iloc[-1]['exit_time']}")
        print(f"  Duration: {(trades_df.iloc[-1]['exit_time'] - trades_df.iloc[0]['entry_time']).days} days")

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
        print(f"  Min: {trades_df['duration_hours'].min():.1f} hours")
        print(f"  Max: {trades_df['duration_hours'].max():.1f} hours")

        print(f"\n{'='*80}")
        print("GOAL COMPARISON")
        print(f"{'='*80}")

        win_status = "ACHIEVED" if win_rate >= 0.70 else f"MISSING BY {(0.70 - win_rate)*100:.1f}%"
        rr_status = "ACHIEVED" if rr_ratio >= 1.5 else f"MISSING (at {rr_ratio:.2f}:1)"

        print(f"  Win Rate 70%: {win_rate*100:.1f}% | {win_status}")
        print(f"  RR 1.5:1: {rr_ratio:.2f}:1 | {rr_status}")
        print(f"  Profitable: {final_return*100:+.2f}% | {'YES' if final_return > 0 else 'NO'}")
        print(f"{'='*80}\n")


def main():
    """Main entry point"""
    # Load data
    data_path = Path(__file__).parent.parent / 'data' / 'raw' / 'BTCUSD_8h.csv'

    if not data_path.exists():
        print(f"[ERROR] Data file not found: {data_path}")
        return

    # Create backtest
    backtest = StreamingBacktest(threshold=0.15, position_size_btc=0.01)

    # Load data
    df = backtest.load_data(data_path)

    # Run backtest
    backtest.run(df)


if __name__ == "__main__":
    main()
