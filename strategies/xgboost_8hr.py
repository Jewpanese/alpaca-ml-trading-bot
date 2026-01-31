# xgboost_8hr.py - XGBoost trained directly on 8hr data
# Theory: Tree models are more robust than deep learning on limited data

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

sys.path.append(str(Path(__file__).parent.parent))

from scripts.train_tft_multi_timeframe import create_higher_tf_features

print("="*80)
print("XGBOOST 8HR TRADING MODEL")
print("="*80)
print("Tree-based model trained directly on 8hr bars")
print("Theory: XGBoost is more robust than deep learning on small datasets")
print("="*80)


class XGBoostTrader:
    """XGBoost trading model"""

    def __init__(self, threshold=0.5, position_size_btc=0.01):
        self.threshold = threshold
        self.position_size_btc = position_size_btc

        self.model = None
        self.scaler = StandardScaler()

        # Feature columns
        self.feature_cols = [
            'close', 'volume', 'rsi', 'macd', 'macd_signal',
            'bb_upper', 'bb_lower', 'atr', 'ema_12', 'ema_26',
            'close_24h', 'high_24h', 'low_24h', 'volume_24h',
            'rsi_24h', 'atr_24h'
        ]

        # Trading state
        self.equity = 100000
        self.starting_equity = 100000
        self.position = None
        self.trades = []

    def prepare_data(self, df, lookback=10):
        """Prepare features with lookback window"""
        print(f"\n[PREP] Preparing features with {lookback}-bar lookback...")

        # Create lagged features
        features = []
        labels = []

        for i in range(lookback, len(df)):
            # Get lookback window
            window = df.iloc[i-lookback:i]

            # Aggregate features
            feature_row = []

            # Current bar features
            current = df.iloc[i]
            for col in self.feature_cols:
                if col in current:
                    feature_row.append(current[col])
                else:
                    feature_row.append(0)

            # Lookback features (mean, std, min, max)
            for col in ['close', 'volume', 'rsi', 'atr']:
                if col in window:
                    feature_row.append(window[col].mean())
                    feature_row.append(window[col].std())
                    feature_row.append(window[col].min())
                    feature_row.append(window[col].max())
                else:
                    feature_row.extend([0, 0, 0, 0])

            features.append(feature_row)

            # Label: Future return (next bar)
            if i + 1 < len(df):
                future_return = (df.iloc[i+1]['close'] - current['close']) / current['close']

                # Convert to classification
                if future_return > 0.01:  # 1% gain
                    label = 1  # BUY
                elif future_return < -0.01:  # 1% loss
                    label = 2  # SELL
                else:
                    label = 0  # HOLD
            else:
                label = 0

            labels.append(label)

        features = np.array(features)
        labels = np.array(labels)

        print(f"[OK] Created {len(features)} samples")
        print(f"     Feature dim: {features.shape[1]}")
        print(f"     Label distribution: BUY={np.sum(labels==1)}, SELL={np.sum(labels==2)}, HOLD={np.sum(labels==0)}")

        return features, labels

    def train(self, df, test_size=0.2):
        """Train XGBoost model"""
        print(f"\n[TRAIN] Training XGBoost model...")

        # Prepare data
        X, y = self.prepare_data(df)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False  # Don't shuffle time series
        )

        print(f"\n[SPLIT] Train: {len(X_train)}, Test: {len(X_test)}")

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train XGBoost
        print(f"\n[TRAIN] Training XGBoost classifier...")

        # Try to use GPU, fall back to CPU
        try:
            device = 'cuda'
            tree_method = 'hist'
        except:
            device = 'cpu'
            tree_method = 'hist'

        self.model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softmax',
            num_class=3,
            random_state=42,
            tree_method=tree_method,
            device=device
        )

        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            verbose=True
        )

        # Evaluate
        train_acc = self.model.score(X_train_scaled, y_train)
        test_acc = self.model.score(X_test_scaled, y_test)

        print(f"\n[RESULTS]")
        print(f"  Train Accuracy: {train_acc*100:.2f}%")
        print(f"  Test Accuracy: {test_acc*100:.2f}%")

        # Save model
        model_path = Path(__file__).parent.parent / 'models' / 'xgboost_8hr.json'
        scaler_path = Path(__file__).parent.parent / 'models' / 'xgboost_8hr_scaler.pkl'

        self.model.save_model(str(model_path))
        joblib.dump(self.scaler, scaler_path)

        print(f"\n[SAVED] Model saved to: {model_path}")

    def predict(self, df_window):
        """Make prediction on latest data"""
        if self.model is None:
            return "HOLD", 0.0

        # Prepare features
        X, _ = self.prepare_data(df_window, lookback=10)

        if len(X) == 0:
            return "HOLD", 0.0

        # Get latest
        X_latest = X[-1:]
        X_scaled = self.scaler.transform(X_latest)

        # Predict
        pred = self.model.predict(X_scaled)[0]
        probs = self.model.predict_proba(X_scaled)[0]

        # Map to signal
        if pred == 1:
            signal = "BUY"
            strength = probs[1]
        elif pred == 2:
            signal = "SELL"
            strength = probs[2]
        else:
            signal = "HOLD"
            strength = 0.0

        return signal, strength

    def backtest(self, df):
        """Run backtest"""
        print(f"\n[BACKTEST] Testing XGBoost model...")
        print(f"           Threshold: {self.threshold}")
        print(f"           Position Size: {self.position_size_btc} BTC\n")

        warmup = 50

        for i in range(warmup, len(df)):
            # Get window
            df_window = df.iloc[:i+1].copy()
            current_bar = df.iloc[i]

            # Predict
            prediction, signal_strength = self.predict(df_window)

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
            if (i - warmup) % 100 == 0:
                progress = (i - warmup) / (len(df) - warmup) * 100
                print(f"[PROGRESS] {progress:.1f}% | Equity: ${self.equity:,.2f} | Trades: {len(self.trades)}")

        # Close final position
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
            'duration_hours': duration_hours
        })

        print(f"[CLOSE] {self.position['type']} @ ${exit_price:,.2f} | P&L: ${pnl_net:+,.2f} | {timestamp}")

        self.position = None

    def print_results(self):
        """Print backtest results"""
        print(f"\n{'='*80}")
        print("XGBOOST RESULTS")
        print(f"{'='*80}")

        if len(self.trades) == 0:
            print("No trades executed")
            return

        trades_df = pd.DataFrame(self.trades)

        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl'] > 0).sum()
        losing_trades = (trades_df['pnl'] <= 0).sum()
        win_rate = winning_trades / total_trades

        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].mean()) if losing_trades > 0 else 1
        rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

        total_pnl = trades_df['pnl'].sum()
        final_return = (self.equity - self.starting_equity) / self.starting_equity

        avg_duration = trades_df['duration_hours'].mean()

        print(f"\nPerformance:")
        print(f"  Total Trades: {total_trades}")
        print(f"  Winning: {winning_trades} ({winning_trades/total_trades*100:.1f}%)")
        print(f"  Losing: {losing_trades} ({losing_trades/total_trades*100:.1f}%)")
        print(f"  Win Rate: {win_rate*100:.1f}%")

        print(f"\nRisk/Reward:")
        print(f"  Avg Win: ${avg_win:,.2f}")
        print(f"  Avg Loss: ${avg_loss:,.2f}")
        print(f"  RR Ratio: {rr_ratio:.2f}:1")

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
            'strategy': 'XGBoost 8hr',
            'trades': total_trades,
            'win_rate': win_rate,
            'rr_ratio': rr_ratio,
            'return': final_return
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

    # Create trader
    trader = XGBoostTrader(threshold=0.5, position_size_btc=0.01)

    # Train
    trader.train(df, test_size=0.2)

    # Backtest
    trader.backtest(df)


if __name__ == "__main__":
    main()
