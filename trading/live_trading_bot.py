# live_trading_bot.py - Production trading bot with Multi-TF TFT model
# Streams 8hr BTC/USD data, generates predictions, executes trades with brackets

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import torch
import joblib
import asyncio
import signal
from collections import deque

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Alpaca imports
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.data.live import CryptoDataStream
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

# Model imports
from scripts.train_tft_multi_timeframe import TemporalFusionTransformer_Multi, create_higher_tf_features

# Load environment
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

API_KEY = os.getenv('ALPACA_PAPER_API_KEY') or os.getenv('ALPACA_API_KEY')
API_SECRET = os.getenv('ALPACA_PAPER_SECRET_KEY') or os.getenv('ALPACA_API_SECRET')

if not API_KEY or not API_SECRET:
    print("[ERROR] Alpaca API keys not found!")
    sys.exit(1)

# Configuration
CONFIG = {
    'timeframe_hours': 8,
    'signal_threshold': 0.15,  # Based on backtesting: 78.3% WR @ 0.15
    'position_size_btc': 0.01,  # Start small (0.01 BTC)
    'stop_loss_pct': 0.02,      # 2% stop loss
    'take_profit_pct': 0.03,    # 3% take profit
    'paper_trading': True,      # SAFETY: Always start with paper
    'max_daily_loss': 0.05,     # 5% max daily loss
}

print("="*80)
print("LIVE TRADING BOT - MULTI-TF TFT MODEL")
print("="*80)
print(f"Mode: {'PAPER TRADING' if CONFIG['paper_trading'] else 'LIVE TRADING'}")
print(f"Timeframe: {CONFIG['timeframe_hours']}hr")
print(f"Signal Threshold: {CONFIG['signal_threshold']}")
print(f"Position Size: {CONFIG['position_size_btc']} BTC")
print(f"Stop Loss: -{CONFIG['stop_loss_pct']*100}%")
print(f"Take Profit: +{CONFIG['take_profit_pct']*100}%")
print("="*80)


class TradingBot:
    """Live trading bot with Multi-TF TFT model"""

    def __init__(self):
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
        print(f"     Features: {len(self.features)}")

        # Trading clients
        self.trading_client = TradingClient(API_KEY, API_SECRET, paper=CONFIG['paper_trading'])
        self.data_stream = CryptoDataStream(API_KEY, API_SECRET)
        self.historical_client = CryptoHistoricalDataClient()

        # Data storage
        self.bars_8h = deque(maxlen=100)  # Store last 100 8hr bars
        self.current_bar_data = None
        self.current_bar_start = None
        self.minute_bars_buffer = deque(maxlen=480)  # 8 hours of 1min bars

        # Trading state
        self.position = None
        self.daily_pnl = 0.0
        self.starting_equity = None
        self.trades_today = []

        # Stats
        self.predictions_made = 0
        self.signals_generated = 0
        self.trades_executed = 0

        # Subscribe to bars
        self.data_stream.subscribe_bars(self.bar_handler, "BTC/USD")

        # Shutdown handling
        signal.signal(signal.SIGINT, self.shutdown_handler)
        signal.signal(signal.SIGTERM, self.shutdown_handler)

    def load_historical_data(self, days=30):
        """Bootstrap with historical 8hr bars"""
        print(f"\n[HISTORICAL] Loading {days} days of 8hr data...")

        try:
            request_params = CryptoBarsRequest(
                symbol_or_symbols=["BTC/USD"],
                timeframe=TimeFrame.Hour,
                start=datetime.now() - timedelta(days=days),
                end=datetime.now()
            )

            bars = self.historical_client.get_crypto_bars(request_params)
            btc_bars = bars['BTC/USD']

            # Convert to DataFrame
            df = pd.DataFrame([{
                'timestamp': bar.timestamp,
                'open': bar.open,
                'high': bar.high,
                'low': bar.low,
                'close': bar.close,
                'volume': bar.volume
            } for bar in btc_bars])

            # Resample to 8hr
            df = df.set_index('timestamp')
            df_8h = pd.DataFrame()
            df_8h['open'] = df['open'].resample('8H').first()
            df_8h['high'] = df['high'].resample('8H').max()
            df_8h['low'] = df['low'].resample('8H').min()
            df_8h['close'] = df['close'].resample('8H').last()
            df_8h['volume'] = df['volume'].resample('8H').sum()
            df_8h = df_8h.dropna().reset_index()

            # Add features
            df_8h = create_higher_tf_features(df_8h)
            df_8h = df_8h.dropna().reset_index(drop=True)

            # Store bars
            for _, row in df_8h.iterrows():
                self.bars_8h.append(row.to_dict())

            print(f"[OK] Loaded {len(self.bars_8h)} historical 8hr bars")
            print(f"     Latest bar: {df_8h.iloc[-1]['timestamp']}")

            return True

        except Exception as e:
            print(f"[ERROR] Failed to load historical data: {e}")
            return False

    async def bar_handler(self, bar):
        """Handle incoming 1-minute bars"""
        # Add to buffer
        self.minute_bars_buffer.append({
            'timestamp': bar.timestamp,
            'open': bar.open,
            'high': bar.high,
            'low': bar.low,
            'close': bar.close,
            'volume': bar.volume
        })

        # Determine 8hr bar boundary (00:00, 08:00, 16:00 UTC)
        hour = bar.timestamp.hour
        if hour < 8:
            bar_start_hour = 0
        elif hour < 16:
            bar_start_hour = 8
        else:
            bar_start_hour = 16

        bar_start = bar.timestamp.replace(hour=bar_start_hour, minute=0, second=0, microsecond=0)

        # Check if new 8hr bar started
        if self.current_bar_start is None or bar_start != self.current_bar_start:
            # Complete previous bar
            if self.current_bar_data is not None:
                await self.on_8hr_bar_complete(self.current_bar_data)

            # Start new bar
            self.current_bar_start = bar_start
            self.current_bar_data = {
                'timestamp': bar_start,
                'open': bar.open,
                'high': bar.high,
                'low': bar.low,
                'close': bar.close,
                'volume': bar.volume
            }
        else:
            # Update current bar
            self.current_bar_data['high'] = max(self.current_bar_data['high'], bar.high)
            self.current_bar_data['low'] = min(self.current_bar_data['low'], bar.low)
            self.current_bar_data['close'] = bar.close
            self.current_bar_data['volume'] += bar.volume

    async def on_8hr_bar_complete(self, bar_data):
        """Called when an 8hr bar completes"""
        print(f"\n[8HR BAR] Complete: {bar_data['timestamp']} | Close: ${bar_data['close']:,.2f}")

        # Store bar
        self.bars_8h.append(bar_data)

        # Create DataFrame from bars
        df = pd.DataFrame(list(self.bars_8h))

        # Add features
        df = create_higher_tf_features(df)
        df = df.dropna().reset_index(drop=True)

        if len(df) < 75:
            print(f"[SKIP] Not enough data for prediction (have {len(df)}, need 75)")
            return

        # Make prediction
        prediction, signal_strength = self.predict(df)

        print(f"[PREDICTION] {prediction} | Signal Strength: {signal_strength:.4f}")
        self.predictions_made += 1

        # Trading logic
        await self.execute_trading_logic(prediction, signal_strength, bar_data['close'])

    def predict(self, df):
        """Make prediction with Multi-TF TFT model"""
        # Get latest 75 bars
        X = df[self.features].values[-75:]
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

    async def execute_trading_logic(self, prediction, signal_strength, current_price):
        """Execute trades based on predictions"""
        # Check daily loss limit
        if self.starting_equity is None:
            account = self.trading_client.get_account()
            self.starting_equity = float(account.portfolio_value)

        current_equity = float(self.trading_client.get_account().portfolio_value)
        self.daily_pnl = (current_equity - self.starting_equity) / self.starting_equity

        if self.daily_pnl <= -CONFIG['max_daily_loss']:
            print(f"[RISK] Daily loss limit hit: {self.daily_pnl*100:.2f}% | Trading paused")
            return

        # Entry logic
        if self.position is None:
            if signal_strength >= CONFIG['signal_threshold']:
                self.signals_generated += 1

                if prediction == "BUY":
                    await self.open_position("LONG", current_price)
                elif prediction == "SELL":
                    await self.open_position("SHORT", current_price)

        # Exit logic
        else:
            exit_signal = (
                (self.position['type'] == 'LONG' and prediction == 'SELL' and signal_strength >= CONFIG['signal_threshold']) or
                (self.position['type'] == 'SHORT' and prediction == 'BUY' and signal_strength >= CONFIG['signal_threshold'])
            )

            if exit_signal:
                await self.close_position(current_price)

    async def open_position(self, position_type, entry_price):
        """Open a new position with bracket order"""
        print(f"\n[TRADE] Opening {position_type} position @ ${entry_price:,.2f}")

        try:
            # Calculate bracket prices
            if position_type == "LONG":
                side = OrderSide.BUY
                stop_loss_price = entry_price * (1 - CONFIG['stop_loss_pct'])
                take_profit_price = entry_price * (1 + CONFIG['take_profit_pct'])
            else:  # SHORT
                side = OrderSide.SELL
                stop_loss_price = entry_price * (1 + CONFIG['stop_loss_pct'])
                take_profit_price = entry_price * (1 - CONFIG['take_profit_pct'])

            # Create bracket order
            bracket_order = MarketOrderRequest(
                symbol="BTC/USD",
                qty=CONFIG['position_size_btc'],
                side=side,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                stop_loss={'stop_price': stop_loss_price},
                take_profit={'limit_price': take_profit_price}
            )

            # Submit order
            order = self.trading_client.submit_order(order_data=bracket_order)

            self.position = {
                'type': position_type,
                'entry_price': entry_price,
                'entry_time': datetime.now(),
                'order_id': order.id,
                'stop_loss': stop_loss_price,
                'take_profit': take_profit_price,
                'qty': CONFIG['position_size_btc']
            }

            self.trades_executed += 1

            print(f"[OK] Order submitted: {order.id}")
            print(f"     Stop Loss: ${stop_loss_price:,.2f}")
            print(f"     Take Profit: ${take_profit_price:,.2f}")

        except Exception as e:
            print(f"[ERROR] Failed to open position: {e}")

    async def close_position(self, exit_price):
        """Close current position"""
        if self.position is None:
            return

        print(f"\n[TRADE] Closing {self.position['type']} position @ ${exit_price:,.2f}")

        try:
            # Calculate P&L
            if self.position['type'] == 'LONG':
                pnl = (exit_price - self.position['entry_price']) * self.position['qty']
                side = OrderSide.SELL
            else:
                pnl = (self.position['entry_price'] - exit_price) * self.position['qty']
                side = OrderSide.BUY

            # Close position
            close_order = MarketOrderRequest(
                symbol="BTC/USD",
                qty=self.position['qty'],
                side=side,
                time_in_force=TimeInForce.GTC
            )

            order = self.trading_client.submit_order(order_data=close_order)

            duration = (datetime.now() - self.position['entry_time']).total_seconds() / 3600

            print(f"[OK] Position closed: {order.id}")
            print(f"     P&L: ${pnl:+,.2f}")
            print(f"     Duration: {duration:.1f} hours")

            # Track trade
            self.trades_today.append({
                'entry': self.position['entry_price'],
                'exit': exit_price,
                'pnl': pnl,
                'duration_hours': duration
            })

            self.position = None

        except Exception as e:
            print(f"[ERROR] Failed to close position: {e}")

    def shutdown_handler(self, signum, frame):
        """Handle graceful shutdown"""
        print("\n[SHUTDOWN] Stopping trading bot...")
        self.print_summary()
        sys.exit(0)

    def print_summary(self):
        """Print trading session summary"""
        print(f"\n{'='*80}")
        print("TRADING SESSION SUMMARY")
        print(f"{'='*80}")
        print(f"Predictions Made: {self.predictions_made}")
        print(f"Signals Generated: {self.signals_generated}")
        print(f"Trades Executed: {self.trades_executed}")
        print(f"Trades Today: {len(self.trades_today)}")

        if len(self.trades_today) > 0:
            trades_df = pd.DataFrame(self.trades_today)
            winning = (trades_df['pnl'] > 0).sum()
            print(f"Win Rate: {winning / len(trades_df) * 100:.1f}%")
            print(f"Total P&L: ${trades_df['pnl'].sum():+,.2f}")

        print(f"Daily P&L: {self.daily_pnl*100:+.2f}%")
        print(f"Current Position: {self.position['type'] if self.position else 'None'}")
        print(f"{'='*80}")

    async def run(self):
        """Start the trading bot"""
        # Load historical data
        if not self.load_historical_data(days=30):
            print("[ERROR] Failed to load historical data. Exiting.")
            return

        # Get account info
        account = self.trading_client.get_account()
        self.starting_equity = float(account.portfolio_value)

        print(f"\n[ACCOUNT] Paper Trading Account")
        print(f"          Portfolio Value: ${self.starting_equity:,.2f}")
        print(f"          Buying Power: ${float(account.buying_power):,.2f}")

        print(f"\n[READY] Trading bot started")
        print(f"        Press Ctrl+C to stop\n")

        try:
            await self.data_stream._run_forever()
        except KeyboardInterrupt:
            print("\n[STOPPED] Bot stopped by user")
        except Exception as e:
            print(f"\n[ERROR] Bot error: {e}")
        finally:
            await self.data_stream.close()
            self.print_summary()


async def main():
    """Main entry point"""
    bot = TradingBot()
    await bot.run()


if __name__ == "__main__":
    print("\n[START] Initializing trading bot...")
    print(f"[WARNING] This bot will execute {'PAPER' if CONFIG['paper_trading'] else 'LIVE'} trades!")
    print("[INFO] Multi-TF TFT Model: 78.3% WR | +53.55% Return (backtest)")
    print("[INFO] Configuration: 8hr bars | 0.15 threshold\n")

    asyncio.run(main())
