# live_data_stream.py - Stream real-time BTC/USD data from Alpaca WebSocket
# Aggregates 1-minute bars into 8-hour bars for the Multi-TF TFT model

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from collections import deque
import asyncio
import signal

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Alpaca WebSocket imports
from alpaca.data.live import CryptoDataStream
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

# Load environment
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

API_KEY = os.getenv('ALPACA_PAPER_API_KEY') or os.getenv('ALPACA_API_KEY')
API_SECRET = os.getenv('ALPACA_PAPER_SECRET_KEY') or os.getenv('ALPACA_API_SECRET')

if not API_KEY or not API_SECRET:
    print("[ERROR] Alpaca API keys not found!")
    sys.exit(1)

print("="*80)
print("ALPACA CRYPTO WEBSOCKET STREAM - BTC/USD")
print("="*80)
print(f"API Key: {API_KEY[:8]}...")


class BTCDataAggregator:
    """Aggregates 1-minute bars into 8-hour bars for model input"""

    def __init__(self, target_timeframe_hours=8):
        self.target_timeframe_hours = target_timeframe_hours
        self.target_minutes = target_timeframe_hours * 60

        # Store 1-minute bars
        self.minute_bars = deque(maxlen=self.target_minutes * 2)  # Keep 16 hours of data

        # Current 8hr bar being constructed
        self.current_8hr_bar = None
        self.current_8hr_start = None

        # Completed 8hr bars
        self.completed_8hr_bars = deque(maxlen=100)  # Keep last 100 8hr bars

        print(f"[INIT] Aggregator initialized for {target_timeframe_hours}hr bars")

    def add_minute_bar(self, bar_data):
        """Add a 1-minute bar and aggregate into 8hr bars"""
        timestamp = bar_data['timestamp']

        # Store minute bar
        self.minute_bars.append({
            'timestamp': timestamp,
            'open': bar_data['open'],
            'high': bar_data['high'],
            'low': bar_data['low'],
            'close': bar_data['close'],
            'volume': bar_data['volume']
        })

        # Determine 8hr bar boundary (00:00, 08:00, 16:00 UTC)
        hour = timestamp.hour
        if hour < 8:
            bar_start_hour = 0
        elif hour < 16:
            bar_start_hour = 8
        else:
            bar_start_hour = 16

        bar_start = timestamp.replace(hour=bar_start_hour, minute=0, second=0, microsecond=0)

        # Check if new 8hr bar started
        if self.current_8hr_start is None or bar_start != self.current_8hr_start:
            # Complete previous bar if exists
            if self.current_8hr_bar is not None:
                self.completed_8hr_bars.append(self.current_8hr_bar)
                print(f"[8HR BAR] Completed: {self.current_8hr_bar['timestamp']} | Close: ${self.current_8hr_bar['close']:,.2f} | Volume: {self.current_8hr_bar['volume']:,.2f}")

            # Start new 8hr bar
            self.current_8hr_start = bar_start
            self.current_8hr_bar = {
                'timestamp': bar_start,
                'open': bar_data['open'],
                'high': bar_data['high'],
                'low': bar_data['low'],
                'close': bar_data['close'],
                'volume': bar_data['volume']
            }
        else:
            # Update current 8hr bar
            self.current_8hr_bar['high'] = max(self.current_8hr_bar['high'], bar_data['high'])
            self.current_8hr_bar['low'] = min(self.current_8hr_bar['low'], bar_data['low'])
            self.current_8hr_bar['close'] = bar_data['close']
            self.current_8hr_bar['volume'] += bar_data['volume']

    def get_8hr_bars_df(self):
        """Get completed 8hr bars as DataFrame"""
        if len(self.completed_8hr_bars) == 0:
            return pd.DataFrame()

        df = pd.DataFrame(list(self.completed_8hr_bars))
        df = df.sort_values('timestamp').reset_index(drop=True)
        return df

    def get_latest_8hr_bar(self):
        """Get the most recently completed 8hr bar"""
        if len(self.completed_8hr_bars) > 0:
            return self.completed_8hr_bars[-1]
        return None


class BTCStreamHandler:
    """Handles WebSocket streaming and data aggregation"""

    def __init__(self):
        self.aggregator = BTCDataAggregator(target_timeframe_hours=8)
        self.stream = CryptoDataStream(API_KEY, API_SECRET)
        self.historical_client = CryptoHistoricalDataClient()

        # Track stats
        self.bars_received = 0
        self.start_time = datetime.now()

        # Register handlers
        self.stream.subscribe_bars(self.bar_handler, "BTC/USD")

        # Graceful shutdown
        self.running = True
        signal.signal(signal.SIGINT, self.shutdown_handler)
        signal.signal(signal.SIGTERM, self.shutdown_handler)

    async def bar_handler(self, bar):
        """Handle incoming 1-minute bars from WebSocket"""
        self.bars_received += 1

        bar_data = {
            'timestamp': bar.timestamp,
            'open': bar.open,
            'high': bar.high,
            'low': bar.low,
            'close': bar.close,
            'volume': bar.volume
        }

        # Add to aggregator
        self.aggregator.add_minute_bar(bar_data)

        # Print progress
        if self.bars_received % 10 == 0:
            elapsed = (datetime.now() - self.start_time).total_seconds()
            rate = self.bars_received / elapsed if elapsed > 0 else 0
            print(f"[STREAM] Received {self.bars_received} bars | Rate: {rate:.2f} bars/sec | Latest: ${bar.close:,.2f}")

    def shutdown_handler(self, signum, frame):
        """Handle Ctrl+C gracefully"""
        print("\n[SHUTDOWN] Gracefully stopping stream...")
        self.running = False

    def load_historical_8hr_bars(self, days=30):
        """Load historical 8hr bars to bootstrap the model"""
        print(f"\n[HISTORICAL] Loading {days} days of 8hr BTC/USD data...")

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

            # Resample 1hr to 8hr
            df = df.set_index('timestamp')
            df_8h = pd.DataFrame()
            df_8h['open'] = df['open'].resample('8H').first()
            df_8h['high'] = df['high'].resample('8H').max()
            df_8h['low'] = df['low'].resample('8H').min()
            df_8h['close'] = df['close'].resample('8H').last()
            df_8h['volume'] = df['volume'].resample('8H').sum()
            df_8h = df_8h.dropna().reset_index()

            print(f"[OK] Loaded {len(df_8h)} historical 8hr bars")
            print(f"     Range: {df_8h['timestamp'].min()} to {df_8h['timestamp'].max()}")

            # Add to aggregator
            for _, row in df_8h.iterrows():
                self.aggregator.completed_8hr_bars.append({
                    'timestamp': row['timestamp'],
                    'open': row['open'],
                    'high': row['high'],
                    'low': row['low'],
                    'close': row['close'],
                    'volume': row['volume']
                })

            return df_8h

        except Exception as e:
            print(f"[ERROR] Failed to load historical data: {e}")
            return pd.DataFrame()

    async def run(self):
        """Start the WebSocket stream"""
        print("\n[STREAM] Starting BTC/USD WebSocket stream...")
        print("Press Ctrl+C to stop\n")

        try:
            await self.stream._run_forever()
        except KeyboardInterrupt:
            print("\n[STOPPED] Stream stopped by user")
        except Exception as e:
            print(f"\n[ERROR] Stream error: {e}")
        finally:
            await self.stream.close()

    def save_8hr_data(self, filename='BTCUSD_8h_live.csv'):
        """Save collected 8hr bars to CSV"""
        df = self.aggregator.get_8hr_bars_df()

        if len(df) > 0:
            output_path = Path(__file__).parent.parent / 'data' / 'raw' / filename
            df.to_csv(output_path, index=False)
            print(f"\n[SAVED] {len(df)} 8hr bars saved to: {output_path}")
        else:
            print("\n[WARNING] No 8hr bars to save")


async def main():
    """Main entry point"""
    handler = BTCStreamHandler()

    # Load historical data first
    historical_df = handler.load_historical_8hr_bars(days=30)

    print(f"\n[READY] Stream will aggregate 1-minute bars into 8hr bars")
    print(f"        Current 8hr bars in memory: {len(handler.aggregator.completed_8hr_bars)}")

    # Start streaming
    try:
        await handler.run()
    finally:
        # Save data on exit
        handler.save_8hr_data()

        # Print summary
        print(f"\n{'='*80}")
        print("STREAM SUMMARY")
        print(f"{'='*80}")
        print(f"Total bars received: {handler.bars_received}")
        print(f"Total 8hr bars: {len(handler.aggregator.completed_8hr_bars)}")
        print(f"Run time: {(datetime.now() - handler.start_time).total_seconds():.1f} seconds")
        print(f"{'='*80}")


if __name__ == "__main__":
    print("\n[INFO] Starting Alpaca Crypto Stream")
    print("[INFO] This will stream real-time BTC/USD data")
    print("[INFO] Data is aggregated into 8-hour bars for the model\n")

    asyncio.run(main())
