"""
Alpaca Data Feed
Handles real-time and historical market data from Alpaca API
Supports stocks and crypto via REST API and WebSocket streaming
"""

import os
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.live import StockDataStream, CryptoDataStream
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

from alpaca_config import (
    ALPACA_PAPER_API_KEY, ALPACA_PAPER_SECRET_KEY,
    ALPACA_LIVE_API_KEY, ALPACA_LIVE_SECRET_KEY,
    USE_PAPER_TRADING
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()


class AlpacaDataFeed:
    """
    Alpaca Data Feed - handles both REST API and WebSocket streaming
    Similar architecture to TopStep's hybrid approach
    """

    def __init__(self, asset_type='stock', use_paper=True):
        """
        Initialize Alpaca Data Feed

        Args:
            asset_type: 'stock' or 'crypto'
            use_paper: True for paper trading, False for live
        """
        self.asset_type = asset_type
        self.use_paper = use_paper

        # Get API credentials from environment or config
        if use_paper:
            self.api_key = os.getenv('ALPACA_PAPER_API_KEY', ALPACA_PAPER_API_KEY)
            self.secret_key = os.getenv('ALPACA_PAPER_SECRET_KEY', ALPACA_PAPER_SECRET_KEY)
            logger.info("[PAPER MODE] Using paper trading credentials")
        else:
            self.api_key = os.getenv('ALPACA_LIVE_API_KEY', ALPACA_LIVE_API_KEY)
            self.secret_key = os.getenv('ALPACA_LIVE_SECRET_KEY', ALPACA_LIVE_SECRET_KEY)
            logger.warning("[LIVE MODE] Using LIVE trading credentials")

        # Validate API keys
        if self.api_key == "YOUR_PAPER_API_KEY" or "YOUR" in self.api_key:
            raise ValueError("API keys not configured! Set them in .env file")

        # Initialize clients
        self._init_clients()

        # Data storage
        self.current_bar = {}  # Current forming bar (tick-by-tick updates)
        self.bars_history = []  # Historical bars cache
        self.last_trade_price = None
        self.last_trade_time = None

        logger.info(f"[OK] AlpacaDataFeed initialized for {asset_type}")

    def _init_clients(self):
        """Initialize Alpaca API clients"""
        try:
            # Trading client (for account info, orders, positions)
            self.trading_client = TradingClient(
                api_key=self.api_key,
                secret_key=self.secret_key,
                paper=self.use_paper
            )

            # Historical data client
            if self.asset_type == 'stock':
                self.historical_client = StockHistoricalDataClient(
                    api_key=self.api_key,
                    secret_key=self.secret_key
                )
            elif self.asset_type == 'crypto':
                self.historical_client = CryptoHistoricalDataClient(
                    api_key=self.api_key,
                    secret_key=self.secret_key
                )
            else:
                raise ValueError(f"Invalid asset_type: {self.asset_type}")

            # WebSocket stream client (initialized when needed)
            self.stream_client = None

            logger.info("[OK] API clients initialized successfully")

        except Exception as e:
            logger.error(f"[ERROR] Failed to initialize API clients: {e}")
            raise

    def test_connection(self):
        """Test API connection by fetching account info"""
        try:
            account = self.trading_client.get_account()
            logger.info(f"[CONNECTION TEST] Account Status: {account.status}")
            logger.info(f"[CONNECTION TEST] Buying Power: ${float(account.buying_power):,.2f}")
            logger.info(f"[CONNECTION TEST] Portfolio Value: ${float(account.portfolio_value):,.2f}")
            logger.info(f"[CONNECTION TEST] Cash: ${float(account.cash):,.2f}")
            return True
        except Exception as e:
            logger.error(f"[CONNECTION FAILED] {e}")
            return False

    def get_historical_bars(self, symbol: str, timeframe='1Min', bars_back=100) -> Optional[pd.DataFrame]:
        """
        Fetch historical bars from Alpaca API

        Args:
            symbol: Stock symbol (e.g., 'SPY') or crypto pair (e.g., 'BTC/USD')
            timeframe: '1Min', '5Min', '1Hour', '1Day'
            bars_back: Number of bars to fetch

        Returns:
            DataFrame with OHLCV data, or None if failed
        """
        try:
            # Map timeframe string to Alpaca TimeFrame
            timeframe_map = {
                '1Min': TimeFrame.Minute,
                '5Min': TimeFrame(5, 'Min'),
                '15Min': TimeFrame(15, 'Min'),
                '1Hour': TimeFrame.Hour,
                '1Day': TimeFrame.Day
            }

            if timeframe not in timeframe_map:
                logger.error(f"Invalid timeframe: {timeframe}")
                return None

            tf = timeframe_map[timeframe]

            # Calculate time range
            end_time = datetime.now()

            # Estimate start time based on timeframe and bars_back
            if 'Min' in timeframe:
                minutes = int(timeframe.replace('Min', ''))
                hours_back = (bars_back * minutes / 60) * 1.5  # 1.5x buffer for market hours
                start_time = end_time - timedelta(hours=hours_back)
            else:
                start_time = end_time - timedelta(days=bars_back)

            logger.info(f"[API] Fetching {bars_back} bars for {symbol} ({timeframe})")

            # Fetch bars based on asset type
            if self.asset_type == 'stock':
                request = StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=tf,
                    start=start_time,
                    end=end_time,
                    limit=bars_back
                )
                bars = self.historical_client.get_stock_bars(request)

            elif self.asset_type == 'crypto':
                request = CryptoBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=tf,
                    start=start_time,
                    end=end_time,
                    limit=bars_back
                )
                bars = self.historical_client.get_crypto_bars(request)

            # Convert to DataFrame
            if bars and symbol in bars:
                df = bars[symbol].df
                logger.info(f"[API-OK] Fetched {len(df)} bars for {symbol}")
                return df
            else:
                logger.warning(f"[API-EMPTY] No bars returned for {symbol}")
                return None

        except Exception as e:
            logger.error(f"[API-ERROR] Failed to fetch bars: {e}")
            return None

    async def start_websocket_stream(self, symbols: List[str], on_bar=None, on_trade=None):
        """
        Start WebSocket streaming for real-time data

        Args:
            symbols: List of symbols to stream
            on_bar: Callback function for bar updates
            on_trade: Callback function for trade updates
        """
        try:
            # Initialize stream client
            if self.asset_type == 'stock':
                self.stream_client = StockDataStream(
                    api_key=self.api_key,
                    secret_key=self.secret_key
                )
            elif self.asset_type == 'crypto':
                self.stream_client = CryptoDataStream(
                    api_key=self.api_key,
                    secret_key=self.secret_key
                )

            # Subscribe to trades
            if on_trade:
                for symbol in symbols:
                    self.stream_client.subscribe_trades(on_trade, symbol)
                    logger.info(f"[WS] Subscribed to trades for {symbol}")

            # Subscribe to bars (if supported)
            if on_bar:
                for symbol in symbols:
                    self.stream_client.subscribe_bars(on_bar, symbol)
                    logger.info(f"[WS] Subscribed to bars for {symbol}")

            # Start streaming
            logger.info("[WS] Starting WebSocket stream...")
            await self.stream_client.run()

        except Exception as e:
            logger.error(f"[WS-ERROR] WebSocket stream failed: {e}")
            raise

    def stop_websocket_stream(self):
        """Stop WebSocket streaming"""
        if self.stream_client:
            self.stream_client.stop()
            logger.info("[WS] WebSocket stream stopped")


# Test script
if __name__ == "__main__":
    print("="*80)
    print("ALPACA DATA FEED TEST")
    print("="*80)

    # Test stock data feed
    print("\n[TEST] Initializing stock data feed...")
    try:
        stock_feed = AlpacaDataFeed(asset_type='stock', use_paper=True)

        # Test connection
        print("\n[TEST] Testing API connection...")
        if stock_feed.test_connection():
            print("[SUCCESS] API connection working!")

        # Test historical bars
        print("\n[TEST] Fetching historical bars for SPY...")
        df = stock_feed.get_historical_bars('SPY', timeframe='1Min', bars_back=10)

        if df is not None and len(df) > 0:
            print(f"[SUCCESS] Fetched {len(df)} bars")
            print("\nSample data:")
            print(df.tail())
        else:
            print("[FAILED] Could not fetch historical bars")

    except ValueError as e:
        print(f"\n[SETUP REQUIRED] {e}")
        print("\nPlease:")
        print("1. Get your Alpaca API keys from https://alpaca.markets")
        print("2. Copy .env.template to .env")
        print("3. Fill in your API keys in .env file")
    except Exception as e:
        print(f"\n[ERROR] {e}")

    print("\n" + "="*80)
