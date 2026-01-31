"""
Alpaca Trading Configuration
Centralized configuration for Alpaca paper and live trading
"""

# ============================================================================
# ALPACA API CREDENTIALS
# ============================================================================
# NOTE: Set these as environment variables or in a .env file
# DO NOT commit real API keys to version control!

ALPACA_PAPER_API_KEY = "YOUR_PAPER_API_KEY"  # Paper trading key
ALPACA_PAPER_SECRET_KEY = "YOUR_PAPER_SECRET_KEY"  # Paper trading secret

ALPACA_LIVE_API_KEY = "YOUR_LIVE_API_KEY"  # Live trading key (when ready)
ALPACA_LIVE_SECRET_KEY = "YOUR_LIVE_SECRET_KEY"  # Live trading secret

# ============================================================================
# ALPACA API ENDPOINTS
# ============================================================================
ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
ALPACA_LIVE_BASE_URL = "https://api.alpaca.markets"

# Data API endpoints
ALPACA_DATA_BASE_URL = "https://data.alpaca.markets"

# WebSocket endpoints for real-time data
ALPACA_WS_PAPER_URL = "wss://paper-api.alpaca.markets/stream"
ALPACA_WS_LIVE_URL = "wss://api.alpaca.markets/stream"

# Market data WebSocket (stocks)
ALPACA_DATA_WS_URL = "wss://stream.data.alpaca.markets/v2/iex"  # IEX (free)
# ALPACA_DATA_WS_URL = "wss://stream.data.alpaca.markets/v2/sip"  # SIP (paid, more data)

# Crypto WebSocket
ALPACA_CRYPTO_WS_URL = "wss://stream.data.alpaca.markets/v1beta3/crypto/us"

# ============================================================================
# TRADING CONFIGURATION
# ============================================================================

# Trading mode
USE_PAPER_TRADING = True  # Start with paper trading (ALWAYS test first!)

# Account settings
INITIAL_CAPITAL = 100000  # $100k starting capital for paper trading
MAX_POSITION_SIZE = 0.1  # Max 10% of portfolio per position
MAX_TOTAL_POSITIONS = 5  # Max 5 concurrent positions

# Risk management
MAX_DAILY_LOSS = -2000  # Stop trading if daily loss exceeds $2000
MAX_DRAWDOWN = -5000  # Stop trading if drawdown exceeds $5000
STOP_LOSS_PERCENT = 0.02  # 2% stop loss on each trade
TAKE_PROFIT_PERCENT = 0.04  # 4% take profit (2:1 reward:risk)

# ============================================================================
# STOCKS SCALPING CONFIGURATION
# ============================================================================
STOCKS_CONFIG = {
    'symbols': ['SPY', 'QQQ', 'IWM'],  # Start with liquid ETFs
    'timeframe': '1Min',  # 1-minute bars (similar to ES futures)
    'training_window': 75,  # 75 bars for ML model (same as TopStep)
    'max_bars_history': 100,  # Rolling window size

    # Signal thresholds (similar to TopStep hybrid bot)
    'min_signal_strength': 0.08,  # Minimum ML signal confidence
    'min_trend_strength': 0.25,  # Minimum trend strength (start conservative)
    'min_atr_multiplier': 4.0,  # ATR-based volatility filter

    # Trading hours (Eastern Time)
    'market_open': '09:30',  # NYSE open
    'market_close': '16:00',  # NYSE close
    'trade_premarket': False,  # Don't trade pre-market initially
    'trade_afterhours': False,  # Don't trade after-hours initially

    # Session multipliers (adapt TopStep sessions to stock market)
    'sessions': {
        'MORNING': {'start': '09:30', 'end': '11:30', 'multiplier': 1.0},  # Market open volatility
        'MIDDAY': {'start': '11:30', 'end': '14:00', 'multiplier': 0.8},   # Lunch lull
        'AFTERNOON': {'start': '14:00', 'end': '16:00', 'multiplier': 1.2}  # Close rush
    }
}

# ============================================================================
# CRYPTO SCALPING CONFIGURATION
# ============================================================================
CRYPTO_CONFIG = {
    'symbols': ['BTC/USD', 'ETH/USD'],  # Start with major cryptos
    'timeframe': '1Min',  # 1-minute bars
    'training_window': 75,
    'max_bars_history': 100,

    # Signal thresholds (crypto is more volatile)
    'min_signal_strength': 0.10,  # Higher threshold for crypto volatility
    'min_trend_strength': 0.30,  # Stronger trend required
    'min_atr_multiplier': 5.0,  # Higher ATR multiplier for crypto

    # Trading hours (crypto trades 24/7)
    'trade_24_7': True,  # Crypto never closes
    'avoid_low_liquidity': True,  # Skip low-volume hours

    # Session multipliers (based on traditional market overlap)
    'sessions': {
        'ASIAN': {'start': '00:00', 'end': '08:00', 'multiplier': 0.7},
        'LONDON': {'start': '08:00', 'end': '12:00', 'multiplier': 1.0},
        'NY_OPEN': {'start': '12:00', 'end': '16:00', 'multiplier': 1.2},  # Most active
        'NY_CLOSE': {'start': '16:00', 'end': '24:00', 'multiplier': 0.9}
    }
}

# ============================================================================
# OPTIONS TRADING CONFIGURATION (Future Phase)
# ============================================================================
OPTIONS_CONFIG = {
    'underlying_symbols': ['SPY', 'QQQ'],  # Trade options on these
    'strategy_type': 'vertical_spreads',  # credit spreads, iron condors, etc.
    'max_dte': 45,  # Max days to expiration
    'min_dte': 7,  # Min days to expiration
    'min_open_interest': 100,  # Liquidity filter
    'target_delta': 0.30,  # Target delta for sold options
}

# ============================================================================
# PAIRS TRADING CONFIGURATION (Future Phase)
# ============================================================================
PAIRS_CONFIG = {
    'pairs': [
        ('SPY', 'IWM'),  # Large cap vs small cap
        ('QQQ', 'XLF'),  # Tech vs Financials
    ],
    'lookback_period': 60,  # Days for cointegration analysis
    'entry_zscore': 2.0,  # Enter when spread reaches 2 std devs
    'exit_zscore': 0.5,  # Exit when spread returns to 0.5 std devs
    'stop_zscore': 3.0,  # Stop if spread goes to 3 std devs
}

# ============================================================================
# MACHINE LEARNING CONFIGURATION
# ============================================================================
ML_CONFIG = {
    'use_pretrained_models': True,  # Use TopStep-trained models initially
    'models_directory': './ml_models',  # Where ML models are stored
    'retrain_enabled': False,  # Don't retrain in production initially
    'feature_count': 58,  # Same as TopStep bot

    # Models to use (from TopStep bot)
    'models': [
        'xgboost_model.json',
        'lightgbm_model.txt',
        'catboost_model.cbm',
        'random_forest_model.pkl'
    ]
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
LOGGING_CONFIG = {
    'log_level': 'INFO',
    'log_to_file': True,
    'log_directory': './logs',
    'trade_log_file': 'alpaca_trades.log',
    'error_log_file': 'alpaca_errors.log',
}

# ============================================================================
# BACKTESTING CONFIGURATION
# ============================================================================
BACKTEST_CONFIG = {
    'start_date': '2024-01-01',
    'end_date': '2024-12-31',
    'initial_capital': 100000,
    'commission': 0,  # Alpaca is commission-free
    'slippage': 0.001,  # Assume 0.1% slippage
}
