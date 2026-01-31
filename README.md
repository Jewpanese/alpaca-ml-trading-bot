# Alpaca Trading Bots

Multi-strategy algorithmic trading system for Alpaca Markets.

## Project Status

**Phase 1: Core Infrastructure** ✅
- Alpaca data feed (REST + WebSocket)
- Configuration system
- Paper trading environment

**Phase 2: Trading Bots** 🚧
- [ ] Stocks scalping bot (ES strategy port)
- [ ] Crypto scalping bot
- [ ] Options trading bot
- [ ] Pairs trading bot

## Quick Start

### 1. Get Alpaca API Keys

1. Sign up at https://alpaca.markets
2. Navigate to Paper Trading dashboard
3. Generate API keys (API Key ID + Secret Key)
4. Direct link: https://app.alpaca.markets/paper/dashboard/overview

### 2. Setup Environment

```bash
cd C:\Development\alpaca

# Copy template and add your keys
copy .env.template .env
# Edit .env and paste your API keys

# Install dependencies
pip install -r requirements.txt
```

### 3. Test Connection

```bash
python alpaca_data_feed.py
```

Expected output:
```
[CONNECTION TEST] Account Status: ACTIVE
[CONNECTION TEST] Buying Power: $100,000.00
[CONNECTION TEST] Portfolio Value: $100,000.00
[SUCCESS] API connection working!
```

## Project Structure

```
C:\Development\alpaca\
├── alpaca_config.py          # Centralized configuration
├── alpaca_data_feed.py       # Data feed (REST + WebSocket)
├── requirements.txt          # Python dependencies
├── .env                      # API keys (DO NOT COMMIT!)
├── .env.template             # Template for .env
├── README.md                 # This file
│
├── bots/                     # Trading bots (coming soon)
│   ├── stocks_scalper.py
│   ├── crypto_scalper.py
│   ├── options_trader.py
│   └── pairs_trader.py
│
├── ml_models/                # ML models (from TopStep)
│   ├── xgboost_model.json
│   ├── lightgbm_model.txt
│   └── catboost_model.cbm
│
└── logs/                     # Trading logs
    ├── alpaca_trades.log
    └── alpaca_errors.log
```

## Trading Strategies

### 1. Stocks Scalping Bot
- **Symbols**: SPY, QQQ, IWM
- **Timeframe**: 1-minute bars
- **Strategy**: Port of ES futures hybrid ML scalper
- **Sessions**: Morning (09:30-11:30), Midday (11:30-14:00), Afternoon (14:00-16:00)
- **Risk**: 2% stop loss, 4% take profit

### 2. Crypto Scalping Bot
- **Symbols**: BTC/USD, ETH/USD
- **Timeframe**: 1-minute bars
- **Trading Hours**: 24/7
- **Higher volatility thresholds** than stocks

### 3. Options Trading Bot (Future)
- **Underlying**: SPY, QQQ options
- **Strategy**: Vertical spreads, iron condors
- **DTE Range**: 7-45 days

### 4. Pairs Trading Bot (Future)
- **Pairs**: SPY/IWM, QQQ/XLF
- **Strategy**: Mean reversion on spread
- **Entry**: 2σ z-score, Exit: 0.5σ

## Configuration

All configuration is in `alpaca_config.py`:

- **Paper Trading**: Start here (USE_PAPER_TRADING = True)
- **Risk Management**: Daily loss limits, position sizing
- **ML Models**: Use TopStep-trained models initially
- **Sessions**: Time-based trading rules

## Next Steps

1. ✅ Get API keys from Alpaca
2. ✅ Test connection
3. 🚧 Build stocks scalping bot
4. 🚧 Backtest on historical data
5. 🚧 Paper trade for 30 days
6. 🚧 Deploy to live (after consistent profits)

## Important Notes

- **ALWAYS test in paper trading first**
- **Never commit .env file** (contains API keys)
- **Start with small position sizes**
- **Monitor daily loss limits**
- **Review trades regularly**

## Support

- Alpaca Docs: https://alpaca.markets/docs
- Alpaca SDK: https://github.com/alpacahq/alpaca-py
