# Alpaca Trading Bot - Project Structure

## Directory Organization

```
alpaca/
├── data/                          # All data files
│   ├── raw/                       # Raw downloaded data
│   │   ├── BTCUSD_1m.csv         # BTC/USD 1-minute bars
│   │   └── ETHUSD_1m.csv         # ETH/USD 1-minute bars (future)
│   └── processed/                 # Processed feature data
│       ├── BTCUSD_5min_features.csv
│       └── ETHUSD_5min_features.csv
│
├── models/                        # Trained models organized by asset
│   ├── BTC-USD/                   # BTC/USD models
│   │   ├── xgboost_btc_lean.joblib
│   │   ├── lightgbm_btc_lean.joblib
│   │   ├── lstm_momentum_btc_lean.pth
│   │   ├── lstm_momentum_btc_lean_scaler.joblib
│   │   ├── lstm_volatility_btc_lean.pth
│   │   ├── lstm_volatility_btc_lean_scaler.joblib
│   │   ├── tft_btc_lean.pth
│   │   └── tft_btc_lean_scaler.joblib
│   │
│   └── ETH-USD/                   # ETH/USD models (future)
│       └── [same structure as BTC-USD]
│
├── scripts/                       # Utility scripts
│   ├── data_loader.py            # Download historical data from Alpaca
│   ├── feature_engineering.py    # Create 63 features from TopstepX
│   ├── train_ensemble.py         # Train 5-model ensemble
│   └── backtest_ensemble.py      # Backtest trained models
│
├── logs/                          # Trading and training logs
│   ├── training_BTC_20251210.log
│   ├── trading_BTC_20251210.log
│   └── backtest_BTC_20251210.log
│
├── alpaca_config.py              # Configuration settings
├── alpaca_data_feed.py           # Alpaca API data feed wrapper
├── atr_profit_protection.py      # ATR-based risk management
├── live_trading_bot.py           # Main live trading bot
├── .env                          # API keys (DO NOT COMMIT)
├── .env.template                 # Template for .env
├── requirements.txt              # Python dependencies
└── README.md                     # Main documentation

```

## Workflow

### 1. Download Data
```bash
cd scripts
python data_loader.py --symbol BTC/USD --days 365
python data_loader.py --symbol ETH/USD --days 365
```

### 2. Train Models
```bash
cd scripts
python train_ensemble.py --symbol BTC/USD --output ../models/BTC-USD
python train_ensemble.py --symbol ETH/USD --output ../models/ETH-USD
```

### 3. Backtest
```bash
cd scripts
python backtest_ensemble.py --symbol BTC/USD --models ../models/BTC-USD
```

### 4. Live Trading
```bash
python live_trading_bot.py --symbol BTC/USD --paper
```

## Model Organization

Each asset has its own model directory with the complete 5-model ensemble:

- **XGBoost** (20% weight): Tabular scalp classifier, 15 features
- **LightGBM** (20% weight): Breakout classifier, 15 features
- **Momentum LSTM** (25% weight): CNN-LSTM, 20 features, 120-bar sequences
- **Volatility LSTM** (10% weight): Risk conditioning, 18 features, 120-bar sequences
- **TFT** (25% weight): Temporal Fusion Transformer, 20 features, 120-bar sequences

## Data Pipeline

1. **Raw Data** (`data/raw/BTCUSD_1m.csv`): 1-minute OHLCV bars from Alpaca
2. **Aggregation**: Resample to 5-minute bars (like TopstepX)
3. **Feature Engineering**: Generate 63 features
4. **Winsorization**: Reduce to 15-20 LEAN features per model
5. **Processed Data** (`data/processed/BTCUSD_5min_features.csv`): Ready for training

## Configuration

All settings in `alpaca_config.py`:
- API credentials (or use `.env`)
- Asset selection (BTC/USD, ETH/USD, SPY, etc.)
- Model weights (20%, 20%, 25%, 10%, 25%)
- Risk management (ATR multipliers, position sizing)
- Session profiles (ASIAN, LONDON, NY)

## Adding New Assets

To add a new trading asset:

1. Create model directory: `models/[SYMBOL]/`
2. Download data: `python scripts/data_loader.py --symbol [SYMBOL]`
3. Train models: `python scripts/train_ensemble.py --symbol [SYMBOL]`
4. Backtest: `python scripts/backtest_ensemble.py --symbol [SYMBOL]`
5. Deploy: `python live_trading_bot.py --symbol [SYMBOL] --paper`

## Notes

- Always test in **paper trading** first
- Models are asset-specific (train on BTC → trade BTC only)
- Rolling window retraining recommended every 5 days
- Use session filtering (ASIAN/PRE_US most profitable in TopstepX)
