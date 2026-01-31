# Alpaca Trading Bot - Setup Guide

## Complete Setup from Scratch

### 1. Install Dependencies

```bash
cd /c/Development/alpaca
pip install -r requirements.txt --user
```

### 2. Configure API Keys

Edit `.env` file with your Alpaca API keys:

```bash
# Paper Trading (for testing)
ALPACA_PAPER_API_KEY=your_paper_key_here
ALPACA_PAPER_SECRET_KEY=your_paper_secret_here
```

Get keys from: https://app.alpaca.markets/paper/dashboard/overview

### 3. Download Historical Data

```bash
cd scripts

# Download BTC/USD data (1 year)
python download_data.py --symbol BTC/USD --days 365

# Download ETH/USD data (optional)
python download_data.py --symbol ETH/USD --days 365
```

**Output**: `data/raw/BTCUSD_1m.csv` (~23MB, ~525K rows)

### 4. Generate Features

```bash
cd scripts
python feature_engineering.py
```

**What it does**:
- Loads raw 1-minute data
- Aggregates to 5-minute bars (like TopstepX)
- Creates 63 features (volatility, volume, technical, microstructure, time)
- Winsorizes to top 20 most significant features
- Saves to `data/processed/BTCUSD_5min_features.csv`

**Output**:
```
[DONE] Saved 105,048 rows × 68 features to data/processed/BTCUSD_5min_features.csv
```

### 5. Train Models

```bash
cd scripts
python train_ensemble.py
```

**What it trains**:
1. **XGBoost** (20% weight): 15 LEAN features, tabular classifier
2. **LightGBM** (20% weight): 15 LEAN features, breakout detector
3. **Momentum LSTM** (25% weight): 20 features, 120-bar sequences
4. **Volatility LSTM** (10% weight): 18 features, 120-bar sequences
5. **TFT** (25% weight): 20 features, 120-bar sequences, multi-head attention

**Output**: `models/BTC-USD/` directory with all 5 models + scalers

**Training time** (RTX 3060 Ti):
- XGBoost: ~2 min
- LightGBM: ~2 min
- Momentum LSTM: ~15 min (15 epochs)
- Volatility LSTM: ~12 min (15 epochs)
- TFT: ~20 min (15 epochs)
- **Total**: ~51 minutes

### 6. Backtest (Optional)

```bash
cd scripts
python backtest_ensemble.py
```

Simulates trading on historical data to validate performance.

### 7. Live Paper Trading

```bash
python live_trading_bot.py --symbol BTC/USD --paper
```

Runs the bot on Alpaca paper trading account (no real money).

---

## Quick Reference

### Project Structure

```
alpaca/
├── data/
│   ├── raw/                 # Downloaded OHLCV data
│   └── processed/           # Feature-engineered data
├── models/
│   ├── BTC-USD/            # BTC models
│   └── ETH-USD/            # ETH models
├── scripts/
│   ├── download_data.py    # Step 3
│   ├── feature_engineering.py  # Step 4
│   ├── train_ensemble.py   # Step 5
│   └── backtest_ensemble.py  # Step 6
├── logs/                    # Training & trading logs
├── live_trading_bot.py     # Step 7
└── .env                     # API keys
```

### Data Flow

```
Raw Data (1m) → Aggregate (5m) → Features (63) → Winsorize (15-20) → Train Models → Trade
```

### Model Weights (TopstepX Proven)

```
Ensemble Signal =
  20% XGBoost +
  20% LightGBM +
  25% Momentum LSTM +
  10% Volatility LSTM +
  25% TFT
```

### Feature Engineering (63 Total)

- **Basic** (8): Returns, range, close position
- **Volatility** (16): ATR (5,10,14,20), Bollinger Bands, realized vol
- **Volume** (8): MA, ratio, acceleration, OBV
- **Order Flow** (6): Delta volume, tick imbalance, buy/sell pressure
- **Technical** (15): RSI, MACD, ADX, ROC, momentum
- **Time** (5): Hour, session, day of week

**Winsorization**: Reduces to 15-20 most significant features per model using mutual information.

### Risk Management (TopstepX ATR System)

- **Stop Loss**: 2.0 ATR
- **Profit Target**: 3.0 ATR
- **Dynamic Scaling**: ATR-based position sizing
- **Session Multipliers**: ASIAN (1.6×), LONDON (1.2×), NY (1.0×)
- **Profit Protection**: Scale out at 1.0 ATR, 1.5 ATR, 2.5 ATR levels

### Sessions (Crypto 24/7)

| Session | Hours (EST) | Volatility | Profitability (TopstepX) |
|---------|-------------|------------|--------------------------|
| ASIAN | 18:00-03:00 | Low | ⭐⭐⭐ Best |
| LONDON | 03:00-09:00 | Medium | ⭐⭐ Good |
| NY MORNING | 09:00-16:00 | High | ⭐ Moderate |
| NY AFTERNOON | 16:00-18:00 | Medium | ⭐ Moderate |

**TopstepX Finding**: ASIAN and PRE_US sessions 10× more profitable than US sessions.

---

## Troubleshooting

### ModuleNotFoundError: No module named 'ta'

```bash
pip install ta xgboost stable-baselines3 gymnasium rich --user
```

### Data file not found

```bash
cd scripts
python download_data.py --symbol BTC/USD --days 365
```

### GPU not detected

Check PyTorch CUDA installation:
```python
import torch
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.get_device_name(0))  # Should show your GPU
```

### API rate limits

- Alpaca free tier: 200 requests/minute
- Script uses 1-second delays between requests
- Downloads in 30-day chunks

---

## Next Steps

1. ✅ **Setup Complete**: Follow steps 1-5
2. ⏳ **Backtest**: Validate on historical data
3. ⏳ **Paper Trade**: Run for 30 days minimum
4. ⏳ **Analyze Results**: Review logs, P&L, win rate
5. ⏳ **Optimize**: Adjust weights, thresholds, sessions
6. ⏳ **Live Trading**: Only after consistent paper profits

---

## Expected Performance (TopstepX Reference)

**System A (XGBoost only)**:
- Total P&L: $18,060 (90 days)
- Daily P&L: $200.67
- Win Rate: 39.5%
- Profit Factor: 1.03

**System B (Full Ensemble + Stats)**:
- ASIAN session: $16,080 (390 trades, 31.0% win rate)
- PRE_US session: $16,080 (103 trades, 37.9% win rate)

**Goal**: $10K/day with rolling window retraining + stats alpha integration

---

## Safety Reminders

- ⚠️ **ALWAYS start with paper trading**
- ⚠️ **Never commit .env file** (contains API keys)
- ⚠️ **Monitor daily loss limits**
- ⚠️ **Review all trades regularly**
- ⚠️ **Start with small position sizes**

---

## Support

- **Alpaca Docs**: https://alpaca.markets/docs
- **Alpaca SDK**: https://github.com/alpacahq/alpaca-py
- **This Project**: See PROJECT_STRUCTURE.md for detailed architecture
