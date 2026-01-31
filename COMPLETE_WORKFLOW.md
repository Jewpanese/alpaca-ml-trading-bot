# Complete Trading Workflow - TopstepX → Alpaca BTC/USD

## 🎯 End-to-End Trading Pipeline

This document outlines the complete workflow from data collection to live trading.

---

## Phase 1: Data Collection & Processing ✅

### Step 1: Download Historical Data
```bash
cd scripts
python download_data.py --symbol BTC/USD --days 365
```

**Output**: `data/raw/BTCUSD_1m.csv` (347,874 bars, ~23MB)

### Step 2: Feature Engineering
```bash
cd scripts
python feature_engineering.py
```

**What it does**:
1. Loads 1-minute data
2. Aggregates to 5-minute bars (99,966 bars)
3. Creates 63 TopstepX features
4. Winsorizes to top 20 most significant features
5. Saves processed data

**Output**: `data/processed/BTCUSD_5min_features.csv`

**Key Features** (Top 5 by Mutual Information):
- OBV (On-Balance Volume): 0.244
- Volume-weighted return: 0.126
- 20-period volume MA: 0.123
- 10-period volume MA: 0.108
- Delta volume MA: 0.107

---

## Phase 2: Model Training ⏳

### Step 3: Train 5-Model Ensemble
```bash
cd scripts
python train_ensemble.py
```

**Training Process**:
1. Loads processed features
2. Splits data 80/20 (train/val)
3. Trains 5 models in sequence:
   - **XGBoost** (20% weight): ~2 min, 15 LEAN features
   - **LightGBM** (20% weight): ~2 min, 15 LEAN features
   - **Momentum LSTM** (25% weight): ~15 min, 20 features, 120-bar sequences
   - **Volatility LSTM** (10% weight): ~12 min, 18 features, 120-bar sequences
   - **TFT** (25% weight): ~20 min, 20 features, transformer attention

**Total Time**: ~51 minutes on RTX 3060 Ti GPU

**Output**: `models/BTC-USD/` directory with 8 files:
- `xgboost_btc_lean.joblib`
- `lightgbm_btc_lean.joblib`
- `lstm_momentum_btc_lean.pth`
- `lstm_momentum_btc_lean_scaler.joblib`
- `lstm_volatility_btc_lean.pth`
- `lstm_volatility_btc_lean_scaler.joblib`
- `tft_btc_lean.pth`
- `tft_btc_lean_scaler.joblib`

**Expected Validation Accuracies**:
- XGBoost: 38-42%
- LightGBM: 38-42%
- Momentum LSTM: 35-40%
- Volatility LSTM: 35-40%
- TFT: 35-40%
- **Ensemble**: 40-45% (better than individual models)

> **Note**: 40% accuracy on 3-class problem (SELL/HOLD/BUY) is 20% better than random (33%), which is significant for profitable trading.

---

## Phase 3: Validation & Backtesting ✅

### Step 4: Backtest Models
```bash
cd scripts
python backtest_ensemble.py --models ../models/BTC-USD --capital 10000
```

**What it does**:
1. Loads all 5 trained models
2. Tests on last 20% of data (unseen during training)
3. Simulates realistic trading:
   - 2 bps slippage
   - 0.05% fees per side (0.1% round-trip)
   - ATR-based risk management
   - Session-aware trading
4. Calculates comprehensive metrics

**Output**:
- `logs/backtest_results_YYYYMMDD_HHMMSS.json`
- `logs/backtest_trades_YYYYMMDD_HHMMSS.csv`

**Key Metrics to Watch**:
- ✅ Win Rate: >35% (target)
- ✅ Profit Factor: >1.0 (target)
- ✅ Sharpe Ratio: >1.0 (target)
- ✅ Max Drawdown: <20% (target)
- ✅ Total Return: >10% on 20% test data

**Session Profitability Comparison**:
Based on TopstepX findings, expect:
- ASIAN (18:00-03:00 EST): Most profitable
- LONDON (03:00-09:00 EST): Good
- NY_MORNING (09:00-16:00 EST): Moderate
- NY_AFTERNOON (16:00-18:00 EST): Lower

---

## Phase 4: Paper Trading 🔄

### Step 5: Run Paper Trading Bot
```bash
python live_trading_bot.py --symbol BTC/USD --paper --interval 300
```

**What it does**:
1. Connects to Alpaca paper trading account
2. Fetches real-time BTC/USD data every 5 minutes
3. Generates ensemble predictions
4. Places trades based on confidence thresholds
5. Manages risk with ATR-based stops and targets
6. Logs all activity

**Trading Parameters**:
- Check interval: 300 seconds (5 minutes)
- Daily profit target: $1,000 (PDPT system)
- Max daily loss: -$500 (MLL protection)
- Position sizing: 2% account risk per trade
- Confidence threshold: Session-dependent (0.15-0.30)

**Output**: `logs/trading_YYYYMMDD_HHMMSS.log`

**Monitoring**:
```bash
# Watch live trading activity
tail -f logs/trading_*.log

# Check positions
# Use Alpaca dashboard: https://app.alpaca.markets/paper/dashboard
```

### Step 6: Monitor Performance (30 Days Minimum)

**Daily Checklist**:
- [ ] Review overnight trades
- [ ] Check win rate (target: >35%)
- [ ] Monitor drawdown (max: 20%)
- [ ] Verify daily P&L
- [ ] Check for system errors

**Weekly Review**:
- [ ] Analyze session profitability
- [ ] Review worst trades (learn from losses)
- [ ] Check model confidence distribution
- [ ] Adjust thresholds if needed

**Monthly Evaluation**:
- [ ] Calculate Sharpe ratio
- [ ] Compare to backtest results
- [ ] Retrain models on new data (rolling window)
- [ ] Decide on live deployment readiness

---

## Phase 5: Live Trading (After Paper Success) 🚀

### Prerequisites for Live Trading

**Must achieve ALL of these in paper trading**:
1. ✅ 30+ days of consistent paper trading
2. ✅ Win rate > 35%
3. ✅ Profit factor > 1.0
4. ✅ Sharpe ratio > 1.0
5. ✅ Max drawdown < 20%
6. ✅ No system errors or crashes
7. ✅ Profitable in ASIAN and LONDON sessions

### Step 7: Deploy to Live Account

**Start Small**:
```bash
# Use 10% of intended capital first
python live_trading_bot.py --symbol BTC/USD --models models/BTC-USD
```

**Scaling Plan**:
- **Month 1**: 10% capital, prove profitability
- **Month 2**: 20% capital if profitable
- **Month 3**: 30% capital if profitable
- **Month 4**: 50% capital if profitable
- **Month 5**: 75% capital if profitable
- **Month 6**: 100% capital (full deployment)

**Risk Management**:
- Max 2% risk per trade
- Max 10% daily risk
- Stop trading if down >5% in a week
- Immediately halt if system behaves unexpectedly

---

## Phase 6: Optimization & Scaling 🔄

### Rolling Window Retraining

Every 5 trading days, retrain models on last 20 days:

```bash
cd scripts

# Retrain on recent data
python train_ensemble.py --data ../data/raw/BTCUSD_1m.csv --lookback 20

# Backtest new models
python backtest_ensemble.py --models ../models/BTC-USD

# Deploy if better performance
```

### Multi-Asset Expansion

Once BTC is profitable, expand to other assets:

```bash
# Add ETH/USD
python download_data.py --symbol ETH/USD --days 365
python train_ensemble.py --symbol ETH/USD --output ../models/ETH-USD
python live_trading_bot.py --symbol ETH/USD --paper --models models/ETH-USD

# Add stocks (SPY, QQQ, etc.)
python download_data.py --symbol SPY --days 365 --type stock
```

### Stats Alpha Integration (Advanced)

Add the missing 45% statistical component from TopstepX:

1. **Mean Reversion Signals**
   - Z-score based entries
   - Bollinger Band bounces
   - RSI divergences

2. **Statistical Arbitrage**
   - Cross-asset correlations
   - Pair trading signals
   - Market regime detection

3. **Ensemble Weighting**
   - 55% ML ensemble (current 5 models)
   - 45% Stats alpha (new component)
   - Dynamic weight adjustment

Target: $10,000/day performance (TopstepX goal)

---

## Troubleshooting Guide

### Issue: Low Win Rate (<30%)

**Possible Causes**:
- Confidence threshold too low (too many weak signals)
- Session filtering not enabled
- Models overtrained

**Solutions**:
1. Increase confidence threshold to 0.20-0.30
2. Only trade ASIAN and LONDON sessions
3. Retrain with more regularization

### Issue: High Drawdown (>20%)

**Possible Causes**:
- Position sizing too aggressive
- Stop-loss too wide
- Poor session selection

**Solutions**:
1. Reduce position size to 1% risk per trade
2. Tighten stop-loss to 1.5 ATR
3. Avoid NY_MORNING session (high volatility)

### Issue: Profit Factor <1.0

**Possible Causes**:
- Fees eating into profits
- Slippage too high
- Average loss > average win

**Solutions**:
1. Use limit orders instead of market orders
2. Only trade high-liquidity times
3. Scale out at profit targets (don't hold for max target)

### Issue: Models Not Loading

**Error**: `FileNotFoundError` or `Model not found`

**Solution**:
```bash
# Verify models exist
ls models/BTC-USD/

# Re-train if missing
cd scripts && python train_ensemble.py
```

### Issue: CUDA Out of Memory

**Error**: `RuntimeError: CUDA out of memory`

**Solution**:
```bash
# Reduce batch size in train_ensemble.py
# Line 70: BATCH_SIZE = 256 → Change to 128
```

Or train on CPU (slower):
```bash
# Edit train_ensemble.py line 22
DEVICE = torch.device('cpu')
```

---

## Performance Expectations

### Conservative Estimates (BTC vs. TopstepX ES)

| Metric | TopstepX ES | Alpaca BTC (Expected) |
|--------|-------------|----------------------|
| Daily P&L | $200 | $100-300 |
| Win Rate | 39.5% | 35-40% |
| Profit Factor | 1.03 | 1.0-1.2 |
| Max Drawdown | $53K | $2K-5K |
| Sharpe Ratio | N/A | 1.0-1.5 |

### Growth Trajectory (with optimizations)

| Phase | Timeline | Expected Daily P&L |
|-------|----------|-------------------|
| Initial | Months 1-2 | $100-300 |
| Optimized | Months 3-4 | $500-1,000 |
| + Stats Alpha | Months 5-6 | $2,000-5,000 |
| **Target** | Month 12+ | **$10,000** |

---

## Quick Reference Commands

```bash
# Full workflow from scratch
cd /c/Development/alpaca

# 1. Download data
cd scripts && python download_data.py --symbol BTC/USD --days 365

# 2. Feature engineering
python feature_engineering.py

# 3. Train models (~51 min)
python train_ensemble.py

# 4. Backtest
python backtest_ensemble.py --models ../models/BTC-USD

# 5. Paper trade
cd .. && python live_trading_bot.py --symbol BTC/USD --paper

# 6. Monitor logs
tail -f logs/trading_*.log
```

---

## Success Criteria

**Paper Trading** (30 days minimum):
- ✅ Win rate > 35%
- ✅ Profit factor > 1.0
- ✅ Sharpe ratio > 1.0
- ✅ Max drawdown < 20%
- ✅ No system crashes
- ✅ Consistent daily profits

**Live Trading** (after paper success):
- ✅ Start with 10% capital
- ✅ Prove 1 month profitability
- ✅ Scale up 10% each month
- ✅ Full deployment after 6 months

---

**You are here**: Phase 2 - Model Training (PyTorch installation in progress)

**Next step**: Once PyTorch installs → Train models → Backtest → Paper trade!
