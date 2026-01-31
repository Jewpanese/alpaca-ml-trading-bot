# ML Training Plan - 7 Years of BTC Data

**Goal**: Train multiple ML models on 7 years of BTC/USD data to find the best performer

**Data**: 2018-2025 (downloading now...)

---

## Models to Train

### 1. PPO (Proximal Policy Optimization) - Reinforcement Learning

**Type**: Deep RL agent that learns optimal trading policy

**Architecture**:
```
State Space:
- OHLCV (5)
- Technical indicators (RSI, MACD, Bollinger Bands, ATR, ADX) (~10)
- Position info (in position, entry price, P&L) (3)
- Market regime (compressed one-hot) (7)
Total: ~25 state features

Action Space:
- 0: HOLD
- 1: BUY
- 2: SELL

Reward Function:
- +1 for profitable trades
- -1 for losing trades
- +0.01 for unrealized profit growth
- -0.01 for unrealized drawdown
- Bonus for holding winners, penalty for holding losers
```

**Training**:
- Train on 5 years (2018-2023)
- Validate on 1 year (2023-2024)
- Test on 1 year (2024-2025)
- Episodes: 10,000+
- Use Stable-Baselines3 or RLlib

**Expected Performance**: 55-60% win rate, learns to hold winners

---

### 2. TFT (Temporal Fusion Transformer) - Multi-Timeframe

**Type**: Attention-based deep learning for time series

**Architecture**:
```
Input Features:
- Multi-timeframe OHLCV (1m, 5m, 15m, 1h, 4h)
- Rolling statistics (20-period MA, std, etc.)
- Technical indicators (RSI, MACD, Bollinger Bands)
- Volatility features (ATR, Parkinson, Garman-Klass)
- Volume features (VWAP, volume MA, volume ratio)

Lookback Window: 100 bars
Forecast Horizon: 1 bar (next 15m direction)

Output:
- Price direction (-1, 0, +1)
- Confidence (0-1)
```

**Training**:
- Train on 5 years
- Validate on 1 year
- Test on 1 year
- Use PyTorch Forecasting library
- Early stopping on validation loss

**Expected Performance**: 65-70% accuracy on direction prediction

---

### 3. LSTM - Volatility & Momentum Prediction

**Type**: Recurrent neural network for volatility forecasting

**Architecture**:
```
Dual-Output LSTM:

Output 1 - Volatility Forecast:
- Predict next 15m ATR
- Predict next 15m range %
- Predict next hour max drawdown

Output 2 - Momentum Forecast:
- Predict next 15m returns
- Predict trend strength (ADX)
- Predict directional movement (DI+/DI-)

Layers:
- LSTM(128) → Dropout(0.2)
- LSTM(64) → Dropout(0.2)
- Dense(32) → ReLU
- Split to dual outputs
```

**Training**:
- Sequence length: 60 bars (15 hours on 15m)
- Train on 5 years
- Validate on 1 year
- Test on 1 year
- Loss: Combined MSE for volatility + direction

**Expected Performance**:
- Volatility MAE < 10%
- Direction accuracy 60-65%

---

### 4. Tree Models (XGBoost, LightGBM, CatBoost)

**Type**: Gradient boosting for tabular features

**Features** (~200 total):
```
Price Features:
- Returns (1, 5, 15, 60 bars)
- Price ratios (close/open, high/low, etc.)
- Price channels (highs/lows over N periods)

Technical Indicators:
- Trend: EMA (20, 50, 200), MACD, ADX
- Momentum: RSI, Stochastic, ROC
- Volatility: ATR, Bollinger Bands, Keltner Channels
- Volume: OBV, VWAP, Volume ratio

Statistical Features:
- Rolling mean, std, skew, kurtosis
- Percentile ranks
- Z-scores

Regime Features:
- ATR percentile
- ADX level
- Volume regime
- Trend regime (up/down/sideways)
```

**Target**:
- Classification: Price direction in next 15m (up/down/flat)
- Or Regression: Next 15m return

**Training**:
- 5-fold time-series cross-validation
- Train on 5 years
- Validate on 1 year
- Test on 1 year
- Optimize hyperparameters with Optuna

**Expected Performance**: 58-62% accuracy

---

### 5. DeepLOB (Optional - if we get order book data)

**Type**: CNN for limit order book prediction

**Requirements**:
- Need level-2 order book data (bid/ask depths)
- Alpaca may not provide this for crypto
- Alternative: Use Binance API for order book

**Architecture**:
```
Input: Order book snapshot (10 levels × 4 features)
- Bid prices (10 levels)
- Bid volumes (10 levels)
- Ask prices (10 levels)
- Ask volumes (10 levels)

CNN:
- Conv1D(32) → ReLU → MaxPool
- Conv1D(64) → ReLU → MaxPool
- Flatten → Dense(128) → Dense(3)

Output: Price movement in next N seconds
```

**Training**:
- If we get order book data
- Otherwise SKIP this model

**Expected Performance**: 70%+ accuracy (from literature)

---

## Training Infrastructure

### Compute Requirements

**For 7 years of 1m data** (~3.5M bars):

| Model | GPU Memory | Training Time | Priority |
|-------|------------|---------------|----------|
| PPO | 8GB | 12-24 hours | HIGH |
| TFT | 12GB | 6-12 hours | HIGH |
| LSTM | 8GB | 4-8 hours | MEDIUM |
| XGBoost | CPU only | 1-2 hours | HIGH |
| DeepLOB | 8GB | 4-8 hours | LOW (if data available) |

**Your GPU**: RTX 3060 Ti (8GB) - Can train all except TFT might be tight

**Solution for TFT**:
- Use gradient checkpointing
- Smaller batch sizes
- Or use Google Colab Pro (16GB V100)

---

### Data Pipeline

**1. Download** (running now):
```bash
python scripts/download_7_years_btc.py
```

**2. Clean and prepare**:
```bash
python scripts/clean_and_prepare_data.py
# Creates train/val/test splits
# Handles zero-volume bars
# Adds basic features
```

**3. Feature engineering** (new script needed):
```bash
python scripts/create_ml_features.py
# Generates all technical indicators
# Creates regime features
# Adds multi-timeframe features
# Saves feature-rich datasets
```

**4. Train models** (new scripts):
```bash
python training/train_ppo.py
python training/train_tft.py
python training/train_lstm.py
python training/train_tree_models.py
```

---

## Training Methodology

### Data Splits

With 7 years of data (2018-2025):

```
TRAIN:      2018-2023 (5 years, 60%)
  → Used for: Model training, hyperparameter tuning
  → ~2.6M bars on 1m, ~520k on 5m, ~87k on 15m

VALIDATION: 2023-2024 (1 year, 20%)
  → Used for: Early stopping, model selection
  → ~525k bars on 1m, ~105k on 5m, ~17k on 15m

TEST:       2024-2025 (1 year, 20%)
  → Used for: Final performance assessment
  → ~525k bars on 1m, ~105k on 5m, ~17k on 15m
  → NEVER TOUCH until final deployment decision
```

### Walk-Forward Validation

After initial training, test robustness with walk-forward:

```
Window 1: Train 2018-2020 → Test 2021
Window 2: Train 2019-2021 → Test 2022
Window 3: Train 2020-2022 → Test 2023
Window 4: Train 2021-2023 → Test 2024
Window 5: Train 2022-2024 → Test 2025

Check consistency across all windows
```

### Ensemble Strategy

**Final deployment uses ensemble voting**:

1. Train all 5 models (PPO, TFT, LSTM, XGB, LGB)
2. Get predictions from each on VAL set
3. Combine with weighted voting:
   - Weight by validation accuracy
   - Require 60% agreement to trade
   - Confidence = average of agreeing models

4. Backtest ensemble on VAL set
5. If positive expectancy → test on TEST set
6. If still positive → paper trade

---

## Success Criteria

### Individual Models

**Minimum requirements** to include in ensemble:

| Metric | Threshold |
|--------|-----------|
| Accuracy | >55% on VAL |
| Expectancy | >+0.20R |
| Win rate | >50% |
| Sharpe ratio | >1.0 |
| Max drawdown | <20% |

**If model fails these → exclude from ensemble**

### Ensemble

**Deployment criteria**:

| Metric | Threshold |
|--------|-----------|
| VAL expectancy | >+0.40R |
| TEST expectancy | >+0.30R |
| Win rate | >55% |
| Sharpe ratio | >1.5 |
| Max drawdown | <15% |

**If ensemble fails → back to training or try different approach**

---

## Timeline

### Week 1: Data & Features
- ✅ Download 7 years of data (in progress)
- Create feature engineering pipeline
- Generate ML-ready datasets
- Verify data quality

### Week 2-3: Model Training
- Train PPO (RL agent)
- Train TFT (transformer)
- Train LSTM (volatility)
- Train tree models (XGB, LGB)
- Tune hyperparameters

### Week 4: Ensemble & Validation
- Combine models into ensemble
- Backtest on VAL set
- Walk-forward validation
- Performance analysis

### Week 5-6: Testing & Paper Trading
- Test on TEST set (if VAL passed)
- Paper trade for 3 weeks
- Monitor live performance
- Iterate if needed

### Week 7+: Production Deployment
- Deploy to real money (if paper successful)
- Scale position sizes gradually
- Monitor and adapt

---

## Files to Create

### Feature Engineering
- `scripts/create_ml_features.py` - Generate all features
- `features/technical_indicators.py` - Indicator calculations
- `features/regime_detection.py` - Market regime classifier
- `features/multi_timeframe.py` - MTF feature creator

### Model Training
- `training/train_ppo.py` - RL agent training
- `training/train_tft.py` - Transformer training
- `training/train_lstm.py` - LSTM training
- `training/train_tree_models.py` - XGBoost/LightGBM
- `training/train_ensemble.py` - Ensemble combiner

### Evaluation
- `evaluation/backtest_ensemble.py` - Ensemble backtester
- `evaluation/walk_forward.py` - Walk-forward validator
- `evaluation/performance_analysis.py` - Metrics & plots

---

## Expected Outcomes

### Best Case Scenario

**Ensemble achieves**:
- VAL: +0.50R expectancy, 60% win rate
- TEST: +0.40R expectancy, 58% win rate
- Paper: +0.35R expectancy, 56% win rate

**Deployment**:
- Real money with $10k starting capital
- 2% risk per trade
- 10-15 trades/month
- Target: +3-5% monthly return

### Realistic Scenario

**Ensemble achieves**:
- VAL: +0.30R expectancy, 55% win rate
- TEST: +0.20R expectancy, 52% win rate
- Paper: +0.15R expectancy, 50% win rate

**Deployment**:
- Real money with $5k starting capital
- 1.5% risk per trade
- 5-10 trades/month
- Target: +1-3% monthly return

### Worst Case Scenario

**No model beats simple strategy**:
- All models <55% accuracy
- Negative expectancy on TEST
- Paper trading fails

**Action**:
- Accept BTC has no ML edge
- Try different assets (ETH, stocks)
- Or stick with regime-filtered simple strategy

---

## Next Immediate Steps

1. **Wait for download to complete** (1-2 hours)
2. **Verify data coverage** (should have 2019-2025, ~6-7 years)
3. **Create feature engineering pipeline**
4. **Start with XGBoost** (fastest to train, good baseline)
5. **Then PPO** (most promising for RL)

---

**Status**: Data downloading (33 chunks of 3 months each)

**ETA**: 1-2 hours for download, then feature engineering

**Ready to start training**: End of today or tomorrow
