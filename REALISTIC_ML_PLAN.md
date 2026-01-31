# Realistic ML Training Plan - Lean & Fast

**Data**: 5 years BTC/USD (2021-2026) - 2.3M 1m bars, 175k 15m bars
**Goal**: Fast, efficient models that actually work in production
**Philosophy**: Simpler is better, speed matters, regime awareness > prediction

---

## Key Insights (Your Truth Bombs)

1. **TFT is NOT the alpha engine** - Use it for regime/confidence, not entries
2. **Computational efficiency matters** - Winsorize features, compress models
3. **Rolling window validation** - Crypto is non-stationary, need walk-forward
4. **Simpler models win** - Tree models + simple NN > complex transformers
5. **Risk management > Prediction** - You already built the edge (ATR/MEP/regime)

---

## Model Hierarchy (Priority Order)

### Tier 1: Fast Alpha Generators (Train First)

**1. LightGBM Ensemble (HIGHEST PRIORITY)**
- **Why**: Fastest to train, handles non-stationarity, explainable
- **Task**: Binary classification (BUY/SELL/HOLD)
- **Features**: Winsorized technical indicators (~50 features, not 200)
- **Training**: Rolling window (1 year train, 3 months test, walk forward)
- **Speed**: 15 minutes to train 5 models
- **Expected**: 56-58% accuracy, +0.25R expectancy

**2. XGBoost Ensemble (BACKUP)**
- **Why**: Similar to LightGBM but different bias
- **Task**: Same as LightGBM
- **Training**: Same rolling windows
- **Speed**: 20 minutes
- **Use**: Diversity in ensemble, veto disagreements

**3. Simple LSTM (Volatility Predictor)**
- **Why**: Fast, good for volatility forecasting
- **Task**: Predict next 15m ATR (for position sizing)
- **Architecture**: 2 layers LSTM(64) → Dense(1)
- **Training**: 1 hour on GPU
- **Use**: Dynamic position sizing based on vol forecast

---

### Tier 2: Regime Detectors (Support Tools)

**4. TFT-Lite (NOT Alpha Generator)**
- **Why**: Regime probability, confidence modulation
- **Task**: Predict market regime (trending/choppy/volatile)
- **Architecture**: Stripped-down TFT (no VSN, simpler attention)
- **Training**: 2-3 hours
- **Use**: Modulate ensemble confidence, filter bad trades
- **Output**: "Trading regime probability" → scales position size

**5. PPO (Experimental, Low Priority)**
- **Why**: Can learn regime-specific behavior
- **Task**: Learn when to trade vs when to sit out
- **Training**: 12+ hours
- **Use**: IF tree models don't work, try RL
- **Reality**: Probably won't beat LightGBM + regime filter

---

### Tier 3: Skip These (Not Worth It)

❌ **Multi-Horizon TFT** - Overkill, too slow
❌ **Informer-TFT Hybrid** - No proven edge over simple models
❌ **Autoformer-TFT** - Academic toy, not production-ready
❌ **DeepLOB** - Need order book data (don't have it)
❌ **Complex Transformers** - Can't train fast enough for walk-forward

---

## Feature Engineering (WINSORIZED)

### Core Principle: Less is More

**50 features total** (not 200+):

```python
# Price Features (10)
- returns_1, returns_5, returns_15, returns_60
- close/open, high/low, close/ema20, close/ema50
- percentile_rank_20, percentile_rank_100

# Trend (8)
- ema_20, ema_50, ema_200
- macd, macd_signal, macd_hist
- adx, dm_diff (DI+ - DI-)

# Momentum (8)
- rsi_14, rsi_28
- stoch_k, stoch_d
- roc_10, roc_20
- momentum_20, momentum_50

# Volatility (8)
- atr_14, atr_28
- atr_percentile, atr_zscore
- bb_width, kc_width
- high_low_range, close_range

# Volume (6)
- volume_ratio, volume_ma_ratio
- vwap_distance, vwap_slope
- volume_percentile, volume_delta

# Regime (10)
- regime_volatility (compression/normal/expansion)
- regime_trend (choppy/weak/strong)
- regime_combined (7 states as one-hot or ordinal)
- adx_expanding, atr_expanding
```

### Winsorization

```python
def winsorize_features(df, limits=(0.01, 0.99)):
    """
    Cap outliers at 1st and 99th percentile
    Prevents extreme values from dominating training
    """
    for col in numeric_columns:
        lower = df[col].quantile(limits[0])
        upper = df[col].quantile(limits[1])
        df[col] = df[col].clip(lower, upper)
    return df
```

**Why**:
- Prevents flash crashes from skewing models
- Faster training (less variance)
- Better generalization

---

## Training Strategy: Rolling Window

### The Only Way to Validate Non-Stationary Data

```
5 years of data (2021-2026):

Window 1: Train 2021      → Val Q1 2022 → Test Q2 2022
Window 2: Train 2021-H1'22 → Val Q3 2022 → Test Q4 2022
Window 3: Train 2021-2022  → Val Q1 2023 → Test Q2 2023
Window 4: Train 2021-H1'23 → Val Q3 2023 → Test Q4 2023
Window 5: Train 2021-2023  → Val Q1 2024 → Test Q2 2024
Window 6: Train 2021-H1'24 → Val Q3 2024 → Test Q4 2024
Window 7: Train 2021-2024  → Val Q1 2025 → Test Q2 2025
Window 8: Train 2021-H1'25 → Val Q3 2025 → Test Q4 2025

Average performance across ALL windows
```

**Model must be positive on average across windows**

If any model only works in 1-2 windows → OVERFIT → Reject

---

## Realistic Training Timeline

### Week 1: Feature Engineering (NOW)

**Day 1-2**: Create feature pipeline
```bash
python scripts/create_winsorized_features.py
# Output: Train/val/test with 50 features, winsorized
# Time: 30 min to run
```

**Day 3**: Verify data quality
- Check correlations
- Remove redundant features
- Verify regime labels

### Week 2: LightGBM Ensemble (Core Alpha)

**Day 4-5**: Train 5 LightGBM models on rolling windows
```python
# Hyperparameters (simple, fast):
lgbm_params = {
    'objective': 'multiclass',
    'num_class': 3,  # BUY/SELL/HOLD
    'num_leaves': 31,  # Small tree
    'learning_rate': 0.05,
    'n_estimators': 100,  # Fast
    'max_depth': 7,
    'min_child_samples': 100,  # Prevent overfit
    'subsample': 0.8,
    'colsample_bytree': 0.8
}
```

**Day 6**: Ensemble aggregation
- Combine 5 models with voting
- Require 60% agreement
- Backtest on all validation windows

**Day 7**: Walk-forward validation
- Test on 8 rolling windows
- Calculate average expectancy
- If >+0.20R → PROCEED
- If <+0.20R → Tune or try XGBoost

### Week 3: Supporting Models

**Day 8-9**: XGBoost ensemble (diversity)
- Same structure as LightGBM
- Different random seeds
- Combine LGB + XGB outputs

**Day 10-11**: LSTM volatility predictor
```python
class VolatilityLSTM(nn.Module):
    def __init__(self):
        self.lstm1 = nn.LSTM(input_size=20, hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(64, 32)
        self.fc = nn.Linear(32, 1)  # Predict next ATR

    # Sequence length: 60 bars (15 hours on 15m)
    # Fast to train: ~1 hour
```

**Day 12**: TFT-Lite regime detector (optional)
- Only if tree models need confidence modulation
- Predicts regime probability
- Used to scale position sizes

### Week 4: Integration & Backtesting

**Day 13-14**: Ensemble integration
```python
def ensemble_decision(lgb_pred, xgb_pred, vol_pred, regime_prob):
    """
    Combine all models with weighted voting

    Returns:
        signal: BUY/SELL/HOLD
        confidence: 0-1
        position_scalar: 0.5-1.0 (based on vol and regime)
    """
    # Vote requires 60% agreement
    if lgb_pred == xgb_pred:
        signal = lgb_pred
        confidence = 0.8
    else:
        signal = "HOLD"
        confidence = 0.0

    # Scale by regime
    if regime_prob['choppy'] > 0.6:
        position_scalar = 0.5  # Reduce size in chop
    elif vol_pred > current_atr * 1.5:
        position_scalar = 0.7  # Reduce size in high vol
    else:
        position_scalar = 1.0

    return signal, confidence, position_scalar
```

**Day 15-16**: Full backtest on test set
- Combine ML signals with risk management
- Use ATR/ADX/MEP infrastructure already built
- Walk-forward test on 8 windows
- Calculate final metrics

**Day 17-18**: Performance analysis
- If average expectancy >+0.30R → Paper trade
- If <+0.30R → Iterate or abandon ML

---

## Success Criteria (Realistic)

### Individual Models (LightGBM/XGBoost)

| Metric | Minimum | Target |
|--------|---------|--------|
| Accuracy (direction) | >54% | >56% |
| Expectancy | >+0.15R | >+0.25R |
| Win rate | >52% | >55% |
| Profitable windows | >5/8 | >6/8 |
| Max DD (any window) | <25% | <20% |

### Ensemble (Combined)

| Metric | Minimum | Target |
|--------|---------|--------|
| Accuracy | >55% | >58% |
| Expectancy | >+0.25R | >+0.40R |
| Win rate | >53% | >56% |
| Profitable windows | >6/8 | >7/8 |
| Sharpe ratio | >1.0 | >1.5 |
| Max DD | <20% | <15% |

### If Ensemble Fails (<+0.25R)

**Don't force it**:
1. ML may not have edge on BTC
2. Fall back to regime-filtered simple strategy
3. Or try different assets (ETH, stocks)

---

## File Structure

```
scripts/
├── create_winsorized_features.py  # NEW - Feature engineering
├── train_lightgbm_ensemble.py     # NEW - Core alpha
├── train_xgboost_ensemble.py      # NEW - Diversity
├── train_lstm_volatility.py       # NEW - Vol prediction
├── train_tft_lite.py              # NEW - Regime (optional)
└── ensemble_backtester.py         # NEW - Walk-forward test

features/
├── technical_indicators.py        # Feature calculations
├── winsorization.py               # Outlier handling
└── regime_features.py             # Regime detection

models/
├── lightgbm_model_w1.pkl          # Saved models per window
├── lightgbm_model_w2.pkl
├── ...
├── xgboost_model_w1.pkl
└── lstm_volatility.pth

results/
├── lightgbm_walkforward.csv       # Performance per window
├── ensemble_backtest.csv          # Full backtest results
└── performance_plots.png          # Equity curves, etc.
```

---

## Computational Efficiency

### Training Time (RTX 3060 Ti 8GB)

| Model | Training Time | Disk Size |
|-------|---------------|-----------|
| LightGBM (1 window) | 3 min | 5 MB |
| LightGBM (8 windows) | 24 min | 40 MB |
| XGBoost (8 windows) | 30 min | 50 MB |
| LSTM Volatility | 1 hour | 10 MB |
| TFT-Lite (if used) | 2-3 hours | 50 MB |
| **TOTAL** | **4-5 hours** | **150 MB** |

**No GPU bottlenecks, no memory issues, fast iteration**

---

## What Makes This Different

### Old Approach (Overcomplicated)
- 200+ features → slow, overfitting
- Complex TFT as alpha → doesn't work
- 7 different model types → too much
- Single train/val/test → misleading
- Focus on prediction → wrong goal

### New Approach (Realistic)
- 50 winsorized features → fast, generalizes
- LightGBM as alpha → proven to work
- 2-3 model types → manageable
- Rolling window validation → robust
- Focus on regime + risk → actual edge

---

## Next Immediate Steps

**RIGHT NOW**:

1. Create `scripts/create_winsorized_features.py`
   - Load 5 years of 15m data
   - Generate 50 features
   - Winsorize at 1st/99th percentile
   - Create 8 rolling windows
   - Save train/val/test splits

2. Verify features look reasonable
   - Check distributions
   - Remove highly correlated (>0.95)
   - Verify regime labels make sense

3. Train first LightGBM model (Window 1)
   - Train on 2021
   - Validate on Q1 2022
   - Test on Q2 2022
   - Check if expectancy >+0.15R

**If Window 1 passes** → Train windows 2-8
**If Window 1 fails** → Debug features or abandon ML

---

## Reality Check

### Best Case (20% probability)
- LightGBM ensemble: +0.35R across 8 windows
- XGBoost adds diversity: +0.40R combined
- LSTM improves position sizing: +0.45R
- Paper trading validates: +0.35R live
- **Deploy to real money**

### Realistic Case (50% probability)
- LightGBM ensemble: +0.20R across 8 windows
- Marginal improvement over simple strategy
- Inconsistent across windows
- **Maybe paper trade, likely stick with simple + regime filter**

### Worst Case (30% probability)
- No model beats +0.15R
- Negative on 4+ windows
- Ensemble doesn't help
- **Abandon ML, use regime-filtered simple strategy**

---

**Bottom Line**: Focus on LightGBM first. If it doesn't work in 1 week, ML probably won't help.

**Status**: Ready to create feature engineering pipeline

**ETA to first results**: 2-3 days (features + first model)
