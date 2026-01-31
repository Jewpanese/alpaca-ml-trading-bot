# Ensemble Trading System

Dual-pipeline ensemble system combining 5 machine learning models for BTC/USD trading on Alpaca.

## Architecture Overview

### Dual Pipeline Design

The ensemble uses **two separate pipelines** because LSTM/TFT models and Tree models operate differently:

**Pipeline 1: Sequence Models** (75-minute rolling window)
- Momentum LSTM (20 features)
- Volatility LSTM (12 features)
- TFT Transformer (20 features)

These models process **sequences of 75 consecutive 1-minute bars** to capture temporal patterns.

**Pipeline 2: Tree Models** (12-minute adaptive window)
- LightGBM (20 features)
- XGBoost (20 features)

These models use **the latest bar** from a shorter 12-minute window for faster adaptation.

### Rolling Windows (FIFO)

Both windows operate as **First-In-First-Out (FIFO)** queues:
- New bars push into the back
- Oldest bars drop from the front
- Maintains fixed window size

```
75-min window:  [bar1, bar2, ..., bar74, bar75]  →  [bar2, ..., bar75, NEW]
12-min window:  [bar1, ..., bar12]              →  [bar2, ..., bar12, NEW]
```

## Model Weights

### Initial Weights (before optimization)

```python
{
    'momentum_lstm':   0.25,  # 25% - Momentum-focused LSTM
    'volatility_lstm': 0.15,  # 15% - Volatility-focused LSTM
    'tft':             0.20,  # 20% - Temporal Fusion Transformer
    'lightgbm':        0.20,  # 20% - LightGBM tree model
    'xgboost':         0.20   # 20% - XGBoost tree model
}
```

Weights sum to 1.0 and will be optimized using walk-forward validation.

## Walk-Forward Weight Optimization

### Philosophy: NO Model Retraining

✅ **Models are FROZEN** - no retraining, no feature changes
✅ **Only weights change** - optimize ensemble combination
✅ **Prevents leakage** - never optimize on same data we evaluate

### Optimization Procedure

**Step 1: Freeze all models**
- Use pre-trained models as-is
- No parameter updates
- No feature engineering changes

**Step 2: Optimize weights only**

Objective function (ranked by importance):
1. **Maximize profit factor** (primary)
2. **Minimize max drawdown** (primary)
3. **Maximize win rate** (secondary)

**Step 3: Walk-forward validation**

```
Train weights on:  Days 1-7
Validate on:       Day 8
Roll forward:      1 day

Train weights on:  Days 2-8
Validate on:       Day 9
Roll forward:      1 day

... repeat
```

### Example

```python
from ensemble.weight_optimizer import WeightOptimizer

optimizer = WeightOptimizer(train_days=7, commission=0.0003)

# predictions_df: DataFrame with model predictions
# actual_returns_df: DataFrame with actual forward returns

optimized_weights = optimizer.optimize_weights(predictions_df, actual_returns_df)

# Apply to ensemble
ensemble.update_weights(optimized_weights)
```

## ATR Profit Protection

### Dynamic Risk Management

The ATR (Average True Range) system adapts stop-loss and take-profit levels to current market volatility:

```python
from ensemble.atr_protection import ATRProtection

protection = ATRProtection(
    atr_period=14,              # 14-bar ATR
    stop_loss_atr_mult=2.0,     # Stop loss at 2x ATR
    take_profit_atr_mult=3.0,   # Take profit at 3x ATR
    trailing_stop_atr_mult=1.5  # Trailing stop at 1.5x ATR
)
```

### Protection Features

**For LONG positions:**
- Stop Loss: `entry_price - (2.0 × ATR)`
- Take Profit: `entry_price + (3.0 × ATR)`
- Trailing Stop: `highest_price - (1.5 × ATR)`

**For SHORT positions:**
- Stop Loss: `entry_price + (2.0 × ATR)`
- Take Profit: `entry_price - (3.0 × ATR)`
- Trailing Stop: `lowest_price + (1.5 × ATR)`

### Exit Conditions

Positions exit when ANY condition is met:
1. **Stop Loss hit** - maximum acceptable loss
2. **Take Profit hit** - target achieved
3. **Trailing Stop hit** - protect profits
4. **Opposite signal** - ensemble flips direction

## File Structure

```
ensemble/
├── ensemble_predictor.py     # Main dual-pipeline ensemble
├── weight_optimizer.py        # Walk-forward weight optimization
├── atr_protection.py          # ATR-based profit protection
├── ensemble_demo.py           # Demo script showing full system
└── README.md                  # This file

models/BTC-USD/
├── lstm_momentum_btc_lean.pth              # Momentum LSTM model
├── lstm_momentum_btc_lean_scaler.joblib    # Momentum LSTM scaler + features
├── lstm_volatility_btc_lean.pth            # Volatility LSTM model
├── lstm_volatility_btc_lean_scaler.joblib  # Volatility LSTM scaler + features
├── tft_btc_lean.pth                        # TFT Transformer model
├── tft_btc_lean_scaler.joblib              # TFT scaler + features
├── lgb_btc.joblib                          # LightGBM model + scaler + features
└── xgb_btc.joblib                          # XGBoost model + scaler + features
```

## Usage Example

### Basic Prediction

```python
from ensemble.ensemble_predictor import EnsemblePredictor

# Initialize
ensemble = EnsemblePredictor()

# Feed bars (must have all features)
for bar in historical_data.iterrows():
    ensemble.add_bar(bar[1])

    # Once windows are full, get predictions
    if ensemble.long_window.is_ready():
        prediction, probabilities, individual = ensemble.predict()

        print(f"Ensemble: {prediction}")  # 0=HOLD, 1=BUY, 2=SELL
        print(f"Probabilities: {probabilities}")
        print(f"Individual models: {individual}")
```

### Full Trading Loop with ATR Protection

```python
from ensemble.ensemble_predictor import EnsemblePredictor
from ensemble.atr_protection import ATRProtection

ensemble = EnsemblePredictor()
protection = ATRProtection()

position = None

for bar in live_data_stream:
    # Add bar to ensemble
    ensemble.add_bar(bar)

    if not ensemble.long_window.is_ready():
        continue

    # Get prediction
    pred, probs, individual = ensemble.predict()

    if position is None:
        # No position - check for entry
        if pred == 1:  # BUY
            levels = protection.set_protection_levels(
                bar['close'], bar['atr'], 'LONG'
            )
            position = 'LONG'
            # Execute entry order...

        elif pred == 2:  # SELL
            levels = protection.set_protection_levels(
                bar['close'], bar['atr'], 'SHORT'
            )
            position = 'SHORT'
            # Execute entry order...

    else:
        # Has position - update and check exit
        protection.update_trailing_stop(bar['close'], bar['atr'])
        should_exit, reason = protection.check_exit(bar['close'])

        if should_exit:
            pnl = protection.get_position_pnl(bar['close'])
            # Execute exit order...
            protection.close_position()
            position = None
```

## Model Performance

| Model | Accuracy | Features | Type |
|-------|----------|----------|------|
| XGBoost | 84.00% | 20 | Tree |
| LightGBM | 84.02% | 20 | Tree |
| Momentum LSTM | 41.94% | 20 | Sequence |
| Volatility LSTM | 41.60% | 12 | Sequence |
| TFT Transformer | 41.96% | 20 | Sequence |

**Note:** Tree models have higher classification accuracy, but sequence models capture temporal patterns. The ensemble combines both strengths.

## Key Design Principles

### 1. No Leakage
- Models trained on historical data ONLY
- Weight optimization uses walk-forward validation
- Never optimize on data we evaluate

### 2. Frozen Models
- No retraining during optimization
- Prevents overfitting to recent data
- Weights adapt, models don't

### 3. Dual Pipelines
- Sequence models use 75-min context
- Tree models use 12-min adaptive window
- Each pipeline optimized for its model type

### 4. ATR-Based Risk
- Dynamic stop-loss adapts to volatility
- Trailing stop protects profits
- Risk/reward ratio maintained

## Next Steps

1. **Run weight optimization** on full historical dataset
2. **Backtest** with optimized weights
3. **Paper trade** to validate live performance
4. **Deploy** to Alpaca bot with real capital

## Troubleshooting

**Q: "Long window not ready" error**
- Feed at least 75 bars before calling `predict()`
- Check with `ensemble.long_window.is_ready()`

**Q: Models not loading**
- Verify all model files exist in `models/BTC-USD/`
- Check CUDA availability if using GPU

**Q: Weight optimization very slow**
- Reduce `train_days` parameter
- Use smaller dataset for initial testing
- Optimize on daily data instead of 1-minute

**Q: ATR protection too aggressive**
- Increase `stop_loss_atr_mult` (wider stops)
- Decrease `trailing_stop_atr_mult` (tighter trailing)
- Adjust based on backtesting results
