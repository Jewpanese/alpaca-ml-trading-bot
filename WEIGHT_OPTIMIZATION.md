# Ensemble Weight Optimization for Crypto

## Why Optimize Weights?

The TopstepX bot uses ensemble weights optimized for **ES futures trading**:
- **XGBoost**: 20%
- **LightGBM**: 20%
- **Momentum LSTM**: 25%
- **Volatility LSTM**: 10%
- **TFT**: 25%

**However, BTC/USD crypto behaves very differently:**
- ✅ 24/7 trading (no overnight gaps)
- ✅ Higher volatility (requires different model emphasis)
- ✅ Different regime patterns (crypto cycles vs stock market cycles)
- ✅ Faster price movements (1-minute bars vs 5-minute)

**The weight optimizer finds the best ensemble mix for crypto markets.**

---

## How the Optimizer Works

The optimizer tests 8 different weight configurations:

| Configuration | XGB | LGB | MOM | VOL | TFT | Hypothesis |
|---------------|-----|-----|-----|-----|-----|------------|
| **TopstepX Baseline** | 20% | 20% | 25% | 10% | 25% | ES futures proven mix |
| **Tree-Heavy** | 30% | 30% | 15% | 10% | 15% | More weight to quick tree models for crypto volatility |
| **LSTM-Heavy** | 15% | 15% | 30% | 15% | 25% | More regime detection for crypto cycles |
| **Balanced** | 20% | 20% | 20% | 20% | 20% | Equal weight to all models |
| **Momentum-Focused** | 15% | 15% | 40% | 10% | 20% | Trend-following emphasis for crypto |
| **TFT-Focused** | 15% | 15% | 20% | 10% | 40% | Temporal pattern emphasis |
| **Vol-Aware** | 20% | 20% | 20% | 20% | 20% | Volatility regime emphasis |
| **Execution-Heavy** | 35% | 35% | 10% | 10% | 10% | Maximum tree model weight |

Each configuration is evaluated on:
1. **Accuracy**: Prediction correctness
2. **Sharpe Ratio**: Risk-adjusted returns
3. **Win Rate**: Percentage of profitable trades
4. **Profit Factor**: Gross profit / Gross loss
5. **Total Return**: Overall profitability

---

## Running the Optimizer

### Prerequisites
1. Models must be trained first:
```bash
cd scripts
python train_ensemble_optimized.py
```

2. Ensure you have validation data (uses last 20% of dataset)

### Run Optimization
```bash
cd scripts
python optimize_ensemble_weights.py
```

### Output
The optimizer will:
1. Load all 5 trained models
2. Test 8 weight configurations
3. Display results sorted by Sharpe ratio
4. Save results to `models/BTC-USD/weight_optimization_results.csv`
5. Save best weights to `models/BTC-USD/optimized_weights.txt`

### Example Output
```
================================================================================
OPTIMIZATION RESULTS
================================================================================
Configuration             Accuracy   Sharpe     Win Rate   PF      Return     Trades
------------------------------------------------------------------------------------
Tree-Heavy (Crypto Vol)      85.23%    2.145      62.34%   1.89    12.45%      1245
Momentum-Focused             84.12%    2.021      61.22%   1.76    11.23%      1189
TopstepX Baseline            84.00%    1.987      60.45%   1.72    10.89%      1201
TFT-Focused (Temporal)       83.56%    1.923      59.87%   1.68     9.98%      1156
LSTM-Heavy (Regime)          83.21%    1.891      59.12%   1.64     9.45%      1167
Balanced                     82.98%    1.834      58.76%   1.61     8.91%      1178
Vol-Aware                    82.45%    1.789      58.23%   1.58     8.34%      1145
Execution-Heavy              81.67%    1.654      56.89%   1.51     7.12%      1234

================================================================================
RECOMMENDED WEIGHTS FOR CRYPTO:
--------------------------------------------------------------------------------
Configuration: Tree-Heavy (Crypto Vol)
Weights:
  xgboost             : 0.30 (30%)
  lightgbm            : 0.30 (30%)
  momentum_lstm       : 0.15 (15%)
  volatility_lstm     : 0.10 (10%)
  tft                 : 0.15 (15%)

Performance:
  Accuracy: 85.23%
  Sharpe Ratio: 2.145
  Win Rate: 62.34%
  Profit Factor: 1.89
  Total Return: 12.45%
  Number of Trades: 1245
```

---

## Using Optimized Weights

### Option 1: Update live_trading_bot.py Manually

Edit `live_trading_bot.py` line 71-77:
```python
# BEFORE (TopstepX baseline)
MODEL_WEIGHTS = {
    'xgboost': 0.20,
    'lightgbm': 0.20,
    'momentum_lstm': 0.25,
    'volatility_lstm': 0.10,
    'tft': 0.25
}

# AFTER (Crypto-optimized)
MODEL_WEIGHTS = {
    'xgboost': 0.30,           # Increased for crypto volatility
    'lightgbm': 0.30,          # Increased for quick execution
    'momentum_lstm': 0.15,     # Decreased (less regime-driven)
    'volatility_lstm': 0.10,   # Same
    'tft': 0.15                # Decreased
}
```

### Option 2: Load Dynamically

Modify the `__init__` method in `live_trading_bot.py`:
```python
def __init__(self, symbol: str, paper_trading: bool = True,
             model_dir: str = 'models/BTC-USD',
             use_optimized_weights: bool = True):  # Add this parameter

    # ... existing code ...

    # Load weights
    if use_optimized_weights:
        self.MODEL_WEIGHTS = self.load_optimized_weights(model_dir)
        logger.info("[WEIGHTS] Using crypto-optimized weights")
    else:
        logger.info("[WEIGHTS] Using TopstepX baseline weights")
```

---

## Understanding the Results

### Sharpe Ratio (Primary Metric)
- **> 2.0**: Excellent risk-adjusted returns
- **1.5 - 2.0**: Good performance
- **< 1.5**: Consider further optimization

### Win Rate
- **> 60%**: Strong predictive accuracy
- **55-60%**: Acceptable for profitable trading
- **< 55%**: May need model retraining

### Profit Factor
- **> 1.5**: Profitable system (gross profit > 1.5x gross loss)
- **1.0 - 1.5**: Marginal profitability
- **< 1.0**: Losing system

---

## When to Re-optimize

Run the optimizer when:
1. **Market regime changes** (bull to bear, high to low volatility)
2. **After model retraining** (every 5 days with auto_retrain_scheduler.py)
3. **Performance degrades** (live Sharpe drops below 1.5)
4. **Significant BTC market shifts** (halving events, regulatory changes)

---

## Advanced: Custom Weight Ranges

To test custom weight combinations, edit `optimize_ensemble_weights.py`:

```python
weight_configs = [
    # Add your custom config:
    ("My Custom Config", 0.25, 0.25, 0.20, 0.15, 0.15),
    #                    XGB   LGB   MOM   VOL   TFT
]
```

---

## Best Practices

1. **Start with Baseline**: Always test TopstepX baseline first (proven on ES)
2. **Validate on Unseen Data**: Optimizer uses last 20% of data (walk-forward)
3. **Paper Trade First**: Test optimized weights on paper account before live
4. **Monitor Performance**: Track actual Sharpe ratio vs predicted
5. **Reoptimize Regularly**: Every 30-60 days or after major market events

---

## Integration with Auto-Retrainer

The `auto_retrain_scheduler.py` can automatically run weight optimization:

```python
# In auto_retrain_scheduler.py, after training:
if new_model_performance > old_model_performance:
    # Run weight optimizer
    os.system('python scripts/optimize_ensemble_weights.py')
    # Deploy with new weights
```

---

## Crypto-Specific Insights

Based on BTC market behavior, expect:
- **Tree models (XGB/LGB)** may perform better due to quick reversals
- **TFT** may be less effective (crypto less predictable than stock futures)
- **Momentum LSTM** important during trending periods (bull/bear runs)
- **Volatility LSTM** crucial during consolidation/ranging periods

The optimizer will discover the actual best mix for your specific BTC data!
