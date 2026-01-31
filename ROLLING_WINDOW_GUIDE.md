# Rolling Window Retraining Guide

## Why Rolling Windows Are Critical for Crypto

Unlike traditional markets, crypto markets evolve rapidly:
- **Volatility regimes** change weekly
- **Market participants** shift constantly
- **Patterns** that worked last month may not work today
- **Overfitting** to old data is a death sentence

**Solution**: Train only on recent data (rolling window)

---

## Two-Window System

### 1. Fixed Rolling Window (Default)

**File**: `scripts/rolling_window_trainer.py`

**Concept**: Always train on last N days (default: 20)

**Benefits**:
- Prevents overfitting to ancient data
- Adapts to recent market patterns
- Fast retraining (~30 min vs 51 min full training)
- Walk-forward validation

**Usage**:
```bash
cd scripts

# Default: 20-day window
python rolling_window_trainer.py

# Custom window: 15 days
python rolling_window_trainer.py --lookback 15

# Shorter window for high volatility periods
python rolling_window_trainer.py --lookback 10
```

**Window Size Guidelines**:
| Market Condition | Window | Reason |
|-----------------|--------|---------|
| High volatility | 10-15 days | Fast adaptation needed |
| Normal | 20 days | Balance stability & adaptation |
| Low volatility | 25-30 days | More data for patterns |

### 2. Adaptive Volatility Window (Recommended)

**File**: `scripts/rolling_window_trainer.py --adaptive`

**Concept**: Automatically adjusts window based on volatility

**How It Works**:
1. Measures recent ATR vs. average ATR
2. Detects volatility regime (high/normal/low)
3. Adjusts training window:
   - **High volatility** (>1.5x avg): 5 days → Rapid adaptation
   - **Normal** (0.7-1.5x avg): 15 days → Balanced
   - **Low volatility** (<0.7x avg): 25 days → Stability

**Usage**:
```bash
cd scripts
python rolling_window_trainer.py --adaptive
```

**Example Output**:
```
[VOLATILITY] Recent ATR: 750.00
[VOLATILITY] Avg ATR: 500.00
[VOLATILITY] Ratio: 1.50x
[VOLATILITY] Regime: NORMAL
[WINDOW] Using 15-day lookback
```

**When ATR spikes (1.80x)**:
```
[REGIME CHANGE] NORMAL → HIGH_VOL
[WINDOW CHANGE] 15 days → 5 days
```

---

## Automated Retraining Scheduler

**File**: `auto_retrain_scheduler.py`

**Concept**: Automatically retrain every N days (default: 5)

**Features**:
- ✅ Runs daily at midnight UTC
- ✅ Downloads latest data
- ✅ Retrains on rolling window
- ✅ Compares new vs old performance
- ✅ Only deploys if better (or within 1%)
- ✅ Auto-backup old models
- ✅ Email/log notifications

### Setup Automated Retraining

**Option 1: Run as Background Service** (Linux/Mac)
```bash
# Start scheduler (runs forever)
nohup python auto_retrain_scheduler.py --interval 5 --lookback 20 > logs/scheduler.log 2>&1 &

# Check logs
tail -f logs/scheduler.log

# Stop scheduler
ps aux | grep auto_retrain_scheduler.py
kill <PID>
```

**Option 2: Run as Windows Service**
```bash
# Install as Windows service
python auto_retrain_scheduler.py --install-service

# Start service
sc start AlpacaAutoRetrain

# Check logs
type logs\autotrain_*.log
```

**Option 3: Manual Trigger** (for testing)
```bash
# Run once and exit
python auto_retrain_scheduler.py --once

# This will:
# 1. Check if retraining needed (based on --interval days)
# 2. Backup current models
# 3. Download latest data
# 4. Retrain models
# 5. Compare performance
# 6. Deploy only if better
```

### Scheduler Parameters

```bash
python auto_retrain_scheduler.py \
  --interval 5 \        # Retrain every 5 days
  --lookback 20 \       # Use 20-day window
  --adaptive            # Enable adaptive window (optional)
```

**Recommended Settings**:
| Strategy | Interval | Lookback | Adaptive |
|----------|----------|----------|----------|
| Conservative | 7 days | 25 days | No |
| **Balanced** (recommended) | **5 days** | **20 days** | **Yes** |
| Aggressive | 3 days | 15 days | Yes |
| Ultra-aggressive | Daily | 10 days | Yes |

---

## Workflow Integration

### Complete Automated Trading System

```
┌─────────────────────────────────────────────┐
│  Auto-Retrain Scheduler (runs daily)       │
│  • Checks if 5 days since last training    │
│  • Downloads latest data                   │
│  • Retrains models (rolling window)        │
│  • Deploys if better                       │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│  Live Trading Bot (runs 24/7)              │
│  • Loads latest models                     │
│  • Trades on Alpaca                        │
│  • Uses ATR risk management                │
└─────────────────────────────────────────────┘
```

### Setup (One-Time)

```bash
# 1. Initial training
cd scripts
python train_ensemble.py

# 2. Start auto-retrain scheduler
cd ..
python auto_retrain_scheduler.py --interval 5 --lookback 20 --adaptive &

# 3. Start live trading bot
python live_trading_bot.py --symbol BTC/USD --paper &

# Done! Bot trades 24/7, models retrain every 5 days automatically
```

### Monitoring

```bash
# Watch trading activity
tail -f logs/trading_*.log

# Watch retraining activity
tail -f logs/autotrain_*.log

# Check current model performance
cat models/BTC-USD/training_metadata.json
```

---

## Performance Tracking

Every retraining saves metadata:

**File**: `models/BTC-USD/training_metadata.json`

**Contents**:
```json
{
  "trained_date": "2025-12-10T15:30:00",
  "lookback_days": 20,
  "validation_pct": 0.2,
  "train_bars": 15973,
  "val_bars": 3994,
  "accuracies": {
    "xgboost": 0.4125,
    "lightgbm": 0.4089,
    "momentum_lstm": 0.3845,
    "volatility_lstm": 0.3732,
    "tft": 0.3912
  },
  "date_range": {
    "start": "2025-11-20 00:00:00",
    "end": "2025-12-10 00:00:00"
  }
}
```

### Track Model Performance Over Time

```bash
# Create performance tracker
cat > track_performance.sh << 'EOF'
#!/bin/bash
echo "Training History:"
echo "Date,XGBoost,LightGBM,Momentum,Vol,TFT,Avg"

for backup in models/BTC-USD/backups/*/training_metadata.json; do
  if [ -f "$backup" ]; then
    python -c "
import json
with open('$backup') as f:
    data = json.load(f)
    acc = data['accuracies']
    avg = sum(acc.values()) / len(acc)
    print(f\"{data['trained_date']},{acc['xgboost']:.4f},{acc['lightgbm']:.4f},{acc['momentum_lstm']:.4f},{acc['volatility_lstm']:.4f},{acc['tft']:.4f},{avg:.4f}\")
"
  fi
done
EOF

chmod +x track_performance.sh
./track_performance.sh
```

---

## Best Practices

### When to Retrain

**Definitely Retrain**:
- ✅ Every 5 days (scheduled)
- ✅ After major market events (Fed announcements, black swans)
- ✅ When performance drops >10% from backtest
- ✅ After large volatility regime changes

**Don't Retrain**:
- ❌ Daily (too frequent, random noise)
- ❌ After 1-2 bad trades (variance)
- ❌ When models are working well

### Window Size Selection

**Too Short** (<5 days):
- ⚠️ Overfits to recent noise
- ⚠️ Unstable predictions
- ⚠️ High variance

**Too Long** (>30 days):
- ⚠️ Includes stale patterns
- ⚠️ Slow to adapt
- ⚠️ Lower performance

**Just Right** (15-20 days):
- ✅ Balances stability & adaptation
- ✅ Enough data for patterns
- ✅ Recent enough to be relevant

### Adaptive Window Advantages

**Traditional Fixed Window**:
```
Normal volatility: 20 days ✓
High volatility:   20 days ✗ (too slow to adapt)
Low volatility:    20 days ✗ (overfits to noise)
```

**Adaptive Window**:
```
Normal volatility: 15 days ✓
High volatility:    5 days ✓ (fast adaptation)
Low volatility:    25 days ✓ (stability from more data)
```

---

## Troubleshooting

### Issue: New Models Worse Than Old

**Symptoms**:
```
[COMPARE] Old avg: 0.4100 | New avg: 0.3850 | Diff: -0.0250
[WARNING] New models are worse - restoring backup
```

**Causes**:
- Recent data has different patterns
- Too short training window
- Market regime change

**Solutions**:
1. Increase lookback window (20 → 25 days)
2. Wait another period before retraining
3. Use adaptive window to auto-adjust

### Issue: Retraining Too Slow

**Symptoms**: Training takes >1 hour

**Solutions**:
1. Reduce epochs (15 → 10) in `rolling_window_trainer.py`
2. Reduce batch size (256 → 128)
3. Use GPU acceleration
4. Reduce lookback window

### Issue: Scheduler Not Running

**Check**:
```bash
# Linux/Mac
ps aux | grep auto_retrain

# Windows
tasklist | findstr python
```

**Restart**:
```bash
python auto_retrain_scheduler.py --interval 5 &
```

---

## Advanced: Multi-Timeframe Rolling Windows

For maximum performance, train different models on different windows:

```python
# Short-term models (fast adaptation)
python rolling_window_trainer.py --lookback 10 --output models/BTC-USD/short

# Medium-term models (balanced)
python rolling_window_trainer.py --lookback 20 --output models/BTC-USD/medium

# Long-term models (stability)
python rolling_window_trainer.py --lookback 30 --output models/BTC-USD/long

# Ensemble all 3 in trading bot
# Weight: 40% short + 40% medium + 20% long
```

---

## Summary

**Key Takeaways**:
1. ✅ **Always use rolling windows** for crypto (prevents overfitting)
2. ✅ **Retrain every 5 days** (sweet spot for crypto)
3. ✅ **Use adaptive windows** (auto-adjusts to volatility)
4. ✅ **Automate retraining** (set it and forget it)
5. ✅ **Track performance** (compare old vs new models)
6. ✅ **Backup before deploying** (safety net)

**Quick Start**:
```bash
# One-command setup
python auto_retrain_scheduler.py --interval 5 --lookback 20 --adaptive
```

Your models will now automatically adapt to crypto's ever-changing dynamics!
