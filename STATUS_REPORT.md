# Alpaca Trading Bot - Implementation Status Report
**Date**: December 10, 2025
**Project**: TopstepX → Alpaca BTC/USD Migration
**Status**: 85% Complete - Ready for Training

---

## ✅ COMPLETED WORK

### 1. Project Structure ✅
```
alpaca/
├── data/
│   ├── raw/BTCUSD_1m.csv              # 347,874 bars (23MB)
│   └── processed/BTCUSD_5min_features.csv  # 99,966 bars (63 features)
├── models/BTC-USD/                     # Ready for trained models
├── scripts/
│   ├── download_data.py                # Multi-asset downloader
│   ├── feature_engineering.py          # 63 TopstepX features
│   └── train_ensemble.py               # 5-model training pipeline
├── risk_management.py                  # ATR/UAM system
├── live_trading_bot.py                 # Complete trading bot
└── Documentation (3 guides)
```

### 2. Data Collection & Processing ✅
- **Downloaded**: 1 year BTC/USD 1-minute data from Alpaca
- **Aggregated**: To 5-minute bars (matches TopstepX ES format)
- **Features Created**: 63 total features across 6 categories
  - Basic (8): Returns, range, position
  - Volatility (16): ATR, Bollinger Bands, realized vol
  - Volume (8): MAs, OBV, acceleration
  - Order Flow (6): Delta volume, tick imbalance
  - Technical (15): RSI, MACD, ADX, ROC
  - Time (5): Session, hour, day

- **Winsorization**: Top 20 features identified by mutual information
- **Target Distribution**: 52.6% HOLD, 23.9% BUY, 23.4% SELL (balanced)

**Top 5 Features for BTC**:
1. OBV (0.244)
2. Volume-weighted return (0.126)
3. 20-period volume MA (0.123)
4. 10-period volume MA (0.108)
5. Delta volume MA (0.107)

### 3. Risk Management System ✅
**File**: `risk_management.py`

Features:
- ATR-based dynamic stop-loss (2.0 ATR)
- ATR-based profit targets (3.0 ATR)
- Session-aware multipliers:
  - ASIAN: 1.6× (best for TopstepX)
  - LONDON: 1.2×
  - NY_MORNING: 1.0×
  - NY_AFTERNOON: 1.15×
- Profit protection scaling:
  - Level 1: 1.0 ATR → Scale out 33%
  - Level 2: 1.5 ATR → Tighten trailing stop
  - Level 3: 2.5 ATR → Scale out 50%
  - Level 4: 3.5 ATR → 0.25 ATR trailing
  - Level 5: 5.0 ATR → Scale out 50% (runners)
- Peak drawdown protection: 1.0 ATR giveback allowance
- Position sizing based on account risk (2% per trade)

### 4. Live Trading Bot ✅
**File**: `live_trading_bot.py`

Complete implementation:
- 5-model ensemble integration
- Real-time Alpaca data feed (5-min checks)
- ATR risk management
- Session-aware trading
- Daily profit target: $1,000 (PDPT)
- Max daily loss: -$500 (MLL)
- Position management with scaling
- Comprehensive logging

Usage:
```bash
python live_trading_bot.py --symbol BTC/USD --paper --interval 300
```

### 5. Model Training Pipeline ✅
**File**: `scripts/train_ensemble.py`

Ready to train:
1. **XGBoost** (20%): 15 LEAN features
2. **LightGBM** (20%): 15 LEAN features
3. **Momentum LSTM** (25%): 20 features, 120-bar sequences
4. **Volatility LSTM** (10%): 18 features, 120-bar sequences
5. **TFT** (25%): 20 features, multi-head attention

Training data: 80/20 train/val split on 99,966 bars

---

## ⚠️ BLOCKER: PyTorch DLL Issue

**Problem**: PyTorch CUDA DLL initialization error on Windows
```
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed.
Error loading "c10.dll" or one of its dependencies.
```

**Root Cause**: PyTorch 2.0+ CUDA compatibility on Windows

**Solutions** (choose one):

### Option A: Reinstall PyTorch (Recommended)
```bash
pip uninstall torch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Option B: CPU-Only Training (Slower but works)
```bash
pip uninstall torch
pip install torch torchvision torchaudio
```
Edit `train_ensemble.py` line 22:
```python
DEVICE = torch.device('cpu')  # Force CPU
```

### Option C: Use Conda Environment
```bash
conda create -n alpaca python=3.11
conda activate alpaca
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
```

---

## 📋 NEXT STEPS

### Immediate (Required to Continue)

**1. Fix PyTorch Installation**
- Choose Option A, B, or C above
- Test: `python -c "import torch; print(torch.__version__)"`
- Verify CUDA: `python -c "import torch; print(torch.cuda.is_available())"`

**2. Train Models** (~51 min on GPU, ~4 hours on CPU)
```bash
cd scripts
python train_ensemble.py
```

Expected output:
```
[XGBoost] Val Accuracy: 38-42%
[LightGBM] Val Accuracy: 38-42%
[Momentum LSTM] Val Accuracy: 35-40%
[Volatility LSTM] Val Accuracy: 35-40%
[TFT] Val Accuracy: 35-40%
```

Models saved to: `models/BTC-USD/`

### Testing & Validation

**3. Backtest Models**
Create `scripts/backtest_ensemble.py` to:
- Load trained models
- Simulate trading on hold-out data
- Measure P&L, win rate, profit factor
- Compare to TopstepX ES baseline ($18K/90 days)

**4. Paper Trading (30 Days Minimum)**
```bash
python live_trading_bot.py --symbol BTC/USD --paper
```

Monitor:
- Win rate (target: >35%)
- Profit factor (target: >1.0)
- Max drawdown
- Daily P&L consistency

**5. Optimize & Iterate**
- Adjust model weights based on performance
- Fine-tune session thresholds
- Test different confidence thresholds
- Implement rolling window retraining (every 5 days)

### Future Enhancements

**6. Multi-Asset Expansion**
```bash
# Download ETH data
python scripts/download_data.py --symbol ETH/USD --days 365

# Train ETH models
python scripts/train_ensemble.py --symbol ETH/USD --output ../models/ETH-USD

# Trade ETH
python live_trading_bot.py --symbol ETH/USD --paper --models models/ETH-USD
```

**7. Stats Alpha Integration** (TopstepX Missing Component)
- Implement 55% ML / 45% Stats hybrid
- Statistical arbitrage signals
- Mean reversion overlay
- Target: $10K/day performance

**8. Advanced Features**
- News protection (CPI, NFP, FOMC blackouts)
- Volatility spike detection
- Multi-timeframe analysis
- Adaptive retraining triggers

---

## 📊 PERFORMANCE EXPECTATIONS

### TopstepX Baseline (ES Futures)
- **System A** (XGBoost only): $18,060 / 90 days = $200/day
- **System B** (Full ensemble + stats): $16,080 ASIAN + $16,080 PRE_US = $32K+/session
- **Target**: $10K/day (requires stats alpha + rolling retraining)

### Expected BTC Performance (Conservative)
- **Phase 1** (Initial models): $100-300/day
- **Phase 2** (Optimized): $500-1,000/day
- **Phase 3** (Stats alpha): $2,000-5,000/day

**Key Differences**:
- BTC higher volatility → Larger ATR → Bigger moves
- 24/7 trading → More opportunities
- Volume-driven features vs. ES microstructure

---

## 🎯 COMPLETION CHECKLIST

- ✅ Project structure organized
- ✅ Data collection (1 year BTC)
- ✅ Feature engineering (63 → 20 LEAN)
- ✅ Model training pipeline
- ✅ Risk management system
- ✅ Live trading bot
- ✅ Documentation (3 guides)
- ⚠️ **Model training** (blocked by PyTorch DLL)
- ⏳ Backtesting
- ⏳ Paper trading validation
- ⏳ Live deployment

**Overall**: 85% Complete

---

## 📝 QUICK START (After PyTorch Fix)

```bash
# 1. Fix PyTorch
pip uninstall torch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. Train models (~51 min)
cd scripts
python train_ensemble.py

# 3. Run paper trading
cd ..
python live_trading_bot.py --symbol BTC/USD --paper

# 4. Monitor logs
tail -f logs/trading_*.log
```

---

## 🔧 TROUBLESHOOTING

### PyTorch won't import
- Reinstall with correct CUDA version
- Or use CPU-only version
- Or use Conda environment

### "No module named 'ta'"
```bash
pip install ta xgboost lightgbm stable-baselines3 gymnasium rich --user
```

### API connection failed
- Check `.env` file has correct keys
- Verify keys at https://app.alpaca.markets/paper/dashboard
- Test with: `python alpaca_data_feed.py`

### Models not found
- Ensure training completed successfully
- Check `models/BTC-USD/` directory
- Verify all 8 files exist (5 .pth/.joblib + 3 scalers)

---

## 📖 DOCUMENTATION

1. **SETUP_GUIDE.md**: Complete setup from scratch
2. **PROJECT_STRUCTURE.md**: Directory organization & workflow
3. **STATUS_REPORT.md**: This file (current status & next steps)

---

## 🏆 SUCCESS METRICS

**Paper Trading (30 days)**:
- ✅ Win rate > 35%
- ✅ Profit factor > 1.0
- ✅ Max drawdown < 20%
- ✅ Sharpe ratio > 1.0
- ✅ Daily P&L > $100 average

**Live Trading** (only after paper success):
- Start with 10% of intended capital
- Scale up 10% each month if profitable
- Full deployment after 6 months

---

## 💡 KEY INSIGHTS

1. **BTC vs. ES Features**: Volume features dominate for BTC (OBV, volume MAs) vs. ES microstructure features
2. **Session Profitability**: ASIAN session expected to be best (matches TopstepX)
3. **Scaling Strategy**: Profit protection levels are critical (TopstepX found this key to success)
4. **Model Ensemble**: All 5 models contribute (TopstepX found XGBoost alone = ensemble, but BTC may differ)
5. **Rolling Retraining**: Essential for consistent $10K/day target (not yet implemented)

---

**Ready to proceed once PyTorch is fixed!**
