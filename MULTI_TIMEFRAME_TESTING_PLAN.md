# Multi-Timeframe Testing Plan

**Date**: 2026-01-04
**Status**: Processing 1m, 3m, 5m data in monthly blocks
**Reason**: 15m timeframe showed no edge (-0.51R across 8 windows)

---

## Background

### 15m Results (FAILED)
- **Average expectancy**: -0.51R across 8 windows
- **Total trades**: 110 over 4 years (13.8/window average)
- **Win rate**: 20.8%
- **Profitable windows**: 1 out of 8
- **Verdict**: No exploitable edge on BTC 15m

### User Request
> "need to try BTC data at 1min, 3min, and 5min"

**Hypothesis**: Faster timeframes = more trading opportunities = higher frequency testing

---

## Current Approach: Monthly Block Processing

### Problem with Original Approach
- Processing 2.3M bars (1m data) all at once caused memory/time issues
- Features with 200-bar lookback windows are expensive to calculate

### Solution: Monthly Blocks
1. **Split** raw data into monthly chunks
2. **Calculate features** for each month with 200-bar lookback overlap
3. **Save** monthly feature files
4. **Combine** monthly files into full dataset
5. **Create** 8 rolling windows for walk-forward validation

### File Structure
```
data/
├── features_monthly/
│   ├── 1m/
│   │   ├── 2021-01.csv
│   │   ├── 2021-02.csv
│   │   ├── ... (60 months total)
│   │   └── 2025-12.csv
│   ├── 3m/
│   │   └── (same structure)
│   └── 5m/
│       └── (same structure)
├── features/
│   ├── btc_1m_features.csv   (combined from monthly)
│   ├── btc_3m_features.csv
│   └── btc_5m_features.csv
└── windows_1m/
    ├── window_1_train.csv
    ├── window_1_val.csv
    ├── ... (8 windows)
    └── window_8_val.csv
```

---

## Expected Trade Frequencies

Based on 15m results (13.8 trades/window), projecting for faster timeframes:

| Timeframe | Bars/Window | Expected Trades | Frequency Ratio |
|-----------|-------------|-----------------|-----------------|
| **15m** (baseline) | ~17,000 | **13.8** | 1x |
| **5m** | ~51,000 | **40-60** | 3x |
| **3m** | ~85,000 | **70-100** | 5x |
| **1m** | ~255,000 | **200-300** | 15x |

**Goal**: Find timeframe with:
- Sufficient trade frequency (30+ trades/window)
- Positive expectancy (>+0.20R average)
- Consistent across windows (5+ out of 8 positive)

---

## Features (15 Total, Winsorized)

Same lean statistical features across all timeframes:

### Volatility Regime (5)
1. **ATR** (14-period) - Absolute volatility
2. **ATR Percentile** (200-bar rolling) - Volatility regime
3. **Rolling Std** (20-period) - Returns volatility
4. **BB Width** - Bollinger Band width (normalized)
5. **HL Range %** - High-Low range / close

### Trend Structure (4)
6. **ADX** (14-period) - Trend strength
7. **LR Slope** (20-bar) - Linear regression slope
8. **VWAP Deviation** - Distance from VWAP (mean reversion)
9. **Hurst Exponent** (100-bar) - Trend persistence

### Distribution (3)
10. **Returns Skew** (20-period) - Directional bias
11. **Returns Kurtosis** (20-period) - Fat tails
12. **Max Adverse Excursion** (20-bar) - Recent drawdown

### Optional (3)
13. **Volume Z-Score** - Volume anomalies
14. **Approx Entropy** - Market randomness (disabled for 1m due to cost)
15. **US Session** - Time of day (13:00-21:00 UTC)

**All features winsorized** at 1st/99th percentile to prevent outliers from dominating.

---

## Walk-Forward Validation

### 8 Rolling Windows (Expanding Window)
- **Window 1**: Train 2021 → Val Q1-Q2 2022
- **Window 2**: Train 2021-H1'22 → Val Q3-Q4 2022
- **Window 3**: Train 2021-2022 → Val Q1-Q2 2023
- **Window 4**: Train 2021-H1'23 → Val Q3-Q4 2023
- **Window 5**: Train 2021-2023 → Val Q1-Q2 2024
- **Window 6**: Train 2021-H1'24 → Val Q3-Q4 2024
- **Window 7**: Train 2021-2024 → Val Q1-Q2 2025
- **Window 8**: Train 2021-H1'25 → Val Q3-Q4 2025

### Why This Works
- Tests across different market regimes (bull, bear, chop)
- Expanding training set mimics real-world deployment
- Prevents overfitting to single market condition

---

## Testing Procedure

### Step 1: Generate Features (IN PROGRESS)
```bash
python scripts/create_features_monthly.py
```

**Current status**:
- 1m data: Processing (8/60 months done)
- 3m data: Queued
- 5m data: Queued

**ETA**: ~30-60 minutes total

---

### Step 2: Test Each Timeframe
```bash
# Test 1m
python scripts/test_all_windows.py --timeframe 1m

# Test 3m
python scripts/test_all_windows.py --timeframe 3m

# Test 5m
python scripts/test_all_windows.py --timeframe 5m
```

**Each test runs**:
- 8 windows × aggressive statistical baseline
- Outputs: Trades, Win Rate, Expectancy, P&L per window
- Saves: `results/walkforward_1m.csv`, etc.

---

### Step 3: Compare All Timeframes
```bash
python scripts/test_all_windows.py --all
```

**Outputs**:
- Comparison table across all timeframes
- Best timeframe recommendation
- Verdict: PASS / MARGINAL / FAIL

**Saves**: `results/timeframe_comparison.csv`

---

## Aggressive Statistical Baseline (Same for All Timeframes)

### Risk Parameters
- **Account equity**: $100,000
- **Risk per trade**: 3% ($3,000)
- **ATR stop**: 0.8 ATR (tight)
- **ATR target**: 2.0 ATR (wide for runners)
- **MEP giveback**: 0.4 ATR (protect profits)
- **ADX minimum**: 12 (loose - allow weak trends)
- **ADX full size**: 18 (full size at moderate trend)
- **Max consecutive losses**: 4 (aggressive)
- **Max daily loss**: 6% ($6,000)
- **Vol spike threshold**: 2.5 (tolerate expansions)

### Entry Paths (Multiple, Loosened from Conservative)

**LONG Entries** (4 paths):
1. **Trend**: ADX > 15 + slope > 0 OR Hurst > 0.52 + slope > 0
2. **Mean Reversion**: Hurst < 0.48 + below VWAP + low vol
3. **Breakout**: High vol (ATR > 70th %) + bullish momentum
4. **Bounce**: Below VWAP + bullish momentum + normal vol

**SHORT Entries** (4 paths):
1. **Trend**: ADX > 15 + slope < 0 OR Hurst > 0.52 + slope < 0
2. **Mean Reversion**: Hurst < 0.48 + above VWAP + low vol
3. **Breakout**: High vol + bearish momentum
4. **Rejection**: Above VWAP + bearish momentum + normal vol

### Regime Filter (Loosened)
- **Panic** (expansion + chop + fat tails): BLOCK TRADING
- **All other regimes**: ALLOW TRADING with position scalars:
  - Expansion + trend: 1.2x (larger size)
  - Normal: 1.0x
  - Compression: 0.8-0.9x (slightly reduced)

**Key difference from conservative**: Only extreme panic blocked, everything else tradeable.

---

## Success Criteria

### Per-Timeframe
- **Strong edge**: Avg expectancy > +0.20R → Deploy to paper trading
- **Weak edge**: Avg expectancy 0 to +0.20R → Consider optimization or ML
- **No edge**: Avg expectancy < 0 → Try different timeframe/asset

### Overall (If All Fail)
- Try higher timeframes (1h, 4h)
- Try different asset (ETH/USD, SPY)
- Accept BTC systematic trading not viable with simple rules
- Consider ML ensemble (LightGBM) if marginal

---

## Expected Outcomes

### Scenario A: 1m or 3m Shows Edge
**If avg expectancy > +0.20R**:
- Deploy to paper trading on Alpaca
- Run for 3 weeks (30+ trades)
- If paper validates → deploy real money
- **Timeline**: 4-6 weeks to live trading

### Scenario B: Marginal Edge (0 to +0.20R)
**If avg expectancy +0.10R to +0.20R**:
- Try LightGBM ensemble on best timeframe
- See if ML improves by +0.10-0.15R
- If improved → paper trade
- **Timeline**: 2-3 weeks to decision

### Scenario C: No Edge Anywhere
**If all timeframes negative**:
- Conclusion: BTC lower timeframes not systematically tradeable
- Options:
  1. Try 1h or 4h (less noise)
  2. Try ETH/USD or different crypto
  3. Try traditional assets (SPY, QQQ)
  4. Pivot to discretionary trading
- **Timeline**: 1 day to pivot decision

---

## Current Status

### Completed ✅
- [x] Downloaded 5 years BTC data (2021-2026)
- [x] Created 15 statistical features (winsorized)
- [x] Built aggressive statistical baseline
- [x] Tested 15m (FAILED: -0.51R)
- [x] Created monthly block processing script
- [x] Modified test script for multi-timeframe

### In Progress 🔄
- [ ] Generate features for 1m (8/60 months done)
- [ ] Generate features for 3m
- [ ] Generate features for 5m

### Pending ⏳
- [ ] Create rolling windows for 1m, 3m, 5m
- [ ] Test statistical baseline on 1m
- [ ] Test statistical baseline on 3m
- [ ] Test statistical baseline on 5m
- [ ] Compare all timeframes
- [ ] Document final recommendation

---

## Next Actions (After Feature Generation Completes)

1. **Immediate** (30 min):
   - Run `python scripts/test_all_windows.py --all`
   - Review timeframe comparison
   - Identify best timeframe

2. **If Edge Found** (1 day):
   - Review trade distribution
   - Check for data snooping
   - Deploy to Alpaca paper trading

3. **If No Edge** (1 day):
   - Try 1h timeframe (higher quality signals)
   - Or pivot to different asset
   - Document lessons learned

---

## Risk of This Approach

### Potential Issues
1. **Data snooping**: Testing multiple timeframes increases false discovery risk
2. **Overfitting**: Aggressive rules may be too fitted to 15m failure
3. **Execution slippage**: Faster timeframes = more sensitive to fills
4. **False positives**: With 4 timeframes × 8 windows = 32 tests, expect 1-2 false positives

### Mitigation
- Require >50% profitable windows (not just avg expectancy)
- Paper trade for 30+ trades before live
- Use conservative position sizing initially
- Monitor live vs backtest performance closely

---

**STATUS**: Waiting for feature generation to complete (ETA: 30-60 min)

**NEXT**: Test all timeframes and compare results
