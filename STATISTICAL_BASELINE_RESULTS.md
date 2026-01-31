# Statistical Baseline Results - Window 1

**Date**: 2026-01-04
**Test**: Pure statistical rules (no ML)
**Data**: Window 1 VAL (Q1-Q2 2022, 17,277 bars)

---

## Results Summary

| Metric | Value | Status |
|--------|-------|--------|
| **Total Trades** | 5 | ❌ Too few |
| **Win Rate** | 20.0% | ❌ Poor |
| **Expectancy** | **-0.48R** | ❌ Negative |
| **Total P&L** | -$39.61 | ❌ Losing |
| **Sharpe Ratio** | -7.68 | ❌ Terrible |
| **Bars Blocked** | 17,147 / 17,277 (99.2%) | ❌ Too strict |

---

## What Happened

### Problem: Rules Too Conservative

The statistical baseline blocked **99.2% of all bars** (17,147 out of 17,277).

**Why**:
1. Regime filter blocked choppy markets (ADX < 18)
2. Risk manager blocked low confidence setups
3. Zero-volume filter (though caught 0 bars this time)

**Result**: Only 5 trades in 6 months of data

---

### The 5 Trades

All 5 trades happened in early January 2022:

| # | Type | Result | R-Multiple | Reason |
|---|------|--------|------------|--------|
| 1 | ? | Loss | -0.95R | ? |
| 2 | ? | Loss | -0.95R | ? |
| 3 | ? | Loss | -0.95R | ? |
| 4 | ? | Loss | -0.95R | ? |
| 5 | ? | Win | +1.38R | ? |

**Pattern**: 4 losses in a row, then 1 win

**This suggests**: Market conditions in Q1-Q2 2022 were unfavorable for trend following

---

## Root Cause Analysis

### 1. 2022 Was a Bear Market

**Market Context (Q1-Q2 2022)**:
- Jan 2022: BTC $47k → $35k (-25%)
- Feb-Jun 2022: Choppy grind down
- By Jun 2022: BTC reached $20k

**This is**: Choppy downtrend - worst environment for trend strategies

**Our filters correctly identified**: NOT trending conditions

---

### 2. ADX Filter Blocked Most Trades

ADX < 18 means "choppy market" → no trade

**2022 Q1-Q2 was mostly choppy** → filter worked as intended

But this means: **No trades = no performance data**

---

### 3. Trade Frequency Problem

**5 trades in 6 months** = 0.83 trades/month

This is:
- ✅ Correct behavior (don't trade chop)
- ❌ Insufficient data to validate anything

**Need**: More forgiving entry rules OR accept low frequency

---

## Diagnosis

### The Statistical Baseline Did Its Job

**It detected**:
- Choppy market (ADX < 18)
- High volatility with no trend
- Unfavorable risk/reward

**It decided**: Sit out

**This is NOT a bug** - it's the system working as designed.

---

### But We Can't Validate on 5 Trades

With only 5 trades:
- Negative expectancy could be random noise
- Win rate 20% could be bad luck
- Can't draw any conclusions

**Need**: Either loosen rules OR test across multiple windows

---

## What To Do Next

### Option 1: Loosen Entry Rules (RECOMMENDED)

**Current rules** (too strict):
```python
# LONG: Need ALL of:
- slope > 0.0001 (uptrend)
- ADX >= 25 (strong trend)
- Hurst > 0.55 (trending market)

# This is VERY rare in BTC
```

**Proposed loosened rules**:
```python
# LONG: Need ANY of:
- (ADX >= 20 AND slope > 0) OR
- (Hurst > 0.55 AND slope > 0) OR
- (Mean reverting AND below VWAP AND vol < 60th percentile)

# More opportunities, still disciplined
```

**Expected**: 20-40 trades per window instead of 5

---

### Option 2: Test Across All 8 Windows (ALTERNATIVE)

Don't change rules, just test on more data:

- Window 1 (Q1-Q2 2022): Bear market → few trades
- Window 2 (Q3-Q4 2022): Recovery → maybe more
- Window 3 (Q1-Q2 2023): Bull run → expect more
- Etc.

**Average across all windows** to get robust estimate

---

### Option 3: Accept Low Frequency (NOT RECOMMENDED)

If we keep ultra-conservative rules:
- 5-10 trades per 6 months
- 10-20 trades per year
- Need 3-5 years to collect 50 trades

**Problem**: Can't validate quickly enough

---

## Recommended Action

### Immediate (Next 30 min)

**1. Loosen entry rules in statistical_baseline.py**:

```python
# Change from:
long_trend = trend_up and strong_trend and trending_market

# To:
long_trend = (trend_up and moderate_trend) or \
             (trend_up and trending_market) or \
             (trend_up and adx >= 20)
```

**2. Re-run Window 1 VAL**:
```bash
python trading/statistical_baseline.py
```

**3. Check results**:
- Target: 20-40 trades
- Target: Expectancy > +0.10R
- If achieved → Test across all 8 windows

---

### If Loosened Rules Still Fail

**Then**:
1. Try Window 2-8 (different market conditions)
2. If still negative across multiple windows → **Accept no edge**
3. Move to:
   - Different timeframe (1h, 4h)
   - Different asset (ETH, SOL)
   - Or accept BTC can't be systematically traded

---

## Key Insights

### What We Learned

1. **2022 Q1-Q2 was choppy bear market**
   - Correct to block most trades
   - But left us with insufficient data

2. **Conservative filters work as intended**
   - Protected from bad conditions
   - But may be TOO conservative

3. **Need more trades to validate**
   - 5 trades = noise
   - 30+ trades = signal
   - 100+ trades = confident

4. **Walk-forward validation is critical**
   - Can't rely on single window
   - Need to test across bull + bear + chop

---

## Next Steps

### Path A: Loosen Rules + Re-test (1 hour)
1. Modify entry logic
2. Re-run Window 1
3. If better → Run windows 2-8
4. If average >+0.15R → Try LightGBM
5. If average <0 → No edge

### Path B: Test All Windows As-Is (2 hours)
1. Keep strict rules
2. Run baseline across all 8 windows
3. Average expectancy across windows
4. If positive → Deploy
5. If negative → Try Path A

---

## Comparison to Previous Results

| Strategy | Timeframe | Trades | Win Rate | Expectancy |
|----------|-----------|--------|----------|------------|
| Simple EMA | 5m train | 9 | 33% | -0.34R |
| Simple EMA | 15m train | 15 | 47% | +0.36R ✅ |
| Simple EMA | 15m val | 5 | 20% | -1.25R ❌ |
| **Statistical** | **15m val** | **5** | **20%** | **-0.48R** ❌ |

**Pattern**: All strategies struggle on 2022 H1 data (choppy bear market)

**Hypothesis**: 2022 H1 is a "dead zone" for systematic trading

**Test**: Try Window 2 (2022 H2 - recovery period)

---

**Status**: Statistical baseline tested, too conservative

**Blocker**: Insufficient trades (5) to validate

**Next**: Loosen rules OR test more windows

**ETA**: 1-2 hours to decision point
