# Train/Val/Test Methodology for Multi-Timeframe Selection

**Date**: 2026-01-04
**Purpose**: Prevent data snooping when selecting best timeframe

---

## The Problem

When testing multiple timeframes (1m, 3m, 5m, 15m) to find which one has edge, we risk **data snooping**:

- Test 4 timeframes × 8 windows = 32 independent tests
- Expected false discoveries: ~1-2 positive results even if no true edge exists
- If we use the same data to both SELECT and VALIDATE the timeframe, we're cheating

---

## The Solution: Proper Train/Val/Test Split

### 3-Way Split for Each Window

Instead of just Train/Val, we split each 6-month validation period into:

1. **TRAIN** - Historical data for parameter fitting (not used for statistical baseline)
2. **VAL (3 months)** - For selecting which timeframe to use
3. **TEST (3 months)** - Holdout set, touched only ONCE for final verification

### Example: Window 1

```
TRAIN:  2021-01-01 to 2021-12-31  (12 months)
VAL:    2022-01-01 to 2022-03-31  (3 months) ← Test all timeframes here
TEST:   2022-04-01 to 2022-06-30  (3 months) ← Only test winner here
```

### All 8 Windows

| Window | Train Period | Val Period (Selection) | Test Period (Holdout) |
|--------|--------------|------------------------|----------------------|
| 1 | 2021 (12mo) | Q1 2022 (3mo) | Q2 2022 (3mo) |
| 2 | 2021-H1'22 (18mo) | Q3 2022 (3mo) | Q4 2022 (3mo) |
| 3 | 2021-2022 (24mo) | Q1 2023 (3mo) | Q2 2023 (3mo) |
| 4 | 2021-H1'23 (30mo) | Q3 2023 (3mo) | Q4 2023 (3mo) |
| 5 | 2021-2023 (36mo) | Q1 2024 (3mo) | Q2 2024 (3mo) |
| 6 | 2021-H1'24 (42mo) | Q3 2024 (3mo) | Q4 2024 (3mo) |
| 7 | 2021-2024 (48mo) | Q1 2025 (3mo) | Q2 2025 (3mo) |
| 8 | 2021-H1'25 (54mo) | Q3 2025 (3mo) | Q4 2025 (3mo) |

---

## Testing Procedure

### Phase 1: Timeframe Selection (VAL sets)

```bash
# Test all timeframes on VALIDATION sets
python scripts/test_all_windows.py --all --split val
```

**What this does:**
- Tests 1m, 3m, 5m, 15m on VAL periods (first 3 months of each window)
- Compares average expectancy across timeframes
- Selects best timeframe (e.g., "3m has +0.35R, use this")

**Output:**
- `results/walkforward_1m_val.csv`
- `results/walkforward_3m_val.csv`
- `results/walkforward_5m_val.csv`
- `results/walkforward_15m_val.csv`
- `results/timeframe_comparison_val.csv` ← **DECISION MADE HERE**

---

### Phase 2: Final Verification (TEST sets)

**ONLY after selecting best timeframe from VAL results:**

```bash
# Test ONLY the selected timeframe on TEST (holdout) sets
python scripts/test_all_windows.py --timeframe 3m --split test
```

**What this does:**
- Tests the winner (e.g., 3m) on TEST periods (last 3 months of each window)
- This is the TRUE performance estimate
- If TEST results drastically worse than VAL → We overfit to VAL

**Output:**
- `results/walkforward_3m_test.csv` ← **TRUE PERFORMANCE**

---

## Why This Matters

### Without Proper Split (BAD)
1. Test all timeframes on full 6-month periods
2. Select 3m because it has +0.35R
3. **PROBLEM**: That +0.35R was measured on the same data used to select 3m
4. Real performance could be +0.10R or even negative

### With Proper Split (GOOD)
1. Test all timeframes on VAL (first 3 months)
2. Select 3m because it has +0.35R on VAL
3. Test 3m on TEST (last 3 months) → Get +0.28R
4. **+0.28R is honest estimate** - not contaminated by selection process

---

## File Structure

### Raw Data
```
data/raw/
├── BTCUSD_1m.csv   (2.3M bars, 5 years)
├── BTCUSD_3m.csv   (851k bars)
├── BTCUSD_5m.csv   (520k bars)
└── BTCUSD_15m.csv  (175k bars)
```

### Features (Monthly Processing)
```
data/features_monthly/
├── 1m/
│   ├── 2021-01.csv
│   ├── 2021-02.csv
│   └── ... (61 months)
├── 3m/
│   └── (same)
└── 5m/
    └── (same)
```

### Combined Features
```
data/features/
├── btc_1m_features.csv   (1GB, 2.1M bars with features)
├── btc_3m_features.csv
├── btc_5m_features.csv
└── btc_15m_features.csv  (86MB, 170k bars)
```

### Rolling Windows (Train/Val/Test)
```
data/windows_1m/
├── window_1_train.csv   (12 months: 2021)
├── window_1_val.csv     (3 months: Q1 2022) ← For selection
├── window_1_test.csv    (3 months: Q2 2022) ← For verification
├── window_2_train.csv   (18 months: 2021-H1'22)
├── window_2_val.csv     (3 months: Q3 2022)
├── window_2_test.csv    (3 months: Q4 2022)
└── ... (24 files total: 8 windows × 3 splits)
```

### Results
```
results/
├── walkforward_1m_val.csv        ← VAL results for 1m
├── walkforward_3m_val.csv        ← VAL results for 3m
├── walkforward_5m_val.csv        ← VAL results for 5m
├── walkforward_15m_val.csv       ← VAL results for 15m
├── timeframe_comparison_val.csv  ← Decision: Which timeframe wins
├── walkforward_3m_test.csv       ← TEST results (only for winner)
└── timeframe_comparison_test.csv ← Final honest performance
```

---

## Statistical Rigor

### Multiple Testing Correction

When testing 4 timeframes:
- **Bonferroni correction**: Require p < 0.05/4 = 0.0125 for significance
- **In practice**: Require expectancy >+0.20R (not just >0) to be confident

### Expected False Positives

With 4 timeframes × 8 windows = 32 tests:
- **Expected false positives**: ~1-2 windows will show positive expectancy by chance
- **Mitigation**: Require 5+ out of 8 windows positive, not just average

### Validation Criteria

For a timeframe to be considered viable:

✅ **Strong Edge**:
- Avg expectancy >+0.20R on VAL
- 5+ out of 8 windows positive on VAL
- TEST expectancy within 20% of VAL (e.g., VAL +0.35R → TEST +0.28R+)

⚠️ **Weak Edge**:
- Avg expectancy +0.10R to +0.20R on VAL
- 4+ out of 8 windows positive
- May require ML (LightGBM) to improve

❌ **No Edge**:
- Avg expectancy <+0.10R on VAL
- <4 windows positive
- Don't bother testing on TEST set

---

## Workflow Summary

### Step 1: Generate Features (In Progress)
```bash
python scripts/create_features_monthly.py
```
- Processes 1m, 3m, 5m in monthly blocks
- Creates combined feature files
- **Status**: 1m done, 3m/5m in progress

---

### Step 2: Create Train/Val/Test Windows (In Progress)
```bash
python scripts/create_train_val_test_windows.py
```
- Splits each window into train/val/test
- Creates 24 files per timeframe (8 windows × 3 splits)
- **Status**: Running for 1m and 15m

---

### Step 3: Test on VAL Sets
```bash
python scripts/test_all_windows.py --all --split val
```
- Tests all timeframes on validation periods
- Selects best timeframe based on VAL performance
- **ETA**: ~10-15 minutes once windows created

---

### Step 4: Verify on TEST Set
```bash
# Assuming 3m won on VAL
python scripts/test_all_windows.py --timeframe 3m --split test
```
- Tests winner on holdout test periods
- This is the HONEST performance estimate
- **Only done ONCE**

---

### Step 5: Make Decision

Compare VAL vs TEST:

| Scenario | VAL Exp | TEST Exp | Verdict |
|----------|---------|----------|---------|
| **Strong** | +0.35R | +0.28R | Deploy to paper trading |
| **Overfit** | +0.35R | +0.05R | Failed, VAL was noise |
| **Weak** | +0.15R | +0.12R | Try ML or higher timeframe |
| **Failed** | -0.10R | N/A | Try different asset |

---

## Current Status

### ✅ Completed
- [x] Downloaded 5 years of BTC data (2021-2026)
- [x] Created 15 statistical features (winsorized)
- [x] Built aggressive statistical baseline
- [x] Generated features for 1m (2.1M bars, 1GB)
- [x] Generated features for 15m (170k bars, 86MB)
- [x] Created monthly processing script
- [x] Created train/val/test window script
- [x] Modified test script for val/test splits

### 🔄 In Progress
- [ ] Generate features for 3m
- [ ] Generate features for 5m
- [ ] Create train/val/test windows for 1m ← RUNNING
- [ ] Create train/val/test windows for 15m ← RUNNING

### ⏳ Next
- [ ] Create windows for 3m (after features done)
- [ ] Create windows for 5m (after features done)
- [ ] Test all timeframes on VAL sets
- [ ] Select best timeframe
- [ ] Verify on TEST set
- [ ] Make final decision

---

## Key Takeaways

1. **Never test on the same data used for selection**
2. **VAL set = choose which model/timeframe**
3. **TEST set = verify the choice was good**
4. **Each split serves a different purpose**:
   - TRAIN: Fit parameters (not used for statistical baseline)
   - VAL: Model/timeframe selection
   - TEST: Honest performance estimate
5. **Only touch TEST set ONCE** - after all decisions made on VAL

This methodology prevents us from fooling ourselves with data snooping.

---

**Next**: Wait for feature generation and window creation to complete, then test on VAL sets.
