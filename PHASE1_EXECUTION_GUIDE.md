# Phase 1 Execution Guide - Data Download & Validation

**Status**: Ready to execute
**Estimated Time**: 2-4 hours (mostly API download time)
**Prerequisites**: Alpaca API keys in `.env` file

---

## Step-by-Step Execution

### Step 1: Verify API Credentials

```bash
# Check that .env file has your Alpaca keys
cat .env | grep ALPACA_PAPER_API_KEY
cat .env | grep ALPACA_PAPER_SECRET_KEY
```

**Expected**: Both keys should be present and non-empty

---

### Step 2: Run Data Download

```bash
cd c:/Development/alpaca
python scripts/download_alpaca_historical.py
```

**What This Does**:
- Downloads 5 years of BTC/USD 1-minute bars from Alpaca
- Handles pagination automatically (API limit: 10,000 bars/request)
- Splits download into 6-month chunks to avoid timeouts
- Creates resampled datasets: 5m, 15m, 1h
- Saves all data to `data/raw/`

**Expected Output**:
```
================================================================================
ALPACA HISTORICAL DATA DOWNLOAD
================================================================================
Target: 5 years of BTC/USD 1-minute bars
...

CHUNK 1/10
...
[PAGE 1] Fetching... 10000 bars (total: 10000)
[PAGE 2] Fetching... 10000 bars (total: 20000)
...

[SAVED] data/raw/BTCUSD_1m.csv
        Size: ~250 MB
        Rows: ~2,600,000

[SAVED] data/raw/BTCUSD_5m.csv
        Size: ~50 MB
        Rows: ~520,000

...

DOWNLOAD COMPLETE
```

**Expected Files**:
- `data/raw/BTCUSD_1m.csv` (~250 MB, 2.6M bars)
- `data/raw/BTCUSD_5m.csv` (~50 MB, 520k bars)
- `data/raw/BTCUSD_15m.csv` (~17 MB, 173k bars)
- `data/raw/BTCUSD_1h.csv` (~4 MB, 43k bars)

**Time**: 2-3 hours (depends on API rate limits)

**If It Fails**:
- Check API credentials in `.env`
- Verify Alpaca account is active
- Check internet connection
- Check API rate limits (Alpaca free tier may have limits)

---

### Step 3: Validate Data Quality

```bash
python scripts/validate_data.py
```

**What This Checks**:
- Gaps in data (missing bars)
- Price/volume anomalies
- Date coverage (did we get 5 years?)
- OHLC consistency
- Statistics summary

**Expected Output**:
```
================================================================================
DATA QUALITY VALIDATION
================================================================================

VALIDATING: BTCUSD_1m.csv
...
[CHECK] Looking for gaps (expected interval: 1min)
  [OK] No gaps found

[CHECK] Looking for anomalies
  [OK] No anomalies detected

[CHECK] Date coverage
  Expected: 2020-01-04 to 2025-01-04
  Actual:   2020-01-04 to 2025-01-04
  [OK] Coverage within 1 week of expected

[STATISTICS]
  Date Range:
    Start: 2020-01-04 00:00:00
    End:   2025-01-04 23:59:00
    Duration: 1826 days

  Price Statistics:
    Min:  $3,850.00
    Max:  $105,200.00
    Mean: $35,420.00
    ...

[PASS] Data quality: GOOD

...

VALIDATION SUMMARY
BTCUSD_1m.csv       : PASS
BTCUSD_5m.csv       : PASS
BTCUSD_15m.csv      : PASS
BTCUSD_1h.csv       : PASS

[COMPLETE] All files validated successfully
[READY] Data ready for Phase 2 backtesting
```

**If Warnings Appear**:
- Minor gaps (< 1% of data) are acceptable
- Zero volume on some bars is normal (low liquidity periods)
- Extreme price moves (> 20%) should be investigated but may be real

---

## Data Splits for Training/Validation/Testing

**Recommended Split** (automatically calculated):

```
Train (60%):      2020-01-04 to 2023-01-04 (3 years)
  → Use for: Initial backtesting, parameter tuning

Validation (20%): 2023-01-04 to 2024-04-04 (1 year)
  → Use for: Walk-forward validation, regime testing

Test (20%):       2024-04-04 to 2025-01-04 (9 months)
  → Use for: Final out-of-sample test (NEVER touch until final)
```

**Why 5 Years**:
- Covers multiple BTC market cycles (bull + bear)
- Includes 2020 COVID crash, 2021 bull run, 2022 bear, 2023-2024 recovery
- Enough data to test regime adaptation
- Test set is most recent data (most relevant)

---

## What's in the Downloaded Data

**Columns** (from Alpaca API):
- `timestamp` - Bar start time (UTC)
- `open` - Opening price
- `high` - High price
- `low` - Low price
- `close` - Closing price
- `volume` - Total volume (BTC)
- `trade_count` - Number of trades in bar
- `vwap` - Volume-weighted average price

**Data Source**:
- Location: `us` (Alpaca US)
- Exchange aggregated data (not single exchange)
- 24/7 coverage (crypto doesn't close)

---

## Common Issues & Solutions

### Issue 1: API Rate Limit Hit

**Symptoms**:
```
[ERROR] HTTP 429: Too many requests
[RATE LIMIT] Waiting 60 seconds...
```

**Solution**: Script auto-handles this. Just wait. May take longer to download.

---

### Issue 2: Authentication Failed

**Symptoms**:
```
[ERROR] HTTP 401: Authentication failed
```

**Solution**:
1. Check `.env` file has correct keys
2. Verify keys are for **paper trading** (not live)
3. Test with `python scripts/test_alpaca_api.py` first

---

### Issue 3: Gaps in Data

**Symptoms**:
```
[WARNING] Found 45 gaps
Largest gaps:
  2022-11-10 15:23:00: 120 minutes
```

**Solution**:
- Small gaps (< 5% total) are normal
- Exchange outages, maintenance, low liquidity
- Acceptable for backtesting
- Don't trade during gap periods in backtest

---

### Issue 4: Download Interrupted

**Symptoms**: Script stops mid-download

**Solution**:
- Re-run script
- Already downloaded data is NOT saved (re-downloads from start)
- If repeatedly fails, reduce `chunk_months` in script from 6 to 3

---

## Next Steps After Phase 1

Once data is downloaded and validated:

1. **Phase 2**: Run backtests on 5m data
   - Use train set (2020-2023) for initial testing
   - Expect much better results than 8hr

2. **Build Features**: Add technical indicators
   - ATR, ADX already in regime classifier
   - Will be calculated on-the-fly in backtests

3. **Walk-Forward Validation**:
   - Test on validation set (2023-2024)
   - Verify consistency

4. **Save Test Set**: DO NOT touch test set until final deployment decision

---

## File Checklist

After Phase 1, you should have:

```
data/raw/
├── BTCUSD_1m.csv     ✓ 2.6M bars, 5 years
├── BTCUSD_5m.csv     ✓ 520k bars, 5 years
├── BTCUSD_15m.csv    ✓ 173k bars, 5 years
└── BTCUSD_1h.csv     ✓ 43k bars, 5 years

scripts/
├── download_alpaca_historical.py  ✓ Created
└── validate_data.py               ✓ Created

docs/
└── PHASE1_EXECUTION_GUIDE.md      ✓ You are here
```

---

## Time Estimate

- **Download**: 2-3 hours (API dependent)
- **Validation**: 5 minutes
- **Total**: 2-4 hours

**Recommendation**: Start download, go do something else, come back later.

---

## Phase 1 Success Criteria

- [x] Scripts created
- [ ] Data downloaded (all 4 timeframes)
- [ ] Validation passed (or acceptable warnings)
- [ ] Files saved to `data/raw/`
- [ ] 5 years of coverage confirmed

**When all checked**: Phase 1 COMPLETE → Move to Phase 2

---

**Next Phase**: [Phase 2 - Lower TF Edge Validation](DEPLOYMENT_ROADMAP.md#phase-2-lower-tf-edge-validation-week-3-4)
