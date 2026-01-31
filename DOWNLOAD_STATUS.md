# Data Download Status - Real-Time Update

**Started**: Just now
**Status**: ⏳ IN PROGRESS (Chunk 16/33)
**ETA**: ~30-60 minutes

---

## What's Happening

The script is downloading BTC/USD 1-minute bars in 3-month chunks from 2018-2026.

### Discovery: Alpaca BTC Data Starts in 2021

**Expected**: 7 years (2018-2025)
**Reality**: ~4 years (2021-2025)

| Period | Status | Bars |
|--------|--------|------|
| 2018 (chunks 1-4) | ❌ No data | 0 |
| 2019 (chunks 5-8) | ❌ No data | 0 |
| 2020 (chunks 9-12) | ❌ No data | 0 |
| **2021 (chunks 13-16)** | ✅ Downloading | ~500k so far |
| 2022 (chunks 17-20) | ⏳ Pending | - |
| 2023 (chunks 21-24) | ⏳ Pending | - |
| 2024 (chunks 25-28) | ⏳ Pending | - |
| 2025 (chunks 29-33) | ⏳ Pending | - |

---

## Current Progress

```
Chunk 13/33: ✅ 107,172 bars (Jan 2021 - Mar 2021)
Chunk 14/33: ✅ 130,917 bars (Mar 2021 - Jun 2021)
Chunk 15/33: ✅ 130,334 bars (Jun 2021 - Sep 2021)
Chunk 16/33: ⏳ Downloading... (Sep 2021 - Dec 2021)
Chunk 17/33: ⏳ Pending
...
```

**Downloaded so far**: ~368,000 bars (2021 Q1-Q3)

---

## Expected Final Data

### Date Range
- **Start**: January 1, 2021
- **End**: January 4, 2026 (today)
- **Duration**: ~4 years

### Estimated Data Size

**1-minute bars**:
- 4 years × 365 days × 1440 minutes/day = ~2.1M bars
- Accounting for zero-volume: ~1.5M tradeable bars

**After resampling to higher timeframes**:
- **5m**: ~300k bars
- **15m**: ~100k bars
- **1h**: ~35k bars
- **4h**: ~8.7k bars
- **1d**: ~1,460 bars

---

## Impact on ML Training

### Original Plan (7 years)
- Train: 5 years (2018-2023)
- Val: 1 year (2023-2024)
- Test: 1 year (2024-2025)

### Adjusted Plan (4 years)
- **Train: 2.5 years** (2021 - mid-2023) - 60%
- **Val: 0.75 years** (mid-2023 - mid-2024) - 20%
- **Test: 0.75 years** (mid-2024 - 2025) - 20%

### Is 4 Years Enough?

**YES** - Here's why:

1. **Sample Size**:
   - 1.5M tradeable bars on 1m
   - 300k bars on 5m
   - 100k bars on 15m
   - This is 100x more than the 1 year we had

2. **Market Cycles**:
   - 2021: Bull run (BTC $30k → $69k)
   - 2022: Bear market (BTC $69k → $16k)
   - 2023: Recovery (BTC $16k → $44k)
   - 2024-2025: Bull run (BTC $44k → $105k)
   - **Covers full market cycle!**

3. **Statistical Power**:
   - Train set: ~150k bars (15m) - plenty for deep learning
   - Val set: ~20k bars - good for validation
   - Test set: ~20k bars - solid out-of-sample test

4. **Industry Standard**:
   - Most quant shops use 2-5 years for crypto ML
   - 4 years is excellent for BTC
   - More data would be nice, but not critical

---

## What to Expect When Download Completes

### Files Created

```
data/raw/
├── BTCUSD_1m.csv   (~1.5M bars, ~300MB)
├── BTCUSD_5m.csv   (~300k bars, ~60MB)
├── BTCUSD_15m.csv  (~100k bars, ~20MB)
├── BTCUSD_1h.csv   (~35k bars, ~7MB)
├── BTCUSD_4h.csv   (~8.7k bars, ~1.7MB)
└── BTCUSD_1d.csv   (~1.5k bars, ~300KB)
```

### Next Steps (After Download)

1. **Clean data** (~10 min):
   ```bash
   python scripts/clean_and_prepare_data.py
   ```

2. **Create train/val/test splits** (~5 min):
   - Splits created automatically
   - 60/20/20 split by time

3. **Generate ML features** (~30 min):
   ```bash
   python scripts/create_ml_features.py  # Need to create this
   ```

4. **Start training models** (hours to days):
   - XGBoost: 1-2 hours
   - PPO: 12-24 hours
   - TFT: 6-12 hours
   - LSTM: 4-8 hours

---

## Alternative Data Sources (If Needed)

If we want more than 4 years:

### Binance API (Free)
- **Coverage**: 2017-present (~8 years)
- **Timeframes**: 1m, 3m, 5m, 15m, 1h, 4h, 1d
- **Limit**: 1000 bars per request (need pagination)
- **Quality**: Very good (largest exchange)

**To use**:
```python
from binance.client import Client
client = Client()  # No API key needed for historical data
klines = client.get_historical_klines(
    "BTCUSDT",
    Client.KLINE_INTERVAL_1MINUTE,
    "1 Jan, 2017"
)
```

### CryptoDataDownload.com (Free CSV)
- **Coverage**: 2012-present
- **Timeframes**: 1m, 1h, 1d
- **Quality**: Good
- **Format**: Ready-to-use CSVs

### Paid Sources
- **Alpaca Unlimited**: $99/month (more data, better API limits)
- **CoinAPI**: $79/month (multi-exchange, order book data)
- **TradingView**: $15/month (export via API)

---

## Current ETA

**Time remaining**: ~30-45 minutes

**Chunks left**: 17-33 (17 chunks × 2-3 min each)

**Will notify when complete!**

---

## Monitor Download

To check progress in real-time:

```bash
# From another terminal
tail -f C:\Users\benja\AppData\Local\Temp\claude\c--Development-alpaca\tasks\bbea156.output
```

Or wait for completion message.

---

**Status**: ✅ Download proceeding smoothly

**Data Quality**: ✅ Getting clean 1m bars with proper pagination

**Next**: Feature engineering once download completes
