# How to Get Alpaca Trading API Keys

You currently have **Broker API keys** which are for managing client accounts (broker operations).

For **trading stocks/crypto**, you need **Trading API keys**.

## Steps to Get Trading API Keys:

### Option 1: Paper Trading Account (Recommended for Testing)

1. Go to: https://app.alpaca.markets/paper/dashboard/overview
2. Click on your account menu (top right)
3. Look for **"API Keys"** in the menu
4. Click **"Generate New Key"** or **"View API Keys"**
5. You'll get:
   - **API Key ID** (starts with `PK` for paper, `AK` for live)
   - **Secret Key** (long string)
6. Copy both and paste into `.env` file

### Option 2: If You See "Your Keys" Section

1. Navigate to the API section in your dashboard
2. Make sure you're looking at **Trading API Keys**, not **Broker API Keys**
3. Trading keys are used for:
   - Placing orders
   - Getting market data
   - Managing positions
   - Account info

### Current Keys You Have:

```
API Key: PKOUQVT7JPJFKSSTPPFUROULWJ
Secret: 3YbJF4VVcp1ZQKW9L9GW62KffokNbGzf7StjDV1HQaDb
```

These appear to be Broker API keys (from Broker Dashboard).

### What to Look For:

**Paper Trading Keys** start with: `PK...`
**Live Trading Keys** start with: `AK...`
**Broker API Keys** start with: `CK...` (what you currently have)

## Quick Links:

- Paper Trading Dashboard: https://app.alpaca.markets/paper/dashboard
- Live Trading Dashboard: https://app.alpaca.markets/live/dashboard
- API Documentation: https://docs.alpaca.markets/docs/getting-started

## Once You Have Trading API Keys:

1. Update `C:\Development\alpaca\.env` file
2. Run: `python alpaca_data_feed.py`
3. You should see account balance and be able to fetch market data
