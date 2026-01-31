# check_alpaca_data_availability.py - Test what data is actually available from Alpaca

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import requests
from dotenv import load_dotenv

# Load environment
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

API_KEY = os.getenv('ALPACA_PAPER_API_KEY')
API_SECRET = os.getenv('ALPACA_PAPER_SECRET_KEY')

BASE_URL = "https://data.alpaca.markets/v1beta3/crypto/us/bars"

print("="*80)
print("ALPACA DATA AVAILABILITY CHECK")
print("="*80)

headers = {
    "APCA-API-KEY-ID": API_KEY,
    "APCA-API-SECRET-KEY": API_SECRET
}

# Test different date ranges
test_ranges = [
    ("1 week ago", datetime.now() - timedelta(days=7), datetime.now()),
    ("1 month ago", datetime.now() - timedelta(days=30), datetime.now()),
    ("6 months ago", datetime.now() - timedelta(days=180), datetime.now()),
    ("1 year ago", datetime.now() - timedelta(days=365), datetime.now()),
    ("2 years ago", datetime.now() - timedelta(days=730), datetime.now()),
    ("3 years ago", datetime.now() - timedelta(days=1095), datetime.now()),
]

print(f"\nTesting data availability for BTC/USD...")

for label, start, end in test_ranges:
    print(f"\n[TEST] {label}")
    print(f"       Range: {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}")

    params = {
        "symbols": "BTC/USD",
        "timeframe": "1Day",
        "start": start.strftime('%Y-%m-%dT%H:%M:%SZ'),
        "end": end.strftime('%Y-%m-%dT%H:%M:%SZ'),
        "limit": 10
    }

    try:
        response = requests.get(BASE_URL, headers=headers, params=params)
        response.raise_for_status()

        data = response.json()

        if 'bars' in data and 'BTC/USD' in data['bars']:
            bars = data['bars']['BTC/USD']
            if len(bars) > 0:
                first_bar = bars[0]
                last_bar = bars[-1]
                print(f"       ✓ Available: {len(bars)} bars")
                print(f"       First bar: {first_bar['t']}")
                print(f"       Last bar: {last_bar['t']}")
            else:
                print(f"       ✗ No data returned")
        else:
            print(f"       ✗ No bars in response")

    except requests.exceptions.HTTPError as e:
        print(f"       ✗ Error: {e.response.status_code}")
        print(f"       Message: {e.response.text}")
    except Exception as e:
        print(f"       ✗ Error: {e}")

# Check account limits
print(f"\n{'='*80}")
print("CHECKING ACCOUNT PLAN")
print(f"{'='*80}")

# Try to get account info
account_url = "https://paper-api.alpaca.markets/v2/account"

try:
    response = requests.get(account_url, headers=headers)
    response.raise_for_status()

    account = response.json()
    print(f"\nAccount Status: {account.get('status', 'unknown')}")
    print(f"Account Type: Paper Trading")

except Exception as e:
    print(f"Could not get account info: {e}")

print(f"\n{'='*80}")
print("RECOMMENDATIONS")
print(f"{'='*80}")

print(f"""
Based on the test results above:

If data is only available for ~1 year:
  → Alpaca free/paper tier may limit historical data
  → This is COMMON for free crypto data APIs

Solutions:
1. Use the 1 year of data you have (still enough for validation)
   - Split: 6 months train, 3 months val, 3 months test

2. Get data from alternative source (free):
   - CryptoDataDownload.com (free CSV exports)
   - Binance API (free, 1000 bars per request)
   - Kraken API (free)

3. Use paid data (if needed):
   - Alpaca unlimited plan
   - TradingView
   - CoinAPI

For NOW: 1 year is ENOUGH to prove the concept.
  → You don't need 5 years to validate edge exists
  → Once proven, can get more data for production
""")

print(f"{'='*80}\n")
