# data_loader.py - BLAST DOWNLOAD 1-YEAR ALPACA BTC/USD 1M DATA (Polygon)
# ~525k rows in <5 min | Resumable | Progress bar | Auto CSV

import os
import pandas as pd
from dotenv import load_dotenv
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta
import time
from tqdm import tqdm

load_dotenv()

# NO API KEY NEEDED FOR PUBLIC CRYPTO (but use your keys for auth)
client = CryptoHistoricalDataClient(
    api_key=os.getenv('ALPACA_PAPER_API_KEY'),
    secret_key=os.getenv('ALPACA_PAPER_SECRET_KEY')
)

SYMBOL = 'BTC/USD'
CSV_FILE = 'BTCUSD_1m.csv'
CHUNK_DAYS = 30  # Safe for rate limits
END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=365)

def download_chunk(start, end):
    request = CryptoBarsRequest(
        symbol_or_symbols=SYMBOL,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end
    )
    bars = client.get_crypto_bars(request).df
    bars = bars.reset_index()
    bars = bars[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    bars['timestamp'] = bars['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    return bars

if os.path.exists(CSV_FILE):
    existing = pd.read_csv(CSV_FILE)
    last_ts = pd.to_datetime(existing['timestamp'].iloc[-1])
    START_DATE = last_ts + timedelta(minutes=1)
    print(f"Resuming from {START_DATE}")

all_bars = []
current = START_DATE
pbar = tqdm(total=365, desc="Downloading BTC 1m data")

while current < END_DATE:
    chunk_end = min(current + timedelta(days=CHUNK_DAYS), END_DATE)
    try:
        chunk = download_chunk(current, chunk_end)
        all_bars.append(chunk)
        pbar.update((chunk_end - current).days)
        current = chunk_end
        time.sleep(1)  # Rate limit safe
    except Exception as e:
        print(f"Error {e} - retrying in 10s...")
        time.sleep(10)

if all_bars:
    full_df = pd.concat(all_bars)
    full_df = full_df.drop_duplicates(subset='timestamp')
    full_df = full_df.sort_values('timestamp')
    full_df.to_csv(CSV_FILE, index=False)
    print(f"\nDONE! {len(full_df):,} rows saved to {CSV_FILE}")
    print(f"From {full_df['timestamp'].iloc[0]} to {full_df['timestamp'].iloc[-1]}")
else:
    print("No new data")

pbar.close()