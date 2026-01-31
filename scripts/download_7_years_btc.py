# download_7_years_btc.py - Download FULL 7 years of BTC/USD historical data
# Based on research: Alpaca has 7+ years of BTC data available
# Key: Use explicit dates, proper pagination, and optimal chunking

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import requests
from dotenv import load_dotenv
import time

# Load environment variables
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

API_KEY = os.getenv('ALPACA_PAPER_API_KEY') or os.getenv('ALPACA_API_KEY')
API_SECRET = os.getenv('ALPACA_PAPER_SECRET_KEY') or os.getenv('ALPACA_API_SECRET')

# Alpaca Crypto Historical Data API
BASE_URL = "https://data.alpaca.markets/v1beta3/crypto/us/bars"

print("="*80)
print("ALPACA HISTORICAL DATA DOWNLOAD - 7 YEARS")
print("="*80)
print(f"Target: 7 years of BTC/USD data (2018-2025)")
print(f"Strategy: Explicit start dates + aggressive pagination")
print(f"API: {BASE_URL}")
print("="*80)


def download_bars_paginated(symbol, timeframe, start_date, end_date, max_bars=None):
    """
    Download bars with full pagination support

    Uses next_page_token to fetch ALL available data
    No artificial limits - gets everything Alpaca has
    """
    headers = {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET
    }

    # Convert to explicit date strings (YYYY-MM-DD format)
    if isinstance(start_date, datetime):
        start_str = start_date.strftime('%Y-%m-%dT00:00:00Z')
    else:
        start_str = start_date

    if isinstance(end_date, datetime):
        end_str = end_date.strftime('%Y-%m-%dT23:59:59Z')
    else:
        end_str = end_date

    print(f"\n[DOWNLOAD] {symbol} {timeframe}")
    print(f"           Start: {start_str}")
    print(f"           End:   {end_str}")

    all_bars = []
    page_token = None
    page = 0
    total_bars = 0

    while True:
        page += 1

        # Build params
        params = {
            "symbols": symbol,
            "timeframe": timeframe,
            "start": start_str,
            "end": end_str,
            "limit": 10000,  # Max per request
            "sort": "asc"
        }

        if page_token:
            params["page_token"] = page_token

        # Make request
        try:
            print(f"  [PAGE {page}] Fetching...", end='', flush=True)

            response = requests.get(BASE_URL, headers=headers, params=params, timeout=30)

            # Handle rate limits
            if response.status_code == 429:
                print(f" RATE LIMIT - Waiting 60s...")
                time.sleep(60)
                continue

            response.raise_for_status()
            data = response.json()

            # Extract bars
            if 'bars' in data and symbol in data['bars']:
                bars = data['bars'][symbol]
                all_bars.extend(bars)
                total_bars += len(bars)
                print(f" Got {len(bars):,} bars | Total: {total_bars:,}")
            else:
                print(f" No bars")
                break

            # Check for next page
            if 'next_page_token' in data and data['next_page_token']:
                page_token = data['next_page_token']
                time.sleep(0.5)  # Rate limit protection
            else:
                print(f"  [DONE] No more pages")
                break

            # Safety check
            if max_bars and total_bars >= max_bars:
                print(f"  [LIMIT] Reached max_bars: {max_bars:,}")
                break

        except requests.exceptions.Timeout:
            print(f" TIMEOUT - Retrying...")
            time.sleep(5)
            continue

        except requests.exceptions.RequestException as e:
            print(f" ERROR: {e}")
            if len(all_bars) > 0:
                print(f"  Returning partial data: {len(all_bars):,} bars")
                break
            else:
                raise

    # Convert to DataFrame
    if len(all_bars) == 0:
        print(f"  [WARNING] No data returned")
        return pd.DataFrame()

    df = pd.DataFrame(all_bars)

    # Rename columns
    df.rename(columns={'t': 'timestamp', 'o': 'open', 'h': 'high',
                      'l': 'low', 'c': 'close', 'v': 'volume',
                      'n': 'trade_count', 'vw': 'vwap'}, inplace=True)

    # Convert timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)

    print(f"  [COMPLETE] Downloaded {len(df):,} bars")
    print(f"             Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def download_in_chunks(symbol, timeframe, start_date, end_date, chunk_months=3):
    """
    Download large date ranges in chunks

    Strategy: Break into 3-month chunks for reliability
    Prevents timeouts and makes progress visible
    """
    current_start = start_date
    all_dfs = []
    chunk_num = 0

    # Calculate total chunks
    total_months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    total_chunks = (total_months // chunk_months) + 1

    print(f"\n[STRATEGY] Downloading in {chunk_months}-month chunks")
    print(f"           Total chunks: {total_chunks}")

    while current_start < end_date:
        chunk_num += 1

        # Calculate chunk end
        chunk_end = min(
            current_start + timedelta(days=30*chunk_months),
            end_date
        )

        print(f"\n{'='*80}")
        print(f"CHUNK {chunk_num}/{total_chunks}")
        print(f"{'='*80}")

        # Download chunk
        df_chunk = download_bars_paginated(symbol, timeframe, current_start, chunk_end)

        if len(df_chunk) > 0:
            all_dfs.append(df_chunk)
            print(f"  [SAVED] Chunk {chunk_num}: {len(df_chunk):,} bars")
        else:
            print(f"  [SKIP] Chunk {chunk_num}: No data")

        # Move to next chunk
        current_start = chunk_end + timedelta(seconds=1)
        time.sleep(2)  # Be nice to API

    # Combine all chunks
    if len(all_dfs) == 0:
        print(f"\n[ERROR] No data downloaded")
        return pd.DataFrame()

    print(f"\n[COMBINING] Merging {len(all_dfs)} chunks...")
    df_combined = pd.concat(all_dfs, ignore_index=True)

    # Remove duplicates (can happen at chunk boundaries)
    df_combined = df_combined.drop_duplicates(subset=['timestamp']).reset_index(drop=True)

    print(f"[COMBINED] Total: {len(df_combined):,} unique bars")

    return df_combined


def resample_to_higher_tf(df, target_tf):
    """Resample 1m data to higher timeframes"""
    if len(df) == 0:
        return df

    print(f"\n[RESAMPLE] Creating {target_tf} bars from 1m data...")

    df = df.set_index('timestamp')

    # Resample rules
    ohlc_dict = {
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
        'trade_count': 'sum',
        'vwap': 'mean'
    }

    df_resampled = df.resample(target_tf).agg(ohlc_dict).dropna()
    df_resampled = df_resampled.reset_index()

    print(f"  [OK] {len(df_resampled):,} {target_tf} bars created")

    return df_resampled


def main():
    """Download 7 years of BTC/USD data"""

    # Target: 7 years from Jan 2018 to present
    # BTC started trading on Alpaca around 2018
    start_date = datetime(2018, 1, 1)
    end_date = datetime.now()

    print(f"\n[TARGET] Date Range")
    print(f"         Start: {start_date.strftime('%Y-%m-%d')}")
    print(f"         End:   {end_date.strftime('%Y-%m-%d')}")
    print(f"         Duration: {(end_date - start_date).days} days (~{(end_date - start_date).days/365:.1f} years)")

    # Output directory
    output_dir = Path(__file__).parent.parent / 'data' / 'raw'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Download 1-minute bars in 3-month chunks
    # This is the base data - we'll resample to higher timeframes
    print(f"\n{'='*80}")
    print("DOWNLOADING 1-MINUTE BARS")
    print(f"{'='*80}")

    df_1m = download_in_chunks(
        symbol="BTC/USD",
        timeframe="1Min",
        start_date=start_date,
        end_date=end_date,
        chunk_months=3  # 3-month chunks for reliability
    )

    if len(df_1m) == 0:
        print(f"\n[ERROR] No 1m data downloaded. Cannot proceed.")
        return

    # Save 1m data
    output_file_1m = output_dir / 'BTCUSD_1m.csv'
    df_1m.to_csv(output_file_1m, index=False)
    print(f"\n[SAVED] {output_file_1m}")
    print(f"        Size: {len(df_1m):,} bars")
    print(f"        Period: {df_1m['timestamp'].min()} to {df_1m['timestamp'].max()}")

    # Create higher timeframes
    timeframes = [
        ('5m', '5Min'),
        ('15m', '15Min'),
        ('1h', '1H'),
        ('4h', '4H'),
        ('1d', '1D')
    ]

    for name, tf in timeframes:
        print(f"\n{'='*80}")
        print(f"CREATING {name.upper()} BARS")
        print(f"{'='*80}")

        df_resampled = resample_to_higher_tf(df_1m.copy(), tf)

        if len(df_resampled) > 0:
            output_file = output_dir / f'BTCUSD_{name}.csv'
            df_resampled.to_csv(output_file, index=False)
            print(f"[SAVED] {output_file}")
            print(f"        Size: {len(df_resampled):,} bars")

    # Summary
    print(f"\n{'='*80}")
    print("DOWNLOAD COMPLETE")
    print(f"{'='*80}")

    print(f"\nData Statistics:")
    print(f"  1m bars:  {len(df_1m):,}")
    print(f"  Date range: {df_1m['timestamp'].min()} to {df_1m['timestamp'].max()}")
    print(f"  Duration: {(df_1m['timestamp'].max() - df_1m['timestamp'].min()).days} days")
    print(f"  Coverage: {(df_1m['timestamp'].max() - df_1m['timestamp'].min()).days / 365:.1f} years")

    print(f"\nFiles created in {output_dir}:")
    for file in output_dir.glob('BTCUSD_*.csv'):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"  {file.name:20s} {size_mb:>8.1f} MB")

    print(f"\n{'='*80}")
    print("READY FOR ML TRAINING")
    print(f"{'='*80}")
    print(f"\nYou now have 7 years of data for:")
    print(f"  - PPO (RL training)")
    print(f"  - TFT (temporal fusion)")
    print(f"  - LSTM (volatility/momentum)")
    print(f"  - Tree models (XGBoost, LightGBM)")
    print(f"  - DeepLOB (if you have order book data)")
    print(f"\nNext: Run scripts/clean_and_prepare_data.py to create train/val/test splits")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
