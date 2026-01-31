# download_alpaca_historical.py - Download 5 years of BTC/USD historical data
# Uses Alpaca Crypto Historical Bars API with pagination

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
print("ALPACA HISTORICAL DATA DOWNLOAD")
print("="*80)
print(f"Target: 5 years of BTC/USD 1-minute bars")
print(f"API: {BASE_URL}")
print("="*80)


def download_bars(symbol, timeframe, start_date, end_date, limit=10000):
    """
    Download bars with pagination handling

    Args:
        symbol: Crypto pair (e.g., "BTC/USD")
        timeframe: Bar aggregation (e.g., "1Min", "5Min", "1Hour")
        start_date: Start date (datetime or string)
        end_date: End date (datetime or string)
        limit: Max bars per request (max 10000)

    Returns:
        DataFrame with OHLCV data
    """
    headers = {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET
    }

    # Convert dates to RFC-3339 format
    if isinstance(start_date, datetime):
        start_str = start_date.strftime('%Y-%m-%dT%H:%M:%SZ')
    else:
        start_str = start_date

    if isinstance(end_date, datetime):
        end_str = end_date.strftime('%Y-%m-%dT%H:%M:%SZ')
    else:
        end_str = end_date

    print(f"\n[REQUEST] Downloading {symbol} {timeframe}")
    print(f"          Start: {start_str}")
    print(f"          End: {end_str}")

    all_bars = []
    page_token = None
    page = 0

    while True:
        page += 1

        # Build request params
        params = {
            "symbols": symbol,
            "timeframe": timeframe,
            "start": start_str,
            "end": end_str,
            "limit": limit,
            "sort": "asc"
        }

        if page_token:
            params["page_token"] = page_token

        # Make request
        print(f"  [PAGE {page}] Fetching...", end='', flush=True)

        try:
            response = requests.get(BASE_URL, headers=headers, params=params)
            response.raise_for_status()

            data = response.json()

            # Extract bars for this symbol
            if 'bars' in data and symbol in data['bars']:
                bars = data['bars'][symbol]
                all_bars.extend(bars)
                print(f" {len(bars)} bars (total: {len(all_bars)})")
            else:
                print(f" No bars returned")
                break

            # Check for next page
            page_token = data.get('next_page_token')

            if not page_token:
                print(f"  [COMPLETE] All pages fetched")
                break

            # Rate limit protection
            time.sleep(0.2)  # 5 requests per second max

        except requests.exceptions.HTTPError as e:
            print(f"\n  [ERROR] HTTP {e.response.status_code}: {e.response.text}")

            # Check rate limit
            if e.response.status_code == 429:
                retry_after = int(e.response.headers.get('Retry-After', 60))
                print(f"  [RATE LIMIT] Waiting {retry_after} seconds...")
                time.sleep(retry_after)
                continue
            else:
                raise

        except Exception as e:
            print(f"\n  [ERROR] {type(e).__name__}: {e}")
            raise

    # Convert to DataFrame
    if len(all_bars) == 0:
        print(f"  [WARNING] No data received")
        return pd.DataFrame()

    df = pd.DataFrame(all_bars)

    # Rename columns to match our format
    df = df.rename(columns={
        't': 'timestamp',
        'o': 'open',
        'h': 'high',
        'l': 'low',
        'c': 'close',
        'v': 'volume',
        'n': 'trade_count',
        'vw': 'vwap'
    })

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)

    print(f"\n  [SUMMARY] Downloaded {len(df)} bars")
    print(f"            Range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def download_in_chunks(symbol, timeframe, start_date, end_date, chunk_months=6):
    """
    Download large date ranges in chunks to handle API limits

    Alpaca may limit large requests, so we split into chunks
    """
    current_start = start_date
    all_dfs = []

    total_months = ((end_date.year - start_date.year) * 12 +
                    end_date.month - start_date.month)
    num_chunks = (total_months // chunk_months) + 1

    print(f"\n[CHUNKING] Splitting {total_months} months into {num_chunks} chunks of {chunk_months} months")

    chunk_num = 0

    while current_start < end_date:
        chunk_num += 1

        # Calculate chunk end (6 months later or end_date, whichever is earlier)
        chunk_end = min(
            current_start + timedelta(days=30*chunk_months),
            end_date
        )

        print(f"\n{'='*80}")
        print(f"CHUNK {chunk_num}/{num_chunks}")
        print(f"{'='*80}")

        # Download chunk
        df_chunk = download_bars(symbol, timeframe, current_start, chunk_end)

        if len(df_chunk) > 0:
            all_dfs.append(df_chunk)

        # Move to next chunk
        current_start = chunk_end + timedelta(seconds=1)

        # Rate limit protection between chunks
        if current_start < end_date:
            print(f"\n[WAIT] Cooling down before next chunk...")
            time.sleep(2)

    # Combine all chunks
    if len(all_dfs) == 0:
        print(f"\n[ERROR] No data downloaded")
        return pd.DataFrame()

    df_combined = pd.concat(all_dfs, ignore_index=True)

    # Remove duplicates (may occur at chunk boundaries)
    df_combined = df_combined.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)

    print(f"\n{'='*80}")
    print(f"COMBINED DATA")
    print(f"{'='*80}")
    print(f"Total bars: {len(df_combined)}")
    print(f"Date range: {df_combined['timestamp'].min()} to {df_combined['timestamp'].max()}")
    print(f"Data points: {len(df_combined):,}")

    return df_combined


def save_data(df, filepath):
    """Save DataFrame to CSV"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(filepath, index=False)

    file_size_mb = filepath.stat().st_size / (1024 * 1024)

    print(f"\n[SAVED] {filepath}")
    print(f"        Size: {file_size_mb:.2f} MB")
    print(f"        Rows: {len(df):,}")


def resample_to_higher_tf(df_1m, timeframe_minutes):
    """
    Resample 1m data to higher timeframes

    Args:
        df_1m: DataFrame with 1-minute bars
        timeframe_minutes: Target timeframe in minutes

    Returns:
        Resampled DataFrame
    """
    print(f"\n[RESAMPLE] Creating {timeframe_minutes}m bars from 1m data...")

    df = df_1m.copy()
    df = df.set_index('timestamp')

    # Resample OHLCV
    resampled = df.resample(f'{timeframe_minutes}T').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
        'trade_count': 'sum',
        'vwap': 'mean'
    }).dropna()

    resampled = resampled.reset_index()

    print(f"           Resampled to {len(resampled):,} bars")
    print(f"           Range: {resampled['timestamp'].min()} to {resampled['timestamp'].max()}")

    return resampled


def main():
    """Main download process"""

    # Check API credentials
    if not API_KEY or not API_SECRET:
        print("[ERROR] Alpaca API credentials not found in .env file")
        print("        Required: ALPACA_PAPER_API_KEY and ALPACA_PAPER_SECRET_KEY")
        return

    print(f"\n[AUTH] API Key: {API_KEY[:8]}...")

    # Define date range (5 years)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*5)

    print(f"\n[DATES] Start: {start_date.strftime('%Y-%m-%d')}")
    print(f"        End: {end_date.strftime('%Y-%m-%d')}")
    print(f"        Duration: 5 years")

    # Expected data points
    expected_1m_bars = 365 * 5 * 24 * 60  # ~2.6 million bars
    print(f"\n[ESTIMATE] Expected ~{expected_1m_bars:,} 1-minute bars")
    print(f"           File size ~{expected_1m_bars * 100 / 1024 / 1024:.0f} MB")

    # Download 1-minute data
    print(f"\n{'='*80}")
    print("DOWNLOADING 1-MINUTE DATA")
    print(f"{'='*80}")

    df_1m = download_in_chunks(
        symbol="BTC/USD",
        timeframe="1Min",
        start_date=start_date,
        end_date=end_date,
        chunk_months=6  # Download in 6-month chunks
    )

    if len(df_1m) == 0:
        print("[ERROR] No data downloaded. Exiting.")
        return

    # Save 1-minute data
    data_dir = Path(__file__).parent.parent / 'data' / 'raw'
    save_data(df_1m, data_dir / 'BTCUSD_1m.csv')

    # Create resampled timeframes
    print(f"\n{'='*80}")
    print("CREATING RESAMPLED TIMEFRAMES")
    print(f"{'='*80}")

    # 5-minute
    df_5m = resample_to_higher_tf(df_1m, 5)
    save_data(df_5m, data_dir / 'BTCUSD_5m.csv')

    # 15-minute
    df_15m = resample_to_higher_tf(df_1m, 15)
    save_data(df_15m, data_dir / 'BTCUSD_15m.csv')

    # 1-hour
    df_1h = resample_to_higher_tf(df_1m, 60)
    save_data(df_1h, data_dir / 'BTCUSD_1h.csv')

    # Data splits for train/val/test
    print(f"\n{'='*80}")
    print("RECOMMENDED DATA SPLITS (5 years)")
    print(f"{'='*80}")

    total_days = (df_1m['timestamp'].max() - df_1m['timestamp'].min()).days

    train_end = df_1m['timestamp'].min() + timedelta(days=int(total_days * 0.6))
    val_end = train_end + timedelta(days=int(total_days * 0.2))
    test_end = df_1m['timestamp'].max()

    print(f"\nTrain (60%): {df_1m['timestamp'].min().strftime('%Y-%m-%d')} to {train_end.strftime('%Y-%m-%d')}")
    print(f"  Duration: {int(total_days * 0.6)} days")
    print(f"  Bars (1m): {len(df_1m[df_1m['timestamp'] <= train_end]):,}")

    print(f"\nValidation (20%): {train_end.strftime('%Y-%m-%d')} to {val_end.strftime('%Y-%m-%d')}")
    print(f"  Duration: {int(total_days * 0.2)} days")
    print(f"  Bars (1m): {len(df_1m[(df_1m['timestamp'] > train_end) & (df_1m['timestamp'] <= val_end)]):,}")

    print(f"\nTest (20%): {val_end.strftime('%Y-%m-%d')} to {test_end.strftime('%Y-%m-%d')}")
    print(f"  Duration: {int(total_days * 0.2)} days")
    print(f"  Bars (1m): {len(df_1m[df_1m['timestamp'] > val_end]):,}")

    # Summary
    print(f"\n{'='*80}")
    print("DOWNLOAD COMPLETE")
    print(f"{'='*80}")

    print(f"\nFiles created:")
    print(f"  {data_dir / 'BTCUSD_1m.csv'}")
    print(f"  {data_dir / 'BTCUSD_5m.csv'}")
    print(f"  {data_dir / 'BTCUSD_15m.csv'}")
    print(f"  {data_dir / 'BTCUSD_1h.csv'}")

    print(f"\nData points:")
    print(f"  1m:  {len(df_1m):,} bars")
    print(f"  5m:  {len(df_5m):,} bars")
    print(f"  15m: {len(df_15m):,} bars")
    print(f"  1h:  {len(df_1h):,} bars")

    print(f"\n[NEXT STEPS]")
    print(f"1. Review data quality (check for gaps)")
    print(f"2. Calculate technical indicators")
    print(f"3. Run backtest on 5m data (Phase 2)")

    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()
