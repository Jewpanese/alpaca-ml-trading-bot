# download_data.py - Download historical data from Alpaca
# Supports BTC/USD, ETH/USD, and other assets
# Organized data storage in data/raw/

import os
import sys
import argparse
import pandas as pd
from dotenv import load_dotenv
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta
import time
from tqdm import tqdm

# Add parent directory to path to import alpaca_config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()


def download_crypto_data(symbol, days=365, output_dir='../data/raw'):
    """
    Download crypto data from Alpaca

    Args:
        symbol: Crypto pair (e.g., 'BTC/USD', 'ETH/USD')
        days: Number of days of historical data
        output_dir: Output directory for CSV file
    """
    print("="*80)
    print(f"DOWNLOADING {symbol} DATA FROM ALPACA")
    print("="*80)

    # Initialize client
    client = CryptoHistoricalDataClient(
        api_key=os.getenv('ALPACA_PAPER_API_KEY'),
        secret_key=os.getenv('ALPACA_PAPER_SECRET_KEY')
    )

    # Prepare dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    # Output file
    symbol_clean = symbol.replace('/', '')
    csv_file = os.path.join(output_dir, f'{symbol_clean}_1m.csv')
    os.makedirs(output_dir, exist_ok=True)

    # Check if file exists (resumable download)
    if os.path.exists(csv_file):
        existing = pd.read_csv(csv_file)
        last_ts = pd.to_datetime(existing['timestamp'].iloc[-1])
        start_date = last_ts + timedelta(minutes=1)
        print(f"\n[RESUME] Continuing from {start_date}")
        print(f"[EXISTING] {len(existing):,} rows already downloaded")

    # Download in chunks (30-day chunks to avoid rate limits)
    chunk_days = 30
    all_bars = []
    current = start_date
    pbar = tqdm(total=days, desc=f"Downloading {symbol} 1m data")

    while current < end_date:
        chunk_end = min(current + timedelta(days=chunk_days), end_date)

        try:
            request = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=current,
                end=chunk_end
            )

            bars = client.get_crypto_bars(request).df
            bars = bars.reset_index()
            bars = bars[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            bars['timestamp'] = bars['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

            all_bars.append(bars)
            pbar.update((chunk_end - current).days)
            current = chunk_end
            time.sleep(1)  # Rate limit safety

        except Exception as e:
            print(f"\n[ERROR] {e} - retrying in 10s...")
            time.sleep(10)

    pbar.close()

    # Combine and save
    if all_bars:
        new_df = pd.concat(all_bars)
        new_df = new_df.drop_duplicates(subset='timestamp')
        new_df = new_df.sort_values('timestamp')

        # Merge with existing if resuming
        if os.path.exists(csv_file):
            existing = pd.read_csv(csv_file)
            full_df = pd.concat([existing, new_df])
            full_df = full_df.drop_duplicates(subset='timestamp')
            full_df = full_df.sort_values('timestamp')
        else:
            full_df = new_df

        full_df.to_csv(csv_file, index=False)
        print(f"\n[DONE] {len(full_df):,} rows saved to {csv_file}")
        print(f"[DATE RANGE] {full_df['timestamp'].iloc[0]} to {full_df['timestamp'].iloc[-1]}")

    else:
        print("\n[WARNING] No new data downloaded")

    print("="*80)


def download_stock_data(symbol, days=365, output_dir='../data/raw'):
    """
    Download stock data from Alpaca

    Args:
        symbol: Stock symbol (e.g., 'SPY', 'QQQ')
        days: Number of days of historical data
        output_dir: Output directory for CSV file
    """
    print("="*80)
    print(f"DOWNLOADING {symbol} DATA FROM ALPACA")
    print("="*80)

    # Initialize client
    client = StockHistoricalDataClient(
        api_key=os.getenv('ALPACA_PAPER_API_KEY'),
        secret_key=os.getenv('ALPACA_PAPER_SECRET_KEY')
    )

    # Prepare dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    # Output file
    csv_file = os.path.join(output_dir, f'{symbol}_1m.csv')
    os.makedirs(output_dir, exist_ok=True)

    # Check if file exists (resumable download)
    if os.path.exists(csv_file):
        existing = pd.read_csv(csv_file)
        last_ts = pd.to_datetime(existing['timestamp'].iloc[-1])
        start_date = last_ts + timedelta(minutes=1)
        print(f"\n[RESUME] Continuing from {start_date}")
        print(f"[EXISTING] {len(existing):,} rows already downloaded")

    # Download in chunks
    chunk_days = 30
    all_bars = []
    current = start_date
    pbar = tqdm(total=days, desc=f"Downloading {symbol} 1m data")

    while current < end_date:
        chunk_end = min(current + timedelta(days=chunk_days), end_date)

        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=current,
                end=chunk_end
            )

            bars = client.get_stock_bars(request).df
            bars = bars.reset_index()
            bars = bars[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            bars['timestamp'] = bars['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

            all_bars.append(bars)
            pbar.update((chunk_end - current).days)
            current = chunk_end
            time.sleep(1)

        except Exception as e:
            print(f"\n[ERROR] {e} - retrying in 10s...")
            time.sleep(10)

    pbar.close()

    # Combine and save
    if all_bars:
        new_df = pd.concat(all_bars)
        new_df = new_df.drop_duplicates(subset='timestamp')
        new_df = new_df.sort_values('timestamp')

        if os.path.exists(csv_file):
            existing = pd.read_csv(csv_file)
            full_df = pd.concat([existing, new_df])
            full_df = full_df.drop_duplicates(subset='timestamp')
            full_df = full_df.sort_values('timestamp')
        else:
            full_df = new_df

        full_df.to_csv(csv_file, index=False)
        print(f"\n[DONE] {len(full_df):,} rows saved to {csv_file}")
        print(f"[DATE RANGE] {full_df['timestamp'].iloc[0]} to {full_df['timestamp'].iloc[-1]}")

    else:
        print("\n[WARNING] No new data downloaded")

    print("="*80)


def main():
    parser = argparse.ArgumentParser(description='Download historical data from Alpaca')
    parser.add_argument('--symbol', type=str, required=True, help='Symbol to download (e.g., BTC/USD, ETH/USD, SPY)')
    parser.add_argument('--days', type=int, default=365, help='Number of days of historical data (default: 365)')
    parser.add_argument('--output', type=str, default='../data/raw', help='Output directory')
    parser.add_argument('--type', type=str, choices=['crypto', 'stock', 'auto'], default='auto',
                        help='Asset type (default: auto-detect)')

    args = parser.parse_args()

    # Auto-detect asset type
    if args.type == 'auto':
        if '/' in args.symbol:
            asset_type = 'crypto'
        else:
            asset_type = 'stock'
    else:
        asset_type = args.type

    # Download data
    if asset_type == 'crypto':
        download_crypto_data(args.symbol, args.days, args.output)
    else:
        download_stock_data(args.symbol, args.days, args.output)


if __name__ == '__main__':
    # If no arguments, show examples
    if len(sys.argv) == 1:
        print("="*80)
        print("ALPACA DATA DOWNLOADER")
        print("="*80)
        print("\nUsage:")
        print("  python download_data.py --symbol BTC/USD --days 365")
        print("  python download_data.py --symbol ETH/USD --days 365")
        print("  python download_data.py --symbol SPY --days 365")
        print("\nOptions:")
        print("  --symbol   Symbol to download (required)")
        print("  --days     Number of days (default: 365)")
        print("  --output   Output directory (default: ../data/raw)")
        print("  --type     Asset type: crypto, stock, auto (default: auto)")
        print("\nExamples:")
        print("  python download_data.py --symbol BTC/USD")
        print("  python download_data.py --symbol ETH/USD --days 180")
        print("  python download_data.py --symbol SPY --type stock")
        print("="*80)
        sys.exit(0)

    main()
