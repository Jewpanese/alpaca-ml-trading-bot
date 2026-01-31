# clean_and_prepare_data.py - Clean downloaded data and prepare for backtesting
# Handles zero-volume bars and gaps

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta

print("="*80)
print("DATA CLEANING & PREPARATION")
print("="*80)


def load_and_clean(filepath, timeframe_minutes):
    """
    Load and clean data

    Issues to fix:
    - Zero volume bars (fill with previous non-zero)
    - Gaps (mark for exclusion in backtest)
    """
    print(f"\n[LOAD] {Path(filepath).name}")

    df = pd.read_csv(filepath, parse_dates=['timestamp'])
    print(f"  Original: {len(df):,} rows")

    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Fix zero volume bars
    # Strategy: Forward-fill from last non-zero volume
    zero_vol_count = (df['volume'] == 0).sum()
    if zero_vol_count > 0:
        print(f"  Zero volume bars: {zero_vol_count} ({zero_vol_count/len(df)*100:.1f}%)")

        # Option 1: Mark zero-volume bars
        df['has_volume'] = df['volume'] > 0

        # Option 2: For price data, keep it (may be valid low-liquidity periods)
        # Don't trade these bars in backtest

    # Identify gaps
    df['time_diff'] = df['timestamp'].diff()
    expected_interval = timedelta(minutes=timeframe_minutes)
    tolerance = timedelta(seconds=30)

    df['is_gap_after'] = df['time_diff'] > (expected_interval + tolerance)
    gap_count = df['is_gap_after'].sum()

    if gap_count > 0:
        print(f"  Gaps: {gap_count}")

    # Add features we'll need
    print(f"  Adding basic features...")

    # Returns
    df['returns'] = df['close'].pct_change()

    # Price range
    df['range'] = df['high'] - df['low']
    df['range_pct'] = df['range'] / df['close']

    # Clean up
    df = df.dropna(subset=['returns']).reset_index(drop=True)

    print(f"  Clean: {len(df):,} rows")

    return df


def create_train_val_test_splits(df):
    """
    Split data into train/val/test

    With 1 year of data:
    - Train: 60% (7.2 months)
    - Val: 20% (2.4 months)
    - Test: 20% (2.4 months)
    """
    print(f"\n[SPLIT] Creating train/val/test splits")

    total_rows = len(df)

    train_end_idx = int(total_rows * 0.6)
    val_end_idx = int(total_rows * 0.8)

    train_df = df.iloc[:train_end_idx].copy()
    val_df = df.iloc[train_end_idx:val_end_idx].copy()
    test_df = df.iloc[val_end_idx:].copy()

    print(f"\n  Train: {len(train_df):,} rows")
    print(f"    {train_df['timestamp'].min()} to {train_df['timestamp'].max()}")

    print(f"\n  Validation: {len(val_df):,} rows")
    print(f"    {val_df['timestamp'].min()} to {val_df['timestamp'].max()}")

    print(f"\n  Test: {len(test_df):,} rows")
    print(f"    {test_df['timestamp'].min()} to {test_df['timestamp'].max()}")

    return train_df, val_df, test_df


def save_splits(train_df, val_df, test_df, timeframe_name, output_dir):
    """Save train/val/test splits"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_file = output_dir / f'{timeframe_name}_train.csv'
    val_file = output_dir / f'{timeframe_name}_val.csv'
    test_file = output_dir / f'{timeframe_name}_test.csv'

    train_df.to_csv(train_file, index=False)
    val_df.to_csv(val_file, index=False)
    test_df.to_csv(test_file, index=False)

    print(f"\n[SAVED]")
    print(f"  {train_file}")
    print(f"  {val_file}")
    print(f"  {test_file}")


def print_data_summary(df, name):
    """Print summary statistics"""
    print(f"\n{'='*80}")
    print(f"{name} SUMMARY")
    print(f"{'='*80}")

    print(f"\nRows: {len(df):,}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")

    print(f"\nPrice statistics:")
    print(f"  Min:  ${df['close'].min():,.2f}")
    print(f"  Max:  ${df['close'].max():,.2f}")
    print(f"  Mean: ${df['close'].mean():,.2f}")
    print(f"  Std:  ${df['close'].std():,.2f}")

    print(f"\nVolume statistics:")
    print(f"  Mean: {df['volume'].mean():.2f}")
    print(f"  Median: {df['volume'].median():.2f}")
    print(f"  Max: {df['volume'].max():.2f}")
    print(f"  Zero volume: {(df['volume'] == 0).sum()} ({(df['volume'] == 0).sum()/len(df)*100:.1f}%)")

    print(f"\nReturns statistics:")
    print(f"  Mean: {df['returns'].mean()*100:.4f}%")
    print(f"  Std: {df['returns'].std()*100:.2f}%")
    print(f"  Min: {df['returns'].min()*100:.2f}%")
    print(f"  Max: {df['returns'].max()*100:.2f}%")


def main():
    """Main cleaning process"""

    data_dir = Path(__file__).parent.parent / 'data' / 'raw'
    processed_dir = Path(__file__).parent.parent / 'data' / 'processed'

    # Process each timeframe
    timeframes = [
        ('BTCUSD_1m.csv', 1, 'btc_1m'),
        ('BTCUSD_5m.csv', 5, 'btc_5m'),
        ('BTCUSD_15m.csv', 15, 'btc_15m'),
        ('BTCUSD_1h.csv', 60, 'btc_1h'),
    ]

    for filename, interval_min, tf_name in timeframes:
        print(f"\n{'='*80}")
        print(f"PROCESSING: {filename}")
        print(f"{'='*80}")

        filepath = data_dir / filename

        if not filepath.exists():
            print(f"  [SKIP] File not found")
            continue

        # Load and clean
        df = load_and_clean(filepath, interval_min)

        # Print summary
        print_data_summary(df, f"{tf_name.upper()}")

        # Create splits
        train_df, val_df, test_df = create_train_val_test_splits(df)

        # Save splits
        save_splits(train_df, val_df, test_df, tf_name, processed_dir)

    # Summary
    print(f"\n{'='*80}")
    print("DATA PREPARATION COMPLETE")
    print(f"{'='*80}")

    print(f"\nProcessed data location:")
    print(f"  {processed_dir}/")

    print(f"\nFiles created:")
    print(f"  btc_1m_train.csv, btc_1m_val.csv, btc_1m_test.csv")
    print(f"  btc_5m_train.csv, btc_5m_val.csv, btc_5m_test.csv")
    print(f"  btc_15m_train.csv, btc_15m_val.csv, btc_15m_test.csv")
    print(f"  btc_1h_train.csv, btc_1h_val.csv, btc_1h_test.csv")

    print(f"\n[IMPORTANT NOTES]")
    print(f"""
1. Zero Volume Bars:
   - {((pd.read_csv(data_dir / 'BTCUSD_5m.csv')['volume'] == 0).sum() / len(pd.read_csv(data_dir / 'BTCUSD_5m.csv')) * 100):.1f}% of 5m bars have zero volume
   - This is NORMAL for crypto (low liquidity periods)
   - Strategy: Don't trade these bars (filter in backtest)

2. Data Coverage:
   - You have ~1 year of data (not 5 years)
   - This is ENOUGH to validate edge
   - Splits: 60% train, 20% val, 20% test

3. Next Steps:
   - Run backtest on 5m TRAIN set only
   - Validate on VAL set
   - Keep TEST set untouched until final decision

4. Zero-Volume Filter:
   - Add to your bot: if bar['volume'] == 0: skip
   - This will prevent trading during low-liquidity periods
""")

    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
