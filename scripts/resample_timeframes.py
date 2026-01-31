# resample_timeframes.py - Create higher timeframe data from 1-minute bars
# Generates 5m, 15m, 30m, 1h, 4h data for multi-timeframe testing

import pandas as pd
import numpy as np
from pathlib import Path

print("="*80)
print("TIMEFRAME RESAMPLING")
print("="*80)

# Load 1-minute data
print("\n[1/2] Loading 1-minute data...")
df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
print(f"Loaded {len(df):,} 1-minute bars")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# Set timestamp as index for resampling
df.set_index('timestamp', inplace=True)

# Define timeframes to generate
timeframes = {
    '5T': 'BTCUSD_5m.csv',
    '15T': 'BTCUSD_15m.csv',
    '30T': 'BTCUSD_30m.csv',
    '1H': 'BTCUSD_1h.csv',
    '2H': 'BTCUSD_2h.csv',
    '3H': 'BTCUSD_3h.csv',
    '4H': 'BTCUSD_4h.csv',
    '6H': 'BTCUSD_6h.csv',
    '8H': 'BTCUSD_8h.csv'
}

print(f"\n[2/2] Resampling to {len(timeframes)} timeframes...")

output_dir = Path('../data/raw')

for rule, filename in timeframes.items():
    print(f"\nResampling to {rule}...")

    # Resample OHLCV data
    resampled = pd.DataFrame()
    resampled['open'] = df['open'].resample(rule).first()
    resampled['high'] = df['high'].resample(rule).max()
    resampled['low'] = df['low'].resample(rule).min()
    resampled['close'] = df['close'].resample(rule).last()
    resampled['volume'] = df['volume'].resample(rule).sum()

    # Drop any NaN rows
    resampled = resampled.dropna()

    # Reset index to get timestamp as column
    resampled = resampled.reset_index()

    # Save to CSV
    output_path = output_dir / filename
    resampled.to_csv(output_path, index=False)

    print(f"  Created {len(resampled):,} bars")
    print(f"  Saved to: {output_path}")

print("\n" + "="*80)
print("RESAMPLING COMPLETE")
print("="*80)
print("\nGenerated files:")
for filename in timeframes.values():
    print(f"  - {filename}")
