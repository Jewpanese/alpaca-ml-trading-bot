"""
Create Train/Val/Test Windows for Walk-Forward Validation
==========================================================

Proper 3-way split to prevent data snooping:
- TRAIN: Used to fit statistical parameters or train ML models (not used for our statistical baseline)
- VAL: Used to test different timeframes and select best one
- TEST: Final holdout set, only used ONCE on best timeframe

Split Strategy (for each 6-month validation period):
- First 3 months → VAL
- Last 3 months → TEST

This way we:
1. Test on VAL to select best timeframe
2. Only touch TEST once we've made final decision
3. Prevent overfitting to the selection process
"""

import pandas as pd
from pathlib import Path


def create_train_val_test_windows(df, timeframe):
    """
    Create 8 rolling windows with train/val/test splits

    Each window:
    - TRAIN: Expanding window from 2021 start
    - VAL: First 3 months of validation period (for timeframe selection)
    - TEST: Last 3 months of validation period (for final verification)

    Example Window 1:
    - TRAIN: 2021-01-01 to 2021-12-31 (12 months)
    - VAL:   2022-01-01 to 2022-03-31 (3 months) ← Use this to select timeframe
    - TEST:  2022-04-01 to 2022-06-30 (3 months) ← Use this ONLY for final check
    """

    print(f"\n{'='*80}")
    print(f"CREATING TRAIN/VAL/TEST WINDOWS - {timeframe.upper()}")
    print(f"{'='*80}")

    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'data' / f'windows_{timeframe}'
    output_dir.mkdir(parents=True, exist_ok=True)

    # 8 windows with 3-way split
    windows = [
        # (train_start, train_end, val_start, val_end, test_start, test_end, window_name)
        ('2021-01-01', '2021-12-31', '2022-01-01', '2022-03-31', '2022-04-01', '2022-06-30', 'window_1'),
        ('2021-01-01', '2022-06-30', '2022-07-01', '2022-09-30', '2022-10-01', '2022-12-31', 'window_2'),
        ('2021-01-01', '2022-12-31', '2023-01-01', '2023-03-31', '2023-04-01', '2023-06-30', 'window_3'),
        ('2021-01-01', '2023-06-30', '2023-07-01', '2023-09-30', '2023-10-01', '2023-12-31', 'window_4'),
        ('2021-01-01', '2023-12-31', '2024-01-01', '2024-03-31', '2024-04-01', '2024-06-30', 'window_5'),
        ('2021-01-01', '2024-06-30', '2024-07-01', '2024-09-30', '2024-10-01', '2024-12-31', 'window_6'),
        ('2021-01-01', '2024-12-31', '2025-01-01', '2025-03-31', '2025-04-01', '2025-06-30', 'window_7'),
        ('2021-01-01', '2025-06-30', '2025-07-01', '2025-09-30', '2025-10-01', '2025-12-31', 'window_8'),
    ]

    print(f"\nStrategy:")
    print(f"  VAL: First 3 months of each period (for timeframe selection)")
    print(f"  TEST: Last 3 months of each period (holdout set)")
    print(f"  This prevents data snooping during timeframe selection\n")

    for train_start, train_end, val_start, val_end, test_start, test_end, name in windows:
        print(f"\n[{name.upper()}]")
        print(f"  Train: {train_start} to {train_end}")
        print(f"  Val:   {val_start} to {val_end} (for selection)")
        print(f"  Test:  {test_start} to {test_end} (holdout)")

        # Split data
        train_df = df[(df['timestamp'] >= train_start) & (df['timestamp'] <= train_end)].copy()
        val_df = df[(df['timestamp'] >= val_start) & (df['timestamp'] <= val_end)].copy()
        test_df = df[(df['timestamp'] >= test_start) & (df['timestamp'] <= test_end)].copy()

        # Save
        train_path = output_dir / f'{name}_train.csv'
        val_path = output_dir / f'{name}_val.csv'
        test_path = output_dir / f'{name}_test.csv'

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)

        print(f"  Train: {len(train_df):,} bars -> {train_path.name}")
        print(f"  Val:   {len(val_df):,} bars -> {val_path.name}")
        print(f"  Test:  {len(test_df):,} bars -> {test_path.name}")

    print(f"\n{'='*80}")
    print(f"Created 8 rolling windows (3-way split) in {output_dir}")
    print(f"{'='*80}")
    print(f"\nNext steps:")
    print(f"  1. Test on VAL sets to select best timeframe")
    print(f"  2. ONLY touch TEST set once for final verification")
    print(f"{'='*80}\n")


def main():
    """Create train/val/test windows for all timeframes"""

    project_root = Path(__file__).parent.parent

    # Process timeframes that have feature files
    timeframes = ['1m', '3m', '5m', '15m']

    for tf in timeframes:
        print(f"\n{'#'*80}")
        print(f"# TIMEFRAME: {tf.upper()}")
        print(f"{'#'*80}\n")

        # Load combined features
        features_path = project_root / 'data' / 'features' / f'btc_{tf}_features.csv'

        if not features_path.exists():
            print(f"[SKIP] Features not found: {features_path}")
            continue

        print(f"[LOAD] Reading {features_path.name}...")
        df = pd.read_csv(features_path, parse_dates=['timestamp'])
        print(f"  Loaded {len(df):,} bars from {df['timestamp'].min()} to {df['timestamp'].max()}")

        # Create windows
        create_train_val_test_windows(df, tf)

    print(f"\n{'='*80}")
    print("ALL TIMEFRAMES COMPLETE")
    print(f"{'='*80}")
    print(f"\nCreated train/val/test splits for: {', '.join(timeframes)}")
    print(f"\nTesting procedure:")
    print(f"  1. Run test_all_windows.py on VAL sets (all timeframes)")
    print(f"  2. Select best timeframe based on VAL performance")
    print(f"  3. Run ONCE on TEST set for final verification")
    print(f"  4. This prevents overfitting to timeframe selection")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
