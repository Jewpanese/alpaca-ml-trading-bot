# validate_data.py - Validate downloaded historical data quality
# Checks for gaps, anomalies, and data integrity

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import timedelta

print("="*80)
print("DATA QUALITY VALIDATION")
print("="*80)


def load_data(filepath):
    """Load CSV data"""
    print(f"\n[LOAD] {filepath}")

    if not Path(filepath).exists():
        print(f"  [ERROR] File not found")
        return None

    df = pd.read_csv(filepath, parse_dates=['timestamp'])
    print(f"  [OK] Loaded {len(df):,} rows")

    return df


def check_gaps(df, expected_interval_minutes):
    """Check for missing bars (gaps in data)"""
    print(f"\n[CHECK] Looking for gaps (expected interval: {expected_interval_minutes}min)")

    df = df.sort_values('timestamp').reset_index(drop=True)

    # Calculate time differences
    df['time_diff'] = df['timestamp'].diff()

    # Expected interval
    expected = timedelta(minutes=expected_interval_minutes)
    tolerance = timedelta(seconds=30)  # Allow 30s tolerance

    # Find gaps
    gaps = df[df['time_diff'] > expected + tolerance].copy()

    if len(gaps) == 0:
        print(f"  [OK] No gaps found")
        return True

    print(f"  [WARNING] Found {len(gaps)} gaps")
    print(f"\n  Largest gaps:")

    gaps['gap_minutes'] = gaps['time_diff'].dt.total_seconds() / 60
    largest_gaps = gaps.nlargest(5, 'gap_minutes')[['timestamp', 'gap_minutes']]

    for _, row in largest_gaps.iterrows():
        print(f"    {row['timestamp']}: {row['gap_minutes']:.0f} minutes")

    total_gap_minutes = gaps['gap_minutes'].sum()
    print(f"\n  Total gap: {total_gap_minutes:.0f} minutes ({total_gap_minutes/60:.1f} hours)")

    return len(gaps) < len(df) * 0.01  # Allow up to 1% gaps


def check_anomalies(df):
    """Check for price/volume anomalies"""
    print(f"\n[CHECK] Looking for anomalies")

    issues = []

    # Check for zero/negative prices
    zero_prices = (df['close'] <= 0).sum()
    if zero_prices > 0:
        issues.append(f"Zero/negative prices: {zero_prices}")

    # Check for zero volume
    zero_volume = (df['volume'] == 0).sum()
    if zero_volume > len(df) * 0.05:  # More than 5%
        issues.append(f"Zero volume bars: {zero_volume} ({zero_volume/len(df)*100:.1f}%)")

    # Check for extreme price moves (> 20% in one bar)
    df['pct_change'] = df['close'].pct_change().abs()
    extreme_moves = (df['pct_change'] > 0.20).sum()
    if extreme_moves > 0:
        issues.append(f"Extreme price moves (>20%): {extreme_moves}")

    # Check for OHLC consistency
    invalid_bars = (
        (df['high'] < df['low']) |
        (df['close'] > df['high']) |
        (df['close'] < df['low']) |
        (df['open'] > df['high']) |
        (df['open'] < df['low'])
    ).sum()

    if invalid_bars > 0:
        issues.append(f"Invalid OHLC bars: {invalid_bars}")

    if len(issues) == 0:
        print(f"  [OK] No anomalies detected")
        return True

    print(f"  [WARNING] Found issues:")
    for issue in issues:
        print(f"    - {issue}")

    return len(issues) == 0


def check_coverage(df, expected_start, expected_end):
    """Check if data covers expected date range"""
    print(f"\n[CHECK] Date coverage")

    actual_start = df['timestamp'].min()
    actual_end = df['timestamp'].max()

    print(f"  Expected: {expected_start} to {expected_end}")
    print(f"  Actual:   {actual_start} to {actual_end}")

    start_diff = abs((actual_start - pd.to_datetime(expected_start)).days)
    end_diff = abs((actual_end - pd.to_datetime(expected_end)).days)

    if start_diff <= 7 and end_diff <= 7:
        print(f"  [OK] Coverage within 1 week of expected")
        return True
    else:
        print(f"  [WARNING] Coverage differs by start:{start_diff}d, end:{end_diff}d")
        return False


def print_statistics(df):
    """Print data statistics"""
    print(f"\n[STATISTICS]")

    print(f"\n  Date Range:")
    print(f"    Start: {df['timestamp'].min()}")
    print(f"    End:   {df['timestamp'].max()}")
    print(f"    Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")

    print(f"\n  Price Statistics:")
    print(f"    Min:  ${df['close'].min():,.2f}")
    print(f"    Max:  ${df['close'].max():,.2f}")
    print(f"    Mean: ${df['close'].mean():,.2f}")
    print(f"    Std:  ${df['close'].std():,.2f}")

    print(f"\n  Volume Statistics:")
    print(f"    Mean: {df['volume'].mean():.2f}")
    print(f"    Max:  {df['volume'].max():.2f}")
    print(f"    Zero volume bars: {(df['volume'] == 0).sum()} ({(df['volume'] == 0).sum()/len(df)*100:.1f}%)")

    print(f"\n  Sample Data (first 5 rows):")
    print(df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].head())


def validate_file(filepath, expected_interval_minutes, expected_start=None, expected_end=None):
    """
    Full validation of a data file

    Returns: (passed, issues)
    """
    print(f"\n{'='*80}")
    print(f"VALIDATING: {Path(filepath).name}")
    print(f"{'='*80}")

    df = load_data(filepath)

    if df is None:
        return False, ["File not found"]

    issues = []

    # Run all checks
    if not check_gaps(df, expected_interval_minutes):
        issues.append("Gaps in data")

    if not check_anomalies(df):
        issues.append("Anomalies detected")

    if expected_start and expected_end:
        if not check_coverage(df, expected_start, expected_end):
            issues.append("Coverage incomplete")

    # Print statistics
    print_statistics(df)

    # Final verdict
    print(f"\n{'='*80}")
    if len(issues) == 0:
        print(f"[PASS] Data quality: GOOD")
        print(f"{'='*80}")
        return True, []
    else:
        print(f"[ISSUES] Data quality: ACCEPTABLE WITH WARNINGS")
        print(f"Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        print(f"{'='*80}")
        return False, issues


def main():
    """Validate all downloaded files"""

    data_dir = Path(__file__).parent.parent / 'data' / 'raw'

    # Expected date range (5 years from now)
    from datetime import datetime
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*5)

    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')

    # Validate each timeframe
    files_to_validate = [
        ('BTCUSD_1m.csv', 1),
        ('BTCUSD_5m.csv', 5),
        ('BTCUSD_15m.csv', 15),
        ('BTCUSD_1h.csv', 60),
    ]

    results = {}

    for filename, interval_minutes in files_to_validate:
        filepath = data_dir / filename
        passed, issues = validate_file(filepath, interval_minutes, start_str, end_str)
        results[filename] = {'passed': passed, 'issues': issues}

    # Summary
    print(f"\n{'='*80}")
    print("VALIDATION SUMMARY")
    print(f"{'='*80}")

    all_passed = True

    for filename, result in results.items():
        status = "PASS" if result['passed'] else "WARNINGS"
        print(f"\n{filename:20s}: {status}")
        if result['issues']:
            for issue in result['issues']:
                print(f"  - {issue}")

        if not result['passed']:
            all_passed = False

    print(f"\n{'='*80}")

    if all_passed:
        print("[COMPLETE] All files validated successfully")
        print("\n[READY] Data ready for Phase 2 backtesting")
    else:
        print("[COMPLETE] Validation complete with warnings")
        print("\n[NOTE] Minor issues are acceptable for backtesting")
        print("       Major gaps or anomalies should be investigated")

    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
