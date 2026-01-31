"""
Create Statistical Features in Monthly Blocks
==============================================

For large datasets (1m, 3m data), process month-by-month to avoid memory issues.
Then combine monthly feature files for final analysis.

Strategy:
1. Split raw data into monthly chunks
2. Calculate features for each month (with lookback overlap)
3. Save monthly feature files
4. Combine for rolling windows
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from scipy import stats


def add_volatility_features(df):
    """Volatility Regime Features (5)"""
    # 1. ATR (14-period)
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
    df['atr'] = df['tr'].rolling(14).mean()
    df.drop(['h-l', 'h-pc', 'l-pc', 'tr'], axis=1, inplace=True)

    # 2. ATR Percentile (rolling 200 bars)
    df['atr_percentile'] = df['atr'].rolling(200).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100 if len(x) > 0 else 50
    )

    # 3. Rolling sigma (20-period returns std)
    df['returns'] = df['close'].pct_change()
    df['rolling_std'] = df['returns'].rolling(20).std()

    # 4. Bollinger Band width (normalized)
    df['bb_ma'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_width'] = (df['bb_std'] * 2) / df['bb_ma']

    # 5. High-Low range / close
    df['hl_range_pct'] = (df['high'] - df['low']) / df['close']

    return df


def add_trend_features(df):
    """Trend Structure Features (4)"""
    # 1. ADX
    df = calculate_adx(df, period=14)

    # 2. Linear regression slope (20 bars)
    def calc_slope(y):
        if len(y) < 10:
            return 0
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        return slope

    df['lr_slope_20'] = df['close'].rolling(20).apply(calc_slope)

    # 3. VWAP deviation
    df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).cumsum() / df['volume'].cumsum()
    df['vwap_daily'] = df.groupby(df['timestamp'].dt.date)['vwap'].transform('last')
    df['vwap_deviation'] = (df['close'] - df['vwap_daily']) / df['vwap_daily']

    # 4. Hurst exponent (simplified)
    def calc_hurst(prices, lags=20):
        if len(prices) < lags * 2:
            return 0.5
        prices = np.array(prices)
        tau = []
        for lag in range(2, lags):
            diff = prices[lag:] - prices[:-lag]
            std = np.sqrt(np.std(diff))
            tau.append(std)
        if len(tau) < 5:
            return 0.5
        lags_used = np.arange(2, 2 + len(tau))
        poly = np.polyfit(np.log(lags_used), np.log(tau), 1)
        return poly[0]

    df['hurst'] = df['close'].rolling(100).apply(calc_hurst)

    return df


def add_distribution_features(df):
    """Distribution Awareness Features (3)"""
    # 1. Rolling skew
    df['returns_skew'] = df['returns'].rolling(20).skew()

    # 2. Rolling kurtosis
    df['returns_kurtosis'] = df['returns'].rolling(20).apply(lambda x: stats.kurtosis(x))

    # 3. Maximum Adverse Excursion
    df['rolling_max'] = df['close'].rolling(20).max()
    df['max_adverse_excursion'] = (df['close'] - df['rolling_max']) / df['rolling_max']

    return df


def add_optional_features(df):
    """Optional Features (3)"""
    # Volume Z-score
    df['volume_ma'] = df['volume'].rolling(20).mean()
    df['volume_std'] = df['volume'].rolling(20).std()
    df['volume_zscore'] = (df['volume'] - df['volume_ma']) / df['volume_std']

    # Approximate Entropy (simplified version for speed)
    df['approx_entropy'] = 0.5  # Placeholder - too expensive for 1m data

    # Time of day
    df['hour'] = df['timestamp'].dt.hour
    df['is_us_session'] = ((df['hour'] >= 13) & (df['hour'] <= 21)).astype(int)

    return df


def calculate_adx(df, period=14):
    """Calculate ADX"""
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)

    df['plus_dm'] = np.where((df['high'] - df['high'].shift(1)) > (df['low'].shift(1) - df['low']),
                              df['high'] - df['high'].shift(1), 0)
    df['plus_dm'] = np.where(df['plus_dm'] < 0, 0, df['plus_dm'])

    df['minus_dm'] = np.where((df['low'].shift(1) - df['low']) > (df['high'] - df['high'].shift(1)),
                               df['low'].shift(1) - df['low'], 0)
    df['minus_dm'] = np.where(df['minus_dm'] < 0, 0, df['minus_dm'])

    df['tr_smooth'] = df['tr'].rolling(period).sum()
    df['plus_dm_smooth'] = df['plus_dm'].rolling(period).sum()
    df['minus_dm_smooth'] = df['minus_dm'].rolling(period).sum()

    df['plus_di'] = 100 * df['plus_dm_smooth'] / df['tr_smooth']
    df['minus_di'] = 100 * df['minus_dm_smooth'] / df['tr_smooth']

    df['dx'] = 100 * abs(df['plus_di'] - df['minus_di']) / (df['plus_di'] + df['minus_di'])
    df['adx'] = df['dx'].rolling(period).mean()

    df.drop(['h-l', 'h-pc', 'l-pc', 'tr', 'plus_dm', 'minus_dm',
             'tr_smooth', 'plus_dm_smooth', 'minus_dm_smooth',
             'plus_di', 'minus_di', 'dx'], axis=1, inplace=True)

    return df


def winsorize_features(df, feature_cols, limits=(0.01, 0.99)):
    """Cap outliers at 1st and 99th percentile"""
    for col in feature_cols:
        if col not in df.columns:
            continue
        lower = df[col].quantile(limits[0])
        upper = df[col].quantile(limits[1])
        df[col] = df[col].clip(lower, upper)
    return df


def process_monthly_block(df, month_name):
    """Process a single month of data"""
    print(f"\n[PROCESSING] {month_name}")
    print(f"  Bars: {len(df):,}")

    # Add features
    df = add_volatility_features(df)
    df = add_trend_features(df)
    df = add_distribution_features(df)
    df = add_optional_features(df)

    # Feature columns
    feature_cols = [
        'atr', 'atr_percentile', 'rolling_std', 'bb_width', 'hl_range_pct',
        'adx', 'lr_slope_20', 'vwap_deviation', 'hurst',
        'returns_skew', 'returns_kurtosis', 'max_adverse_excursion',
        'volume_zscore', 'approx_entropy', 'is_us_session'
    ]

    # Winsorize
    df = winsorize_features(df, feature_cols)

    # Drop NaN rows
    original_len = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = original_len - len(df)

    print(f"  After NaN removal: {len(df):,} bars ({dropped} dropped)")

    return df


def create_monthly_features(timeframe):
    """Create features for a timeframe in monthly blocks"""

    print("="*80)
    print(f"MONTHLY FEATURE GENERATION - {timeframe.upper()}")
    print("="*80)

    project_root = Path(__file__).parent.parent
    input_path = project_root / 'data' / 'raw' / f'BTCUSD_{timeframe}.csv'
    output_dir = project_root / 'data' / 'features_monthly' / timeframe
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"\n[ERROR] {input_path} not found")
        return

    # Load full dataset
    print(f"\n[LOAD] Reading {input_path}...")
    df = pd.read_csv(input_path, parse_dates=['timestamp'])
    print(f"  Total bars: {len(df):,}")
    print(f"  Period: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Add year-month column
    df['year_month'] = df['timestamp'].dt.to_period('M')

    # Get all unique months
    months = df['year_month'].unique()
    print(f"\n[SPLIT] Found {len(months)} months")

    all_monthly_dfs = []

    for month in months:
        month_str = str(month)

        # Get this month's data PLUS 200 bars lookback for rolling features
        month_data = df[df['year_month'] == month].copy()

        if len(month_data) == 0:
            continue

        # Get lookback data (200 bars before month start)
        month_start_idx = month_data.index[0]
        lookback_start = max(0, month_start_idx - 200)

        # Combine lookback + month data
        combined_data = df.iloc[lookback_start:month_data.index[-1]+1].copy()

        # Process with features
        featured_df = process_monthly_block(combined_data, month_str)

        # Only keep the actual month (not lookback)
        featured_month = featured_df[featured_df['year_month'] == month].copy()

        if len(featured_month) > 0:
            # Save monthly file
            monthly_path = output_dir / f'{month_str}.csv'
            featured_month.to_csv(monthly_path, index=False)
            print(f"  Saved: {monthly_path.name} ({len(featured_month):,} bars)")

            all_monthly_dfs.append(featured_month)

    # Combine all months
    if all_monthly_dfs:
        print(f"\n[COMBINE] Merging {len(all_monthly_dfs)} monthly files...")
        combined_df = pd.concat(all_monthly_dfs, ignore_index=True)
        combined_df = combined_df.drop('year_month', axis=1, errors='ignore')
        combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)

        # Save combined file
        combined_path = project_root / 'data' / 'features' / f'btc_{timeframe}_features.csv'
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(combined_path, index=False)

        print(f"\n[SAVED] Combined features: {combined_path}")
        print(f"  Total bars: {len(combined_df):,}")
        print(f"  Period: {combined_df['timestamp'].min()} to {combined_df['timestamp'].max()}")

        return combined_df
    else:
        print(f"\n[ERROR] No monthly data processed")
        return None


def create_rolling_windows(df, timeframe):
    """Create 8 rolling windows from combined features"""

    print(f"\n{'='*80}")
    print(f"CREATING ROLLING WINDOWS - {timeframe.upper()}")
    print(f"{'='*80}")

    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'data' / f'windows_{timeframe}'
    output_dir.mkdir(parents=True, exist_ok=True)

    windows = [
        ('2021-01-01', '2021-12-31', '2022-01-01', '2022-06-30', 'window_1'),
        ('2021-01-01', '2022-06-30', '2022-07-01', '2022-12-31', 'window_2'),
        ('2021-01-01', '2022-12-31', '2023-01-01', '2023-06-30', 'window_3'),
        ('2021-01-01', '2023-06-30', '2023-07-01', '2023-12-31', 'window_4'),
        ('2021-01-01', '2023-12-31', '2024-01-01', '2024-06-30', 'window_5'),
        ('2021-01-01', '2024-06-30', '2024-07-01', '2024-12-31', 'window_6'),
        ('2021-01-01', '2024-12-31', '2025-01-01', '2025-06-30', 'window_7'),
        ('2021-01-01', '2025-06-30', '2025-07-01', '2025-12-31', 'window_8'),
    ]

    for train_start, train_end, val_start, val_end, name in windows:
        print(f"\n[{name.upper()}]")
        print(f"  Train: {train_start} → {train_end}")
        print(f"  Val:   {val_start} → {val_end}")

        train_df = df[(df['timestamp'] >= train_start) & (df['timestamp'] <= train_end)].copy()
        val_df = df[(df['timestamp'] >= val_start) & (df['timestamp'] <= val_end)].copy()

        train_path = output_dir / f'{name}_train.csv'
        val_path = output_dir / f'{name}_val.csv'

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)

        print(f"  Train: {len(train_df):,} bars → {train_path.name}")
        print(f"  Val:   {len(val_df):,} bars → {val_path.name}")

    print(f"\n{'='*80}")
    print(f"Created 8 rolling windows in {output_dir}")
    print(f"{'='*80}\n")


def main():
    """Process all timeframes in monthly blocks"""

    # User requested: 1m, 3m, 5m after 15m failed
    timeframes = ['1m', '3m', '5m']

    for tf in timeframes:
        print(f"\n\n{'#'*80}")
        print(f"# TIMEFRAME: {tf.upper()}")
        print(f"{'#'*80}\n")

        # Create monthly features
        combined_df = create_monthly_features(tf)

        # Create rolling windows if successful
        if combined_df is not None:
            create_rolling_windows(combined_df, tf)

    print(f"\n{'='*80}")
    print("ALL TIMEFRAMES COMPLETE")
    print(f"{'='*80}")
    print("\nNext: Run test_multi_timeframe.py to test statistical baseline")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
