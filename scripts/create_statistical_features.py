"""
Statistical Feature Engineering - BTC Trading
==============================================

Philosophy: 12-15 features max, pure statistical, regime-focused

No prediction, just:
- Volatility state detection
- Trend strength measurement
- Distribution awareness
- Risk quantification

These features feed into:
1. Pure statistical rules (primary)
2. Optional LightGBM confidence weighting (secondary)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from scipy.special import entr


def add_volatility_features(df):
    """
    Volatility Regime Features (5)

    Most important for BTC - volatility regime IS the edge
    """
    # 1. ATR (14-period)
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
    df['atr'] = df['tr'].rolling(14).mean()
    df.drop(['h-l', 'h-pc', 'l-pc', 'tr'], axis=1, inplace=True)

    # 2. ATR Percentile (rolling 200 bars)
    # Core regime detector: compression (<25), normal (25-75), expansion (>75)
    df['atr_percentile'] = df['atr'].rolling(200).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100 if len(x) > 0 else 50
    )

    # 3. Rolling sigma (20-period returns std)
    df['returns'] = df['close'].pct_change()
    df['rolling_std'] = df['returns'].rolling(20).std()

    # 4. Bollinger Band width (normalized)
    df['bb_ma'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_width'] = (df['bb_std'] * 2) / df['bb_ma']  # Normalized

    # 5. High-Low range / close (intrabar volatility)
    df['hl_range_pct'] = (df['high'] - df['low']) / df['close']

    return df


def add_trend_features(df):
    """
    Trend Structure Features (4)

    Detect trending vs choppy markets
    """
    # 1. ADX (14-period) - Trend strength
    df = calculate_adx(df, period=14)

    # 2. Linear regression slope (20 bars)
    # Positive = uptrend, negative = downtrend, near-zero = range
    def calc_slope(y):
        if len(y) < 10:
            return 0
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        return slope

    df['lr_slope_20'] = df['close'].rolling(20).apply(calc_slope)

    # 3. VWAP deviation (mean reversion indicator)
    # Calculate VWAP
    df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).cumsum() / df['volume'].cumsum()
    df['vwap_daily'] = df.groupby(df['timestamp'].dt.date)['vwap'].transform('last')
    df['vwap_deviation'] = (df['close'] - df['vwap_daily']) / df['vwap_daily']

    # 4. Hurst exponent (optional - trend persistence)
    # Simplified Hurst: 0.5 = random walk, >0.5 = trending, <0.5 = mean reverting
    def calc_hurst(prices, lags=20):
        """Simplified Hurst exponent"""
        if len(prices) < lags * 2:
            return 0.5

        prices = np.array(prices)

        # Calculate standard deviations at different lags
        tau = []
        for lag in range(2, lags):
            # Calculate differences
            diff = prices[lag:] - prices[:-lag]
            # Calculate std
            std = np.sqrt(np.std(diff))
            tau.append(std)

        # Fit log(tau) vs log(lag)
        if len(tau) < 5:
            return 0.5

        lags_used = np.arange(2, 2 + len(tau))
        poly = np.polyfit(np.log(lags_used), np.log(tau), 1)

        return poly[0]  # Hurst exponent

    df['hurst'] = df['close'].rolling(100).apply(calc_hurst)

    return df


def add_distribution_features(df):
    """
    Distribution Awareness Features (3)

    BTC returns are NOT normal - heavy tails matter
    """
    # 1. Rolling skew (20-period)
    # Positive skew = upside bias, negative = downside bias
    df['returns_skew'] = df['returns'].rolling(20).skew()

    # 2. Rolling kurtosis (20-period)
    # High kurtosis = fat tails, expect violent moves
    df['returns_kurtosis'] = df['returns'].rolling(20).apply(lambda x: stats.kurtosis(x))

    # 3. Maximum Adverse Excursion (recent)
    # Track max drawdown in last 20 bars
    df['rolling_max'] = df['close'].rolling(20).max()
    df['max_adverse_excursion'] = (df['close'] - df['rolling_max']) / df['rolling_max']

    return df


def add_optional_features(df):
    """
    Optional Features (pick 1-3)

    Only add if needed for specific strategies
    """
    # Volume Z-score
    df['volume_ma'] = df['volume'].rolling(20).mean()
    df['volume_std'] = df['volume'].rolling(20).std()
    df['volume_zscore'] = (df['volume'] - df['volume_ma']) / df['volume_std']

    # Approximate Entropy (market efficiency)
    def approx_entropy(prices, m=2, r=None):
        """
        Approximate entropy - measures randomness
        High entropy = random (no edge)
        Low entropy = structure forming (potential edge)
        """
        if len(prices) < 10:
            return 0.5

        prices = np.array(prices)

        if r is None:
            r = 0.2 * np.std(prices)

        def _maxdist(x_i, x_j):
            return max([abs(x_i[k] - x_j[k]) for k in range(len(x_i))])

        def _phi(m):
            patterns = np.array([[prices[i + j] for j in range(m)]
                                for i in range(len(prices) - m + 1)])
            C = [len([1 for p in patterns if _maxdist(p, pattern) <= r]) / len(patterns)
                 for pattern in patterns]
            return sum(np.log(C)) / len(C)

        try:
            return abs(_phi(m+1) - _phi(m))
        except:
            return 0.5

    df['approx_entropy'] = df['close'].rolling(50).apply(approx_entropy)

    # Time of day (Asia/EU/US session)
    df['hour'] = df['timestamp'].dt.hour
    df['is_us_session'] = ((df['hour'] >= 13) & (df['hour'] <= 21)).astype(int)  # 8am-4pm ET
    df['is_asia_session'] = ((df['hour'] >= 0) & (df['hour'] <= 8)).astype(int)  # 7pm-3am ET

    return df


def calculate_adx(df, period=14):
    """Calculate ADX (Average Directional Index)"""
    # True Range
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)

    # Directional Movement
    df['plus_dm'] = np.where((df['high'] - df['high'].shift(1)) > (df['low'].shift(1) - df['low']),
                              df['high'] - df['high'].shift(1), 0)
    df['plus_dm'] = np.where(df['plus_dm'] < 0, 0, df['plus_dm'])

    df['minus_dm'] = np.where((df['low'].shift(1) - df['low']) > (df['high'] - df['high'].shift(1)),
                               df['low'].shift(1) - df['low'], 0)
    df['minus_dm'] = np.where(df['minus_dm'] < 0, 0, df['minus_dm'])

    # Smooth
    df['tr_smooth'] = df['tr'].rolling(period).sum()
    df['plus_dm_smooth'] = df['plus_dm'].rolling(period).sum()
    df['minus_dm_smooth'] = df['minus_dm'].rolling(period).sum()

    # Directional Indicators
    df['plus_di'] = 100 * df['plus_dm_smooth'] / df['tr_smooth']
    df['minus_di'] = 100 * df['minus_dm_smooth'] / df['tr_smooth']

    # ADX
    df['dx'] = 100 * abs(df['plus_di'] - df['minus_di']) / (df['plus_di'] + df['minus_di'])
    df['adx'] = df['dx'].rolling(period).mean()

    # Clean up
    df.drop(['h-l', 'h-pc', 'l-pc', 'tr', 'plus_dm', 'minus_dm',
             'tr_smooth', 'plus_dm_smooth', 'minus_dm_smooth',
             'plus_di', 'minus_di', 'dx'], axis=1, inplace=True)

    return df


def winsorize_features(df, feature_cols, limits=(0.01, 0.99)):
    """
    Cap outliers at 1st and 99th percentile

    Prevents flash crashes and extreme events from dominating
    """
    print(f"\n[WINSORIZE] Capping outliers at {limits[0]*100:.0f}% and {limits[1]*100:.0f}% percentiles")

    for col in feature_cols:
        if col not in df.columns:
            continue

        lower = df[col].quantile(limits[0])
        upper = df[col].quantile(limits[1])

        # Count how many values are capped
        n_lower = (df[col] < lower).sum()
        n_upper = (df[col] > upper).sum()

        if n_lower + n_upper > 0:
            df[col] = df[col].clip(lower, upper)
            print(f"  {col:20s}: Capped {n_lower} lower, {n_upper} upper outliers")

    return df


def create_statistical_features(input_path, output_path):
    """
    Main pipeline: Create lean statistical features

    Output: 12-15 features max, winsorized, ready for statistical rules or LightGBM
    """
    print("="*80)
    print("STATISTICAL FEATURE ENGINEERING")
    print("="*80)
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")

    # Load data
    print(f"\n[LOAD] Reading data...")
    df = pd.read_csv(input_path, parse_dates=['timestamp'])
    print(f"  Loaded {len(df):,} bars from {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Add features
    print(f"\n[FEATURES] Creating statistical features...")

    print(f"  1. Volatility features (5)...")
    df = add_volatility_features(df)

    print(f"  2. Trend features (4)...")
    df = add_trend_features(df)

    print(f"  3. Distribution features (3)...")
    df = add_distribution_features(df)

    print(f"  4. Optional features (3)...")
    df = add_optional_features(df)

    # Define feature columns (exclude OHLCV and timestamp)
    feature_cols = [
        # Volatility (5)
        'atr', 'atr_percentile', 'rolling_std', 'bb_width', 'hl_range_pct',
        # Trend (4)
        'adx', 'lr_slope_20', 'vwap_deviation', 'hurst',
        # Distribution (3)
        'returns_skew', 'returns_kurtosis', 'max_adverse_excursion',
        # Optional (3)
        'volume_zscore', 'approx_entropy', 'is_us_session'
    ]

    print(f"\n  Total features: {len(feature_cols)}")

    # Winsorize
    df = winsorize_features(df, feature_cols)

    # Drop NaN rows (from rolling windows)
    original_len = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = original_len - len(df)

    print(f"\n[CLEAN] Dropped {dropped:,} rows with NaN ({dropped/original_len*100:.1f}%)")
    print(f"  Final dataset: {len(df):,} bars")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\n[SAVED] {output_path}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Rows: {len(df):,}")

    # Summary statistics
    print(f"\n[SUMMARY] Feature Statistics")
    print(f"{'='*80}")

    for col in feature_cols:
        if col in df.columns:
            print(f"{col:25s}: μ={df[col].mean():7.4f}, σ={df[col].std():7.4f}, "
                  f"min={df[col].min():7.4f}, max={df[col].max():7.4f}")

    print(f"{'='*80}\n")

    return df


def create_rolling_windows(df, output_dir):
    """
    Create 8 rolling windows for walk-forward validation

    5 years of data (2021-2026):
    - Window 1: Train 2021 → Val Q1-Q2 2022
    - Window 2: Train 2021-H1'22 → Val Q3-Q4 2022
    - Window 3: Train 2021-2022 → Val Q1-Q2 2023
    - Window 4: Train 2021-H1'23 → Val Q3-Q4 2023
    - Window 5: Train 2021-2023 → Val Q1-Q2 2024
    - Window 6: Train 2021-H1'24 → Val Q3-Q4 2024
    - Window 7: Train 2021-2024 → Val Q1-Q2 2025
    - Window 8: Train 2021-H1'25 → Val Q3-Q4 2025
    """
    print(f"\n{'='*80}")
    print("CREATING ROLLING WINDOWS")
    print(f"{'='*80}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    windows = [
        # (train_start, train_end, val_start, val_end, window_name)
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

        # Split data
        train_df = df[(df['timestamp'] >= train_start) & (df['timestamp'] <= train_end)].copy()
        val_df = df[(df['timestamp'] >= val_start) & (df['timestamp'] <= val_end)].copy()

        # Save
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
    """
    Create statistical features for all timeframes (1m, 3m, 5m, 15m)
    """
    project_root = Path(__file__).parent.parent

    # Timeframes to process (user requested: 1m, 3m, 5m after 15m failed)
    timeframes = ['1m', '3m', '5m', '15m']

    for tf in timeframes:
        print("\n" + "="*80)
        print(f"PROCESSING {tf.upper()} DATA")
        print("="*80)

        input_path = project_root / 'data' / 'raw' / f'BTCUSD_{tf}.csv'
        output_path = project_root / 'data' / 'features' / f'btc_{tf}_features.csv'

        # Check if input file exists
        if not input_path.exists():
            print(f"\n[SKIP] {input_path} not found")
            continue

        # Create features
        df = create_statistical_features(input_path, output_path)

        # Create rolling windows
        windows_dir = project_root / 'data' / f'windows_{tf}'
        create_rolling_windows(df, windows_dir)

    print("\n" + "="*80)
    print("ALL TIMEFRAMES COMPLETE")
    print("="*80)
    print(f"\nTimeframes processed: {', '.join(timeframes)}")
    print(f"\nNext steps:")
    print(f"  1. Test statistical baseline on each timeframe")
    print(f"  2. Compare expectancy across 1m, 3m, 5m, 15m")
    print(f"  3. Find which timeframe has best edge")
    print(f"  4. If positive expectancy found -> deploy to paper trading")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
