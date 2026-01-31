# feature_engineering.py - TOPSTEPX FEATURE ENGINEERING PORTED TO BTC/USD
# 63 feature union from TopstepX scalp_ensemble_v2.py
# Generates all features, then Winsorize to 15-20 LEAN features per model

import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.trend import ADXIndicator, MACD
import warnings

warnings.filterwarnings('ignore')


def create_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic price and return features
    Returns: 8 features
    """
    feat = pd.DataFrame(index=df.index)

    # Price returns
    feat['return'] = df['close'].pct_change()
    feat['open_return'] = df['open'].pct_change()
    feat['high_return'] = df['high'].pct_change()
    feat['low_return'] = df['low'].pct_change()

    # Intrabar range
    feat['range'] = (df['high'] - df['low']) / df['close']
    feat['close_pos'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-8)

    # Previous bar returns
    feat['prev_return'] = df['close'].pct_change().shift(1)
    feat['prev_range'] = ((df['high'] - df['low']) / df['close']).shift(1)

    return feat


def create_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volatility features (ATR, Bollinger Bands, realized vol)
    Returns: 16 features
    """
    feat = pd.DataFrame(index=df.index)

    # ATR for multiple windows
    for window in [5, 10, 14, 20]:
        atr = AverageTrueRange(df['high'], df['low'], df['close'], window=window)
        feat[f'atr_{window}'] = atr.average_true_range()

    # Normalized ATR (ATR / price)
    feat['atr_norm'] = feat['atr_14'] / df['close']

    # Realized volatility
    feat['vol_30'] = df['close'].pct_change().rolling(30).std()
    feat['vol_60'] = df['close'].pct_change().rolling(60).std()

    # Bollinger Bands
    bb = BollingerBands(df['close'], window=20, window_dev=2)
    feat['bb_upper'] = bb.bollinger_hband()
    feat['bb_middle'] = bb.bollinger_mavg()
    feat['bb_lower'] = bb.bollinger_lband()
    feat['bb_width'] = (feat['bb_upper'] - feat['bb_lower']) / feat['bb_middle']
    feat['bb_pct'] = (df['close'] - feat['bb_lower']) / (feat['bb_upper'] - feat['bb_lower'] + 1e-8)

    # Volatility of volatility
    feat['vol_of_vol'] = feat['vol_30'].rolling(10).std()

    # ATR momentum (expanding/contracting)
    feat['atr_mom'] = feat['atr_14'].pct_change(5)

    # High-low range as % of ATR
    feat['range_atr_ratio'] = (df['high'] - df['low']) / (feat['atr_14'] + 1e-8)

    # Parkinson volatility (uses high-low range)
    feat['parkinson_vol'] = np.sqrt(
        np.log(df['high'] / df['low']) ** 2 / (4 * np.log(2))
    ).rolling(20).mean()

    return feat


def create_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volume features (moving averages, momentum, OBV)
    Returns: 8 features
    """
    feat = pd.DataFrame(index=df.index)

    # Volume moving averages
    feat['vol_ma_5'] = df['volume'].rolling(5).mean()
    feat['vol_ma_10'] = df['volume'].rolling(10).mean()
    feat['vol_ma_20'] = df['volume'].rolling(20).mean()

    # Volume ratio (current vs MA)
    feat['vol_ratio'] = df['volume'] / (feat['vol_ma_20'] + 1e-8)

    # Volume acceleration
    feat['vol_acc'] = feat['vol_ma_5'] / (feat['vol_ma_20'] + 1e-8)

    # On-Balance Volume
    obv = (df['volume'] * np.sign(df['close'].diff())).cumsum()
    feat['obv'] = obv
    feat['obv_ma'] = obv.rolling(20).mean()

    # Volume momentum
    feat['vol_mom'] = df['volume'].pct_change(5)

    return feat


def create_order_flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Order flow / microstructure features
    Returns: 6 features
    """
    feat = pd.DataFrame(index=df.index)

    # Delta volume (approximation: volume weighted by price direction)
    price_change = df['close'].diff()
    feat['delta_vol'] = df['volume'] * np.sign(price_change)
    feat['delta_vol_ma'] = feat['delta_vol'].rolling(10).mean()

    # Tick imbalance (sum of positive vs negative price changes)
    feat['tick_imbalance'] = np.sign(price_change).rolling(10).sum()

    # Volume-weighted returns
    feat['vw_return'] = (df['close'].pct_change() * df['volume']).rolling(10).mean()

    # Buy/sell pressure (approximation)
    feat['buy_pressure'] = ((df['close'] - df['low']) / (df['high'] - df['low'] + 1e-8)) * df['volume']
    feat['sell_pressure'] = ((df['high'] - df['close']) / (df['high'] - df['low'] + 1e-8)) * df['volume']

    return feat


def create_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Technical indicators (RSI, MACD, ADX, momentum)
    Returns: 15 features
    """
    feat = pd.DataFrame(index=df.index)

    # RSI
    rsi = RSIIndicator(df['close'], window=14)
    feat['rsi'] = rsi.rsi()
    feat['rsi_ma'] = feat['rsi'].rolling(5).mean()

    # MACD
    macd = MACD(df['close'], window_slow=26, window_fast=12, window_sign=9)
    feat['macd'] = macd.macd()
    feat['macd_signal'] = macd.macd_signal()
    feat['macd_diff'] = macd.macd_diff()

    # ADX
    adx = ADXIndicator(df['high'], df['low'], df['close'], window=14)
    feat['adx'] = adx.adx()
    feat['adx_pos'] = adx.adx_pos()
    feat['adx_neg'] = adx.adx_neg()

    # Rate of Change (multiple periods)
    feat['roc_5'] = df['close'].pct_change(5)
    feat['roc_10'] = df['close'].pct_change(10)
    feat['roc_20'] = df['close'].pct_change(20)

    # Momentum indicators
    feat['momentum'] = df['close'].diff(10)
    feat['momentum_ma'] = feat['momentum'].rolling(5).mean()

    # Stochastic oscillator
    low_min = df['low'].rolling(14).min()
    high_max = df['high'].rolling(14).max()
    feat['stoch_k'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-8)

    return feat


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Time-based features (hour, session, day of week)
    Returns: 5 features
    """
    feat = pd.DataFrame(index=df.index)

    # Extract timestamp features
    feat['hour'] = df.index.hour
    feat['minute'] = df.index.minute
    feat['day_of_week'] = df.index.dayofweek

    # Crypto session (24/7 but different volatility patterns)
    # ASIAN: 18-03, LONDON: 03-09, NY: 09-18 (EST)
    def get_crypto_session(hour):
        if hour >= 18 or hour < 3:
            return 0  # ASIAN
        elif 3 <= hour < 9:
            return 1  # LONDON
        elif 9 <= hour < 16:
            return 2  # NY_MORNING
        else:
            return 3  # NY_AFTERNOON

    feat['session'] = feat['hour'].apply(get_crypto_session)

    # Minutes into session
    feat['minutes_into_session'] = feat['minute'] + (feat['hour'] % 6) * 60

    return feat


def create_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create complete 63-feature union from TopstepX

    Args:
        df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']

    Returns:
        DataFrame with 63 engineered features
    """
    # Ensure index is datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'timestamp' in df.columns:
            df = df.set_index('timestamp')
        df.index = pd.to_datetime(df.index)

    # Create feature groups
    feat_basic = create_basic_features(df)           # 8 features
    feat_vol = create_volatility_features(df)        # 16 features
    feat_volume = create_volume_features(df)         # 8 features
    feat_flow = create_order_flow_features(df)       # 6 features
    feat_tech = create_technical_indicators(df)      # 15 features
    feat_time = create_time_features(df)             # 5 features

    # Concatenate all features
    features = pd.concat([
        feat_basic,   # 8
        feat_vol,     # 16
        feat_volume,  # 8
        feat_flow,    # 6
        feat_tech,    # 15
        feat_time     # 5
    ], axis=1)

    # Add OHLCV to features for reference
    features['open'] = df['open']
    features['high'] = df['high']
    features['low'] = df['low']
    features['close'] = df['close']
    features['volume'] = df['volume']

    # Total: 8+16+8+6+15+5+5 = 63 features

    # Cleanup: forward-fill then zero-fill NaNs
    features = features.fillna(method='ffill').fillna(0)

    # Replace inf values with 0
    features = features.replace([np.inf, -np.inf], 0)

    return features


def create_targets(df: pd.DataFrame, lookahead_bars: int = 5, threshold_pct: float = 0.0015) -> pd.DataFrame:
    """
    Create targets for classification

    Args:
        df: DataFrame with 'close' column
        lookahead_bars: How many bars ahead to look
        threshold_pct: Threshold for BUY/SELL (0.0015 = 0.15% for BTC)

    Returns:
        DataFrame with 'target' column (0=HOLD, 1=BUY, 2=SELL)
    """
    df = df.copy()

    # Calculate future price
    df['future_close'] = df['close'].shift(-lookahead_bars)

    # Calculate return
    df['future_return'] = (df['future_close'] - df['close']) / df['close']

    # Create targets
    # BUY (1) if future return > threshold (e.g., +0.15%)
    # SELL (2) if future return < -threshold (e.g., -0.15%)
    # HOLD (0) otherwise
    df['target'] = np.where(
        df['future_return'] > threshold_pct, 1,
        np.where(df['future_return'] < -threshold_pct, 2, 0)
    )

    # Drop temporary columns
    df = df.drop(columns=['future_close', 'future_return'])

    return df


def aggregate_to_5min(df_1min: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate 1-minute data to 5-minute bars
    Similar to TopstepX data processing

    Args:
        df_1min: 1-minute OHLCV DataFrame

    Returns:
        5-minute OHLCV DataFrame
    """
    # Ensure index is datetime
    if not isinstance(df_1min.index, pd.DatetimeIndex):
        if 'timestamp' in df_1min.columns:
            df_1min = df_1min.set_index('timestamp')
        df_1min.index = pd.to_datetime(df_1min.index)

    # Aggregate to 5-min OHLCV
    df_5min = df_1min.resample('5min').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()

    return df_5min


# ==================== WINSORIZATION / FEATURE SELECTION ====================

def winsorize_features(features_df: pd.DataFrame, targets_df: pd.DataFrame, top_n: int = 20) -> list:
    """
    Winsorize features to keep only the most significant
    Uses correlation with target and variance analysis

    Args:
        features_df: DataFrame with all features
        targets_df: DataFrame with 'target' column
        top_n: Number of top features to keep

    Returns:
        List of top feature names
    """
    from sklearn.feature_selection import mutual_info_classif

    # Exclude OHLCV and time features from selection
    exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target', 'hour', 'minute', 'day_of_week', 'session']
    feature_cols = [c for c in features_df.columns if c not in exclude_cols]

    X = features_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    y = targets_df['target']

    # Remove rows with NaN targets
    valid_idx = ~y.isna()
    X = X[valid_idx]
    y = y[valid_idx]

    # Calculate mutual information (feature importance)
    mi_scores = mutual_info_classif(X, y, random_state=42)

    # Create feature importance DataFrame
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'mi_score': mi_scores
    }).sort_values('mi_score', ascending=False)

    # Select top N features
    top_features = feature_importance.head(top_n)['feature'].tolist()

    print(f"\n[WINSORIZATION] Selected top {top_n} features:")
    print(feature_importance.head(top_n))

    return top_features


# ==================== TEST SCRIPT ====================

if __name__ == '__main__':
    print("="*80)
    print("FEATURE ENGINEERING TEST - TOPSTEPX -> ALPACA BTC/USD")
    print("="*80)

    # Load sample data
    import os
    csv_file = '../data/raw/BTCUSD_1m.csv'

    if not os.path.exists(csv_file):
        print(f"\n[ERROR] {csv_file} not found!")
        print("Run data_loader.py first to download BTC data")
        exit(1)

    print(f"\n[1/5] Loading {csv_file}...")
    df = pd.read_csv(csv_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    print(f"Loaded {len(df):,} 1-minute bars")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")

    # Aggregate to 5-min (like TopstepX)
    print("\n[2/5] Aggregating to 5-minute bars...")
    df_5min = aggregate_to_5min(df)
    print(f"Aggregated to {len(df_5min):,} 5-minute bars")

    # Create features
    print("\n[3/5] Creating 63 features (TopstepX feature union)...")
    features = create_all_features(df_5min)
    print(f"Created {len(features.columns)} features")
    print(f"Features: {list(features.columns)}")

    # Create targets
    print("\n[4/5] Creating targets (lookahead=5 bars, threshold=0.15%)...")
    df_with_targets = create_targets(df_5min.copy(), lookahead_bars=5, threshold_pct=0.0015)
    features['target'] = df_with_targets['target']

    # Check target distribution
    target_counts = features['target'].value_counts()
    print(f"\nTarget distribution:")
    print(f"  HOLD (0): {target_counts.get(0, 0):,} ({target_counts.get(0, 0)/len(features)*100:.1f}%)")
    print(f"  BUY (1):  {target_counts.get(1, 0):,} ({target_counts.get(1, 0)/len(features)*100:.1f}%)")
    print(f"  SELL (2): {target_counts.get(2, 0):,} ({target_counts.get(2, 0)/len(features)*100:.1f}%)")

    # Winsorize to top 20 features
    print("\n[5/5] Winsorizing to top 20 features...")
    top_features = winsorize_features(features, features, top_n=20)

    # Save processed data
    output_file = '../data/processed/BTCUSD_5min_features.csv'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    features.to_csv(output_file)
    print(f"\n[DONE] Saved {len(features):,} rows × {len(features.columns)} features to {output_file}")

    print("\n" + "="*80)
    print("READY FOR MODEL TRAINING!")
    print("="*80)
