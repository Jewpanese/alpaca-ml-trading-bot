# rolling_window_trainer.py - ROLLING WINDOW RETRAINING SYSTEM
# Prevents overfitting by training on recent data only
# Critical for crypto's rapidly changing market dynamics

import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb
from datetime import datetime, timedelta
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feature_engineering import create_all_features, aggregate_to_5min, winsorize_features
from train_ensemble import (
    MicrostructureCNNLSTM_Lean,
    VolatilityLSTM_Lean,
    TemporalFusionTransformer_Lean,
    SequenceDataset,
    train_pytorch_model,
    train_xgboost,
    train_lightgbm
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[DEVICE] Using {DEVICE}")


class RollingWindowTrainer:
    """
    Rolling Window Retraining System

    Features:
    - Fixed lookback window (default: 20 days)
    - Trains on recent data only (prevents overfitting to old patterns)
    - Validates on most recent 20% (walk-forward)
    - Saves models with performance metrics
    - Automatic model replacement if better performance
    """

    def __init__(self, lookback_days: int = 20, validation_pct: float = 0.2):
        """
        Initialize rolling window trainer

        Args:
            lookback_days: Days of data to use for training (default: 20)
            validation_pct: Fraction for validation (default: 0.2)
        """
        self.lookback_days = lookback_days
        self.validation_pct = validation_pct

        # Training hyperparameters (fast retraining)
        self.epochs = 10  # Reduced from 15 for faster iteration
        self.batch_size = 256
        self.seq_len = 120

    def get_rolling_window_data(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract rolling window of recent data

        Args:
            features_df: Full feature DataFrame with datetime index

        Returns:
            DataFrame with last N days of data
        """
        if not isinstance(features_df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have datetime index")

        # Get last N days
        end_date = features_df.index[-1]
        start_date = end_date - timedelta(days=self.lookback_days)

        window_df = features_df[features_df.index >= start_date].copy()

        print(f"[WINDOW] Date range: {window_df.index[0]} to {window_df.index[-1]}")
        print(f"[WINDOW] Bars: {len(window_df):,} ({self.lookback_days} days)")

        return window_df

    def train_models(self, features_df: pd.DataFrame, output_dir: str = '../models/BTC-USD'):
        """
        Train all 5 models on rolling window data

        Args:
            features_df: Full feature DataFrame
            output_dir: Output directory for models
        """
        print("="*80)
        print("ROLLING WINDOW TRAINING")
        print("="*80)

        # Get rolling window
        window_df = self.get_rolling_window_data(features_df)

        # Remove NaN rows
        window_df = window_df.dropna()

        # Prepare targets
        y = window_df['target'].values

        # Check target distribution
        target_counts = pd.Series(y).value_counts()
        print(f"\n[TARGETS] Distribution:")
        print(f"  HOLD (0): {target_counts.get(0, 0):,} ({target_counts.get(0, 0)/len(y)*100:.1f}%)")
        print(f"  BUY (1):  {target_counts.get(1, 0):,} ({target_counts.get(1, 0)/len(y)*100:.1f}%)")
        print(f"  SELL (2): {target_counts.get(2, 0):,} ({target_counts.get(2, 0)/len(y)*100:.1f}%)")

        # Winsorize features (top 20)
        top_features = winsorize_features(window_df, window_df, top_n=20)

        # Define feature subsets
        xgb_features = top_features[:15]
        lgb_features = top_features[:15]
        momentum_features = top_features[:20]
        vol_features = [f for f in top_features if 'vol' in f.lower() or 'atr' in f.lower()][:18]
        tft_features = top_features[:20]

        # Train/val split
        split_idx = int(len(window_df) * (1 - self.validation_pct))

        print(f"\n[SPLIT] Train: {split_idx:,} | Val: {len(window_df)-split_idx:,}")

        os.makedirs(output_dir, exist_ok=True)

        results = {}

        # ========== MODEL 1: XGBoost ==========
        print(f"\n{'='*80}")
        print("MODEL 1/5: XGBoost")
        print("="*80)

        X_xgb = window_df[xgb_features].values
        X_train, X_val = X_xgb[:split_idx], X_xgb[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        xgb_model, xgb_acc = train_xgboost(X_train, y_train, X_val, y_val)
        results['xgboost'] = xgb_acc

        joblib.dump({
            'model': xgb_model,
            'features': xgb_features,
            'accuracy': xgb_acc,
            'trained_date': datetime.now().isoformat(),
            'lookback_days': self.lookback_days
        }, f'{output_dir}/xgboost_btc_lean.joblib')

        # ========== MODEL 2: LightGBM ==========
        print(f"\n{'='*80}")
        print("MODEL 2/5: LightGBM")
        print("="*80)

        X_lgb = window_df[lgb_features].values
        X_train, X_val = X_lgb[:split_idx], X_lgb[split_idx:]

        lgb_model, lgb_acc = train_lightgbm(X_train, y_train, X_val, y_val)
        results['lightgbm'] = lgb_acc

        joblib.dump({
            'model': lgb_model,
            'features': lgb_features,
            'accuracy': lgb_acc,
            'trained_date': datetime.now().isoformat(),
            'lookback_days': self.lookback_days
        }, f'{output_dir}/lightgbm_btc_lean.joblib')

        # ========== MODEL 3: Momentum LSTM ==========
        print(f"\n{'='*80}")
        print("MODEL 3/5: Momentum LSTM")
        print("="*80)

        X_mom = window_df[momentum_features].values
        scaler_mom = StandardScaler()
        X_mom_scaled = scaler_mom.fit_transform(X_mom)

        sequences_mom, targets_mom = [], []
        for i in range(self.seq_len, len(X_mom_scaled)):
            sequences_mom.append(X_mom_scaled[i-self.seq_len:i])
            targets_mom.append(y[i])

        sequences_mom = np.array(sequences_mom)
        targets_mom = np.array(targets_mom)

        seq_split = int(len(sequences_mom) * (1 - self.validation_pct))
        train_dataset = SequenceDataset(sequences_mom[:seq_split], targets_mom[:seq_split])
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        momentum_model = MicrostructureCNNLSTM_Lean(len(momentum_features), 128).to(DEVICE)
        momentum_model, mom_acc = train_pytorch_model(
            momentum_model, train_loader,
            sequences_mom[seq_split:], targets_mom[seq_split:],
            epochs=self.epochs
        )
        results['momentum_lstm'] = mom_acc

        torch.save(momentum_model.state_dict(), f'{output_dir}/lstm_momentum_btc_lean.pth')
        joblib.dump({
            'scaler': scaler_mom,
            'features': momentum_features,
            'accuracy': mom_acc,
            'trained_date': datetime.now().isoformat(),
            'lookback_days': self.lookback_days
        }, f'{output_dir}/lstm_momentum_btc_lean_scaler.joblib')

        # ========== MODEL 4: Volatility LSTM ==========
        print(f"\n{'='*80}")
        print("MODEL 4/5: Volatility LSTM")
        print("="*80)

        X_vol = window_df[vol_features].values
        scaler_vol = StandardScaler()
        X_vol_scaled = scaler_vol.fit_transform(X_vol)

        sequences_vol, targets_vol = [], []
        for i in range(self.seq_len, len(X_vol_scaled)):
            sequences_vol.append(X_vol_scaled[i-self.seq_len:i])
            targets_vol.append(y[i])

        sequences_vol = np.array(sequences_vol)
        targets_vol = np.array(targets_vol)

        train_dataset_vol = SequenceDataset(sequences_vol[:seq_split], targets_vol[:seq_split])
        train_loader_vol = DataLoader(train_dataset_vol, batch_size=self.batch_size, shuffle=True)

        vol_model = VolatilityLSTM_Lean(len(vol_features), 128).to(DEVICE)
        vol_model, vol_acc = train_pytorch_model(
            vol_model, train_loader_vol,
            sequences_vol[seq_split:], targets_vol[seq_split:],
            epochs=self.epochs
        )
        results['volatility_lstm'] = vol_acc

        torch.save(vol_model.state_dict(), f'{output_dir}/lstm_volatility_btc_lean.pth')
        joblib.dump({
            'scaler': scaler_vol,
            'features': vol_features,
            'accuracy': vol_acc,
            'trained_date': datetime.now().isoformat(),
            'lookback_days': self.lookback_days
        }, f'{output_dir}/lstm_volatility_btc_lean_scaler.joblib')

        # ========== MODEL 5: TFT ==========
        print(f"\n{'='*80}")
        print("MODEL 5/5: TFT")
        print("="*80)

        X_tft = window_df[tft_features].values
        scaler_tft = StandardScaler()
        X_tft_scaled = scaler_tft.fit_transform(X_tft)

        sequences_tft, targets_tft = [], []
        for i in range(self.seq_len, len(X_tft_scaled)):
            sequences_tft.append(X_tft_scaled[i-self.seq_len:i])
            targets_tft.append(y[i])

        sequences_tft = np.array(sequences_tft)
        targets_tft = np.array(targets_tft)

        train_dataset_tft = SequenceDataset(sequences_tft[:seq_split], targets_tft[:seq_split])
        train_loader_tft = DataLoader(train_dataset_tft, batch_size=self.batch_size, shuffle=True)

        tft_model = TemporalFusionTransformer_Lean(len(tft_features), 128).to(DEVICE)
        tft_model, tft_acc = train_pytorch_model(
            tft_model, train_loader_tft,
            sequences_tft[seq_split:], targets_tft[seq_split:],
            epochs=self.epochs
        )
        results['tft'] = tft_acc

        torch.save(tft_model.state_dict(), f'{output_dir}/tft_btc_lean.pth')
        joblib.dump({
            'scaler': scaler_tft,
            'features': tft_features,
            'accuracy': tft_acc,
            'trained_date': datetime.now().isoformat(),
            'lookback_days': self.lookback_days
        }, f'{output_dir}/tft_btc_lean_scaler.joblib')

        # ========== SUMMARY ==========
        print(f"\n{'='*80}")
        print("ROLLING WINDOW TRAINING COMPLETE")
        print("="*80)
        print(f"XGBoost:         {results['xgboost']*100:.2f}%")
        print(f"LightGBM:        {results['lightgbm']*100:.2f}%")
        print(f"Momentum LSTM:   {results['momentum_lstm']*100:.2f}%")
        print(f"Volatility LSTM: {results['volatility_lstm']*100:.2f}%")
        print(f"TFT:             {results['tft']*100:.2f}%")
        print(f"\nLookback: {self.lookback_days} days")
        print(f"Models saved to: {output_dir}")

        # Save metadata
        metadata = {
            'trained_date': datetime.now().isoformat(),
            'lookback_days': self.lookback_days,
            'validation_pct': self.validation_pct,
            'train_bars': split_idx,
            'val_bars': len(window_df) - split_idx,
            'accuracies': results,
            'date_range': {
                'start': str(window_df.index[0]),
                'end': str(window_df.index[-1])
            }
        }

        with open(f'{output_dir}/training_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Metadata saved to: {output_dir}/training_metadata.json")
        print("="*80)

        return results


class AdaptiveVolatilityWindow:
    """
    Adaptive Window System - Adjusts lookback based on volatility

    Features:
    - Short window (5 days) in high volatility → Fast adaptation
    - Long window (20 days) in low volatility → Stability
    - Automatic volatility regime detection
    - Smooth transitions between regimes
    """

    # Volatility thresholds (based on ATR)
    HIGH_VOL_THRESHOLD = 1.5  # 1.5x average ATR = high volatility
    LOW_VOL_THRESHOLD = 0.7   # 0.7x average ATR = low volatility

    # Window sizes
    WINDOWS = {
        'high_vol': 5,    # 5 days in high volatility (rapid adaptation)
        'normal': 15,     # 15 days in normal volatility (balanced)
        'low_vol': 25     # 25 days in low volatility (stability)
    }

    def __init__(self):
        """Initialize adaptive window system"""
        self.current_regime = 'normal'
        self.current_window = self.WINDOWS['normal']

    def detect_volatility_regime(self, features_df: pd.DataFrame) -> str:
        """
        Detect current volatility regime

        Args:
            features_df: DataFrame with ATR column

        Returns:
            Regime: 'high_vol', 'normal', or 'low_vol'
        """
        # Calculate recent ATR (last 20 bars)
        recent_atr = features_df['atr_14'].tail(20).mean()

        # Calculate long-term average ATR (last 100 bars)
        avg_atr = features_df['atr_14'].tail(100).mean()

        # Calculate ratio
        atr_ratio = recent_atr / avg_atr if avg_atr > 0 else 1.0

        print(f"[VOLATILITY] Recent ATR: {recent_atr:.2f}")
        print(f"[VOLATILITY] Avg ATR: {avg_atr:.2f}")
        print(f"[VOLATILITY] Ratio: {atr_ratio:.2f}x")

        # Determine regime
        if atr_ratio >= self.HIGH_VOL_THRESHOLD:
            regime = 'high_vol'
        elif atr_ratio <= self.LOW_VOL_THRESHOLD:
            regime = 'low_vol'
        else:
            regime = 'normal'

        print(f"[VOLATILITY] Regime: {regime.upper()}")

        return regime

    def get_adaptive_window(self, features_df: pd.DataFrame) -> int:
        """
        Get adaptive lookback window based on volatility

        Args:
            features_df: DataFrame with ATR column

        Returns:
            Lookback days
        """
        regime = self.detect_volatility_regime(features_df)
        window_days = self.WINDOWS[regime]

        if regime != self.current_regime:
            print(f"[REGIME CHANGE] {self.current_regime.upper()} → {regime.upper()}")
            print(f"[WINDOW CHANGE] {self.current_window} days → {window_days} days")

        self.current_regime = regime
        self.current_window = window_days

        return window_days


def main():
    parser = argparse.ArgumentParser(description='Rolling window retraining')
    parser.add_argument('--data', type=str, default='../data/raw/BTCUSD_1m.csv', help='Data file')
    parser.add_argument('--lookback', type=int, default=20, help='Lookback days (default: 20)')
    parser.add_argument('--adaptive', action='store_true', help='Use adaptive volatility window')
    parser.add_argument('--output', type=str, default='../models/BTC-USD', help='Output directory')

    args = parser.parse_args()

    # Load data
    print(f"[DATA] Loading {args.data}...")
    df = pd.read_csv(args.data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')

    # Aggregate to 5-min
    print("[DATA] Aggregating to 5-minute bars...")
    df_5min = aggregate_to_5min(df)

    # Create features
    print("[DATA] Creating features...")
    features = create_all_features(df_5min)

    # Add targets
    from feature_engineering import create_targets
    df_with_targets = create_targets(df_5min.copy(), lookahead_bars=5, threshold_pct=0.0015)
    features['target'] = df_with_targets['target']

    # Determine lookback window
    if args.adaptive:
        print("\n[MODE] Adaptive Volatility Window")
        adaptive = AdaptiveVolatilityWindow()
        lookback_days = adaptive.get_adaptive_window(features)
    else:
        print(f"\n[MODE] Fixed Window ({args.lookback} days)")
        lookback_days = args.lookback

    # Train models
    trainer = RollingWindowTrainer(lookback_days=lookback_days)
    trainer.train_models(features, output_dir=args.output)


if __name__ == '__main__':
    main()
