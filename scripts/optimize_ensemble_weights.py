# optimize_ensemble_weights.py - CRYPTO ENSEMBLE WEIGHT OPTIMIZATION
# Tests different weight combinations to find optimal mix for BTC/USD
# Baseline: TopstepX weights (25/10/20/20/25)
# Goal: Find crypto-optimized weights that maximize Sharpe ratio & win rate

import os
import sys
import pandas as pd
import numpy as np
import joblib
import torch
from itertools import product
from typing import Dict, List, Tuple
from datetime import datetime
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# Add parent to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_ensemble_optimized import (
    create_1min_features,
    create_targets_1min,
    MicrostructureCNNLSTM_Lean,
    VolatilityLSTM_Lean,
    TemporalFusionTransformer_Lean
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class EnsembleWeightOptimizer:
    """
    Optimize ensemble weights for crypto trading

    Tests different weight combinations and selects best based on:
    - Validation accuracy
    - Sharpe ratio (returns / volatility)
    - Win rate
    - Profit factor
    """

    def __init__(self, model_dir: str = '../models/BTC-USD'):
        self.model_dir = model_dir
        self.models = {}
        self.scalers = {}
        self.features = {}

        # TopstepX baseline weights (ES futures)
        self.baseline_weights = {
            'xgboost': 0.20,
            'lightgbm': 0.20,
            'momentum_lstm': 0.25,
            'volatility_lstm': 0.10,
            'tft': 0.25
        }

        print("="*80)
        print("ENSEMBLE WEIGHT OPTIMIZER - CRYPTO EDITION")
        print("="*80)
        print(f"[BASELINE] TopstepX weights: {self.baseline_weights}")
        print(f"[GOAL] Find optimal weights for BTC/USD crypto trading")

    def load_models(self):
        """Load all trained models"""
        print("\n[1/5] Loading trained models...")

        # XGBoost
        xgb_data = joblib.load(f'{self.model_dir}/xgboost_btc_lean.joblib')
        self.models['xgboost'] = xgb_data['model']
        self.features['xgboost'] = xgb_data['features']
        print(f"  ✓ XGBoost: {len(self.features['xgboost'])} features")

        # LightGBM
        lgb_data = joblib.load(f'{self.model_dir}/lightgbm_btc_lean.joblib')
        self.models['lightgbm'] = lgb_data['model']
        self.features['lightgbm'] = lgb_data['features']
        print(f"  ✓ LightGBM: {len(self.features['lightgbm'])} features")

        # Momentum LSTM
        mom_data = joblib.load(f'{self.model_dir}/lstm_momentum_btc_lean_scaler.joblib')
        self.scalers['momentum_lstm'] = mom_data['scaler']
        self.features['momentum_lstm'] = mom_data['features']
        self.models['momentum_lstm'] = MicrostructureCNNLSTM_Lean(len(self.features['momentum_lstm']), 128).to(DEVICE)
        self.models['momentum_lstm'].load_state_dict(torch.load(f'{self.model_dir}/lstm_momentum_btc_lean.pth', map_location=DEVICE))
        self.models['momentum_lstm'].eval()
        print(f"  ✓ Momentum LSTM: {len(self.features['momentum_lstm'])} features")

        # Volatility LSTM
        vol_data = joblib.load(f'{self.model_dir}/lstm_volatility_btc_lean_scaler.joblib')
        self.scalers['volatility_lstm'] = vol_data['scaler']
        self.features['volatility_lstm'] = vol_data['features']
        self.models['volatility_lstm'] = VolatilityLSTM_Lean(len(self.features['volatility_lstm']), 128).to(DEVICE)
        self.models['volatility_lstm'].load_state_dict(torch.load(f'{self.model_dir}/lstm_volatility_btc_lean.pth', map_location=DEVICE))
        self.models['volatility_lstm'].eval()
        print(f"  ✓ Volatility LSTM: {len(self.features['volatility_lstm'])} features")

        # TFT
        tft_data = joblib.load(f'{self.model_dir}/tft_btc_lean_scaler.joblib')
        self.scalers['tft'] = tft_data['scaler']
        self.features['tft'] = tft_data['features']
        self.models['tft'] = TemporalFusionTransformer_Lean(len(self.features['tft']), 128).to(DEVICE)
        self.models['tft'].load_state_dict(torch.load(f'{self.model_dir}/tft_btc_lean.pth', map_location=DEVICE))
        self.models['tft'].eval()
        print(f"  ✓ TFT: {len(self.features['tft'])} features")

    def get_model_predictions(self, features_df: pd.DataFrame, seq_len: int = 120) -> Dict[str, np.ndarray]:
        """Get probability predictions from all models"""
        predictions = {}

        # Tree models (last bar only)
        X_xgb = features_df[self.features['xgboost']].tail(1).values
        predictions['xgboost'] = self.models['xgboost'].predict_proba(X_xgb)[0]

        X_lgb = features_df[self.features['lightgbm']].tail(1).values
        predictions['lightgbm'] = self.models['lightgbm'].predict_proba(X_lgb)[0]

        # Sequence models (need seq_len bars)
        if len(features_df) >= seq_len:
            # Momentum LSTM
            X_mom = features_df[self.features['momentum_lstm']].tail(seq_len).values
            X_mom_scaled = self.scalers['momentum_lstm'].transform(X_mom)
            X_mom_tensor = torch.tensor(X_mom_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                mom_logits = self.models['momentum_lstm'](X_mom_tensor)
                predictions['momentum_lstm'] = torch.softmax(mom_logits, dim=1)[0].cpu().numpy()

            # Volatility LSTM
            X_vol = features_df[self.features['volatility_lstm']].tail(seq_len).values
            X_vol_scaled = self.scalers['volatility_lstm'].transform(X_vol)
            X_vol_tensor = torch.tensor(X_vol_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                vol_logits = self.models['volatility_lstm'](X_vol_tensor)
                predictions['volatility_lstm'] = torch.softmax(vol_logits, dim=1)[0].cpu().numpy()

            # TFT
            X_tft = features_df[self.features['tft']].tail(seq_len).values
            X_tft_scaled = self.scalers['tft'].transform(X_tft)
            X_tft_tensor = torch.tensor(X_tft_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                tft_logits = self.models['tft'](X_tft_tensor)
                predictions['tft'] = torch.softmax(tft_logits, dim=1)[0].cpu().numpy()

        return predictions

    def evaluate_weights(self, weights: Dict[str, float], val_features: pd.DataFrame,
                        val_targets: pd.Series, seq_len: int = 120) -> Dict:
        """
        Evaluate ensemble performance with given weights

        Returns:
            Dict with accuracy, sharpe, win_rate, profit_factor
        """
        predictions = []
        targets = []

        # Generate predictions for each bar
        for i in range(seq_len, len(val_features)):
            # Get window of data
            window = val_features.iloc[i-seq_len:i+1]

            # Get model predictions
            model_preds = self.get_model_predictions(window, seq_len)

            # Skip if not all models have predictions
            if len(model_preds) != 5:
                continue

            # Weighted ensemble
            ensemble_probs = (
                weights['xgboost'] * model_preds['xgboost'] +
                weights['lightgbm'] * model_preds['lightgbm'] +
                weights['momentum_lstm'] * model_preds['momentum_lstm'] +
                weights['volatility_lstm'] * model_preds['volatility_lstm'] +
                weights['tft'] * model_preds['tft']
            )

            signal = np.argmax(ensemble_probs)
            predictions.append(signal)
            targets.append(val_targets.iloc[i])

        predictions = np.array(predictions)
        targets = np.array(targets)

        # Calculate metrics
        accuracy = accuracy_score(targets, predictions)

        # Simulate returns (0.15% per correct trade, -0.15% per wrong trade)
        returns = []
        for pred, target in zip(predictions, targets):
            if pred == 0:  # HOLD
                returns.append(0.0)
            elif pred == target:  # Correct prediction
                returns.append(0.0015)
            else:  # Wrong prediction
                returns.append(-0.0015)

        returns = np.array(returns)
        sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252 * 390)  # Annualized

        # Win rate (excluding HOLD)
        trades = predictions != 0
        if trades.sum() > 0:
            wins = (predictions[trades] == targets[trades]).sum()
            win_rate = wins / trades.sum()
        else:
            win_rate = 0.0

        # Profit factor
        profits = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        profit_factor = profits / (losses + 1e-8)

        return {
            'accuracy': accuracy,
            'sharpe': sharpe,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_return': returns.sum(),
            'num_trades': trades.sum()
        }

    def grid_search_weights(self, val_features: pd.DataFrame, val_targets: pd.Series) -> List[Tuple]:
        """
        Grid search over weight combinations

        Tests:
        - Baseline (TopstepX): 25/10/20/20/25
        - Tree-heavy (crypto volatility): 30/30/15/10/15
        - LSTM-heavy (regime detection): 15/15/30/15/25
        - Balanced: 20/20/20/20/20
        - Momentum-focused: 15/15/40/10/20
        """
        print("\n[2/5] Testing weight combinations...")

        weight_configs = [
            # Name, XGB, LGB, MOM, VOL, TFT
            ("TopstepX Baseline", 0.20, 0.20, 0.25, 0.10, 0.25),
            ("Tree-Heavy (Crypto Vol)", 0.30, 0.30, 0.15, 0.10, 0.15),
            ("LSTM-Heavy (Regime)", 0.15, 0.15, 0.30, 0.15, 0.25),
            ("Balanced", 0.20, 0.20, 0.20, 0.20, 0.20),
            ("Momentum-Focused", 0.15, 0.15, 0.40, 0.10, 0.20),
            ("TFT-Focused (Temporal)", 0.15, 0.15, 0.20, 0.10, 0.40),
            ("Vol-Aware", 0.20, 0.20, 0.20, 0.20, 0.20),
            ("Execution-Heavy", 0.35, 0.35, 0.10, 0.10, 0.10),
        ]

        results = []

        for name, xgb_w, lgb_w, mom_w, vol_w, tft_w in tqdm(weight_configs, desc="Testing configs"):
            weights = {
                'xgboost': xgb_w,
                'lightgbm': lgb_w,
                'momentum_lstm': mom_w,
                'volatility_lstm': vol_w,
                'tft': tft_w
            }

            metrics = self.evaluate_weights(weights, val_features, val_targets)

            results.append({
                'name': name,
                'weights': weights,
                'accuracy': metrics['accuracy'],
                'sharpe': metrics['sharpe'],
                'win_rate': metrics['win_rate'],
                'profit_factor': metrics['profit_factor'],
                'total_return': metrics['total_return'],
                'num_trades': metrics['num_trades']
            })

        return results

    def run_optimization(self):
        """Main optimization pipeline"""
        # Load models
        self.load_models()

        # Load validation data
        print("\n[3/5] Loading validation data...")
        csv_file = '../data/raw/BTCUSD_1m.csv'
        df = pd.read_csv(csv_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')

        # Create features
        print("[4/5] Creating features...")
        features = create_1min_features(df)
        targets = create_targets_1min(features)
        features['target'] = targets
        features = features.dropna()

        # Use last 20% for validation
        split_idx = int(len(features) * 0.8)
        val_features = features.iloc[split_idx:].copy()
        val_targets = val_features['target']

        print(f"Validation set: {len(val_features):,} bars")

        # Run grid search
        results = self.grid_search_weights(val_features, val_targets)

        # Display results
        print("\n[5/5] OPTIMIZATION RESULTS")
        print("="*100)
        print(f"{'Configuration':<25} {'Accuracy':<10} {'Sharpe':<10} {'Win Rate':<10} {'PF':<8} {'Return':<10} {'Trades':<8}")
        print("-"*100)

        # Sort by Sharpe ratio
        results_sorted = sorted(results, key=lambda x: x['sharpe'], reverse=True)

        for r in results_sorted:
            print(f"{r['name']:<25} {r['accuracy']*100:>8.2f}%  {r['sharpe']:>8.3f}  "
                  f"{r['win_rate']*100:>8.2f}%  {r['profit_factor']:>6.2f}  "
                  f"{r['total_return']*100:>8.2f}%  {r['num_trades']:>6.0f}")

        # Best configuration
        best = results_sorted[0]
        print("\n" + "="*100)
        print("RECOMMENDED WEIGHTS FOR CRYPTO:")
        print("-"*100)
        print(f"Configuration: {best['name']}")
        print(f"Weights:")
        for model, weight in best['weights'].items():
            print(f"  {model:<20}: {weight:.2f} ({weight*100:.0f}%)")
        print(f"\nPerformance:")
        print(f"  Accuracy: {best['accuracy']*100:.2f}%")
        print(f"  Sharpe Ratio: {best['sharpe']:.3f}")
        print(f"  Win Rate: {best['win_rate']*100:.2f}%")
        print(f"  Profit Factor: {best['profit_factor']:.2f}")
        print(f"  Total Return: {best['total_return']*100:.2f}%")
        print(f"  Number of Trades: {best['num_trades']:.0f}")

        # Save results
        results_df = pd.DataFrame(results)
        results_df.to_csv('../models/BTC-USD/weight_optimization_results.csv', index=False)
        print(f"\n✓ Results saved to: models/BTC-USD/weight_optimization_results.csv")

        # Save best weights
        with open('../models/BTC-USD/optimized_weights.txt', 'w') as f:
            f.write(f"# CRYPTO-OPTIMIZED ENSEMBLE WEIGHTS\n")
            f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Configuration: {best['name']}\n")
            f.write(f"# Sharpe Ratio: {best['sharpe']:.3f}\n")
            f.write(f"# Win Rate: {best['win_rate']*100:.2f}%\n\n")
            f.write(f"MODEL_WEIGHTS = {{\n")
            for model, weight in best['weights'].items():
                f.write(f"    '{model}': {weight},\n")
            f.write(f"}}\n")

        print(f"✓ Best weights saved to: models/BTC-USD/optimized_weights.txt")

        return best


if __name__ == '__main__':
    optimizer = EnsembleWeightOptimizer()
    best_config = optimizer.run_optimization()
