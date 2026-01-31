# ensemble_predictor.py - Dual-Pipeline Ensemble System
# Combines LSTM/TFT models (sequence-based) with Tree models (feature-based)
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from collections import deque
from typing import Dict, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# ==================== MODEL ARCHITECTURES ====================
class MomentumLSTM_Lean(nn.Module):
    """Lightweight Momentum-focused LSTM"""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


class VolatilityLSTM_Lean(nn.Module):
    """Lightweight Volatility-focused LSTM"""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


class TemporalFusionTransformer_Lean(nn.Module):
    """Lightweight Temporal Fusion Transformer"""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()

        # LSTM for temporal processing
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)

        # Self-attention mechanism
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=0.2, batch_first=True)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

        # Layer normalization
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Output layer
        self.output = nn.Linear(hidden_dim, 3)

    def forward(self, x):
        # LSTM processing
        lstm_out, _ = self.lstm(x)

        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.norm1(lstm_out + attn_out)

        # Feed-forward network
        ffn_out = self.ffn(attn_out)
        ffn_out = self.norm2(attn_out + ffn_out)

        # Use last timestep for classification
        final_hidden = ffn_out[:, -1, :]

        return self.output(final_hidden)


# ==================== ROLLING WINDOW FIFO BUFFER ====================
class RollingWindow:
    """FIFO rolling window buffer for maintaining recent data"""
    def __init__(self, window_size: int):
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)

    def add(self, data: pd.Series):
        """Add new bar to the rolling window (FIFO)"""
        self.buffer.append(data)

    def get_window(self) -> pd.DataFrame:
        """Get current window as DataFrame"""
        if len(self.buffer) < self.window_size:
            return None
        return pd.DataFrame(list(self.buffer))

    def is_ready(self) -> bool:
        """Check if window is full"""
        return len(self.buffer) == self.window_size

    def reset(self):
        """Clear the buffer"""
        self.buffer.clear()


# ==================== ENSEMBLE PREDICTOR ====================
class EnsemblePredictor:
    """
    Dual-Pipeline Ensemble System

    Pipeline 1 (Sequence Models): Momentum LSTM, Volatility LSTM, TFT
    Pipeline 2 (Tree Models): XGBoost, LightGBM

    Uses two rolling windows:
    - Long-term: 75 minutes (for sequence models)
    - Short-term: 12 minutes (adaptive window for trees)
    """

    def __init__(self, model_dir: str = '../models/BTC-USD', device: str = 'cuda'):
        self.model_dir = model_dir
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Model weights (starting values - will be optimized)
        # Heavy weighting on tree models (84% accuracy)
        # Light weighting on neural networks (42% accuracy)
        self.weights = {
            'momentum_lstm': 0.10,   # 10% - Momentum LSTM (42% accuracy)
            'volatility_lstm': 0.05, # 5%  - Volatility LSTM (42% accuracy)
            'tft': 0.10,             # 10% - TFT Transformer (42% accuracy)
            'lightgbm': 0.375,       # 37.5% - LightGBM (84% accuracy)
            'xgboost': 0.375         # 37.5% - XGBoost (84% accuracy)
        }

        # Rolling windows (FIFO)
        self.long_window = RollingWindow(75)   # 75 minutes for sequences
        self.short_window = RollingWindow(12)  # 12 minutes for adaptive tree features

        # Models and scalers
        self.models = {}
        self.scalers = {}
        self.features = {}

        # Load all models
        self._load_models()

        print(f"[ENSEMBLE] Loaded on {self.device}")
        print(f"[WEIGHTS] {self.weights}")

    def _load_models(self):
        """Load all 5 models and their scalers"""

        # ===== MOMENTUM LSTM =====
        print("[LOADING] Momentum LSTM...")
        mom_scaler_data = joblib.load(os.path.join(self.model_dir, 'lstm_momentum_btc_lean_scaler.joblib'))
        self.scalers['momentum_lstm'] = mom_scaler_data['scaler']
        self.features['momentum_lstm'] = mom_scaler_data['features']

        momentum_model = MomentumLSTM_Lean(len(self.features['momentum_lstm']), 64)
        momentum_model.load_state_dict(torch.load(
            os.path.join(self.model_dir, 'lstm_momentum_btc_lean.pth'),
            map_location=self.device
        ))
        momentum_model.eval()
        self.models['momentum_lstm'] = momentum_model.to(self.device)

        # ===== VOLATILITY LSTM =====
        print("[LOADING] Volatility LSTM...")
        vol_scaler_data = joblib.load(os.path.join(self.model_dir, 'lstm_volatility_btc_lean_scaler.joblib'))
        self.scalers['volatility_lstm'] = vol_scaler_data['scaler']
        self.features['volatility_lstm'] = vol_scaler_data['features']

        volatility_model = VolatilityLSTM_Lean(len(self.features['volatility_lstm']), 64)
        volatility_model.load_state_dict(torch.load(
            os.path.join(self.model_dir, 'lstm_volatility_btc_lean.pth'),
            map_location=self.device
        ))
        volatility_model.eval()
        self.models['volatility_lstm'] = volatility_model.to(self.device)

        # ===== TFT TRANSFORMER =====
        print("[LOADING] TFT Transformer...")
        tft_scaler_data = joblib.load(os.path.join(self.model_dir, 'tft_btc_lean_scaler.joblib'))
        self.scalers['tft'] = tft_scaler_data['scaler']
        self.features['tft'] = tft_scaler_data['features']

        tft_model = TemporalFusionTransformer_Lean(len(self.features['tft']), 64)
        tft_model.load_state_dict(torch.load(
            os.path.join(self.model_dir, 'tft_btc_lean.pth'),
            map_location=self.device
        ))
        tft_model.eval()
        self.models['tft'] = tft_model.to(self.device)

        # ===== LIGHTGBM =====
        print("[LOADING] LightGBM...")
        lgb_data = joblib.load(os.path.join(self.model_dir, 'lightgbm_btc_lean.joblib'))
        self.models['lightgbm'] = lgb_data['model']
        self.scalers['lightgbm'] = None  # Tree models don't need scaling
        self.features['lightgbm'] = lgb_data['features']

        # ===== XGBOOST =====
        print("[LOADING] XGBoost...")
        xgb_data = joblib.load(os.path.join(self.model_dir, 'xgboost_btc_lean.joblib'))
        self.models['xgboost'] = xgb_data['model']
        self.scalers['xgboost'] = None  # Tree models don't need scaling
        self.features['xgboost'] = xgb_data['features']

        # ===== PPO RL ===== (DISABLED - using tree-heavy weighting instead)
        # print("[LOADING] PPO RL...")
        # from stable_baselines3 import PPO as PPO_SB3
        # from scipy.stats.mstats import winsorize
        #
        # ppo_info = joblib.load(os.path.join(self.model_dir, 'ppo_btc_rl_info.joblib'))
        # self.models['ppo_rl'] = PPO_SB3.load(os.path.join(self.model_dir, 'ppo_btc_rl.zip'), device=self.device)
        # self.scalers['ppo_rl'] = None  # PPO uses winsorization, not standard scaling
        # self.features['ppo_rl'] = ppo_info['features']
        # self.ppo_winsor_limits = ppo_info['winsor_limits']

        print("[SUCCESS] All 5 models loaded (tree-heavy weighting)!\n")

    def update_weights(self, new_weights: Dict[str, float]):
        """Update ensemble weights (from walk-forward optimization)"""
        assert abs(sum(new_weights.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"
        self.weights = new_weights
        print(f"[WEIGHTS UPDATED] {self.weights}")

    def add_bar(self, bar_data: pd.Series):
        """
        Add new 1-minute bar to rolling windows

        Args:
            bar_data: Series with OHLCV + all computed features
        """
        self.long_window.add(bar_data)
        self.short_window.add(bar_data)

    def predict(self) -> Tuple[int, Dict[str, float], Dict[str, int]]:
        """
        Generate ensemble prediction

        Returns:
            final_prediction: 0 (HOLD), 1 (BUY), 2 (SELL)
            probabilities: Dict of probabilities for each class {0, 1, 2}
            individual_predictions: Dict of each model's prediction
        """

        # Check if windows are ready
        if not self.long_window.is_ready():
            raise ValueError(f"Long window not ready: {len(self.long_window.buffer)}/75 bars")

        individual_preds = {}
        weighted_probs = np.zeros(3)  # [HOLD, BUY, SELL]

        # ===== PIPELINE 1: SEQUENCE MODELS (use 75-min window) =====
        long_df = self.long_window.get_window()

        # Momentum LSTM
        mom_seq = self._prepare_sequence(long_df, 'momentum_lstm')
        with torch.no_grad():
            mom_output = self.models['momentum_lstm'](mom_seq)
            mom_probs = torch.softmax(mom_output, dim=1).cpu().numpy()[0]
            mom_pred = np.argmax(mom_probs)

        individual_preds['momentum_lstm'] = mom_pred
        weighted_probs += mom_probs * self.weights['momentum_lstm']

        # Volatility LSTM
        vol_seq = self._prepare_sequence(long_df, 'volatility_lstm')
        with torch.no_grad():
            vol_output = self.models['volatility_lstm'](vol_seq)
            vol_probs = torch.softmax(vol_output, dim=1).cpu().numpy()[0]
            vol_pred = np.argmax(vol_probs)

        individual_preds['volatility_lstm'] = vol_pred
        weighted_probs += vol_probs * self.weights['volatility_lstm']

        # TFT Transformer
        tft_seq = self._prepare_sequence(long_df, 'tft')
        with torch.no_grad():
            tft_output = self.models['tft'](tft_seq)
            tft_probs = torch.softmax(tft_output, dim=1).cpu().numpy()[0]
            tft_pred = np.argmax(tft_probs)

        individual_preds['tft'] = tft_pred
        weighted_probs += tft_probs * self.weights['tft']

        # ===== PIPELINE 2: TREE MODELS (use latest bar from 12-min window) =====
        if self.short_window.is_ready():
            short_df = self.short_window.get_window()
            latest_bar = short_df.iloc[-1]  # Most recent bar

            # LightGBM (no scaling needed for tree models)
            lgb_features = latest_bar[self.features['lightgbm']].values.reshape(1, -1)
            lgb_probs = self.models['lightgbm'].predict_proba(lgb_features)[0]
            lgb_pred = np.argmax(lgb_probs)

            individual_preds['lightgbm'] = lgb_pred
            weighted_probs += lgb_probs * self.weights['lightgbm']

            # XGBoost (no scaling needed for tree models)
            xgb_features = latest_bar[self.features['xgboost']].values.reshape(1, -1)
            xgb_probs = self.models['xgboost'].predict_proba(xgb_features)[0]
            xgb_pred = np.argmax(xgb_probs)

            individual_preds['xgboost'] = xgb_pred
            weighted_probs += xgb_probs * self.weights['xgboost']

            # PPO RL (DISABLED - using tree-heavy weighting instead)
            # from scipy.stats.mstats import winsorize
            # ppo_features = latest_bar[self.features['ppo_rl']].values.astype(np.float64).reshape(-1)
            # ppo_features_winsor = winsorize(ppo_features, limits=self.ppo_winsor_limits)
            # ppo_features_winsor = np.nan_to_num(ppo_features_winsor, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
            #
            # # Get PPO action (0=HOLD, 1=BUY, 2=SELL)
            # ppo_action, _states = self.models['ppo_rl'].predict(ppo_features_winsor, deterministic=True)
            # ppo_pred = int(ppo_action)
            #
            # # Convert to probabilities (deterministic action gets high prob)
            # ppo_probs = np.array([0.1, 0.1, 0.1])
            # ppo_probs[ppo_pred] = 0.8
            #
            # individual_preds['ppo_rl'] = ppo_pred
            # weighted_probs += ppo_probs * self.weights['ppo_rl']
        else:
            # Short window not ready - use equal probability for tree models
            individual_preds['lightgbm'] = 0
            individual_preds['xgboost'] = 0
            neutral = np.array([1/3, 1/3, 1/3])
            weighted_probs += neutral * (self.weights['lightgbm'] + self.weights['xgboost'])

        # Final ensemble prediction
        final_pred = np.argmax(weighted_probs)

        # Convert to probability dict
        prob_dict = {
            0: weighted_probs[0],  # HOLD
            1: weighted_probs[1],  # BUY
            2: weighted_probs[2]   # SELL
        }

        return final_pred, prob_dict, individual_preds

    def _prepare_sequence(self, df: pd.DataFrame, model_name: str) -> torch.Tensor:
        """Prepare 75-bar sequence for LSTM/TFT models"""
        features = self.features[model_name]
        scaler = self.scalers[model_name]

        # Extract features and scale
        X = df[features].values
        X_scaled = scaler.transform(X)

        # Convert to tensor (batch_size=1, seq_len=75, features)
        seq_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0)
        return seq_tensor.to(self.device)

    def reset_windows(self):
        """Reset both rolling windows (e.g., at start of new day)"""
        self.long_window.reset()
        self.short_window.reset()
        print("[RESET] Rolling windows cleared")


# ==================== HELPER FUNCTIONS ====================
def get_action_name(pred: int) -> str:
    """Convert prediction to action name"""
    return {0: 'HOLD', 1: 'BUY', 2: 'SELL'}[pred]


if __name__ == "__main__":
    print("="*80)
    print("DUAL-PIPELINE ENSEMBLE PREDICTOR")
    print("="*80)

    # Initialize ensemble
    ensemble = EnsemblePredictor()

    print("\n[INFO] Ensemble ready for predictions")
    print("[INFO] Rolling windows: 75-min (sequences), 12-min (trees)")
    print("[INFO] Use ensemble.add_bar() to feed data, ensemble.predict() to get signal")
