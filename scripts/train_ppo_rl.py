# train_ppo_rl.py - Train PPO Reinforcement Learning Model
# Uses winsorized features for noise reduction and improved accuracy

import os
import sys
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from scipy.stats.mstats import winsorize
import joblib
import torch
from datetime import datetime

# Add parent directory
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from scripts.train_lstm_monthly import create_1min_features

print("="*80)
print("PPO REINFORCEMENT LEARNING TRAINING")
print("="*80)

# Winsorization configuration
WINSOR_LIMITS = (0.05, 0.05)  # Clip at 5th and 95th percentiles

def winsorize_features(df, feature_cols, limits=WINSOR_LIMITS):
    """
    Winsorize features to reduce noise and outliers

    Benefits:
    - Reduces noise from extreme outliers
    - Improves model stability
    - Reduces computational load (smoother gradients)
    - Maximizes alpha by focusing on normal market conditions
    - Improves accuracy by preventing overfitting to rare events

    Args:
        df: DataFrame with features
        feature_cols: List of feature column names
        limits: Tuple (lower, upper) percentiles to clip (e.g., 0.05 = 5%)

    Returns:
        DataFrame with winsorized features
    """
    df_winsor = df.copy()

    for col in feature_cols:
        if col in df_winsor.columns:
            # Winsorize: clip values at 5th and 95th percentiles
            df_winsor[col] = winsorize(df_winsor[col].values, limits=limits)

    return df_winsor


class BTCTradingEnv(gym.Env):
    """
    Custom Gymnasium environment for BTC trading with PPO

    State: Winsorized technical features
    Action: 0=HOLD, 1=BUY, 2=SELL
    Reward: Profit/Loss from trades
    """

    def __init__(self, df, feature_cols, initial_balance=100000):
        super(BTCTradingEnv, self).__init__()

        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.initial_balance = initial_balance
        self.current_step = 0
        self.done = False

        # Trading state
        self.balance = initial_balance
        self.position = None  # None, 'LONG', 'SHORT'
        self.entry_price = 0.0

        # Define action space: 0=HOLD, 1=BUY, 2=SELL
        self.action_space = spaces.Discrete(3)

        # Define observation space (normalized features)
        n_features = len(feature_cols)
        self.observation_space = spaces.Box(
            low=-10, high=10, shape=(n_features,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)

        self.current_step = 0
        self.balance = self.initial_balance
        self.position = None
        self.entry_price = 0.0
        self.done = False

        return self._get_observation(), {}

    def _get_observation(self):
        """Get current state (winsorized features)"""
        if self.current_step >= len(self.df):
            return np.zeros(len(self.feature_cols), dtype=np.float32)

        obs = self.df.iloc[self.current_step][self.feature_cols].values.astype(np.float32)

        # Handle NaN/inf
        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

        return obs

    def step(self, action):
        """
        Execute action and return (observation, reward, done, truncated, info)

        Actions:
        0 = HOLD (do nothing or close position)
        1 = BUY (enter long or close short)
        2 = SELL (enter short or close long)
        """
        if self.current_step >= len(self.df) - 1:
            self.done = True
            return self._get_observation(), 0.0, True, False, {}

        current_price = self.df.iloc[self.current_step]['close']
        reward = 0.0

        # Process action
        if action == 0:  # HOLD
            # Close any existing position
            if self.position == 'LONG':
                pnl = current_price - self.entry_price
                reward = pnl
                self.balance += pnl
                self.position = None
            elif self.position == 'SHORT':
                pnl = self.entry_price - current_price
                reward = pnl
                self.balance += pnl
                self.position = None

        elif action == 1:  # BUY
            if self.position == 'SHORT':
                # Close short first
                pnl = self.entry_price - current_price
                reward = pnl
                self.balance += pnl

            # Enter long
            self.position = 'LONG'
            self.entry_price = current_price

        elif action == 2:  # SELL
            if self.position == 'LONG':
                # Close long first
                pnl = current_price - self.entry_price
                reward = pnl
                self.balance += pnl

            # Enter short
            self.position = 'SHORT'
            self.entry_price = current_price

        # Move to next step
        self.current_step += 1

        # Check if done
        if self.current_step >= len(self.df) - 1:
            # Close any open position at end
            if self.position == 'LONG':
                pnl = self.df.iloc[self.current_step]['close'] - self.entry_price
                reward += pnl
                self.balance += pnl
            elif self.position == 'SHORT':
                pnl = self.entry_price - self.df.iloc[self.current_step]['close']
                reward += pnl
                self.balance += pnl

            self.done = True

        # Normalize reward (to help training)
        normalized_reward = reward / 100.0

        return self._get_observation(), normalized_reward, self.done, False, {'balance': self.balance}


def train_ppo_monthly():
    """Train PPO model in monthly batches to avoid memory issues"""

    print("\n[1/5] Loading data...")
    df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} bars")

    print("\n[2/5] Creating features...")
    df = create_1min_features(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Features created: {len(df):,} bars")

    # Select top features (reduce dimensionality for PPO)
    from sklearn.feature_selection import mutual_info_classif

    # Create target (1 = price up next bar, 0 = price down/flat)
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    df = df.dropna()

    feature_cols = [col for col in df.columns if col not in
                   ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'target']]

    # Select top 20 features by mutual information
    X = df[feature_cols].values
    y = df['target'].values

    mi_scores = mutual_info_classif(X, y, random_state=42)
    feature_importance = sorted(zip(feature_cols, mi_scores), key=lambda x: x[1], reverse=True)
    top_features = [f[0] for f in feature_importance[:20]]

    print(f"\nTop 20 features selected:")
    for i, (feat, score) in enumerate(feature_importance[:20], 1):
        print(f"  {i}. {feat}: {score:.4f}")

    print(f"\n[3/5] Winsorizing features...")
    df_winsor = winsorize_features(df, top_features, limits=WINSOR_LIMITS)
    print(f"Features winsorized at {WINSOR_LIMITS[0]*100:.0f}th and {100-WINSOR_LIMITS[1]*100:.0f}th percentiles")

    # Split into monthly batches
    df_winsor['month'] = pd.to_datetime(df_winsor['timestamp']).dt.to_period('M')
    months = df_winsor['month'].unique()

    print(f"\n[4/5] Training PPO on {len(months)} months...")

    # Train on first 80% of data
    train_months = months[:int(len(months) * 0.8)]

    # Initialize PPO model
    print("\nInitializing PPO model...")

    # Create environment for first month
    first_month_df = df_winsor[df_winsor['month'] == train_months[0]]
    env = BTCTradingEnv(first_month_df, top_features)
    env = DummyVecEnv([lambda: env])

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    print(f"\nTraining on {len(train_months)} months (monthly batches)...")

    for i, month in enumerate(train_months, 1):
        month_df = df_winsor[df_winsor['month'] == month]

        if len(month_df) < 1000:
            print(f"\n[MONTH {i}/{len(train_months)}] {month} - SKIPPED (only {len(month_df)} bars)")
            continue

        print(f"\n[MONTH {i}/{len(train_months)}] {month}")
        print(f"  Bars: {len(month_df):,}")

        # Create environment for this month
        env = BTCTradingEnv(month_df, top_features)
        env = DummyVecEnv([lambda: env])

        # Update model's environment
        model.set_env(env)

        # Train for this month
        model.learn(total_timesteps=10000, reset_num_timesteps=False)

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n[5/5] Saving PPO model...")

    # Save model
    model.save("../models/BTC-USD/ppo_btc_rl")

    # Save feature list and scaler info
    joblib.dump({
        'features': top_features,
        'winsor_limits': WINSOR_LIMITS,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/ppo_btc_rl_info.joblib')

    print("\n[SUCCESS] PPO model saved!")
    print(f"  Model: ../models/BTC-USD/ppo_btc_rl.zip")
    print(f"  Info: ../models/BTC-USD/ppo_btc_rl_info.joblib")
    print(f"  Features: {len(top_features)}")

    # Quick validation
    print("\n[VALIDATION] Testing on validation set...")
    val_months = months[int(len(months) * 0.8):]
    val_df = df_winsor[df_winsor['month'].isin(val_months)]

    env = BTCTradingEnv(val_df, top_features)
    obs, info = env.reset()

    total_reward = 0
    done = False

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward

    final_balance = info['balance']
    pnl = final_balance - 100000

    print(f"\nValidation Results:")
    print(f"  Initial Balance: $100,000.00")
    print(f"  Final Balance:   ${final_balance:,.2f}")
    print(f"  P&L:             ${pnl:,.2f}")
    print(f"  Return:          {pnl/100000*100:+.2f}%")

    print("\n" + "="*80)
    print("PPO TRAINING COMPLETE")
    print("="*80)


if __name__ == "__main__":
    train_ppo_monthly()
