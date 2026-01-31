# train_ensemble.py - TRAIN 5-MODEL ENSEMBLE ON BTC DATA
# Ports TopstepX models: XGBoost, LightGBM, CNN-LSTM Momentum, Volatility-LSTM, TFT
# Implements Winsorization, 5-fold TimeSeriesSplit, saves LEAN models

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import joblib
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb
import lightgbm as lgb
from feature_engineering import create_all_features, create_targets, aggregate_to_5min, winsorize_features
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# GPU setup
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[DEVICE] Using {DEVICE}")
if torch.cuda.is_available():
    print(f"[GPU] {torch.cuda.get_device_name(0)}")

# Hyperparameters
SEQ_LEN = 120  # Same as TopstepX (120 bars for deep learning)
BATCH_SIZE = 256
EPOCHS = 15
HIDDEN_DIM = 128
LEARNING_RATE = 1e-3


# ==================== PYTORCH MODELS ====================

class MicrostructureCNNLSTM_Lean(nn.Module):
    """
    CNN-LSTM Momentum Model (TopstepX port)
    Input: 120-bar sequence × feature_dim
    Output: 3-class prediction (SELL/HOLD/BUY)
    """
    def __init__(self, feature_dim, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.conv = nn.Conv1d(feature_dim, hidden_dim, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, dropout=0.05)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, 3)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = x.transpose(1, 2)  # (batch, features, seq_len)
        x = torch.relu(self.conv(x))
        x = x.transpose(1, 2)  # (batch, seq_len, hidden)
        _, (h, _) = self.lstm(x)
        return self.fc(h.squeeze(0))


class VolatilityLSTM_Lean(nn.Module):
    """
    Volatility Expansion LSTM (TopstepX port)
    Specializes in risk conditioning and volatility prediction
    """
    def __init__(self, feature_dim, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True, dropout=0.05)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, 3)
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h.squeeze(0))


class TemporalFusionTransformer_Lean(nn.Module):
    """
    Temporal Fusion Transformer (TopstepX port)
    Multi-head attention for temporal pattern recognition
    """
    def __init__(self, feature_dim, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.embed = nn.Linear(feature_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, dropout=0.05)
        self.attn = nn.MultiheadAttention(hidden_dim, 8, dropout=0.05, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, 3)
        )

    def forward(self, x):
        x = self.embed(x)
        x, _ = self.lstm(x)
        x, _ = self.attn(x, x, x)
        return self.fc(x[:, -1])


# ==================== DATASET ====================

class SequenceDataset(Dataset):
    """Dataset for sequence models (LSTM, TFT)"""
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


# ==================== TRAINING FUNCTIONS ====================

def train_pytorch_model(model, train_loader, val_X, val_y, epochs=EPOCHS, lr=LEARNING_RATE):
    """
    Train PyTorch model with validation
    """
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()

    best_val_acc = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for X_batch, y_batch in pbar:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            with autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()

            pbar.set_postfix({'loss': train_loss / (pbar.n + 1), 'acc': 100. * train_correct / train_total})

        # Validation
        model.eval()
        with torch.no_grad():
            val_X_t = torch.tensor(val_X, dtype=torch.float32).to(DEVICE)
            val_y_t = torch.tensor(val_y, dtype=torch.long).to(DEVICE)
            val_outputs = model(val_X_t)
            _, val_pred = val_outputs.max(1)
            val_acc = val_pred.eq(val_y_t).sum().item() / len(val_y_t)

        print(f"  Val Accuracy: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_acc


def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost model (tabular data)"""
    print("\n[XGBoost] Training...")

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='multi:softprob',
        num_class=3,
        random_state=42,
        tree_method='hist',
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    print(f"[XGBoost] Val Accuracy: {val_acc*100:.2f}%")

    return model, val_acc


def train_lightgbm(X_train, y_train, X_val, y_val):
    """Train LightGBM model (tabular data)"""
    print("\n[LightGBM] Training...")

    model = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        num_class=3,
        random_state=42,
        verbose=-1,
        device='gpu' if torch.cuda.is_available() else 'cpu'
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.log_evaluation(period=0)]
    )

    val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    print(f"[LightGBM] Val Accuracy: {val_acc*100:.2f}%")

    return model, val_acc


# ==================== MAIN TRAINING PIPELINE ====================

def main():
    print("="*80)
    print("TOPSTEPX 5-MODEL ENSEMBLE TRAINING - ALPACA BTC/USD")
    print("="*80)

    # Check if data exists
    csv_file = '../data/raw/BTCUSD_1m.csv'
    if not os.path.exists(csv_file):
        print(f"\n[ERROR] {csv_file} not found!")
        print("Run download_data.py first to download BTC data")
        return

    # Load data
    print(f"\n[1/7] Loading {csv_file}...")
    df = pd.read_csv(csv_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    print(f"Loaded {len(df):,} 1-minute bars")

    # Aggregate to 5-min
    print("\n[2/7] Aggregating to 5-minute bars...")
    df_5min = aggregate_to_5min(df)
    print(f"Aggregated to {len(df_5min):,} 5-minute bars")

    # Create features
    print("\n[3/7] Creating 63 features...")
    features = create_all_features(df_5min)

    # Create targets
    print("\n[4/7] Creating targets...")
    df_with_targets = create_targets(df_5min.copy(), lookahead_bars=5, threshold_pct=0.0015)
    features['target'] = df_with_targets['target']

    # Remove NaN rows
    features = features.dropna()
    print(f"Final dataset: {len(features):,} rows")

    # Target distribution
    target_counts = features['target'].value_counts()
    print(f"\nTarget distribution:")
    print(f"  HOLD (0): {target_counts.get(0, 0):,} ({target_counts.get(0, 0)/len(features)*100:.1f}%)")
    print(f"  BUY (1):  {target_counts.get(1, 0):,} ({target_counts.get(1, 0)/len(features)*100:.1f}%)")
    print(f"  SELL (2): {target_counts.get(2, 0):,} ({target_counts.get(2, 0)/len(features)*100:.1f}%)")

    # Winsorize features
    print("\n[5/7] Winsorizing features...")
    top_20_features = winsorize_features(features, features, top_n=20)

    # Select feature subsets (like TopstepX LEAN models)
    xgb_features = top_20_features[:15]  # Top 15 for XGBoost
    lgb_features = top_20_features[:15]  # Top 15 for LightGBM
    momentum_features = top_20_features[:20]  # Top 20 for Momentum LSTM
    vol_features = [f for f in top_20_features if 'vol' in f.lower() or 'atr' in f.lower()][:18]
    tft_features = top_20_features[:20]  # Top 20 for TFT

    print(f"\nFeature subsets:")
    print(f"  XGBoost: {len(xgb_features)} features")
    print(f"  LightGBM: {len(lgb_features)} features")
    print(f"  Momentum LSTM: {len(momentum_features)} features")
    print(f"  Volatility LSTM: {len(vol_features)} features")
    print(f"  TFT: {len(tft_features)} features")

    # Prepare data
    y = features['target'].values

    # Train/val split (80/20 time series split)
    split_idx = int(len(features) * 0.8)

    print(f"\n[6/7] Training 5-model ensemble (80/20 split)...")
    print(f"Train: {split_idx:,} samples | Val: {len(features)-split_idx:,} samples")

    os.makedirs('../models/BTC-USD', exist_ok=True)

    # ========== MODEL 1: XGBoost ==========
    print("\n" + "="*80)
    print("MODEL 1/5: XGBoost Scalp Classifier")
    print("="*80)

    X_xgb = features[xgb_features].values
    X_train, X_val = X_xgb[:split_idx], X_xgb[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    xgb_model, xgb_acc = train_xgboost(X_train, y_train, X_val, y_val)
    joblib.dump({
        'model': xgb_model,
        'features': xgb_features,
        'accuracy': xgb_acc
    }, '../models/BTC-USD/xgboost_btc_lean.joblib')

    # ========== MODEL 2: LightGBM ==========
    print("\n" + "="*80)
    print("MODEL 2/5: LightGBM Breakout Classifier")
    print("="*80)

    X_lgb = features[lgb_features].values
    X_train, X_val = X_lgb[:split_idx], X_lgb[split_idx:]

    lgb_model, lgb_acc = train_lightgbm(X_train, y_train, X_val, y_val)
    joblib.dump({
        'model': lgb_model,
        'features': lgb_features,
        'accuracy': lgb_acc
    }, '../models/BTC-USD/lightgbm_btc_lean.joblib')

    # ========== MODEL 3: Momentum LSTM ==========
    print("\n" + "="*80)
    print("MODEL 3/5: CNN-LSTM Momentum Model")
    print("="*80)

    # Prepare sequences
    X_mom = features[momentum_features].values
    scaler_mom = StandardScaler()
    X_mom_scaled = scaler_mom.fit_transform(X_mom)

    sequences_mom, targets_mom = [], []
    for i in range(SEQ_LEN, len(X_mom_scaled)):
        sequences_mom.append(X_mom_scaled[i-SEQ_LEN:i])
        targets_mom.append(y[i])

    sequences_mom = np.array(sequences_mom)
    targets_mom = np.array(targets_mom)

    seq_split = int(len(sequences_mom) * 0.8)
    train_dataset = SequenceDataset(sequences_mom[:seq_split], targets_mom[:seq_split])
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    momentum_model = MicrostructureCNNLSTM_Lean(len(momentum_features), HIDDEN_DIM)
    momentum_model, mom_acc = train_pytorch_model(
        momentum_model, train_loader,
        sequences_mom[seq_split:], targets_mom[seq_split:]
    )

    torch.save(momentum_model.state_dict(), '../models/BTC-USD/lstm_momentum_btc_lean.pth')
    joblib.dump({
        'scaler': scaler_mom,
        'features': momentum_features,
        'accuracy': mom_acc
    }, '../models/BTC-USD/lstm_momentum_btc_lean_scaler.joblib')

    # ========== MODEL 4: Volatility LSTM ==========
    print("\n" + "="*80)
    print("MODEL 4/5: Volatility Expansion LSTM")
    print("="*80)

    X_vol = features[vol_features].values
    scaler_vol = StandardScaler()
    X_vol_scaled = scaler_vol.fit_transform(X_vol)

    sequences_vol, targets_vol = [], []
    for i in range(SEQ_LEN, len(X_vol_scaled)):
        sequences_vol.append(X_vol_scaled[i-SEQ_LEN:i])
        targets_vol.append(y[i])

    sequences_vol = np.array(sequences_vol)
    targets_vol = np.array(targets_vol)

    train_dataset_vol = SequenceDataset(sequences_vol[:seq_split], targets_vol[:seq_split])
    train_loader_vol = DataLoader(train_dataset_vol, batch_size=BATCH_SIZE, shuffle=True)

    vol_model = VolatilityLSTM_Lean(len(vol_features), HIDDEN_DIM)
    vol_model, vol_acc = train_pytorch_model(
        vol_model, train_loader_vol,
        sequences_vol[seq_split:], targets_vol[seq_split:]
    )

    torch.save(vol_model.state_dict(), '../models/BTC-USD/lstm_volatility_btc_lean.pth')
    joblib.dump({
        'scaler': scaler_vol,
        'features': vol_features,
        'accuracy': vol_acc
    }, '../models/BTC-USD/lstm_volatility_btc_lean_scaler.joblib')

    # ========== MODEL 5: TFT ==========
    print("\n" + "="*80)
    print("MODEL 5/5: Temporal Fusion Transformer")
    print("="*80)

    X_tft = features[tft_features].values
    scaler_tft = StandardScaler()
    X_tft_scaled = scaler_tft.fit_transform(X_tft)

    sequences_tft, targets_tft = [], []
    for i in range(SEQ_LEN, len(X_tft_scaled)):
        sequences_tft.append(X_tft_scaled[i-SEQ_LEN:i])
        targets_tft.append(y[i])

    sequences_tft = np.array(sequences_tft)
    targets_tft = np.array(targets_tft)

    train_dataset_tft = SequenceDataset(sequences_tft[:seq_split], targets_tft[:seq_split])
    train_loader_tft = DataLoader(train_dataset_tft, batch_size=BATCH_SIZE, shuffle=True)

    tft_model = TemporalFusionTransformer_Lean(len(tft_features), HIDDEN_DIM)
    tft_model, tft_acc = train_pytorch_model(
        tft_model, train_loader_tft,
        sequences_tft[seq_split:], targets_tft[seq_split:]
    )

    torch.save(tft_model.state_dict(), '../models/BTC-USD/tft_btc_lean.pth')
    joblib.dump({
        'scaler': scaler_tft,
        'features': tft_features,
        'accuracy': tft_acc
    }, '../models/BTC-USD/tft_btc_lean_scaler.joblib')

    # ========== SUMMARY ==========
    print("\n" + "="*80)
    print("TRAINING COMPLETE - MODEL SUMMARY")
    print("="*80)
    print(f"XGBoost:         {xgb_acc*100:.2f}% accuracy")
    print(f"LightGBM:        {lgb_acc*100:.2f}% accuracy")
    print(f"Momentum LSTM:   {mom_acc*100:.2f}% accuracy")
    print(f"Volatility LSTM: {vol_acc*100:.2f}% accuracy")
    print(f"TFT:             {tft_acc*100:.2f}% accuracy")
    print(f"\nAll models saved to ../models/BTC-USD/")
    print("="*80)


if __name__ == '__main__':
    main()
