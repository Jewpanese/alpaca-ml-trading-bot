# train_ensemble_optimized.py - OPTIMIZED 5-MODEL ENSEMBLE TRAINING
# 1. Computes features ONCE, all models use same feature set
# 2. 1-MINUTE training (crypto needs fast reaction)
# 3. Saves winsorized features with models
# 4. No duplicate feature calculation

import os
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import mutual_info_classif
import warnings
from tqdm import tqdm
from datetime import datetime

# Add parent to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

warnings.filterwarnings('ignore')

# GPU setup
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[DEVICE] Using {DEVICE}")
if torch.cuda.is_available():
    print(f"[GPU] {torch.cuda.get_device_name(0)}")

# Hyperparameters
SEQ_LEN = 120  # 120 minutes = 2 hours of history
BATCH_SIZE = 512
EPOCHS = 15
HIDDEN_DIM = 128
LEARNING_RATE = 1e-3


# ==================== MODELS ====================

class MicrostructureCNNLSTM_Lean(nn.Module):
    """CNN-LSTM Momentum Model"""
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
        x = x.transpose(1, 2)
        x = torch.relu(self.conv(x))
        x = x.transpose(1, 2)
        _, (h, _) = self.lstm(x)
        return self.fc(h.squeeze(0))


class VolatilityLSTM_Lean(nn.Module):
    """Volatility Expansion LSTM"""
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
    """Temporal Fusion Transformer"""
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
    """Dataset for sequence models"""
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


# ==================== FEATURE ENGINEERING (COMPUTE ONCE) ====================

def create_1min_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features on 1-minute data (crypto needs fast reaction)
    COMPUTE ONCE - all models use same features
    """
    from ta.momentum import RSIIndicator
    from ta.volatility import AverageTrueRange, BollingerBands
    from ta.trend import ADXIndicator, MACD

    df = df.copy()

    # Price features
    df['return'] = df['close'].pct_change()
    df['range'] = (df['high'] - df['low']) / df['close']
    df['close_pos'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-8)

    # ATR (multiple windows)
    for window in [5, 10, 14, 20]:
        atr = AverageTrueRange(df['high'], df['low'], df['close'], window=window)
        df[f'atr_{window}'] = atr.average_true_range()

    df['atr_norm'] = df['atr_14'] / df['close']

    # Volatility
    df['vol_5'] = df['close'].pct_change().rolling(5).std()
    df['vol_10'] = df['close'].pct_change().rolling(10).std()
    df['vol_20'] = df['close'].pct_change().rolling(20).std()

    # Bollinger Bands
    bb = BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()
    df['bb_pct'] = (df['close'] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband() + 1e-8)

    # Volume
    df['vol_ma_5'] = df['volume'].rolling(5).mean()
    df['vol_ma_10'] = df['volume'].rolling(10).mean()
    df['vol_ma_20'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma_20'] + 1e-8)

    # On-Balance Volume
    obv = (df['volume'] * np.sign(df['close'].diff())).cumsum()
    df['obv'] = obv
    df['obv_ma'] = obv.rolling(20).mean()

    # Order flow
    df['delta_vol'] = df['volume'] * np.sign(df['close'].diff())
    df['delta_vol_ma'] = df['delta_vol'].rolling(10).mean()

    # Technical indicators
    df['rsi'] = RSIIndicator(df['close'], window=14).rsi()

    macd = MACD(df['close'])
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()

    adx = ADXIndicator(df['high'], df['low'], df['close'], window=14)
    df['adx'] = adx.adx()

    # Momentum
    df['momentum'] = df['close'].diff(10)
    df['roc_5'] = df['close'].pct_change(5)
    df['roc_10'] = df['close'].pct_change(10)

    # Cleanup
    df = df.fillna(method='ffill').fillna(0)
    df = df.replace([np.inf, -np.inf], 0)

    return df


def create_targets_1min(df: pd.DataFrame) -> pd.Series:
    """
    Create targets for 1-minute data
    Crypto: 0.15% move in next 5 minutes
    """
    future_close = df['close'].shift(-5)
    future_return = (future_close - df['close']) / df['close']

    # 0=HOLD, 1=BUY, 2=SELL
    targets = np.where(
        future_return > 0.0015, 1,  # +0.15% = BUY
        np.where(future_return < -0.0015, 2, 0)  # -0.15% = SELL
    )

    return pd.Series(targets, index=df.index)


def winsorize_features_optimized(features_df: pd.DataFrame, targets: pd.Series, top_n: int = 20) -> dict:
    """
    Winsorize features using mutual information
    Returns dict with top features for each model type
    """
    # Exclude OHLCV and categorical
    exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
    feature_cols = [c for c in features_df.columns if c not in exclude_cols]

    X = features_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    y = targets

    # Remove NaN targets
    valid_idx = ~y.isna()
    X = X[valid_idx]
    y = y[valid_idx]

    # Calculate mutual information
    mi_scores = mutual_info_classif(X, y, random_state=42)

    # Create importance DataFrame
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'mi_score': mi_scores
    }).sort_values('mi_score', ascending=False)

    print(f"\n[WINSORIZATION] Top {top_n} Features by Mutual Information:")
    print(feature_importance.head(top_n))

    # Get top features
    top_features = feature_importance.head(top_n)['feature'].tolist()

    # Create feature sets for each model
    # All models use SAME base features (no duplicate calculation!)
    feature_sets = {
        'xgboost': top_features[:15],  # Top 15 for XGBoost
        'lightgbm': top_features[:15],  # Top 15 for LightGBM
        'momentum_lstm': top_features[:20],  # Top 20 for Momentum LSTM
        'volatility_lstm': [f for f in top_features if 'vol' in f.lower() or 'atr' in f.lower()][:18],  # Vol-specific
        'tft': top_features[:20]  # Top 20 for TFT
    }

    return feature_sets, feature_importance


# ==================== TRAINING FUNCTIONS ====================

def train_pytorch_model(model, train_loader, val_X, val_y, epochs=EPOCHS, lr=LEARNING_RATE):
    """Train PyTorch model"""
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

            with autocast(enabled=torch.cuda.is_available()):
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
    """Train XGBoost"""
    import xgboost as xgb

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
    """Train LightGBM"""
    import lightgbm as lgb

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


# ==================== MAIN TRAINING ====================

def main():
    print("="*80)
    print("OPTIMIZED 5-MODEL ENSEMBLE TRAINING - 1-MINUTE BTC DATA")
    print("="*80)

    # Load 1-minute data
    csv_file = '../data/raw/BTCUSD_1m.csv'
    if not os.path.exists(csv_file):
        print(f"\n[ERROR] {csv_file} not found!")
        return

    print(f"\n[1/6] Loading {csv_file}...")
    df = pd.read_csv(csv_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    print(f"Loaded {len(df):,} 1-minute bars")

    # Create features (COMPUTE ONCE!)
    print("\n[2/6] Creating features on 1-minute data...")
    features = create_1min_features(df)
    print(f"Created {len(features.columns)} features")

    # Create targets
    print("\n[3/6] Creating targets...")
    targets = create_targets_1min(features)
    features['target'] = targets

    # Remove NaN
    features = features.dropna()
    print(f"Final dataset: {len(features):,} bars")

    # Target distribution
    target_counts = features['target'].value_counts()
    print(f"\nTarget distribution:")
    print(f"  HOLD (0): {target_counts.get(0, 0):,} ({target_counts.get(0, 0)/len(features)*100:.1f}%)")
    print(f"  BUY (1):  {target_counts.get(1, 0):,} ({target_counts.get(1, 0)/len(features)*100:.1f}%)")
    print(f"  SELL (2): {target_counts.get(2, 0):,} ({target_counts.get(2, 0)/len(features)*100:.1f}%)")

    # Winsorize (get feature sets for each model)
    print("\n[4/6] Winsorizing features...")
    feature_sets, feature_importance = winsorize_features_optimized(features, features['target'], top_n=20)

    print(f"\nFeature sets:")
    for model_name, feats in feature_sets.items():
        print(f"  {model_name}: {len(feats)} features")

    # Train/val split
    split_idx = int(len(features) * 0.8)
    y = features['target'].values

    print(f"\n[5/6] Training models (80/20 split)...")
    print(f"Train: {split_idx:,} | Val: {len(features)-split_idx:,}")

    os.makedirs('../models/BTC-USD', exist_ok=True)

    results = {}

    # Save feature importance
    feature_importance.to_csv('../models/BTC-USD/feature_importance.csv', index=False)

    # ========== XGBoost ==========
    print(f"\n{'='*80}")
    print("MODEL 1/5: XGBoost")
    print("="*80)

    X_xgb = features[feature_sets['xgboost']].values
    X_train, X_val = X_xgb[:split_idx], X_xgb[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    xgb_model, xgb_acc = train_xgboost(X_train, y_train, X_val, y_val)
    results['xgboost'] = xgb_acc

    joblib.dump({
        'model': xgb_model,
        'features': feature_sets['xgboost'],
        'accuracy': xgb_acc,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/xgboost_btc_lean.joblib')

    # ========== LightGBM ==========
    print(f"\n{'='*80}")
    print("MODEL 2/5: LightGBM")
    print("="*80)

    X_lgb = features[feature_sets['lightgbm']].values
    X_train, X_val = X_lgb[:split_idx], X_lgb[split_idx:]

    lgb_model, lgb_acc = train_lightgbm(X_train, y_train, X_val, y_val)
    results['lightgbm'] = lgb_acc

    joblib.dump({
        'model': lgb_model,
        'features': feature_sets['lightgbm'],
        'accuracy': lgb_acc,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/lightgbm_btc_lean.joblib')

    # ========== Momentum LSTM ==========
    print(f"\n{'='*80}")
    print("MODEL 3/5: Momentum LSTM")
    print("="*80)

    X_mom = features[feature_sets['momentum_lstm']].values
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

    momentum_model = MicrostructureCNNLSTM_Lean(len(feature_sets['momentum_lstm']), HIDDEN_DIM).to(DEVICE)
    momentum_model, mom_acc = train_pytorch_model(
        momentum_model, train_loader,
        sequences_mom[seq_split:], targets_mom[seq_split:]
    )
    results['momentum_lstm'] = mom_acc

    torch.save(momentum_model.state_dict(), '../models/BTC-USD/lstm_momentum_btc_lean.pth')
    joblib.dump({
        'scaler': scaler_mom,
        'features': feature_sets['momentum_lstm'],
        'accuracy': mom_acc,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/lstm_momentum_btc_lean_scaler.joblib')

    # ========== Volatility LSTM ==========
    print(f"\n{'='*80}")
    print("MODEL 4/5: Volatility LSTM")
    print("="*80)

    X_vol = features[feature_sets['volatility_lstm']].values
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

    vol_model = VolatilityLSTM_Lean(len(feature_sets['volatility_lstm']), HIDDEN_DIM).to(DEVICE)
    vol_model, vol_acc = train_pytorch_model(
        vol_model, train_loader_vol,
        sequences_vol[seq_split:], targets_vol[seq_split:]
    )
    results['volatility_lstm'] = vol_acc

    torch.save(vol_model.state_dict(), '../models/BTC-USD/lstm_volatility_btc_lean.pth')
    joblib.dump({
        'scaler': scaler_vol,
        'features': feature_sets['volatility_lstm'],
        'accuracy': vol_acc,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/lstm_volatility_btc_lean_scaler.joblib')

    # ========== TFT ==========
    print(f"\n{'='*80}")
    print("MODEL 5/5: TFT")
    print("="*80)

    X_tft = features[feature_sets['tft']].values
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

    tft_model = TemporalFusionTransformer_Lean(len(feature_sets['tft']), HIDDEN_DIM).to(DEVICE)
    tft_model, tft_acc = train_pytorch_model(
        tft_model, train_loader_tft,
        sequences_tft[seq_split:], targets_tft[seq_split:]
    )
    results['tft'] = tft_acc

    torch.save(tft_model.state_dict(), '../models/BTC-USD/tft_btc_lean.pth')
    joblib.dump({
        'scaler': scaler_tft,
        'features': feature_sets['tft'],
        'accuracy': tft_acc,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/tft_btc_lean_scaler.joblib')

    # ========== SUMMARY ==========
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"XGBoost:         {results['xgboost']*100:.2f}%")
    print(f"LightGBM:        {results['lightgbm']*100:.2f}%")
    print(f"Momentum LSTM:   {results['momentum_lstm']*100:.2f}%")
    print(f"Volatility LSTM: {results['volatility_lstm']*100:.2f}%")
    print(f"TFT:             {results['tft']*100:.2f}%")
    print(f"\nModels saved to: ../models/BTC-USD/")
    print(f"Feature importance saved to: ../models/BTC-USD/feature_importance.csv")
    print("="*80)


if __name__ == '__main__':
    main()
