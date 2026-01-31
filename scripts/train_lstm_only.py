# train_lstm_only.py - Train ONLY Momentum LSTM to debug crashes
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

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# ==================== HYPERPARAMETERS ====================
BATCH_SIZE = 512
SEQ_LEN = 75
HIDDEN_DIM = 64
LEARNING_RATE = 0.001
EPOCHS = 15

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[DEVICE] Using {DEVICE}")
if torch.cuda.is_available():
    print(f"[GPU] {torch.cuda.get_device_name(0)}")

# ==================== MODELS ====================
class SequenceDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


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


def create_1min_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features on 1-minute data"""
    from ta.momentum import RSIIndicator, ROCIndicator
    from ta.trend import MACD
    from ta.volatility import AverageTrueRange, BollingerBands

    df = df.copy()

    # Price features
    df['return'] = df['close'].pct_change()
    df['range'] = (df['high'] - df['low']) / df['close']

    # ATR (multiple windows)
    for window in [5, 10, 14, 20]:
        atr = AverageTrueRange(df['high'], df['low'], df['close'], window=window)
        df[f'atr_{window}'] = atr.average_true_range()

    df['atr_norm'] = df['atr_14'] / df['close']

    # Volume features
    for window in [5, 10, 20]:
        df[f'vol_{window}'] = df['volume'].rolling(window).std()
        df[f'vol_ma_{window}'] = df['volume'].rolling(window).mean()

    # Bollinger Bands
    bb = BollingerBands(df['close'], window=20)
    df['bb_width'] = bb.bollinger_wband()

    # RSI
    for window in [7, 14, 21]:
        rsi = RSIIndicator(df['close'], window=window)
        df[f'rsi_{window}'] = rsi.rsi()

    # MACD
    macd = MACD(df['close'])
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()

    # ROC
    for window in [5, 10]:
        roc = ROCIndicator(df['close'], window=window)
        df[f'roc_{window}'] = roc.roc()

    # OBV
    df['obv'] = (df['volume'] * (~df['close'].diff().le(0) * 2 - 1)).cumsum()
    df['obv_ma'] = df['obv'].rolling(20).mean()
    df['delta_vol_ma'] = df['volume'].rolling(10).mean() - df['volume'].rolling(20).mean()

    return df.dropna()


def train_pytorch_model(model, train_loader, val_X, val_y, epochs=EPOCHS, lr=LEARNING_RATE):
    """Train PyTorch model with error handling"""
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()

    best_val_acc = 0
    best_state = None

    try:
        for epoch in range(epochs):
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch_idx, (X_batch, y_batch) in enumerate(pbar):
                try:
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

                    pbar.set_postfix({'loss': train_loss / (batch_idx + 1), 'acc': 100. * train_correct / train_total})

                    # Save checkpoint every 100 batches
                    if batch_idx % 100 == 0 and batch_idx > 0:
                        torch.cuda.empty_cache()  # Clear CUDA cache

                except RuntimeError as e:
                    print(f"\n[ERROR] Batch {batch_idx} failed: {e}")
                    torch.cuda.empty_cache()
                    continue

            # Validation
            model.eval()
            with torch.no_grad():
                val_X_t = torch.tensor(val_X, dtype=torch.float32).to(DEVICE)
                val_y_t = torch.tensor(val_y, dtype=torch.long).to(DEVICE)
                val_outputs = model(val_X_t)
                _, val_pred = val_outputs.max(1)
                val_acc = accuracy_score(val_y_t.cpu(), val_pred.cpu())

            print(f"Epoch {epoch+1}/{epochs} - Val Acc: {val_acc*100:.2f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict().copy()

        # Load best model
        if best_state is not None:
            model.load_state_dict(best_state)

        return model, best_val_acc

    except Exception as e:
        print(f"\n[FATAL ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise


# ==================== MAIN ====================
if __name__ == "__main__":
    print("="*80)
    print("MOMENTUM LSTM TRAINING - 1-MINUTE BTC DATA")
    print("="*80)

    # Load data
    print("\n[1/4] Loading data...")
    df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} 1-minute bars")

    # Create features
    print("\n[2/4] Creating features...")
    df = create_1min_features(df)
    print(f"Created features, {len(df):,} bars remaining")

    # Create targets
    print("\n[3/4] Creating targets...")
    future_return = df['close'].shift(-5) / df['close'] - 1
    df['target'] = 0  # HOLD
    df.loc[future_return > 0.0005, 'target'] = 1  # BUY
    df.loc[future_return < -0.0005, 'target'] = 2  # SELL
    df = df.dropna()

    # Load winsorized features (from previous training)
    print("\n[4/4] Loading winsorized features...")
    scaler_path = '../models/BTC-USD/lstm_momentum_btc_lean_scaler.joblib'
    if os.path.exists(scaler_path):
        saved_data = joblib.load(scaler_path)
        feature_list = saved_data['features']
        print(f"Using saved features: {len(feature_list)} features")
    else:
        # Use top 20 features by mutual information
        feature_cols = [c for c in df.columns if c not in ['timestamp', 'target']]
        X = df[feature_cols].fillna(0).values
        y = df['target'].values
        mi_scores = mutual_info_classif(X, y, random_state=42)
        top_indices = np.argsort(mi_scores)[::-1][:20]
        feature_list = [feature_cols[i] for i in top_indices]
        print(f"Computed top 20 features")

    # Prepare data
    X = df[feature_list].values
    y = df['target'].values

    scaler_mom = StandardScaler()
    X_scaled = scaler_mom.fit_transform(X)

    # Create sequences
    sequences_mom, targets_mom = [], []
    for i in range(SEQ_LEN, len(X_scaled)):
        sequences_mom.append(X_scaled[i-SEQ_LEN:i])
        targets_mom.append(y[i])

    sequences_mom = np.array(sequences_mom)
    targets_mom = np.array(targets_mom)

    # Train/val split (80/20)
    seq_split = int(len(sequences_mom) * 0.8)
    print(f"\nTrain: {seq_split:,} | Val: {len(sequences_mom) - seq_split:,}")

    train_dataset_mom = SequenceDataset(sequences_mom[:seq_split], targets_mom[:seq_split])
    train_loader = DataLoader(train_dataset_mom, batch_size=BATCH_SIZE, shuffle=True)

    # Train model
    print("\n" + "="*80)
    print("TRAINING MOMENTUM LSTM")
    print("="*80)

    momentum_model = MomentumLSTM_Lean(len(feature_list), HIDDEN_DIM).to(DEVICE)
    momentum_model, mom_acc = train_pytorch_model(
        momentum_model, train_loader,
        sequences_mom[seq_split:], targets_mom[seq_split:]
    )

    print(f"\n[Momentum LSTM] Final Val Accuracy: {mom_acc*100:.2f}%")

    # Save model
    torch.save(momentum_model.state_dict(), '../models/BTC-USD/lstm_momentum_btc_lean.pth')
    joblib.dump({
        'scaler': scaler_mom,
        'features': feature_list,
        'accuracy': mom_acc,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/lstm_momentum_btc_lean_scaler.joblib')

    print(f"\n[SUCCESS] Momentum LSTM saved!")
    print(f"Model: ../models/BTC-USD/lstm_momentum_btc_lean.pth")
    print(f"Scaler: ../models/BTC-USD/lstm_momentum_btc_lean_scaler.joblib")
