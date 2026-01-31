# train_tft_4h.py - Train TFT Transformer on 4-HOUR data
# Optimized for 4hr timeframe to improve win rate and RR ratio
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
BATCH_SIZE = 128  # Smaller batch for 4hr data
SEQ_LEN = 75
HIDDEN_DIM = 64
LEARNING_RATE = 0.0005  # Lower LR for higher timeframe
EPOCHS = 20  # More epochs for less data

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[DEVICE] Using {DEVICE}")
if torch.cuda.is_available():
    print(f"[GPU] {torch.cuda.get_device_name(0)}")
    print(f"[GPU Memory] {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ==================== MODELS ====================
class SequenceDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class TemporalFusionTransformer_4H(nn.Module):
    """TFT optimized for 4-hour timeframe"""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()

        # LSTM for temporal processing
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=3, batch_first=True, dropout=0.3)

        # Self-attention mechanism (more heads for better pattern recognition)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=0.3, batch_first=True)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim * 4, hidden_dim)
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


def create_4h_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features optimized for 4-hour data"""
    from ta.momentum import RSIIndicator, ROCIndicator
    from ta.trend import MACD
    from ta.volatility import AverageTrueRange, BollingerBands

    # Price features
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

    # Volume
    df['volume_ma5'] = df['volume'].rolling(5).mean()
    df['volume_ratio'] = df['volume'] / df['volume_ma5']

    # RSI at multiple periods (4hr specific)
    df['rsi_14'] = RSIIndicator(df['close'], window=14).rsi()
    df['rsi_28'] = RSIIndicator(df['close'], window=28).rsi()
    df['rsi_50'] = RSIIndicator(df['close'], window=50).rsi()

    # MACD (adjusted for 4hr)
    macd = MACD(df['close'], window_slow=26, window_fast=12, window_sign=9)
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()

    # Rate of Change (4hr specific)
    df['roc_12'] = ROCIndicator(df['close'], window=12).roc()
    df['roc_24'] = ROCIndicator(df['close'], window=24).roc()

    # ATR (volatility)
    df['atr'] = AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()

    # Bollinger Bands
    bb = BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_high'] = bb.bollinger_hband()
    df['bb_low'] = bb.bollinger_lband()
    df['bb_mid'] = bb.bollinger_mavg()
    df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['bb_mid']

    # Price position in BB
    df['bb_position'] = (df['close'] - df['bb_low']) / (df['bb_high'] - df['bb_low'])

    # Moving averages (4hr specific)
    df['sma_10'] = df['close'].rolling(10).mean()
    df['sma_20'] = df['close'].rolling(20).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    df['ema_12'] = df['close'].ewm(span=12).mean()
    df['ema_26'] = df['close'].ewm(span=26).mean()

    # Price vs MAs
    df['price_sma10'] = df['close'] / df['sma_10'] - 1
    df['price_sma20'] = df['close'] / df['sma_20'] - 1
    df['price_sma50'] = df['close'] / df['sma_50'] - 1

    # Trend strength
    df['trend_strength'] = (df['sma_10'] - df['sma_50']) / df['sma_50']

    return df.dropna()


def create_sequences(data, targets, seq_len):
    """Create sequences for TFT"""
    sequences = []
    seq_targets = []

    for i in range(len(data) - seq_len):
        seq = data[i:i + seq_len]
        target = targets[i + seq_len]
        sequences.append(seq)
        seq_targets.append(target)

    return np.array(sequences), np.array(seq_targets)


def validate_model(model, val_X, val_y):
    """Validate model"""
    model.eval()
    val_dataset = SequenceDataset(val_X, val_y)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)

    correct = 0
    total = 0

    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            outputs = model(batch_X)
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()

    return correct / total


def train_model(model, train_X, train_y, val_X, val_y, epochs):
    """Train TFT model"""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler()

    # Create dataloaders
    train_dataset = SequenceDataset(train_X, train_y)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (batch_X, batch_y) in enumerate(pbar):
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            with autocast():
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += batch_y.size(0)
            train_correct += predicted.eq(batch_y).sum().item()

            pbar.set_postfix({
                'loss': train_loss / (batch_idx + 1),
                'acc': 100. * train_correct / train_total
            })

        scheduler.step()

        # Validation
        val_acc = validate_model(model, val_X, val_y)

        print(f"Epoch {epoch+1}/{epochs} - Train Acc: {100.*train_correct/train_total:.2f}% | Val Acc: {val_acc*100:.2f}% | LR: {scheduler.get_last_lr()[0]:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), '../models/tft_4h_best.pth')
            print(f"  Best model saved! Val Acc: {val_acc*100:.2f}%")

    return best_val_acc


# ==================== MAIN ====================
if __name__ == "__main__":
    print("="*80)
    print("TFT TRANSFORMER TRAINING - 4-HOUR BTC DATA")
    print("="*80)

    # Load data
    print("\n[1/5] Loading 4hr data...")
    df = pd.read_csv('../data/raw/BTCUSD_4h.csv', parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} 4-hour bars")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Create features
    print("\n[2/5] Creating 4hr features...")
    df = create_4h_features(df)
    print(f"Created features, {len(df):,} bars remaining")

    # Create targets (4hr: predict 3 bars ahead = 12 hours)
    print("\n[3/5] Creating targets (12hr forward)...")
    future_return = df['close'].shift(-3) / df['close'] - 1
    df['target'] = 0  # HOLD
    df.loc[future_return > 0.005, 'target'] = 1  # BUY (0.5% threshold)
    df.loc[future_return < -0.005, 'target'] = 2  # SELL (0.5% threshold)
    df = df.dropna()

    print(f"Target distribution:")
    print(f"  HOLD: {(df['target'] == 0).sum()} ({(df['target'] == 0).sum() / len(df) * 100:.1f}%)")
    print(f"  BUY:  {(df['target'] == 1).sum()} ({(df['target'] == 1).sum() / len(df) * 100:.1f}%)")
    print(f"  SELL: {(df['target'] == 2).sum()} ({(df['target'] == 2).sum() / len(df) * 100:.1f}%)")

    # Get top 20 features by mutual information
    print("\n[4/5] Selecting top 20 features...")
    feature_cols = [c for c in df.columns if c not in ['timestamp', 'target']]
    X = df[feature_cols].fillna(0).values
    y = df['target'].values

    mi_scores = mutual_info_classif(X, y, random_state=42)
    top_20_idx = np.argsort(mi_scores)[-20:]
    top_20_features = [feature_cols[i] for i in top_20_idx]

    print(f"Top 20 features selected:")
    for i, feat in enumerate(top_20_features, 1):
        print(f"  {i:2d}. {feat}")

    # Prepare data
    X = df[top_20_features].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Create sequences
    print("\n[5/5] Creating sequences and training...")
    X_seq, y_seq = create_sequences(X, y, SEQ_LEN)
    print(f"Created {len(X_seq):,} sequences")

    # Train/val split (80/20)
    split_idx = int(len(X_seq) * 0.8)
    train_X, val_X = X_seq[:split_idx], X_seq[split_idx:]
    train_y, val_y = y_seq[:split_idx], y_seq[split_idx:]

    print(f"Train: {len(train_X):,} sequences")
    print(f"Val:   {len(val_X):,} sequences")

    # Initialize model
    model = TemporalFusionTransformer_4H(input_dim=20, hidden_dim=HIDDEN_DIM).to(DEVICE)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    print("\nStarting training...")
    best_val_acc = train_model(model, train_X, train_y, val_X, val_y, EPOCHS)

    # Save final model and scaler
    torch.save(model.state_dict(), '../models/tft_4h_final.pth')
    joblib.dump(scaler, '../models/tft_4h_scaler.pkl')
    joblib.dump(top_20_features, '../models/tft_4h_features.pkl')

    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"Models saved:")
    print(f"  - models/tft_4h_best.pth")
    print(f"  - models/tft_4h_final.pth")
    print(f"  - models/tft_4h_scaler.pkl")
    print(f"  - models/tft_4h_features.pkl")
    print(f"{'='*80}")
