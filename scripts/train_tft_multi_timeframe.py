# train_tft_multi_timeframe.py - Train TFT on 15m, 30m, 1h, 2h combined
# Strategy: More training data from intermediate timeframes
# Goal: Learn higher timeframe patterns with sufficient data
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
from sklearn.feature_selection import mutual_info_classif
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# ==================== HYPERPARAMETERS ====================
BATCH_SIZE = 256
SEQ_LEN = 75
HIDDEN_DIM = 64
LEARNING_RATE = 0.0007
EPOCHS = 15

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


class TemporalFusionTransformer_Multi(nn.Module):
    """TFT for multi-timeframe training"""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()

        # LSTM for temporal processing (3 layers for complexity)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=3, batch_first=True, dropout=0.3)

        # Multi-head self-attention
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

        # Use last timestep
        final_hidden = ffn_out[:, -1, :]

        return self.output(final_hidden)


def create_higher_tf_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features for higher timeframes"""
    from ta.momentum import RSIIndicator, ROCIndicator
    from ta.trend import MACD
    from ta.volatility import AverageTrueRange, BollingerBands

    # Price features
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

    # Volume
    df['volume_ma5'] = df['volume'].rolling(5).mean()
    df['volume_ratio'] = df['volume'] / df['volume_ma5']

    # RSI
    df['rsi_14'] = RSIIndicator(df['close'], window=14).rsi()
    df['rsi_28'] = RSIIndicator(df['close'], window=28).rsi()
    df['rsi_50'] = RSIIndicator(df['close'], window=50).rsi()

    # MACD
    macd = MACD(df['close'], window_slow=26, window_fast=12, window_sign=9)
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()

    # Rate of Change
    df['roc_12'] = ROCIndicator(df['close'], window=12).roc()
    df['roc_24'] = ROCIndicator(df['close'], window=24).roc()

    # ATR
    df['atr'] = AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()

    # Bollinger Bands
    bb = BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_high'] = bb.bollinger_hband()
    df['bb_low'] = bb.bollinger_lband()
    df['bb_mid'] = bb.bollinger_mavg()
    df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['bb_mid']
    df['bb_position'] = (df['close'] - df['bb_low']) / (df['bb_high'] - df['bb_low'])

    # Moving averages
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
    """Create sequences"""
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
            torch.save(model.state_dict(), '../models/tft_multi_tf_best.pth')
            print(f"  Best model saved! Val Acc: {val_acc*100:.2f}%")

    return best_val_acc


# ==================== MAIN ====================
if __name__ == "__main__":
    print("="*80)
    print("TFT TRANSFORMER TRAINING - MULTI-TIMEFRAME (15m, 30m, 1h, 2h)")
    print("="*80)

    # Load data from multiple timeframes
    timeframes = {
        '15m': ('../data/raw/BTCUSD_15m.csv', 2),  # predict 30 min ahead
        '30m': ('../data/raw/BTCUSD_30m.csv', 2),  # predict 1 hour ahead
        '1h': ('../data/raw/BTCUSD_1h.csv', 2),    # predict 2 hours ahead
        '2h': ('../data/raw/BTCUSD_2h.csv', 2),    # predict 4 hours ahead
    }

    all_data = []

    for tf_name, (csv_path, forward_bars) in timeframes.items():
        print(f"\n[1/{len(timeframes)}] Loading {tf_name} data...")
        df = pd.read_csv(csv_path, parse_dates=['timestamp'])
        print(f"Loaded {len(df):,} bars")

        # Create features
        df = create_higher_tf_features(df)
        print(f"After features: {len(df):,} bars")

        # Create targets (0.3% threshold for higher TF)
        future_return = df['close'].shift(-forward_bars) / df['close'] - 1
        df['target'] = 0  # HOLD
        df.loc[future_return > 0.003, 'target'] = 1  # BUY
        df.loc[future_return < -0.003, 'target'] = 2  # SELL
        df = df.dropna()

        print(f"Target distribution for {tf_name}:")
        print(f"  HOLD: {(df['target'] == 0).sum()} ({(df['target'] == 0).sum() / len(df) * 100:.1f}%)")
        print(f"  BUY:  {(df['target'] == 1).sum()} ({(df['target'] == 1).sum() / len(df) * 100:.1f}%)")
        print(f"  SELL: {(df['target'] == 2).sum()} ({(df['target'] == 2).sum() / len(df) * 100:.1f}%)")

        all_data.append(df)

    # Combine all timeframes
    print(f"\n[2/4] Combining all timeframes...")
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Combined dataset: {len(combined_df):,} bars")

    print(f"\nCombined target distribution:")
    print(f"  HOLD: {(combined_df['target'] == 0).sum()} ({(combined_df['target'] == 0).sum() / len(combined_df) * 100:.1f}%)")
    print(f"  BUY:  {(combined_df['target'] == 1).sum()} ({(combined_df['target'] == 1).sum() / len(combined_df) * 100:.1f}%)")
    print(f"  SELL: {(combined_df['target'] == 2).sum()} ({(combined_df['target'] == 2).sum() / len(combined_df) * 100:.1f}%)")

    # Select top 20 features
    print("\n[3/4] Selecting top 20 features...")
    feature_cols = [c for c in combined_df.columns if c not in ['timestamp', 'target']]
    X = combined_df[feature_cols].fillna(0).values
    y = combined_df['target'].values

    mi_scores = mutual_info_classif(X, y, random_state=42)
    top_20_idx = np.argsort(mi_scores)[-20:]
    top_20_features = [feature_cols[i] for i in top_20_idx]

    print(f"Top 20 features:")
    for i, feat in enumerate(top_20_features, 1):
        print(f"  {i:2d}. {feat}")

    # Prepare data
    X = combined_df[top_20_features].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Create sequences
    print("\n[4/4] Creating sequences and training...")
    X_seq, y_seq = create_sequences(X, y, SEQ_LEN)
    print(f"Created {len(X_seq):,} sequences")

    # Shuffle for multi-timeframe training
    shuffle_idx = np.random.permutation(len(X_seq))
    X_seq = X_seq[shuffle_idx]
    y_seq = y_seq[shuffle_idx]

    # Train/val split (80/20)
    split_idx = int(len(X_seq) * 0.8)
    train_X, val_X = X_seq[:split_idx], X_seq[split_idx:]
    train_y, val_y = y_seq[:split_idx], y_seq[split_idx:]

    print(f"Train: {len(train_X):,} sequences")
    print(f"Val:   {len(val_X):,} sequences")

    # Initialize model
    model = TemporalFusionTransformer_Multi(input_dim=20, hidden_dim=HIDDEN_DIM).to(DEVICE)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    print("\nStarting training...")
    best_val_acc = train_model(model, train_X, train_y, val_X, val_y, EPOCHS)

    # Save final model and artifacts
    torch.save(model.state_dict(), '../models/tft_multi_tf_final.pth')
    joblib.dump(scaler, '../models/tft_multi_tf_scaler.pkl')
    joblib.dump(top_20_features, '../models/tft_multi_tf_features.pkl')

    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"Training data: {len(train_X):,} sequences from 4 timeframes")
    print(f"Models saved:")
    print(f"  - models/tft_multi_tf_best.pth")
    print(f"  - models/tft_multi_tf_final.pth")
    print(f"  - models/tft_multi_tf_scaler.pkl")
    print(f"  - models/tft_multi_tf_features.pkl")
    print(f"{'='*80}")
