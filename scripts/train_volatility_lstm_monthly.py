# train_volatility_lstm_monthly.py - Train Volatility LSTM on MONTHLY batches
# Solves CUDA memory issues by processing data month-by-month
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
BATCH_SIZE = 256
SEQ_LEN = 75
HIDDEN_DIM = 64
LEARNING_RATE = 0.001
EPOCHS = 10  # 10 epochs per month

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


def validate_in_batches(model, val_X, val_y, batch_size=2048):
    """Validate model in batches to avoid OOM errors"""
    model.eval()
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(val_X), batch_size):
            batch_X = val_X[i:i+batch_size]
            batch_X_t = torch.tensor(batch_X, dtype=torch.float32).to(DEVICE)
            batch_outputs = model(batch_X_t)
            _, batch_pred = batch_outputs.max(1)
            all_preds.extend(batch_pred.cpu().numpy())

            # Clear cache after each batch
            del batch_X_t, batch_outputs, batch_pred
            torch.cuda.empty_cache()

    return accuracy_score(val_y, all_preds)


def train_on_month(model, optimizer, criterion, scaler, train_loader, val_X, val_y, month_name, epochs=10):
    """Train model on one month of data"""
    print(f"\n{'='*80}")
    print(f"TRAINING ON {month_name}")
    print(f"Train batches: {len(train_loader)} | Val samples: {len(val_y):,}")
    print('='*80)

    best_val_acc = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (X_batch, y_batch) in enumerate(pbar):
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

            pbar.set_postfix({
                'loss': train_loss / (batch_idx + 1),
                'acc': 100. * train_correct / train_total
            })

            # Clear cache periodically
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()

        # Validation (in batches to avoid OOM)
        val_acc = validate_in_batches(model, val_X, val_y, batch_size=2048)

        print(f"Epoch {epoch+1}/{epochs} - Train Acc: {100.*train_correct/train_total:.2f}% | Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc

    return best_val_acc


# ==================== MAIN ====================
if __name__ == "__main__":
    print("="*80)
    print("VOLATILITY LSTM TRAINING - MONTHLY BATCHES (1-MINUTE BTC DATA)")
    print("="*80)

    # Load data
    print("\n[1/5] Loading data...")
    df = pd.read_csv('../data/raw/BTCUSD_1m.csv', parse_dates=['timestamp'])
    print(f"Loaded {len(df):,} 1-minute bars")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Create features
    print("\n[2/5] Creating features...")
    df = create_1min_features(df)
    print(f"Created features, {len(df):,} bars remaining")

    # Create targets
    print("\n[3/5] Creating targets...")
    future_return = df['close'].shift(-5) / df['close'] - 1
    df['target'] = 0  # HOLD
    df.loc[future_return > 0.0005, 'target'] = 1  # BUY
    df.loc[future_return < -0.0005, 'target'] = 2  # SELL
    df = df.dropna()

    # Select VOLATILITY-focused features (prioritize ATR, vol, bb_width)
    print("\n[4/5] Selecting volatility-focused features...")
    feature_cols = [c for c in df.columns if c not in ['timestamp', 'target']]

    # Prioritize volatility features
    volatility_keywords = ['vol', 'atr', 'bb_width', 'range']
    volatility_features = [f for f in feature_cols if any(kw in f.lower() for kw in volatility_keywords)]

    # Get remaining features and compute MI scores
    X = df[feature_cols].fillna(0).values
    y = df['target'].values
    mi_scores = mutual_info_classif(X, y, random_state=42)

    # Create feature importance mapping
    feature_importance = dict(zip(feature_cols, mi_scores))

    # Sort volatility features by MI score and take top ones
    vol_features_sorted = sorted(volatility_features, key=lambda f: feature_importance[f], reverse=True)

    # Take top 12 volatility features (as per original design)
    feature_list = vol_features_sorted[:12]

    # If we need more features, add highest MI non-volatility features
    if len(feature_list) < 12:
        remaining = [f for f in feature_cols if f not in feature_list]
        remaining_sorted = sorted(remaining, key=lambda f: feature_importance[f], reverse=True)
        feature_list.extend(remaining_sorted[:12-len(feature_list)])

    print(f"Selected {len(feature_list)} volatility-focused features:")
    for f in feature_list:
        print(f"  - {f} (MI: {feature_importance[f]:.4f})")

    # Add month column
    df['month'] = df['timestamp'].dt.to_period('M')
    months = df['month'].unique()
    print(f"\n[5/5] Found {len(months)} months of data")
    print(f"Months: {[str(m) for m in months]}")

    # Initialize model
    print("\n" + "="*80)
    print("INITIALIZING VOLATILITY LSTM MODEL")
    print("="*80)

    model = VolatilityLSTM_Lean(len(feature_list), HIDDEN_DIM).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()

    # Global scaler (fit on first month, use for all)
    global_scaler = StandardScaler()
    first_month_data = df[df['month'] == months[0]]
    global_scaler.fit(first_month_data[feature_list].values)

    monthly_results = []

    # Train on each month
    print("\n" + "="*80)
    print("MONTHLY TRAINING")
    print("="*80)

    for month_idx, month in enumerate(months):
        month_data = df[df['month'] == month].copy()

        # Skip if too small
        if len(month_data) < 1000:
            print(f"\n[SKIP] {month}: Only {len(month_data)} samples")
            continue

        # Prepare data for this month
        X_month = global_scaler.transform(month_data[feature_list].values)
        y_month = month_data['target'].values

        # Create sequences
        sequences, targets = [], []
        for i in range(SEQ_LEN, len(X_month)):
            sequences.append(X_month[i-SEQ_LEN:i])
            targets.append(y_month[i])

        sequences = np.array(sequences)
        targets = np.array(targets)

        if len(sequences) < 100:
            print(f"\n[SKIP] {month}: Only {len(sequences)} sequences after windowing")
            continue

        # 80/20 split within month
        split_idx = int(len(sequences) * 0.8)
        train_seq = sequences[:split_idx]
        train_tgt = targets[:split_idx]
        val_seq = sequences[split_idx:]
        val_tgt = targets[split_idx:]

        # Create dataset and loader
        train_dataset = SequenceDataset(train_seq, train_tgt)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        # Train on this month
        month_val_acc = train_on_month(
            model, optimizer, criterion, scaler,
            train_loader, val_seq, val_tgt,
            str(month), epochs=EPOCHS
        )

        monthly_results.append({
            'month': str(month),
            'train_samples': len(train_seq),
            'val_samples': len(val_seq),
            'val_accuracy': month_val_acc
        })

        print(f"\n[{month}] Best Val Accuracy: {month_val_acc*100:.2f}%")

        # Clear memory between months
        torch.cuda.empty_cache()

    # Print summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    for result in monthly_results:
        print(f"{result['month']}: {result['val_accuracy']*100:.2f}% "
              f"(Train: {result['train_samples']:,}, Val: {result['val_samples']:,})")

    avg_acc = np.mean([r['val_accuracy'] for r in monthly_results])
    print(f"\nAverage Monthly Accuracy: {avg_acc*100:.2f}%")

    # Save final model
    print("\n" + "="*80)
    print("SAVING MODEL")
    print("="*80)

    torch.save(model.state_dict(), '../models/BTC-USD/lstm_volatility_btc_lean.pth')
    joblib.dump({
        'scaler': global_scaler,
        'features': feature_list,
        'accuracy': avg_acc,
        'monthly_results': monthly_results,
        'trained_date': datetime.now().isoformat()
    }, '../models/BTC-USD/lstm_volatility_btc_lean_scaler.joblib')

    print(f"\n[SUCCESS] Volatility LSTM saved!")
    print(f"Model: ../models/BTC-USD/lstm_volatility_btc_lean.pth")
    print(f"Scaler: ../models/BTC-USD/lstm_volatility_btc_lean_scaler.joblib")
    print(f"Final Average Accuracy: {avg_acc*100:.2f}%")
