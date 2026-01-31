# test_retrained_tft.py - Test RETRAINED 4hr TFT model on 4hr, 6hr, 8hr
# Compare performance of model trained on 4hr data vs original 1m data
import os
import sys
import pandas as pd
import numpy as np
import torch
import joblib
import warnings

warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from scripts.train_tft_4h import TemporalFusionTransformer_4H, create_4h_features

print("="*80)
print("TESTING RETRAINED 4HR TFT MODEL")
print("="*80)

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n[DEVICE] Using {DEVICE}")

# Load retrained 4hr model
print("\n[1/4] Loading retrained 4hr TFT model...")
model = TemporalFusionTransformer_4H(input_dim=20, hidden_dim=64).to(DEVICE)
model.load_state_dict(torch.load('../models/tft_4h_best.pth'))
model.eval()

scaler = joblib.load('../models/tft_4h_scaler.pkl')
features = joblib.load('../models/tft_4h_features.pkl')

print(f"Loaded model with {sum(p.numel() for p in model.parameters()):,} parameters")
print(f"Features: {features}")

# Timeframes to test
timeframes = {
    '4h': '../data/raw/BTCUSD_4h.csv',
    '6h': '../data/raw/BTCUSD_6h.csv',
    '8h': '../data/raw/BTCUSD_8h.csv'
}

# Thresholds to test
configs = [
    {'threshold': 0.15, 'name': 'T0.15'},
    {'threshold': 0.20, 'name': 'T0.20'},
    {'threshold': 0.25, 'name': 'T0.25'},
    {'threshold': 0.30, 'name': 'T0.30'},
]

print(f"\n[2/4] Testing {len(timeframes)} timeframes × {len(configs)} thresholds = {len(timeframes)*len(configs)} combinations\n")

all_results = []

def predict_with_model(data_window):
    """Make prediction with retrained TFT model"""
    if len(data_window) < 75:
        return 0, np.array([1.0, 0.0, 0.0])  # HOLD

    seq = data_window[-75:]  # Last 75 bars
    seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(seq_tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        pred = np.argmax(probs)

    return pred, probs


for tf_name, csv_path in timeframes.items():
    print(f"\n{'='*80}")
    print(f"TIMEFRAME: {tf_name}")
    print(f"{'='*80}")

    # Load data
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = create_4h_features(df)
    df = df.dropna().reset_index(drop=True)

    # Prepare features
    X = df[features].values
    X_scaled = scaler.transform(X)

    test_df = df

    print(f"Testing {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})")

    for config in configs:
        print(f"\n  Config: {config['name']}")

        # Run backtest
        trades = []
        position = None
        equity = 100000
        data_window = []

        # Warmup
        warmup_bars = min(75, len(test_df) - 100)
        for i in range(warmup_bars):
            data_window.append(X_scaled[i])

        # Trade
        for i in range(warmup_bars, len(test_df)):
            bar = test_df.iloc[i]
            data_window.append(X_scaled[i])

            pred, probs = predict_with_model(np.array(data_window))
            price = bar['close']

            # Signal strength
            if pred == 1:
                signal_strength = probs[1] - probs[0]
            elif pred == 2:
                signal_strength = probs[2] - probs[0]
            else:
                signal_strength = 0.0

            # Position management
            if position is None:
                if pred == 1 and signal_strength >= config['threshold']:
                    position = {'type': 'LONG', 'entry': price, 'entry_time': bar['timestamp']}
                elif pred == 2 and signal_strength >= config['threshold']:
                    position = {'type': 'SHORT', 'entry': price, 'entry_time': bar['timestamp']}
            else:
                exit_signal = (position['type'] == 'LONG' and pred == 2 and signal_strength >= config['threshold']) or \
                             (position['type'] == 'SHORT' and pred == 1 and signal_strength >= config['threshold'])

                if exit_signal:
                    pnl = (price - position['entry']) if position['type'] == 'LONG' else (position['entry'] - price)
                    commission = equity * 0.0006
                    pnl_net = pnl - commission
                    equity += pnl_net

                    # Calculate duration in hours
                    duration_hours = (bar['timestamp'] - position['entry_time']).total_seconds() / 3600

                    trades.append({
                        'pnl': pnl_net,
                        'duration_hours': duration_hours
                    })
                    position = None

        # Calculate metrics
        if len(trades) > 0:
            trades_df = pd.DataFrame(trades)
            total_trades = len(trades_df)
            winning = (trades_df['pnl'] > 0).sum()
            win_rate = winning / total_trades

            avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning > 0 else 0
            avg_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].mean()) if (total_trades - winning) > 0 else 1
            rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

            avg_duration = trades_df['duration_hours'].mean()

            total_pnl = trades_df['pnl'].sum()
            gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if winning > 0 else 0
            gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if (total_trades - winning) > 0 else 1
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

            result_return = (equity - 100000) / 100000

            all_results.append({
                'timeframe': tf_name,
                'threshold': config['threshold'],
                'trades': total_trades,
                'win_rate': win_rate,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'rr_ratio': rr_ratio,
                'avg_duration_hrs': avg_duration,
                'return_pct': result_return * 100,
                'profit_factor': profit_factor
            })

            print(f"    {total_trades} trades | {win_rate*100:.1f}% WR | {rr_ratio:.2f}:1 RR | {result_return*100:+.2f}% | PF: {profit_factor:.2f} | Avg: {avg_duration:.1f}hrs")
        else:
            print(f"    No trades (threshold too high)")
            all_results.append({
                'timeframe': tf_name,
                'threshold': config['threshold'],
                'trades': 0,
                'win_rate': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'rr_ratio': 0,
                'avg_duration_hrs': 0,
                'return_pct': 0,
                'profit_factor': 0
            })

# Display results
print(f"\n{'='*80}")
print("RETRAINED 4HR TFT RESULTS")
print(f"{'='*80}")

results_df = pd.DataFrame(all_results)
results_df = results_df[results_df['trades'] > 0]  # Filter out no-trade configs
results_df = results_df.sort_values('return_pct', ascending=False)

print(f"\n{'TF':<6} {'Thr':<6} {'Trades':<8} {'Win%':<8} {'RR':<8} {'AvgDur':<10} {'Return':<10} {'PF':<6}")
print(f"{'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*6}")

for _, row in results_df.iterrows():
    dur_str = f"{row['avg_duration_hrs']:.1f}h"
    print(f"{row['timeframe']:<6} {row['threshold']:<6.2f} {row['trades']:<8} {row['win_rate']*100:<7.1f}% {row['rr_ratio']:<7.2f} {dur_str:<10} {row['return_pct']:>+8.2f}% {row['profit_factor']:<6.2f}")

# Best result
if len(results_df) > 0:
    best = results_df.iloc[0]
    print(f"\n{'='*80}")
    print(f"BEST CONFIGURATION (RETRAINED MODEL)")
    print(f"{'='*80}")
    print(f"  Timeframe: {best['timeframe']}")
    print(f"  Threshold: {best['threshold']}")
    print(f"  Trades: {best['trades']}")
    print(f"  Win Rate: {best['win_rate']*100:.1f}%")
    print(f"  Avg Win: ${best['avg_win']:,.2f}")
    print(f"  Avg Loss: ${best['avg_loss']:,.2f}")
    print(f"  RR Ratio: {best['rr_ratio']:.2f}:1")
    print(f"  Avg Trade Duration: {best['avg_duration_hrs']:.1f} hours")
    print(f"  Return: {best['return_pct']:+.2f}%")
    print(f"  Profit Factor: {best['profit_factor']:.2f}")

    # Goal analysis
    print(f"\n{'='*80}")
    print(f"GOAL PROGRESS")
    print(f"{'='*80}")

    win_status = "ACHIEVED" if best['win_rate'] >= 0.70 else f"MISSING BY {(0.70 - best['win_rate'])*100:.1f}%"
    rr_status = "ACHIEVED" if best['rr_ratio'] >= 1.5 else f"MISSING (at {best['rr_ratio']:.2f}:1)"
    profit_status = "PROFITABLE" if best['return_pct'] > 0 else "LOSING"

    print(f"  Win Rate 70%: {best['win_rate']*100:.1f}% | {win_status}")
    print(f"  RR 1.5:1: {best['rr_ratio']:.2f}:1 | {rr_status}")
    print(f"  Profitable: {best['return_pct']:+.2f}% | {profit_status}")

    # Check if BOTH goals achieved
    if best['win_rate'] >= 0.70 and best['rr_ratio'] >= 1.5:
        print(f"\n{'='*80}")
        print(f"GOALS ACHIEVED! BOTH 70% WIN RATE AND 1.5:1 RR!")
        print(f"{'='*80}")
    elif best['win_rate'] >= 0.70:
        print(f"\n  Win rate goal achieved! Need to improve RR to 1.5:1")
    elif best['rr_ratio'] >= 1.5:
        print(f"\n  RR goal achieved! Need to improve win rate to 70%")

    # Comparison with original TFT
    print(f"\n{'='*80}")
    print(f"COMPARISON: RETRAINED vs ORIGINAL TFT (4hr @ 0.25)")
    print(f"{'='*80}")
    print(f"{'Metric':<20} {'Original':<15} {'Retrained':<15} {'Change'}")
    print(f"{'-'*20} {'-'*15} {'-'*15} {'-'*15}")

    # Find 4hr @ 0.25 result
    retrained_4h_25 = results_df[(results_df['timeframe'] == '4h') & (results_df['threshold'] == 0.25)]
    if len(retrained_4h_25) > 0:
        r = retrained_4h_25.iloc[0]
        original_wr = 50.8
        original_rr = 1.50
        original_return = 39.59

        wr_change = r['win_rate']*100 - original_wr
        rr_change = r['rr_ratio'] - original_rr
        return_change = r['return_pct'] - original_return

        print(f"{'Win Rate':<20} {original_wr:.1f}%{'':<9} {r['win_rate']*100:.1f}%{'':<9} {wr_change:+.1f}%")
        print(f"{'RR Ratio':<20} {original_rr:.2f}:1{'':<10} {r['rr_ratio']:.2f}:1{'':<10} {rr_change:+.2f}")
        print(f"{'Return':<20} +{original_return:.2f}%{'':<8} {r['return_pct']:+.2f}%{'':<8} {return_change:+.2f}%")

print(f"\n{'='*80}")
print("TEST COMPLETE")
print(f"{'='*80}")
