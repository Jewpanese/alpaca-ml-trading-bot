# test_temporal_only.py - Test TEMPORAL models only (TFT + LSTMs, NO TREES)
# Hypothesis: Tree models fail on longer timeframes, temporal models capture trends better
# Test on 1hr and 4hr timeframes with different weight configurations

import os
import sys
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor
from scripts.train_lstm_monthly import create_1min_features

print("="*80, flush=True)
print("TEMPORAL MODELS ONLY - TFT + LSTM (NO TREES)", flush=True)
print("="*80, flush=True)

# Test configurations
timeframes = {
    '1h': '../data/raw/BTCUSD_1h.csv',
    '4h': '../data/raw/BTCUSD_4h.csv'
}

# Temporal-only weight configurations
weight_configs = [
    {
        'name': 'Momentum-Heavy',
        'weights': {'momentum_lstm': 0.50, 'volatility_lstm': 0.20, 'tft': 0.30, 'lightgbm': 0.0, 'xgboost': 0.0},
        'threshold': 0.15
    },
    {
        'name': 'TFT-Heavy',
        'weights': {'momentum_lstm': 0.25, 'volatility_lstm': 0.15, 'tft': 0.60, 'lightgbm': 0.0, 'xgboost': 0.0},
        'threshold': 0.15
    },
    {
        'name': 'Balanced Temporal',
        'weights': {'momentum_lstm': 0.33, 'volatility_lstm': 0.33, 'tft': 0.34, 'lightgbm': 0.0, 'xgboost': 0.0},
        'threshold': 0.15
    },
    {
        'name': 'Low Threshold',
        'weights': {'momentum_lstm': 0.40, 'volatility_lstm': 0.20, 'tft': 0.40, 'lightgbm': 0.0, 'xgboost': 0.0},
        'threshold': 0.10
    }
]

all_results = []

for tf_name, csv_path in timeframes.items():
    print(f"\n{'='*80}", flush=True)
    print(f"TIMEFRAME: {tf_name}", flush=True)
    print(f"{'='*80}", flush=True)

    # Load data
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = create_1min_features(df)
    df = df.dropna().reset_index(drop=True)

    # Use last 2,000 bars (enough history for higher TFs)
    if len(df) > 2000:
        test_df = df.tail(2000).reset_index(drop=True)
    else:
        test_df = df

    print(f"Testing {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})", flush=True)

    for config in weight_configs:
        print(f"\n{'-'*80}", flush=True)
        print(f"Config: {config['name']} | Threshold: {config['threshold']}", flush=True)
        print(f"Weights: {config['weights']}", flush=True)

        # Initialize ensemble
        ensemble = EnsemblePredictor()
        ensemble.update_weights(config['weights'])

        # Run backtest
        trades = []
        position = None
        equity = 100000

        # Warmup
        warmup_bars = min(75, len(test_df) - 100)
        for i in range(warmup_bars):
            ensemble.add_bar(test_df.iloc[i])

        # Trade
        for i in range(warmup_bars, len(test_df)):
            bar = test_df.iloc[i]
            ensemble.add_bar(bar)

            pred, probs, individual = ensemble.predict()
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

                    trades.append({'pnl': pnl_net})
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

            total_pnl = trades_df['pnl'].sum()
            gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum() if winning > 0 else 0
            gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum()) if (total_trades - winning) > 0 else 1
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

            result_return = (equity - 100000) / 100000

            all_results.append({
                'timeframe': tf_name,
                'config': config['name'],
                'threshold': config['threshold'],
                'trades': total_trades,
                'win_rate': win_rate,
                'rr_ratio': rr_ratio,
                'return_pct': result_return * 100,
                'profit_factor': profit_factor
            })

            print(f"  Trades: {total_trades} | Win Rate: {win_rate*100:.1f}% | RR: {rr_ratio:.2f}:1 | Return: {result_return*100:+.2f}% | PF: {profit_factor:.2f}", flush=True)
        else:
            print(f"  No trades", flush=True)
            all_results.append({
                'timeframe': tf_name,
                'config': config['name'],
                'threshold': config['threshold'],
                'trades': 0,
                'win_rate': 0,
                'rr_ratio': 0,
                'return_pct': 0,
                'profit_factor': 0
            })

# Display results
print(f"\n{'='*80}", flush=True)
print("TEMPORAL-ONLY RESULTS SUMMARY", flush=True)
print(f"{'='*80}", flush=True)

results_df = pd.DataFrame(all_results)
results_df = results_df.sort_values('return_pct', ascending=False)

print(f"\n{'TF':<6} {'Config':<20} {'Thr':<6} {'Trades':<8} {'Win%':<8} {'RR':<8} {'Return':<10} {'PF':<6}", flush=True)
print(f"{'-'*6} {'-'*20} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*6}", flush=True)

for _, row in results_df.iterrows():
    if row['trades'] > 0:
        print(f"{row['timeframe']:<6} {row['config']:<20} {row['threshold']:<6.2f} {row['trades']:<8} {row['win_rate']*100:<7.1f}% {row['rr_ratio']:<7.2f} {row['return_pct']:>+8.2f}% {row['profit_factor']:<6.2f}", flush=True)

# Best result
if len(results_df[results_df['trades'] > 0]) > 0:
    best = results_df[results_df['trades'] > 0].iloc[0]
    print(f"\n{'='*80}", flush=True)
    print(f"BEST TEMPORAL-ONLY CONFIGURATION", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Timeframe: {best['timeframe']}", flush=True)
    print(f"  Config: {best['config']}", flush=True)
    print(f"  Threshold: {best['threshold']}", flush=True)
    print(f"  Trades: {best['trades']}", flush=True)
    print(f"  Win Rate: {best['win_rate']*100:.1f}%", flush=True)
    print(f"  RR Ratio: {best['rr_ratio']:.2f}:1", flush=True)
    print(f"  Return: {best['return_pct']:+.2f}%", flush=True)
    print(f"  Profit Factor: {best['profit_factor']:.2f}", flush=True)

print(f"\n{'='*80}", flush=True)
