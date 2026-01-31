# backtest_ensemble.py - BACKTEST 5-MODEL ENSEMBLE
# Simulates live trading on historical data to validate models
# Ports TopstepX backtesting methodology

import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
from datetime import datetime
from typing import Dict, List
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from risk_management import ATRRiskManager
from feature_engineering import create_all_features, aggregate_to_5min
from train_ensemble import (
    MicrostructureCNNLSTM_Lean,
    VolatilityLSTM_Lean,
    TemporalFusionTransformer_Lean
)

# GPU setup
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[DEVICE] Using {DEVICE}")


class EnsembleBacktester:
    """
    Backtest 5-model ensemble on historical data

    Features:
    - Realistic order execution (slippage, fees)
    - ATR-based risk management
    - Session-aware trading
    - Detailed trade logging
    - Performance metrics (P&L, win rate, Sharpe, drawdown)
    """

    # Model weights (TopstepX proven)
    MODEL_WEIGHTS = {
        'xgboost': 0.20,
        'lightgbm': 0.20,
        'momentum_lstm': 0.25,
        'volatility_lstm': 0.10,
        'tft': 0.25
    }

    # Trading parameters
    FEE_RATE = 0.0005  # 0.05% per side (0.1% round-trip)
    SLIPPAGE_BPS = 2  # 2 basis points slippage
    SEQ_LEN = 120  # Sequence length for LSTM/TFT

    def __init__(self, model_dir: str, test_split: float = 0.2):
        """
        Initialize backtester

        Args:
            model_dir: Directory containing trained models
            test_split: Fraction of data to use for testing (default: 20%)
        """
        self.model_dir = model_dir
        self.test_split = test_split

        # Load models
        self._load_models()

        # Initialize risk manager
        self.risk_manager = ATRRiskManager(tick_value=1.0)

        # State
        self.trades = []
        self.equity_curve = []
        self.position = None

    def _load_models(self):
        """Load all 5 trained models"""
        print("[MODELS] Loading ensemble models...")

        # Load XGBoost
        xgb_data = joblib.load(f'{self.model_dir}/xgboost_btc_lean.joblib')
        self.xgb_model = xgb_data['model']
        self.xgb_features = xgb_data['features']
        print(f"[XGBoost] Loaded ({len(self.xgb_features)} features)")

        # Load LightGBM
        lgb_data = joblib.load(f'{self.model_dir}/lightgbm_btc_lean.joblib')
        self.lgb_model = lgb_data['model']
        self.lgb_features = lgb_data['features']
        print(f"[LightGBM] Loaded ({len(self.lgb_features)} features)")

        # Load Momentum LSTM
        mom_data = joblib.load(f'{self.model_dir}/lstm_momentum_btc_lean_scaler.joblib')
        self.mom_scaler = mom_data['scaler']
        self.mom_features = mom_data['features']
        self.mom_model = MicrostructureCNNLSTM_Lean(len(self.mom_features), 128).to(DEVICE)
        self.mom_model.load_state_dict(torch.load(f'{self.model_dir}/lstm_momentum_btc_lean.pth', map_location=DEVICE))
        self.mom_model.eval()
        print(f"[Momentum LSTM] Loaded ({len(self.mom_features)} features)")

        # Load Volatility LSTM
        vol_data = joblib.load(f'{self.model_dir}/lstm_volatility_btc_lean_scaler.joblib')
        self.vol_scaler = vol_data['scaler']
        self.vol_features = vol_data['features']
        self.vol_model = VolatilityLSTM_Lean(len(self.vol_features), 128).to(DEVICE)
        self.vol_model.load_state_dict(torch.load(f'{self.model_dir}/lstm_volatility_btc_lean.pth', map_location=DEVICE))
        self.vol_model.eval()
        print(f"[Volatility LSTM] Loaded ({len(self.vol_features)} features)")

        # Load TFT
        tft_data = joblib.load(f'{self.model_dir}/tft_btc_lean_scaler.joblib')
        self.tft_scaler = tft_data['scaler']
        self.tft_features = tft_data['features']
        self.tft_model = TemporalFusionTransformer_Lean(len(self.tft_features), 128).to(DEVICE)
        self.tft_model.load_state_dict(torch.load(f'{self.model_dir}/tft_btc_lean.pth', map_location=DEVICE))
        self.tft_model.eval()
        print(f"[TFT] Loaded ({len(self.tft_features)} features)")

        print("[MODELS] All models loaded successfully")

    def generate_ensemble_signal(self, features_df: pd.DataFrame, index: int) -> Dict:
        """
        Generate trading signal from ensemble

        Args:
            features_df: DataFrame with features
            index: Current bar index

        Returns:
            Dict with signal, confidence, probabilities
        """
        # Need enough history for sequences
        if index < self.SEQ_LEN:
            return {'signal': 0, 'confidence': 0.0}

        # Prepare data for tree models (current bar only)
        X_xgb = features_df.iloc[index:index+1][self.xgb_features].values
        X_lgb = features_df.iloc[index:index+1][self.lgb_features].values

        # Get tree model predictions
        xgb_probs = self.xgb_model.predict_proba(X_xgb)[0]
        lgb_probs = self.lgb_model.predict_proba(X_lgb)[0]

        # Prepare sequences for deep learning (last SEQ_LEN bars)
        start_idx = index - self.SEQ_LEN + 1
        end_idx = index + 1

        # Momentum LSTM
        X_mom = features_df.iloc[start_idx:end_idx][self.mom_features].values
        X_mom_scaled = self.mom_scaler.transform(X_mom)
        X_mom_tensor = torch.tensor(X_mom_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            mom_logits = self.mom_model(X_mom_tensor)
            mom_probs = torch.softmax(mom_logits, dim=1)[0].cpu().numpy()

        # Volatility LSTM
        X_vol = features_df.iloc[start_idx:end_idx][self.vol_features].values
        X_vol_scaled = self.vol_scaler.transform(X_vol)
        X_vol_tensor = torch.tensor(X_vol_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            vol_logits = self.vol_model(X_vol_tensor)
            vol_probs = torch.softmax(vol_logits, dim=1)[0].cpu().numpy()

        # TFT
        X_tft = features_df.iloc[start_idx:end_idx][self.tft_features].values
        X_tft_scaled = self.tft_scaler.transform(X_tft)
        X_tft_tensor = torch.tensor(X_tft_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            tft_logits = self.tft_model(X_tft_tensor)
            tft_probs = torch.softmax(tft_logits, dim=1)[0].cpu().numpy()

        # Ensemble weighted average
        ensemble_probs = (
            self.MODEL_WEIGHTS['xgboost'] * xgb_probs +
            self.MODEL_WEIGHTS['lightgbm'] * lgb_probs +
            self.MODEL_WEIGHTS['momentum_lstm'] * mom_probs +
            self.MODEL_WEIGHTS['volatility_lstm'] * vol_probs +
            self.MODEL_WEIGHTS['tft'] * tft_probs
        )

        signal = np.argmax(ensemble_probs)  # 0=HOLD, 1=BUY, 2=SELL
        confidence = ensemble_probs[signal] - (1/3)  # Above random baseline

        return {
            'signal': signal,
            'confidence': confidence,
            'ensemble_probs': ensemble_probs,
            'xgb_probs': xgb_probs,
            'lgb_probs': lgb_probs,
            'mom_probs': mom_probs,
            'vol_probs': vol_probs,
            'tft_probs': tft_probs
        }

    def simulate_order_fill(self, price: float, side: str) -> float:
        """
        Simulate realistic order fill with slippage

        Args:
            price: Market price
            side: 'buy' or 'sell'

        Returns:
            Actual fill price
        """
        slippage = price * (self.SLIPPAGE_BPS / 10000)

        if side == 'buy':
            return price + slippage  # Pay slippage on buys
        else:
            return price - slippage  # Lose slippage on sells

    def run_backtest(self, features_df: pd.DataFrame, initial_capital: float = 10000.0):
        """
        Run backtest on historical data

        Args:
            features_df: DataFrame with engineered features
            initial_capital: Starting capital in USD
        """
        print(f"\n{'='*80}")
        print(f"BACKTEST STARTED")
        print(f"{'='*80}")
        print(f"Total bars: {len(features_df):,}")
        print(f"Date range: {features_df.index[0]} to {features_df.index[-1]}")
        print(f"Initial capital: ${initial_capital:,.2f}")

        # Split data (use last test_split% for testing)
        split_idx = int(len(features_df) * (1 - self.test_split))
        test_df = features_df.iloc[split_idx:].copy()

        print(f"Train bars: {split_idx:,}")
        print(f"Test bars: {len(test_df):,}")
        print(f"Test period: {test_df.index[0]} to {test_df.index[-1]}")

        # Initialize
        capital = initial_capital
        self.equity_curve = [capital]
        position_size = 0.01  # Fixed 0.01 BTC position size

        # Run backtest
        print(f"\n[BACKTEST] Running simulation...")

        for i in range(self.SEQ_LEN, len(test_df)):
            current_bar = test_df.iloc[i]
            current_price = current_bar['close']
            current_atr = current_bar['atr_14']
            timestamp = current_bar.name

            # Get session config
            session = self.risk_manager.get_session(timestamp)

            # Update existing position
            if self.position:
                action = self.risk_manager.update_position(current_price, current_atr)

                # Check exit conditions
                if action.get('stop_hit') or action.get('target_hit') or action.get('exit_all'):
                    # Close position
                    fill_price = self.simulate_order_fill(current_price,
                                                          'sell' if self.position['side'] == 'long' else 'buy')

                    result = self.risk_manager.close_position(fill_price)

                    # Calculate fees
                    fees = abs(result['pnl']) * self.FEE_RATE * 2  # Both entry and exit
                    net_pnl = result['pnl'] - fees

                    capital += net_pnl

                    # Log trade
                    self.trades.append({
                        'entry_time': self.position['entry_time'],
                        'exit_time': timestamp,
                        'side': self.position['side'],
                        'entry_price': self.position['entry_price'],
                        'exit_price': fill_price,
                        'size': position_size,
                        'pnl': net_pnl,
                        'pnl_pct': result['pnl_pct'],
                        'pnl_atr': result['pnl_atr'],
                        'reason': action.get('reason', 'Exit'),
                        'session': session.name
                    })

                    self.position = None

            # Generate signal if no position
            if not self.position:
                # Get absolute index in full dataframe
                abs_idx = split_idx + i
                signal_data = self.generate_ensemble_signal(features_df, abs_idx)

                # Check if signal meets threshold
                if signal_data['confidence'] >= session.confidence_threshold:
                    if signal_data['signal'] == 1:  # BUY
                        fill_price = self.simulate_order_fill(current_price, 'buy')

                        # Open position in risk manager
                        self.risk_manager.open_position(
                            symbol='BTC/USD',
                            side='long',
                            entry_price=fill_price,
                            size=position_size,
                            atr=current_atr,
                            timestamp=timestamp
                        )

                        self.position = {
                            'side': 'long',
                            'entry_price': fill_price,
                            'entry_time': timestamp
                        }

                    elif signal_data['signal'] == 2:  # SELL
                        fill_price = self.simulate_order_fill(current_price, 'sell')

                        self.risk_manager.open_position(
                            symbol='BTC/USD',
                            side='short',
                            entry_price=fill_price,
                            size=position_size,
                            atr=current_atr,
                            timestamp=timestamp
                        )

                        self.position = {
                            'side': 'short',
                            'entry_price': fill_price,
                            'entry_time': timestamp
                        }

            # Track equity
            unrealized_pnl = 0
            if self.position:
                unrealized_pnl = self.risk_manager.get_unrealized_pnl()

            self.equity_curve.append(capital + unrealized_pnl)

        # Close any remaining position
        if self.position:
            fill_price = self.simulate_order_fill(test_df.iloc[-1]['close'],
                                                  'sell' if self.position['side'] == 'long' else 'buy')
            result = self.risk_manager.close_position(fill_price)
            fees = abs(result['pnl']) * self.FEE_RATE * 2
            net_pnl = result['pnl'] - fees
            capital += net_pnl

            self.trades.append({
                'entry_time': self.position['entry_time'],
                'exit_time': test_df.index[-1],
                'side': self.position['side'],
                'entry_price': self.position['entry_price'],
                'exit_price': fill_price,
                'size': position_size,
                'pnl': net_pnl,
                'pnl_pct': result['pnl_pct'],
                'pnl_atr': result['pnl_atr'],
                'reason': 'End of backtest',
                'session': 'N/A'
            })

        # Calculate metrics
        self._calculate_metrics(initial_capital, capital)

    def _calculate_metrics(self, initial_capital: float, final_capital: float):
        """Calculate and display performance metrics"""
        print(f"\n{'='*80}")
        print(f"BACKTEST RESULTS")
        print(f"{'='*80}")

        if not self.trades:
            print("[WARNING] No trades executed!")
            return

        trades_df = pd.DataFrame(self.trades)

        # Basic metrics
        total_pnl = final_capital - initial_capital
        total_return_pct = (total_pnl / initial_capital) * 100
        num_trades = len(trades_df)

        # Win/Loss metrics
        winning_trades = trades_df[trades_df['pnl'] > 0]
        losing_trades = trades_df[trades_df['pnl'] < 0]

        num_wins = len(winning_trades)
        num_losses = len(losing_trades)
        win_rate = (num_wins / num_trades) * 100 if num_trades > 0 else 0

        avg_win = winning_trades['pnl'].mean() if num_wins > 0 else 0
        avg_loss = losing_trades['pnl'].mean() if num_losses > 0 else 0

        # Profit factor
        gross_profit = winning_trades['pnl'].sum() if num_wins > 0 else 0
        gross_loss = abs(losing_trades['pnl'].sum()) if num_losses > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        # Drawdown
        equity_curve = pd.Series(self.equity_curve)
        running_max = equity_curve.cummax()
        drawdown = equity_curve - running_max
        max_drawdown = drawdown.min()
        max_drawdown_pct = (max_drawdown / initial_capital) * 100

        # Sharpe ratio (assuming daily returns)
        returns = equity_curve.pct_change().dropna()
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if len(returns) > 0 and returns.std() > 0 else 0

        # Print results
        print(f"\n[PERFORMANCE]")
        print(f"Initial Capital:    ${initial_capital:,.2f}")
        print(f"Final Capital:      ${final_capital:,.2f}")
        print(f"Total P&L:          ${total_pnl:,.2f} ({total_return_pct:+.2f}%)")

        print(f"\n[TRADES]")
        print(f"Total Trades:       {num_trades}")
        print(f"Winning Trades:     {num_wins} ({num_wins/num_trades*100:.1f}%)")
        print(f"Losing Trades:      {num_losses} ({num_losses/num_trades*100:.1f}%)")
        print(f"Win Rate:           {win_rate:.2f}%")

        print(f"\n[AVERAGES]")
        print(f"Avg Win:            ${avg_win:,.2f}")
        print(f"Avg Loss:           ${avg_loss:,.2f}")
        print(f"Avg Trade:          ${total_pnl/num_trades:,.2f}")

        print(f"\n[RISK METRICS]")
        print(f"Profit Factor:      {profit_factor:.2f}")
        print(f"Sharpe Ratio:       {sharpe:.2f}")
        print(f"Max Drawdown:       ${max_drawdown:,.2f} ({max_drawdown_pct:.2f}%)")

        # Session breakdown
        print(f"\n[SESSION BREAKDOWN]")
        for session in trades_df['session'].unique():
            if session == 'N/A':
                continue
            session_trades = trades_df[trades_df['session'] == session]
            session_pnl = session_trades['pnl'].sum()
            session_count = len(session_trades)
            session_wins = len(session_trades[session_trades['pnl'] > 0])
            session_wr = (session_wins / session_count * 100) if session_count > 0 else 0

            print(f"{session:12s}: ${session_pnl:>10,.2f} | {session_count:3d} trades | {session_wr:5.1f}% WR")

        # Save results
        output_file = f'../logs/backtest_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        results = {
            'initial_capital': initial_capital,
            'final_capital': final_capital,
            'total_pnl': total_pnl,
            'total_return_pct': total_return_pct,
            'num_trades': num_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct
        }

        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        # Save trades
        trades_file = f'../logs/backtest_trades_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        trades_df.to_csv(trades_file, index=False)

        print(f"\n[SAVED]")
        print(f"Results: {output_file}")
        print(f"Trades:  {trades_file}")
        print(f"\n{'='*80}")


def main():
    parser = argparse.ArgumentParser(description='Backtest ensemble models')
    parser.add_argument('--models', type=str, default='../models/BTC-USD', help='Model directory')
    parser.add_argument('--data', type=str, default='../data/raw/BTCUSD_1m.csv', help='Data file')
    parser.add_argument('--test-split', type=float, default=0.2, help='Test data fraction')
    parser.add_argument('--capital', type=float, default=10000.0, help='Initial capital')

    args = parser.parse_args()

    # Load data
    print(f"[DATA] Loading {args.data}...")
    df = pd.read_csv(args.data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    print(f"[DATA] Loaded {len(df):,} 1-minute bars")

    # Aggregate to 5-min
    print("[DATA] Aggregating to 5-minute bars...")
    df_5min = aggregate_to_5min(df)
    print(f"[DATA] Aggregated to {len(df_5min):,} 5-minute bars")

    # Create features
    print("[DATA] Creating features...")
    features = create_all_features(df_5min)
    print(f"[DATA] Created {len(features.columns)} features")

    # Initialize backtester
    backtester = EnsembleBacktester(
        model_dir=args.models,
        test_split=args.test_split
    )

    # Run backtest
    backtester.run_backtest(features, initial_capital=args.capital)


if __name__ == '__main__':
    main()
