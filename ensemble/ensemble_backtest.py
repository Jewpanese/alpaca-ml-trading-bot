# ensemble_backtest.py - Full Ensemble Backtest with Weight Optimization
# Complete backtesting system with walk-forward weight optimization and ATR protection

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Add parent directory
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ensemble.ensemble_predictor import EnsemblePredictor, get_action_name
from ensemble.weight_optimizer import WeightOptimizer
from ensemble.atr_protection import ATRProtection

# Import feature engineering
from scripts.train_lstm_monthly import create_1min_features


class EnsembleBacktest:
    """
    Complete backtesting system for ensemble

    Features:
    - Walk-forward weight optimization
    - ATR-based profit protection
    - Detailed performance metrics
    - Trade logging
    """

    def __init__(
        self,
        data_path: str,
        start_date: str = None,
        end_date: str = None,
        initial_capital: float = 100000,
        commission: float = 0.0003,
        optimize_weights: bool = True
    ):
        self.data_path = data_path
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.commission = commission
        self.optimize_weights = optimize_weights

        # Components
        self.ensemble = None
        self.optimizer = None
        self.protection = None

        # Results
        self.trades = []
        self.equity_curve = []
        self.predictions_log = []

    def run_backtest(self) -> dict:
        """Run complete backtest with weight optimization"""

        print("="*80)
        print("ENSEMBLE BACKTEST - WALK-FORWARD OPTIMIZATION")
        print("="*80)

        # Load and prepare data
        print("\n[1/5] Loading data...")
        df = self._load_and_prepare_data()

        # Split into optimization and test periods
        print("\n[2/5] Splitting data...")
        train_df, test_df = self._split_data(df)

        # Optimize weights on training data (if enabled)
        if self.optimize_weights:
            print("\n[3/5] Optimizing weights (walk-forward)...")
            optimized_weights = self._optimize_weights(train_df)
        else:
            print("\n[3/5] Using default weights (no optimization)")
            optimized_weights = {
                'momentum_lstm': 0.25,
                'volatility_lstm': 0.15,
                'tft': 0.20,
                'lightgbm': 0.20,
                'xgboost': 0.20
            }

        # Initialize ensemble with optimized weights
        print("\n[4/5] Initializing ensemble...")
        self.ensemble = EnsemblePredictor()
        self.ensemble.update_weights(optimized_weights)

        # Initialize ATR protection
        self.protection = ATRProtection(
            atr_period=14,
            stop_loss_atr_mult=2.0,
            take_profit_atr_mult=3.0,
            trailing_stop_atr_mult=1.5
        )

        # Run backtest on test data
        print("\n[5/5] Running backtest on test period...")
        self._run_trading_simulation(test_df)

        # Calculate performance metrics
        results = self._calculate_metrics()

        # Print summary
        self._print_summary(results)

        return results

    def _load_and_prepare_data(self) -> pd.DataFrame:
        """Load and prepare data with all features"""

        # Load raw data
        df = pd.read_csv(self.data_path, parse_dates=['timestamp'])
        print(f"Loaded {len(df):,} 1-minute bars")

        # Filter by date range
        if self.start_date:
            df = df[df['timestamp'] >= self.start_date]
        if self.end_date:
            df = df[df['timestamp'] <= self.end_date]

        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        # Create features
        df = create_1min_features(df)
        print(f"Features created, {len(df):,} bars remaining")

        # Calculate ATR
        from ta.volatility import AverageTrueRange
        atr = AverageTrueRange(df['high'], df['low'], df['close'], window=14)
        df['atr'] = atr.average_true_range()

        # Calculate forward returns for weight optimization
        df['forward_return'] = df['close'].pct_change().shift(-1)

        df = df.dropna().reset_index(drop=True)

        return df

    def _split_data(self, df: pd.DataFrame, train_ratio: float = 0.7) -> tuple:
        """Split into train (for weight optimization) and test (for final backtest)"""

        split_idx = int(len(df) * train_ratio)

        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        print(f"Train: {len(train_df):,} bars ({train_df['timestamp'].min()} to {train_df['timestamp'].max()})")
        print(f"Test:  {len(test_df):,} bars ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})")

        return train_df, test_df

    def _optimize_weights(self, train_df: pd.DataFrame) -> dict:
        """Run walk-forward weight optimization on training data"""

        # Generate predictions from all models on training data
        print("\n[STEP 1] Generating model predictions...")
        predictions = self._generate_predictions(train_df)

        # Prepare data for optimizer
        predictions_df = pd.DataFrame(predictions)
        actual_returns_df = train_df[['timestamp', 'forward_return']].copy()
        actual_returns_df.columns = ['timestamp', 'return']

        # Run optimization
        print("\n[STEP 2] Running walk-forward optimization...")
        optimizer = WeightOptimizer(train_days=7, commission=self.commission)
        optimized_weights = optimizer.optimize_weights(predictions_df, actual_returns_df)

        return optimized_weights

    def _generate_predictions(self, df: pd.DataFrame) -> list:
        """Generate predictions from all models"""

        temp_ensemble = EnsemblePredictor()
        predictions = []

        # Warmup period
        for i in range(75):
            temp_ensemble.add_bar(df.iloc[i])

        # Generate predictions
        for i in range(75, len(df)):
            bar = df.iloc[i]
            temp_ensemble.add_bar(bar)

            pred, probs, individual = temp_ensemble.predict()

            predictions.append({
                'timestamp': bar['timestamp'],
                'momentum_lstm': individual['momentum_lstm'],
                'volatility_lstm': individual['volatility_lstm'],
                'tft': individual['tft'],
                'lightgbm': individual['lightgbm'],
                'xgboost': individual['xgboost']
            })

            if i % 5000 == 0:
                print(f"  Generated {i}/{len(df)} predictions...")

        print(f"  Generated {len(predictions):,} total predictions")

        return predictions

    def _run_trading_simulation(self, test_df: pd.DataFrame):
        """Run trading simulation on test data"""

        # Reset ensemble windows
        self.ensemble.reset_windows()

        # Trading state
        current_position = None
        equity = self.initial_capital

        # Warmup
        for i in range(75):
            self.ensemble.add_bar(test_df.iloc[i])

        print(f"\n[WARMUP] Fed {75} bars")
        print(f"[TRADING] Starting simulation on {len(test_df) - 75:,} bars...\n")

        # Main trading loop
        for i in range(75, len(test_df)):
            bar = test_df.iloc[i]
            self.ensemble.add_bar(bar)

            timestamp = bar['timestamp']
            price = bar['close']
            atr_val = bar['atr']

            # Get ensemble prediction
            pred, probs, individual = self.ensemble.predict()

            # Log prediction
            self.predictions_log.append({
                'timestamp': timestamp,
                'price': price,
                'prediction': pred,
                'prob_hold': probs[0],
                'prob_buy': probs[1],
                'prob_sell': probs[2]
            })

            # Position management
            if current_position is None:
                # No position - check for entry
                if pred == 1:  # BUY
                    levels = self.protection.set_protection_levels(price, atr_val, 'LONG')
                    current_position = {
                        'type': 'LONG',
                        'entry_time': timestamp,
                        'entry_price': price,
                        'entry_index': i,
                        'entry_equity': equity
                    }

                elif pred == 2:  # SELL
                    levels = self.protection.set_protection_levels(price, atr_val, 'SHORT')
                    current_position = {
                        'type': 'SHORT',
                        'entry_time': timestamp,
                        'entry_price': price,
                        'entry_index': i,
                        'entry_equity': equity
                    }

            else:
                # Has position - update and check exit
                self.protection.update_trailing_stop(price, atr_val)
                should_exit, exit_reason = self.protection.check_exit(price)

                # Check for opposite signal
                opposite = (current_position['type'] == 'LONG' and pred == 2) or \
                          (current_position['type'] == 'SHORT' and pred == 1)

                if should_exit or opposite:
                    pnl_pct = self.protection.get_position_pnl(price)
                    pnl_dollars = current_position['entry_equity'] * pnl_pct

                    # Apply commission
                    commission_cost = current_position['entry_equity'] * self.commission * 2  # Entry + exit
                    pnl_dollars -= commission_cost

                    equity += pnl_dollars

                    self.trades.append({
                        'entry_time': current_position['entry_time'],
                        'exit_time': timestamp,
                        'type': current_position['type'],
                        'entry_price': current_position['entry_price'],
                        'exit_price': price,
                        'pnl_pct': pnl_pct * 100,
                        'pnl_dollars': pnl_dollars,
                        'exit_reason': exit_reason if should_exit else 'OPPOSITE_SIGNAL',
                        'bars_held': i - current_position['entry_index']
                    })

                    self.protection.close_position()
                    current_position = None

            # Track equity
            self.equity_curve.append({
                'timestamp': timestamp,
                'equity': equity,
                'position': current_position['type'] if current_position else 'FLAT'
            })

            # Progress update
            if i % 10000 == 0:
                print(f"[{timestamp}] Bars: {i}/{len(test_df)} | Equity: ${equity:,.2f} | Trades: {len(self.trades)}")

        print(f"\n[COMPLETE] Processed {len(test_df) - 75:,} bars")

    def _calculate_metrics(self) -> dict:
        """Calculate performance metrics"""

        if len(self.trades) == 0:
            return {'error': 'No trades executed'}

        trades_df = pd.DataFrame(self.trades)
        equity_df = pd.DataFrame(self.equity_curve)

        # Basic metrics
        total_trades = len(trades_df)
        winning_trades = (trades_df['pnl_dollars'] > 0).sum()
        losing_trades = (trades_df['pnl_dollars'] < 0).sum()
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        # P&L metrics
        total_pnl = trades_df['pnl_dollars'].sum()
        avg_win = trades_df[trades_df['pnl_dollars'] > 0]['pnl_dollars'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['pnl_dollars'] < 0]['pnl_dollars'].mean() if losing_trades > 0 else 0

        # Profit factor
        gross_profit = trades_df[trades_df['pnl_dollars'] > 0]['pnl_dollars'].sum()
        gross_loss = abs(trades_df[trades_df['pnl_dollars'] < 0]['pnl_dollars'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Max drawdown
        equity_df['peak'] = equity_df['equity'].cummax()
        equity_df['drawdown'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak']
        max_drawdown = abs(equity_df['drawdown'].min())

        # Returns
        final_equity = equity_df['equity'].iloc[-1]
        total_return = (final_equity - self.initial_capital) / self.initial_capital

        # Sharpe ratio (annualized)
        equity_df['returns'] = equity_df['equity'].pct_change()
        sharpe = (equity_df['returns'].mean() / equity_df['returns'].std()) * np.sqrt(525600) if equity_df['returns'].std() > 0 else 0

        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'total_return': total_return,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'trades_df': trades_df,
            'equity_df': equity_df
        }

    def _print_summary(self, results: dict):
        """Print backtest summary"""

        print("\n" + "="*80)
        print("BACKTEST RESULTS")
        print("="*80)

        if 'error' in results:
            print(f"\n{results['error']}")
            return

        print(f"\n[CAPITAL]")
        print(f"  Initial:        ${results['initial_capital']:,.2f}")
        print(f"  Final:          ${results['final_equity']:,.2f}")
        print(f"  Total P&L:      ${results['total_pnl']:,.2f}")
        print(f"  Total Return:   {results['total_return']*100:+.2f}%")

        print(f"\n[TRADES]")
        print(f"  Total:          {results['total_trades']}")
        print(f"  Winning:        {results['winning_trades']} ({results['win_rate']*100:.1f}%)")
        print(f"  Losing:         {results['losing_trades']}")
        print(f"  Avg Win:        ${results['avg_win']:,.2f}")
        print(f"  Avg Loss:       ${results['avg_loss']:,.2f}")

        print(f"\n[PERFORMANCE]")
        print(f"  Profit Factor:  {results['profit_factor']:.2f}")
        print(f"  Max Drawdown:   {results['max_drawdown']*100:.2f}%")
        print(f"  Sharpe Ratio:   {results['sharpe_ratio']:.2f}")

        print(f"\n[EXIT REASONS]")
        exit_summary = results['trades_df']['exit_reason'].value_counts()
        for reason, count in exit_summary.items():
            pct = count / results['total_trades'] * 100
            print(f"  {reason:<20} {count:>5} ({pct:>5.1f}%)")

        print(f"\n[TOP 5 TRADES]")
        top_trades = results['trades_df'].nlargest(5, 'pnl_dollars')[['entry_time', 'type', 'pnl_dollars', 'exit_reason']]
        print(top_trades.to_string(index=False))

        print(f"\n[BOTTOM 5 TRADES]")
        bottom_trades = results['trades_df'].nsmallest(5, 'pnl_dollars')[['entry_time', 'type', 'pnl_dollars', 'exit_reason']]
        print(bottom_trades.to_string(index=False))


if __name__ == "__main__":
    # Run backtest
    backtest = EnsembleBacktest(
        data_path='../data/raw/BTCUSD_1m.csv',
        initial_capital=100000,
        commission=0.0003,
        optimize_weights=True  # Set to False to skip weight optimization
    )

    results = backtest.run_backtest()

    # Save results
    if 'trades_df' in results:
        results['trades_df'].to_csv('backtest_trades.csv', index=False)
        results['equity_df'].to_csv('backtest_equity.csv', index=False)
        print("\n[SAVED] Results saved to backtest_trades.csv and backtest_equity.csv")
