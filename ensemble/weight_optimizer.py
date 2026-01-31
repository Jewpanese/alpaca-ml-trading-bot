# weight_optimizer.py - Walk-Forward Weight Optimization
# Optimizes ensemble weights WITHOUT retraining models
# Uses walk-forward validation to prevent overfitting

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from scipy.optimize import minimize
from dataclasses import dataclass
import warnings

warnings.filterwarnings('ignore')


@dataclass
class PerformanceMetrics:
    """Performance metrics for weight optimization"""
    profit_factor: float
    max_drawdown: float
    win_rate: float
    total_return: float
    num_trades: int
    sharpe_ratio: float


class WeightOptimizer:
    """
    Walk-Forward Weight Optimization

    Optimizes weights on training window, validates on next day
    Rolls forward 1 day at a time

    Objective (ranked by importance):
    1. Maximize profit factor
    2. Minimize max drawdown
    3. Secondary: win rate
    """

    def __init__(self, train_days: int = 7, commission: float = 0.0003):
        """
        Args:
            train_days: Days to use for weight optimization (default: 7)
            commission: Trading commission per trade (default: 0.03%)
        """
        self.train_days = train_days
        self.commission = commission

        # Model names
        self.model_names = ['momentum_lstm', 'volatility_lstm', 'tft', 'lightgbm', 'xgboost']

    def optimize_weights(
        self,
        predictions_df: pd.DataFrame,
        actual_returns_df: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Optimize weights using walk-forward validation

        Args:
            predictions_df: DataFrame with columns ['timestamp', 'momentum_lstm', 'volatility_lstm', 'tft', 'lightgbm', 'xgboost']
                           Each model column contains predictions: 0 (HOLD), 1 (BUY), 2 (SELL)
            actual_returns_df: DataFrame with columns ['timestamp', 'return']
                              Actual forward returns for each timestamp

        Returns:
            Optimized weights dict
        """

        # Merge predictions with actual returns
        df = predictions_df.merge(actual_returns_df, on='timestamp', how='inner')
        df = df.sort_values('timestamp').reset_index(drop=True)

        # Split into training and validation windows
        train_windows, val_windows = self._create_walk_forward_splits(df)

        print(f"\n[WALK-FORWARD] {len(train_windows)} windows created")
        print(f"[TRAIN DAYS] {self.train_days} days per window")

        # Optimize weights on each training window
        optimized_weights_list = []
        val_metrics_list = []

        for i, (train_df, val_df) in enumerate(zip(train_windows, val_windows)):
            print(f"\n[WINDOW {i+1}/{len(train_windows)}] Train: {train_df['timestamp'].min()} to {train_df['timestamp'].max()}")
            print(f"                      Val:   {val_df['timestamp'].min()} to {val_df['timestamp'].max()}")

            # Optimize weights on training window
            best_weights = self._optimize_on_window(train_df)
            optimized_weights_list.append(best_weights)

            # Validate on next day
            val_metrics = self._evaluate_weights(best_weights, val_df)
            val_metrics_list.append(val_metrics)

            print(f"  Train Weights: {self._format_weights(best_weights)}")
            print(f"  Val Metrics:   PF={val_metrics.profit_factor:.2f}, DD={val_metrics.max_drawdown:.2%}, WR={val_metrics.win_rate:.2%}")

        # Average weights across all windows (simple ensemble of weight sets)
        final_weights = self._average_weights(optimized_weights_list)

        print(f"\n{'='*80}")
        print("FINAL OPTIMIZED WEIGHTS")
        print('='*80)
        for model, weight in final_weights.items():
            print(f"  {model:<20} {weight:.4f}")

        # Report average validation metrics
        avg_pf = np.mean([m.profit_factor for m in val_metrics_list])
        avg_dd = np.mean([m.max_drawdown for m in val_metrics_list])
        avg_wr = np.mean([m.win_rate for m in val_metrics_list])

        print(f"\n[VALIDATION PERFORMANCE (Average)]")
        print(f"  Profit Factor:  {avg_pf:.2f}")
        print(f"  Max Drawdown:   {avg_dd:.2%}")
        print(f"  Win Rate:       {avg_wr:.2%}")

        return final_weights

    def _create_walk_forward_splits(self, df: pd.DataFrame) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
        """Create walk-forward train/val splits"""

        df['date'] = pd.to_datetime(df['timestamp']).dt.date
        unique_dates = sorted(df['date'].unique())

        train_windows = []
        val_windows = []

        # Roll forward 1 day at a time
        for i in range(self.train_days, len(unique_dates)):
            train_dates = unique_dates[i - self.train_days:i]
            val_date = unique_dates[i]

            train_df = df[df['date'].isin(train_dates)].copy()
            val_df = df[df['date'] == val_date].copy()

            if len(train_df) > 0 and len(val_df) > 0:
                train_windows.append(train_df)
                val_windows.append(val_df)

        return train_windows, val_windows

    def _optimize_on_window(self, train_df: pd.DataFrame) -> Dict[str, float]:
        """Optimize weights on a single training window"""

        # Initial weights (equal)
        initial_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

        # Bounds: each weight between 0.05 and 0.50
        bounds = [(0.05, 0.50) for _ in range(5)]

        # Constraint: weights sum to 1
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

        # Objective function
        def objective(weights):
            w_dict = dict(zip(self.model_names, weights))
            metrics = self._evaluate_weights(w_dict, train_df)

            # Multi-objective (weighted sum)
            # Maximize profit factor (primary)
            # Minimize drawdown (primary)
            # Maximize win rate (secondary)

            pf_score = -metrics.profit_factor  # Negative because we minimize
            dd_penalty = metrics.max_drawdown * 10  # Penalize drawdown heavily
            wr_bonus = -metrics.win_rate * 0.5  # Small bonus for win rate

            return pf_score + dd_penalty + wr_bonus

        # Optimize
        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 100, 'ftol': 1e-6}
        )

        # Return optimized weights
        return dict(zip(self.model_names, result.x))

    def _evaluate_weights(self, weights: Dict[str, float], df: pd.DataFrame) -> PerformanceMetrics:
        """Evaluate a set of weights on given data"""

        # Generate ensemble predictions
        ensemble_preds = []

        for idx, row in df.iterrows():
            # Weighted vote
            votes = np.zeros(3)  # [HOLD, BUY, SELL]

            for model in self.model_names:
                pred = int(row[model])
                votes[pred] += weights[model]

            ensemble_pred = np.argmax(votes)
            ensemble_preds.append(ensemble_pred)

        df['ensemble_pred'] = ensemble_preds

        # Calculate returns based on predictions
        df['strategy_return'] = 0.0

        # BUY signal: go long
        df.loc[df['ensemble_pred'] == 1, 'strategy_return'] = df['return'] - self.commission

        # SELL signal: go short
        df.loc[df['ensemble_pred'] == 2, 'strategy_return'] = -df['return'] - self.commission

        # HOLD: no return (no position)
        # Already set to 0.0

        # Compute metrics
        total_return = df['strategy_return'].sum()
        num_trades = (df['ensemble_pred'] != 0).sum()

        # Profit factor
        profits = df[df['strategy_return'] > 0]['strategy_return'].sum()
        losses = abs(df[df['strategy_return'] < 0]['strategy_return'].sum())
        profit_factor = profits / losses if losses > 0 else 10.0

        # Max drawdown
        cumulative = (1 + df['strategy_return']).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = abs(drawdown.min())

        # Win rate
        winning_trades = (df['strategy_return'] > 0).sum()
        win_rate = winning_trades / num_trades if num_trades > 0 else 0.0

        # Sharpe ratio (annualized, assuming 1-min bars)
        returns_std = df['strategy_return'].std()
        sharpe = (df['strategy_return'].mean() / returns_std) * np.sqrt(525600) if returns_std > 0 else 0.0

        return PerformanceMetrics(
            profit_factor=profit_factor,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            total_return=total_return,
            num_trades=num_trades,
            sharpe_ratio=sharpe
        )

    def _average_weights(self, weights_list: List[Dict[str, float]]) -> Dict[str, float]:
        """Average weights across multiple windows"""

        avg_weights = {model: 0.0 for model in self.model_names}

        for weights in weights_list:
            for model in self.model_names:
                avg_weights[model] += weights[model]

        # Normalize
        for model in self.model_names:
            avg_weights[model] /= len(weights_list)

        # Ensure they sum to 1.0 (handle floating point errors)
        total = sum(avg_weights.values())
        for model in self.model_names:
            avg_weights[model] /= total

        return avg_weights

    def _format_weights(self, weights: Dict[str, float]) -> str:
        """Format weights for printing"""
        return ', '.join([f"{k[:3]}={v:.3f}" for k, v in weights.items()])


if __name__ == "__main__":
    print("="*80)
    print("WALK-FORWARD WEIGHT OPTIMIZER")
    print("="*80)
    print("\nThis module optimizes ensemble weights using walk-forward validation")
    print("See ensemble_backtest.py for usage example")
