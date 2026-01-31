"""
Test Statistical Baseline Across All 8 Rolling Windows - Multi-Timeframe
==========================================================================

Goal: Find which timeframe (1m, 3m, 5m) has edge after 15m failed

Strategy: Aggressive statistical baseline (1% daily target)
"""

import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from trading.statistical_baseline import StatisticalBaseline
from trading.risk_management import RiskManager


def test_all_windows(timeframe='15m', split='val'):
    """
    Test across all 8 rolling windows for a specific timeframe

    Args:
        timeframe: '1m', '3m', '5m', or '15m'
        split: 'val' (for timeframe selection) or 'test' (final holdout verification)
    """

    project_root = Path(__file__).parent.parent
    windows_dir = project_root / 'data' / f'windows_{timeframe}'

    if not windows_dir.exists():
        print(f"\n[ERROR] Windows directory not found: {windows_dir}")
        return None

    split_name = "VALIDATION" if split == 'val' else "TEST (HOLDOUT)"

    print("="*80)
    print(f"{timeframe.upper()} - WALK-FORWARD {split_name} - ALL 8 WINDOWS")
    print("="*80)
    print("Testing aggressive statistical baseline")
    print("Target: 1% daily return ($1k/day on $100k)")
    if split == 'test':
        print("WARNING: This is the HOLDOUT test set - use only for final verification!")
    print("="*80)

    # Create risk manager (same aggressive settings)
    risk_mgr = RiskManager(
        account_equity=100000,
        max_risk_per_trade=0.03,
        atr_stop_multiplier=0.8,
        atr_target_multiplier=2.0,
        mep_giveback_atr=0.4,
        adx_minimum=12,
        adx_full_size=18,
        max_consecutive_losses=4,
        max_daily_loss_pct=0.06,
        volatility_spike_threshold=2.5
    )

    all_results = []

    for i in range(1, 9):
        window_name = f"window_{i}"
        data_path = windows_dir / f"{window_name}_{split}.csv"

        if not data_path.exists():
            print(f"\n[SKIP] Window {i} {split} file not found: {data_path}")
            continue

        print(f"\n{'='*80}")
        print(f"WINDOW {i}/8 ({split_name})")
        print(f"{'='*80}")

        # Load data
        val_df = pd.read_csv(data_path, parse_dates=['timestamp'])

        print(f"Period: {val_df['timestamp'].min()} to {val_df['timestamp'].max()}")
        print(f"Bars: {len(val_df):,}")

        # Create baseline (fresh for each window)
        baseline = StatisticalBaseline(risk_mgr)

        # Run backtest
        results = baseline.backtest(val_df, f"Window {i}")

        # Store results
        all_results.append({
            'timeframe': timeframe,
            'window': i,
            'period_start': val_df['timestamp'].min(),
            'period_end': val_df['timestamp'].max(),
            'trades': results['total_trades'],
            'win_rate': results['win_rate'],
            'expectancy': results['expectancy'],
            'total_pnl': results['total_pnl'],
            'sharpe': results['sharpe']
        })

        # Print summary
        print(f"\n[SUMMARY WINDOW {i}]")
        print(f"  Trades: {results['total_trades']}")
        print(f"  Win Rate: {results['win_rate']*100:.1f}%")
        print(f"  Expectancy: {results['expectancy']:+.2f}R")
        print(f"  P&L: ${results['total_pnl']:+,.2f}")

    # Overall summary
    print(f"\n\n{'='*80}")
    print("WALK-FORWARD RESULTS SUMMARY")
    print(f"{'='*80}\n")

    results_df = pd.DataFrame(all_results)

    print(results_df.to_string(index=False))

    # Calculate averages
    avg_trades = results_df['trades'].mean()
    avg_expectancy = results_df['expectancy'].mean()
    avg_win_rate = results_df['win_rate'].mean()
    total_pnl = results_df['total_pnl'].sum()

    profitable_windows = (results_df['expectancy'] > 0).sum()

    print(f"\n{'='*80}")
    print("AGGREGATE STATISTICS")
    print(f"{'='*80}")
    print(f"\nAverage per window:")
    print(f"  Trades: {avg_trades:.1f}")
    print(f"  Win Rate: {avg_win_rate*100:.1f}%")
    print(f"  Expectancy: {avg_expectancy:+.2f}R")

    print(f"\nOverall:")
    print(f"  Total Trades: {results_df['trades'].sum()}")
    print(f"  Total P&L: ${total_pnl:+,.2f}")
    print(f"  Profitable Windows: {profitable_windows}/8")

    print(f"\n{'='*80}")
    print("DECISION")
    print(f"{'='*80}")

    if avg_expectancy > 0.20:
        print("\nPASS: Average expectancy >+0.20R")
        print("Next: Try LightGBM to see if ML improves performance")
    elif avg_expectancy > 0:
        print("\nMARGINAL: Positive but weak edge")
        print("Next: Consider LightGBM or adjust parameters")
    else:
        print("\nFAIL: Negative expectancy across windows")
        print("Next: Try different approach or different timeframe")

    print(f"{'='*80}\n")

    # Save results
    output_path = project_root / 'results' / f'walkforward_{timeframe}_{split}.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    print(f"Results saved to: {output_path}\n")

    return results_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--timeframe', '-t', default='15m',
                        help='Timeframe to test (1m, 3m, 5m, 15m)')
    parser.add_argument('--all', action='store_true',
                        help='Test all timeframes and compare')
    parser.add_argument('--split', '-s', default='val', choices=['val', 'test'],
                        help='val=validation (for selection), test=holdout (final verification)')

    args = parser.parse_args()

    project_root = Path(__file__).parent.parent

    if args.all:
        # Test all timeframes and compare
        split_name = "VALIDATION" if args.split == 'val' else "TEST (HOLDOUT)"
        print("\n" + "#"*80)
        print(f"# MULTI-TIMEFRAME COMPARISON ({split_name})")
        print("#"*80 + "\n")

        if args.split == 'test':
            print("="*80)
            print("WARNING: Testing on HOLDOUT set!")
            print("Only do this ONCE after selecting best timeframe on validation set")
            print("="*80 + "\n")

        timeframes = ['1m', '3m', '5m', '15m']
        all_summaries = []

        for tf in timeframes:
            results_df = test_all_windows(tf, args.split)

            if results_df is not None:
                summary = {
                    'timeframe': tf,
                    'avg_trades': results_df['trades'].mean(),
                    'avg_expectancy': results_df['expectancy'].mean(),
                    'avg_win_rate': results_df['win_rate'].mean(),
                    'total_pnl': results_df['total_pnl'].sum(),
                    'profitable_windows': (results_df['expectancy'] > 0).sum()
                }
                all_summaries.append(summary)

        if all_summaries:
            print("\n" + "="*80)
            print("TIMEFRAME COMPARISON SUMMARY")
            print("="*80 + "\n")

            comparison_df = pd.DataFrame(all_summaries)
            print(comparison_df.to_string(index=False))

            # Find best timeframe
            best_idx = comparison_df['avg_expectancy'].idxmax()
            best = comparison_df.iloc[best_idx]

            print(f"\n{'='*80}")
            print("RECOMMENDATION")
            print(f"{'='*80}")
            print(f"\nBest Timeframe: {best['timeframe'].upper()}")
            print(f"  Avg Expectancy: {best['avg_expectancy']:+.2f}R")
            print(f"  Avg Trades/Window: {best['avg_trades']:.1f}")
            print(f"  Total P&L: ${best['total_pnl']:+,.2f}")
            print(f"  Profitable Windows: {best['profitable_windows']}/8")

            if best['avg_expectancy'] > 0.20:
                print(f"\nVERDICT: {best['timeframe'].upper()} shows strong edge - deploy to paper trading")
            elif best['avg_expectancy'] > 0:
                print(f"\nVERDICT: {best['timeframe'].upper()} shows weak edge - proceed with caution")
            else:
                print(f"\nVERDICT: No timeframe shows edge - try different asset or approach")

            print("="*80 + "\n")

            # Save comparison
            comp_path = project_root / 'results' / f'timeframe_comparison_{args.split}.csv'
            comparison_df.to_csv(comp_path, index=False)
            print(f"Comparison saved to: {comp_path}\n")

    else:
        # Test single timeframe
        test_all_windows(args.timeframe, args.split)
