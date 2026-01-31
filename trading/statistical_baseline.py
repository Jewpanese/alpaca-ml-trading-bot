"""
Statistical Baseline Trading System
====================================

Pure statistical rules - NO ML prediction

Philosophy:
- Detect volatility regime (compression/normal/expansion)
- Measure trend strength (ADX, slope)
- Control risk (position sizing, stops, targets)
- Gate trades (only favorable conditions)

This is the BASELINE. If LightGBM can't beat this, ML has no edge.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))
from trading.risk_management import RiskManager


class StatisticalBaseline:
    """
    Pure statistical trading system

    No prediction, just:
    1. Regime detection (vol + trend)
    2. Entry rules (clear, simple)
    3. Risk management (ATR-based)
    4. Exit discipline (MEP, stops, targets)
    """

    def __init__(self, risk_manager):
        self.risk_mgr = risk_manager
        self.position = None
        self.trades = []

        print(f"\n[STATISTICAL BASELINE] Initialized")
        print(f"  Philosophy: State detection > Prediction")

    def detect_regime(self, row):
        """
        AGGRESSIVE regime detection (looser filters for 1% daily target)

        Returns: (regime, trade_allowed, position_scalar, notes)
        """
        atr_pct = row['atr_percentile']
        adx = row['adx']
        returns_kurtosis = row['returns_kurtosis']

        # Volatility state
        if atr_pct < 25:
            vol_state = "COMPRESSION"
        elif atr_pct > 75:
            vol_state = "EXPANSION"
        else:
            vol_state = "NORMAL"

        # Trend state (LOOSENED thresholds)
        if adx < 12:  # Was 18 - only block extreme chop
            trend_state = "CHOPPY"
        elif adx < 20:  # Was 25
            trend_state = "WEAK_TREND"
        else:
            trend_state = "STRONG_TREND"

        # Tail risk (new check)
        extreme_tails = returns_kurtosis > 3.0  # Very fat tails

        # Decision matrix (MORE PERMISSIVE)

        # Only block extreme conditions
        if vol_state == "EXPANSION" and trend_state == "CHOPPY" and extreme_tails:
            return "PANIC", False, 0.0, "Extreme panic - sit out"

        # Allow compression + chop (was blocked before)
        if vol_state == "COMPRESSION" and trend_state == "CHOPPY":
            return "RANGE", True, 0.8, "Range trading allowed"

        # Expansion + strong trend = full size
        if vol_state == "EXPANSION" and trend_state in ["WEAK_TREND", "STRONG_TREND"]:
            return "EXPANSION_TREND", True, 1.2, "Trending volatility = larger size"

        # Normal conditions = full size
        if vol_state == "NORMAL":
            return "NORMAL", True, 1.0, "Normal conditions = full size"

        # Compression = slightly reduce (was 0.7, now 0.9)
        if vol_state == "COMPRESSION":
            return "COMPRESSION", True, 0.9, "Low vol = near-full size"

        # Default - ALLOW trading (was blocking)
        return "TRADEABLE", True, 0.9, "Acceptable conditions"

    def generate_signal(self, row):
        """
        AGGRESSIVE statistical signal generation

        Goal: 1% daily return ($1k/day on $100k)
        Philosophy: More trades, controlled risk, regime-aware

        Entry rules (LOOSENED):
        1. Trend: ADX > 15 (was 25) OR slope aligned
        2. Momentum: Any directional bias
        3. Mean reversion: VWAP + low vol
        4. Breakout: Vol expansion + direction

        Returns: (signal, confidence, notes)
        """
        # Check regime first
        regime, allowed, scalar, notes = self.detect_regime(row)

        if not allowed:
            return "HOLD", 0.0, notes

        # Extract features
        adx = row['adx']
        slope = row['lr_slope_20']
        hurst = row['hurst']
        vwap_dev = row['vwap_deviation']
        skew = row['returns_skew']
        kurtosis = row['returns_kurtosis']
        atr_pct = row['atr_percentile']
        returns = row['returns']

        # Price action
        close = row['close']
        bb_ma = row['bb_ma']
        bb_width = row['bb_width']

        # === TREND DIRECTION (Looser) ===
        trend_up = slope > 0  # Any positive slope
        trend_down = slope < 0  # Any negative slope

        # === TREND STRENGTH (Looser) ===
        any_trend = adx >= 15  # Lowered from 25
        moderate_trend = adx >= 20
        strong_trend = adx >= 25

        # === MOMENTUM ===
        bullish_momentum = returns > 0.0005  # 0.05% up in last bar
        bearish_momentum = returns < -0.0005  # 0.05% down

        # === PERSISTENCE ===
        trending_market = hurst > 0.52  # Lowered from 0.55
        mean_reverting = hurst < 0.48  # Raised from 0.45

        # === VOLATILITY ===
        low_vol = atr_pct < 40
        normal_vol = 40 <= atr_pct <= 70
        high_vol = atr_pct > 70

        # === VWAP (Mean Reversion) ===
        below_vwap = vwap_dev < -0.005  # 0.5% below (was 1%)
        above_vwap = vwap_dev > 0.005  # 0.5% above
        near_vwap = abs(vwap_dev) < 0.005  # Within 0.5%

        # === BOLLINGER BANDS (Breakout) ===
        below_bb = close < bb_ma - (bb_width * bb_ma / 2)
        above_bb = close > bb_ma + (bb_width * bb_ma / 2)

        # ========================================
        # LONG ENTRY CONDITIONS (Multiple Paths)
        # ========================================

        # 1. Trend following (loosened)
        long_trend = (
            trend_up and any_trend  # Any uptrend with ADX > 15
        ) or (
            trend_up and trending_market  # Uptrend + Hurst confirms
        ) or (
            bullish_momentum and moderate_trend  # Strong momentum + ADX
        )

        # 2. Mean reversion
        long_mr = (
            mean_reverting and below_vwap and low_vol  # Classic MR
        ) or (
            below_bb and not bearish_momentum  # BB bounce
        )

        # 3. Breakout
        long_breakout = (
            high_vol and trend_up and bullish_momentum  # Vol expansion breakout
        )

        # 4. Bounce play
        long_bounce = (
            below_vwap and bullish_momentum and (normal_vol or low_vol)  # Bounce from support
        )

        # ========================================
        # SHORT ENTRY CONDITIONS (Multiple Paths)
        # ========================================

        # 1. Trend following
        short_trend = (
            trend_down and any_trend
        ) or (
            trend_down and trending_market
        ) or (
            bearish_momentum and moderate_trend
        )

        # 2. Mean reversion
        short_mr = (
            mean_reverting and above_vwap and low_vol
        ) or (
            above_bb and not bullish_momentum
        )

        # 3. Breakout
        short_breakout = (
            high_vol and trend_down and bearish_momentum
        )

        # 4. Rejection play
        short_rejection = (
            above_vwap and bearish_momentum and (normal_vol or low_vol)
        )

        # ========================================
        # SIGNAL GENERATION WITH CONFIDENCE
        # ========================================

        # LONG signals
        if long_breakout:
            confidence = 0.9 * scalar  # High confidence breakout
            return "BUY", confidence, "Volatility breakout LONG"

        elif long_trend:
            confidence = min(adx / 30.0, 0.85) * scalar  # Scale by ADX
            return "BUY", confidence, "Trend following LONG"

        elif long_bounce:
            confidence = 0.75 * scalar  # Medium-high confidence
            return "BUY", confidence, "Bounce play LONG"

        elif long_mr:
            confidence = 0.6 * scalar  # Medium confidence MR
            return "BUY", confidence, "Mean reversion LONG"

        # SHORT signals
        elif short_breakout:
            confidence = 0.9 * scalar
            return "SELL", confidence, "Volatility breakout SHORT"

        elif short_trend:
            confidence = min(adx / 30.0, 0.85) * scalar
            return "SELL", confidence, "Trend following SHORT"

        elif short_rejection:
            confidence = 0.75 * scalar
            return "SELL", confidence, "Rejection play SHORT"

        elif short_mr:
            confidence = 0.6 * scalar
            return "SELL", confidence, "Mean reversion SHORT"

        else:
            return "HOLD", 0.0, "No setup"

    def can_trade_bar(self, bar):
        """Check if bar has sufficient volume"""
        volume = bar.get('volume', 0)

        if volume == 0:
            return False, "Zero volume"

        if volume < 0.001:
            return False, "Volume too low"

        return True, "OK"

    def backtest(self, df, window_name=""):
        """Run backtest with statistical baseline"""
        print(f"\n{'='*80}")
        print(f"STATISTICAL BASELINE BACKTEST - {window_name}")
        print(f"{'='*80}")
        print(f"Data: {len(df):,} bars from {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"Risk per trade: {self.risk_mgr.max_risk_per_trade*100}%")
        print(f"{'='*80}\n")

        # Reset for this window
        self.position = None
        self.trades = []
        self.risk_mgr = RiskManager(
            account_equity=self.risk_mgr.starting_equity,
            max_risk_per_trade=self.risk_mgr.max_risk_per_trade,
            atr_stop_multiplier=self.risk_mgr.atr_stop_multiplier,
            atr_target_multiplier=self.risk_mgr.atr_target_multiplier,
            atr_trail_activation=self.risk_mgr.atr_trail_activation,
            mep_giveback_atr=self.risk_mgr.mep_giveback_atr,
            adx_minimum=self.risk_mgr.adx_minimum,
            adx_full_size=self.risk_mgr.adx_full_size,
            max_consecutive_losses=self.risk_mgr.max_consecutive_losses,
            max_daily_loss_pct=self.risk_mgr.max_daily_loss_pct,
            volatility_spike_threshold=self.risk_mgr.volatility_spike_threshold
        )

        warmup = 100  # Need 100+ bars for features
        zero_volume_count = 0
        blocked_count = 0

        for i in range(warmup, len(df)):
            row = df.iloc[i]
            price = row['close']
            timestamp = row['timestamp']
            atr = row['atr']

            # Check volume
            can_trade, _ = self.can_trade_bar(row)
            if not can_trade:
                zero_volume_count += 1
                if self.position is None:
                    continue

            # Daily reset
            self.risk_mgr.reset_daily(timestamp)

            # Position management
            if self.position is not None:
                # MEP exit
                should_exit, reason = self.risk_mgr.check_mep_exit(self.position, price, atr)
                if should_exit:
                    self.close_position(price, timestamp, reason)
                    continue

                # Stops and targets
                if self.position['type'] == 'LONG':
                    if price <= self.position['stop_loss']:
                        self.close_position(price, timestamp, "Stop Loss")
                        continue
                    if price >= self.position['take_profit']:
                        self.close_position(price, timestamp, "Take Profit")
                        continue
                else:  # SHORT
                    if price >= self.position['stop_loss']:
                        self.close_position(price, timestamp, "Stop Loss")
                        continue
                    if price <= self.position['take_profit']:
                        self.close_position(price, timestamp, "Take Profit")
                        continue

            # Check if trading allowed
            allowed, reason = self.risk_mgr.check_trading_allowed(row, timestamp)

            if not allowed:
                blocked_count += 1
                continue

            # Generate signal
            signal, confidence, signal_notes = self.generate_signal(row)

            # Entry logic
            if self.position is None:
                if signal in ["BUY", "SELL"]:
                    direction = "LONG" if signal == "BUY" else "SHORT"
                    self.open_position(direction, price, timestamp, row, confidence, signal_notes)

            # Exit on opposite signal
            else:
                exit_signal = (
                    (self.position['type'] == 'LONG' and signal == 'SELL') or
                    (self.position['type'] == 'SHORT' and signal == 'BUY')
                )
                if exit_signal:
                    self.close_position(price, timestamp, "Opposite Signal")

        # Close final position
        if self.position is not None:
            self.close_position(df.iloc[-1]['close'], df.iloc[-1]['timestamp'], "End of Data")

        print(f"\n[COMPLETE] Backtest finished")
        print(f"[FILTERS] Zero-volume: {zero_volume_count}, Risk blocked: {blocked_count}")

        return self.get_results()

    def open_position(self, direction, entry_price, timestamp, current_bar, confidence, notes):
        """Open position with risk management"""
        atr = current_bar['atr']

        # Get stop and target
        stop_loss, take_profit = self.risk_mgr.get_stop_and_target(entry_price, direction, atr)

        # Calculate position size
        position_size = self.risk_mgr.calculate_position_size(
            entry_price, stop_loss, current_bar, confidence
        )

        if position_size <= 0:
            return

        self.position = {
            'type': direction,
            'entry_price': entry_price,
            'entry_time': timestamp,
            'qty': position_size,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'atr_entry': atr,
            'peak_pnl': 0,
            'notes': notes
        }

    def close_position(self, exit_price, timestamp, reason):
        """Close position and record trade"""
        if self.position is None:
            return

        # Calculate P&L
        if self.position['type'] == 'LONG':
            pnl = (exit_price - self.position['entry_price']) * self.position['qty']
        else:
            pnl = (self.position['entry_price'] - exit_price) * self.position['qty']

        # Commission
        commission = (self.position['entry_price'] * self.position['qty'] +
                     exit_price * self.position['qty']) * 0.0006
        pnl_net = pnl - commission

        # Update risk manager
        self.risk_mgr.update_equity(pnl_net)

        # Duration
        duration_hours = (timestamp - self.position['entry_time']).total_seconds() / 3600

        # R-multiple
        r_multiple = pnl_net / (self.position['atr_entry'] * self.position['qty'])

        # Record trade
        self.trades.append({
            'type': self.position['type'],
            'entry_price': self.position['entry_price'],
            'exit_price': exit_price,
            'entry_time': self.position['entry_time'],
            'exit_time': timestamp,
            'pnl': pnl_net,
            'duration_hours': duration_hours,
            'exit_reason': reason,
            'r_multiple': r_multiple,
            'notes': self.position['notes']
        })

        self.position = None

    def get_results(self):
        """Return backtest results as dict"""
        if len(self.trades) == 0:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'expectancy': 0,
                'total_pnl': 0,
                'sharpe': 0
            }

        trades_df = pd.DataFrame(self.trades)

        winning = (trades_df['pnl'] > 0).sum()
        losing = (trades_df['pnl'] <= 0).sum()
        win_rate = winning / len(trades_df) if len(trades_df) > 0 else 0

        avg_r_winner = trades_df[trades_df['pnl'] > 0]['r_multiple'].mean() if winning > 0 else 0
        avg_r_loser = trades_df[trades_df['pnl'] < 0]['r_multiple'].mean() if losing > 0 else 0
        expectancy = win_rate * avg_r_winner + (1 - win_rate) * avg_r_loser

        total_pnl = trades_df['pnl'].sum()
        returns = trades_df['pnl'] / self.risk_mgr.starting_equity
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0

        return {
            'total_trades': len(trades_df),
            'win_rate': win_rate,
            'expectancy': expectancy,
            'total_pnl': total_pnl,
            'sharpe': sharpe,
            'avg_r_winner': avg_r_winner,
            'avg_r_loser': avg_r_loser,
            'trades': trades_df
        }

    def print_results(self):
        """Print detailed results"""
        results = self.get_results()

        if results['total_trades'] == 0:
            print("\n[NO TRADES] No trades executed")
            return

        print(f"\n{'='*80}")
        print("STATISTICAL BASELINE RESULTS")
        print(f"{'='*80}")
        print(f"\nPerformance:")
        print(f"  Total Trades: {results['total_trades']}")
        print(f"  Win Rate: {results['win_rate']*100:.1f}%")
        print(f"  Expectancy: {results['expectancy']:+.2f}R")
        print(f"  Total P&L: ${results['total_pnl']:+,.2f}")
        print(f"  Sharpe Ratio: {results['sharpe']:.2f}")
        print(f"\nRisk/Reward:")
        print(f"  Avg Winner: {results['avg_r_winner']:+.2f}R")
        print(f"  Avg Loser: {results['avg_r_loser']:+.2f}R")
        print(f"{'='*80}\n")


def main():
    """Test statistical baseline on Window 1"""
    project_root = Path(__file__).parent.parent

    # Load Window 1
    train_path = project_root / 'data' / 'windows' / 'window_1_train.csv'
    val_path = project_root / 'data' / 'windows' / 'window_1_val.csv'

    print("="*80)
    print("STATISTICAL BASELINE - WINDOW 1")
    print("="*80)

    # Create risk manager (AGGRESSIVE for 1% daily target)
    risk_mgr = RiskManager(
        account_equity=100000,
        max_risk_per_trade=0.03,        # 3% risk per trade (was 2%)
        atr_stop_multiplier=0.8,        # Tighter stop (was 1.0)
        atr_target_multiplier=2.0,      # Wider target for runners (was 1.5)
        mep_giveback_atr=0.4,           # Tighter profit protection (was 0.5)
        adx_minimum=12,                 # Lower threshold (was 15)
        adx_full_size=18,               # Full size at lower ADX (was 20)
        max_consecutive_losses=4,       # Allow more losses (was 3)
        max_daily_loss_pct=0.06,        # 6% daily loss limit (was 5%)
        volatility_spike_threshold=2.5  # Higher tolerance (was 2.0)
    )

    # Create baseline
    baseline = StatisticalBaseline(risk_mgr)

    # Test on validation
    print(f"\n[LOADING] Validation data...")
    val_df = pd.read_csv(val_path, parse_dates=['timestamp'])

    results = baseline.backtest(val_df, "Window 1 VAL")
    baseline.print_results()

    # Decision
    if results['expectancy'] > 0.20:
        print("✅ BASELINE PASSES - Expectancy >+0.20R")
        print("   Next: Test LightGBM to see if ML can improve")
    elif results['expectancy'] > 0:
        print("⚠️ MARGINAL EDGE - Expectancy positive but weak")
        print("   Consider: Try LightGBM or stick with this")
    else:
        print("❌ NO EDGE - Negative expectancy")
        print("   Next: Try different rules or abandon 15m")


if __name__ == "__main__":
    main()
