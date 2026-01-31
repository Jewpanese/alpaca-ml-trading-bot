# risk_management.py - Risk Management Spine for BTC Trading
# Ported from futures ensemble bot architecture

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import deque


class RiskManager:
    """
    Unified risk management system for BTC trading.

    Components:
    - ATR-based position sizing and stops
    - ADX trend quality filter
    - MEP (Maximum Excursion Protection)
    - Global kill switches and limits
    """

    def __init__(self,
                 account_equity=100000,
                 max_risk_per_trade=0.02,      # 2% of equity
                 atr_stop_multiplier=1.0,       # Stop at 1.0 ATR
                 atr_target_multiplier=1.5,     # Target at 1.5 ATR
                 atr_trail_activation=0.5,      # Trail after 0.5 ATR profit
                 mep_giveback_atr=0.5,          # Exit if giveback > 0.5 ATR
                 adx_minimum=15,                # Minimum ADX to trade
                 adx_full_size=20,              # ADX for full position size
                 max_consecutive_losses=3,      # Kill switch threshold
                 max_daily_loss_pct=0.05,       # 5% max daily loss
                 volatility_spike_threshold=2.0 # Reduce size if ATR > 2x normal
                 ):

        self.account_equity = account_equity
        self.starting_equity = account_equity

        # ATR settings
        self.max_risk_per_trade = max_risk_per_trade
        self.atr_stop_multiplier = atr_stop_multiplier
        self.atr_target_multiplier = atr_target_multiplier
        self.atr_trail_activation = atr_trail_activation
        self.mep_giveback_atr = mep_giveback_atr

        # ADX settings
        self.adx_minimum = adx_minimum
        self.adx_full_size = adx_full_size

        # Kill switches
        self.max_consecutive_losses = max_consecutive_losses
        self.max_daily_loss_pct = max_daily_loss_pct
        self.volatility_spike_threshold = volatility_spike_threshold

        # State tracking
        self.consecutive_losses = 0
        self.daily_pnl = 0.0
        self.daily_start_equity = account_equity
        self.last_reset_date = None
        self.recent_trades = deque(maxlen=100)
        self.kill_switch_active = False
        self.kill_switch_reason = None

        print(f"[RISK MGR] Initialized with:")
        print(f"           Account Equity: ${account_equity:,.2f}")
        print(f"           Max Risk/Trade: {max_risk_per_trade*100}%")
        print(f"           ATR Stop: {atr_stop_multiplier}x")
        print(f"           ATR Target: {atr_target_multiplier}x")
        print(f"           MEP Giveback: {mep_giveback_atr}x ATR")
        print(f"           ADX Minimum: {adx_minimum}")
        print(f"           Max Consecutive Losses: {max_consecutive_losses}")

    def reset_daily(self, current_date):
        """Reset daily tracking"""
        if self.last_reset_date is None or current_date.date() != self.last_reset_date:
            self.last_reset_date = current_date.date()
            self.daily_pnl = 0.0
            self.daily_start_equity = self.account_equity
            print(f"\n[RISK MGR] Daily reset | Date: {current_date.date()} | Equity: ${self.account_equity:,.2f}")

    def check_trading_allowed(self, current_bar, current_date):
        """
        Pre-trade gate: Check if trading is allowed

        Returns: (allowed: bool, reason: str)
        """
        self.reset_daily(current_date)

        # Check kill switch
        if self.kill_switch_active:
            return False, f"Kill switch active: {self.kill_switch_reason}"

        # Check consecutive losses
        if self.consecutive_losses >= self.max_consecutive_losses:
            self.kill_switch_active = True
            self.kill_switch_reason = f"{self.consecutive_losses} consecutive losses"
            return False, self.kill_switch_reason

        # Check daily loss limit
        daily_loss_pct = self.daily_pnl / self.daily_start_equity
        if daily_loss_pct < -self.max_daily_loss_pct:
            self.kill_switch_active = True
            self.kill_switch_reason = f"Daily loss limit hit: {daily_loss_pct*100:.2f}%"
            return False, self.kill_switch_reason

        # Check ATR availability
        if pd.isna(current_bar['atr']):
            return False, "ATR not available"

        # Check ADX minimum
        if 'adx' in current_bar:
            adx = current_bar['adx']
            if not pd.isna(adx) and adx < self.adx_minimum:
                return False, f"ADX too low: {adx:.1f} < {self.adx_minimum}"

        return True, "OK"

    def calculate_position_size(self, entry_price, stop_price, current_bar, ml_confidence=1.0):
        """
        Calculate position size based on:
        - Risk per trade (% of equity)
        - ATR volatility adjustment
        - ADX trend strength adjustment
        - ML confidence scalar

        Returns: position_size in BTC
        """
        # Base risk amount
        risk_amount = self.account_equity * self.max_risk_per_trade

        # Risk per unit
        risk_per_unit = abs(entry_price - stop_price)

        if risk_per_unit == 0:
            return 0.0

        # Base position size
        base_size = risk_amount / risk_per_unit

        # ADX scaling
        adx_scalar = 1.0
        if 'adx' in current_bar and not pd.isna(current_bar['adx']):
            adx = current_bar['adx']
            if adx < self.adx_full_size:
                # Reduce size if trend is weak
                adx_scalar = 0.5 + 0.5 * (adx / self.adx_full_size)

        # Volatility spike suppression
        atr = current_bar['atr']
        atr_ma = current_bar.get('atr_ma', atr)
        if not pd.isna(atr_ma) and atr_ma > 0:
            atr_ratio = atr / atr_ma
            if atr_ratio > self.volatility_spike_threshold:
                vol_scalar = 1.0 / atr_ratio  # Reduce size proportionally
            else:
                vol_scalar = 1.0
        else:
            vol_scalar = 1.0

        # ML confidence scaling (0.5 to 1.0)
        ml_scalar = 0.5 + 0.5 * ml_confidence

        # Final position size
        final_size = base_size * adx_scalar * vol_scalar * ml_scalar

        # Cap at reasonable maximum (e.g., 0.1 BTC)
        final_size = min(final_size, 0.1)

        return final_size

    def get_stop_and_target(self, entry_price, direction, atr):
        """
        Calculate initial stop loss and take profit based on ATR

        Args:
            entry_price: Entry price
            direction: 'LONG' or 'SHORT'
            atr: Current ATR value

        Returns: (stop_price, target_price)
        """
        if direction == 'LONG':
            stop = entry_price - (atr * self.atr_stop_multiplier)
            target = entry_price + (atr * self.atr_target_multiplier)
        else:  # SHORT
            stop = entry_price + (atr * self.atr_stop_multiplier)
            target = entry_price - (atr * self.atr_target_multiplier)

        return stop, target

    def check_mep_exit(self, position, current_price, atr):
        """
        Maximum Excursion Protection (MEP)

        Exit if unrealized profit gives back more than threshold

        Returns: (should_exit: bool, reason: str)
        """
        if position is None:
            return False, ""

        # Calculate current P&L
        if position['type'] == 'LONG':
            current_pnl = (current_price - position['entry_price']) * position['qty']
        else:
            current_pnl = (position['entry_price'] - current_price) * position['qty']

        # Track peak P&L
        if 'peak_pnl' not in position:
            position['peak_pnl'] = current_pnl
        else:
            position['peak_pnl'] = max(position['peak_pnl'], current_pnl)

        # Check if we're in profit
        if position['peak_pnl'] <= 0:
            return False, ""

        # Check if we've reached trail activation threshold
        peak_pnl_atr = position['peak_pnl'] / (atr * position['qty'])

        if peak_pnl_atr < self.atr_trail_activation:
            return False, ""  # Not enough profit yet

        # Calculate giveback
        giveback = position['peak_pnl'] - current_pnl
        giveback_atr = giveback / (atr * position['qty'])

        # Exit if giveback exceeds threshold
        if giveback_atr > self.mep_giveback_atr:
            return True, f"MEP: Giveback {giveback_atr:.2f} ATR (peak: {peak_pnl_atr:.2f} ATR)"

        return False, ""

    def update_equity(self, trade_pnl):
        """Update equity and tracking after trade close"""
        self.account_equity += trade_pnl
        self.daily_pnl += trade_pnl

        # Track consecutive losses
        if trade_pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        # Store trade
        self.recent_trades.append({
            'pnl': trade_pnl,
            'timestamp': datetime.now()
        })

    def get_statistics(self):
        """Get current risk management statistics"""
        daily_loss_pct = self.daily_pnl / self.daily_start_equity if self.daily_start_equity > 0 else 0
        total_return = (self.account_equity - self.starting_equity) / self.starting_equity

        return {
            'equity': self.account_equity,
            'daily_pnl': self.daily_pnl,
            'daily_loss_pct': daily_loss_pct,
            'total_return': total_return,
            'consecutive_losses': self.consecutive_losses,
            'kill_switch': self.kill_switch_active,
            'recent_trades': len(self.recent_trades)
        }

    def print_status(self):
        """Print current risk management status"""
        stats = self.get_statistics()

        print(f"\n[RISK STATUS]")
        print(f"  Equity: ${stats['equity']:,.2f} ({stats['total_return']*100:+.2f}%)")
        print(f"  Daily P&L: ${stats['daily_pnl']:+,.2f} ({stats['daily_loss_pct']*100:+.2f}%)")
        print(f"  Consecutive Losses: {stats['consecutive_losses']}")
        print(f"  Kill Switch: {'ACTIVE' if stats['kill_switch'] else 'OK'}")
        if self.kill_switch_active:
            print(f"  Reason: {self.kill_switch_reason}")


def calculate_adx(df, period=14):
    """
    Calculate ADX (Average Directional Index)

    ADX measures trend strength (0-100)
    - Below 20: Weak/no trend (choppy)
    - 20-40: Strong trend
    - Above 40: Very strong trend
    """
    # Calculate True Range
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)

    # Calculate Directional Movement
    df['plus_dm'] = np.where((df['high'] - df['high'].shift(1)) > (df['low'].shift(1) - df['low']),
                              df['high'] - df['high'].shift(1), 0)
    df['plus_dm'] = np.where(df['plus_dm'] < 0, 0, df['plus_dm'])

    df['minus_dm'] = np.where((df['low'].shift(1) - df['low']) > (df['high'] - df['high'].shift(1)),
                               df['low'].shift(1) - df['low'], 0)
    df['minus_dm'] = np.where(df['minus_dm'] < 0, 0, df['minus_dm'])

    # Smooth the values
    df['tr_smooth'] = df['tr'].rolling(period).sum()
    df['plus_dm_smooth'] = df['plus_dm'].rolling(period).sum()
    df['minus_dm_smooth'] = df['minus_dm'].rolling(period).sum()

    # Calculate Directional Indicators
    df['plus_di'] = 100 * df['plus_dm_smooth'] / df['tr_smooth']
    df['minus_di'] = 100 * df['minus_dm_smooth'] / df['tr_smooth']

    # Calculate DX and ADX
    df['dx'] = 100 * abs(df['plus_di'] - df['minus_di']) / (df['plus_di'] + df['minus_di'])
    df['adx'] = df['dx'].rolling(period).mean()

    # Clean up intermediate columns
    df.drop(['h-l', 'h-pc', 'l-pc', 'tr', 'plus_dm', 'minus_dm',
             'tr_smooth', 'plus_dm_smooth', 'minus_dm_smooth',
             'plus_di', 'minus_di', 'dx'], axis=1, inplace=True)

    return df


def add_atr_ma(df, atr_ma_period=20):
    """Add ATR moving average for volatility regime detection"""
    if 'atr' in df.columns:
        df['atr_ma'] = df['atr'].rolling(atr_ma_period).mean()
        df['atr_percentile'] = df['atr'].rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 50
        ) * 100
    return df


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("RISK MANAGEMENT MODULE - TESTING")
    print("="*80)

    # Initialize risk manager
    rm = RiskManager(
        account_equity=100000,
        max_risk_per_trade=0.02,
        atr_stop_multiplier=1.0,
        atr_target_multiplier=1.5,
        mep_giveback_atr=0.5,
        adx_minimum=15,
        max_consecutive_losses=3,
        max_daily_loss_pct=0.05
    )

    # Simulate market bar
    test_bar = {
        'close': 95000,
        'atr': 2000,
        'atr_ma': 1800,
        'adx': 25
    }

    # Test 1: Check if trading is allowed
    print(f"\n[TEST 1] Check trading allowed")
    allowed, reason = rm.check_trading_allowed(test_bar, datetime.now())
    print(f"  Allowed: {allowed} | Reason: {reason}")

    # Test 2: Calculate position size
    print(f"\n[TEST 2] Calculate position size")
    entry_price = 95000
    stop_price, target_price = rm.get_stop_and_target(entry_price, 'LONG', test_bar['atr'])
    print(f"  Entry: ${entry_price:,.2f}")
    print(f"  Stop: ${stop_price:,.2f} ({abs(entry_price-stop_price):,.2f} risk)")
    print(f"  Target: ${target_price:,.2f} ({abs(target_price-entry_price):,.2f} profit)")

    position_size = rm.calculate_position_size(entry_price, stop_price, test_bar, ml_confidence=0.8)
    print(f"  Position Size: {position_size:.4f} BTC")

    # Test 3: MEP check
    print(f"\n[TEST 3] MEP check")
    test_position = {
        'type': 'LONG',
        'entry_price': 95000,
        'qty': 0.01,
        'peak_pnl': 600  # Made $600 peak
    }

    current_price = 96500  # Currently up $1500
    should_exit, exit_reason = rm.check_mep_exit(test_position, current_price, test_bar['atr'])
    print(f"  Current Price: ${current_price:,.2f}")
    print(f"  Current P&L: ${(current_price - test_position['entry_price']) * test_position['qty']:,.2f}")
    print(f"  Peak P&L: ${test_position['peak_pnl']:,.2f}")
    print(f"  Should Exit: {should_exit} | {exit_reason}")

    # Test 4: Simulate trades
    print(f"\n[TEST 4] Simulate trades with losses")
    for i in range(4):
        trade_pnl = -200  # Losing trade
        rm.update_equity(trade_pnl)
        print(f"  Trade {i+1}: ${trade_pnl:+,.2f} | Consecutive Losses: {rm.consecutive_losses}")

        allowed, reason = rm.check_trading_allowed(test_bar, datetime.now())
        if not allowed:
            print(f"  [KILL SWITCH] {reason}")
            break

    # Final status
    rm.print_status()

    print(f"\n{'='*80}")
    print("Risk management module test complete")
    print(f"{'='*80}\n")
