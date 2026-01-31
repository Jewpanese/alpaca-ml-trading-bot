# atr_protection.py - ATR-based Profit Protection System
# Dynamically adjusts stop-loss and take-profit based on market volatility

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class ProtectionLevels:
    """ATR-based protection levels for a position"""
    entry_price: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    atr_value: float
    direction: str  # 'LONG' or 'SHORT'


class ATRProtection:
    """
    ATR-based Profit Protection System

    Features:
    - Dynamic stop-loss based on ATR (adapts to volatility)
    - Take-profit targets using ATR multiples
    - Trailing stop for profit protection
    - Different parameters for long vs short positions
    """

    def __init__(
        self,
        atr_period: int = 14,
        stop_loss_atr_mult: float = 2.0,
        take_profit_atr_mult: float = 3.0,
        trailing_stop_atr_mult: float = 1.5
    ):
        """
        Args:
            atr_period: Period for ATR calculation (default: 14)
            stop_loss_atr_mult: ATR multiplier for stop-loss (default: 2.0)
            take_profit_atr_mult: ATR multiplier for take-profit (default: 3.0)
            trailing_stop_atr_mult: ATR multiplier for trailing stop (default: 1.5)
        """
        self.atr_period = atr_period
        self.stop_loss_mult = stop_loss_atr_mult
        self.take_profit_mult = take_profit_atr_mult
        self.trailing_mult = trailing_stop_atr_mult

        # Active position tracking
        self.active_position: Optional[ProtectionLevels] = None
        self.highest_price: Optional[float] = None  # For long trailing stop
        self.lowest_price: Optional[float] = None   # For short trailing stop

    def calculate_atr(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """Calculate Average True Range"""

        # True Range
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

        # ATR (exponential moving average of true range)
        atr = true_range.ewm(span=self.atr_period, adjust=False).mean()

        return atr

    def set_protection_levels(
        self,
        entry_price: float,
        atr_value: float,
        direction: str
    ) -> ProtectionLevels:
        """
        Set protection levels for a new position

        Args:
            entry_price: Entry price of position
            atr_value: Current ATR value
            direction: 'LONG' or 'SHORT'

        Returns:
            ProtectionLevels object with stop/target prices
        """

        if direction.upper() == 'LONG':
            # Long position
            stop_loss = entry_price - (atr_value * self.stop_loss_mult)
            take_profit = entry_price + (atr_value * self.take_profit_mult)
            trailing_stop = entry_price - (atr_value * self.trailing_mult)

            # Initialize tracking
            self.highest_price = entry_price

        elif direction.upper() == 'SHORT':
            # Short position
            stop_loss = entry_price + (atr_value * self.stop_loss_mult)
            take_profit = entry_price - (atr_value * self.take_profit_mult)
            trailing_stop = entry_price + (atr_value * self.trailing_mult)

            # Initialize tracking
            self.lowest_price = entry_price

        else:
            raise ValueError(f"Invalid direction: {direction}. Must be 'LONG' or 'SHORT'")

        protection = ProtectionLevels(
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trailing_stop=trailing_stop,
            atr_value=atr_value,
            direction=direction.upper()
        )

        self.active_position = protection

        return protection

    def update_trailing_stop(self, current_price: float, atr_value: float) -> Optional[float]:
        """
        Update trailing stop based on current price

        Args:
            current_price: Current market price
            atr_value: Current ATR value

        Returns:
            New trailing stop level (or None if no position)
        """

        if self.active_position is None:
            return None

        if self.active_position.direction == 'LONG':
            # Update highest price
            if current_price > self.highest_price:
                self.highest_price = current_price

                # Update trailing stop
                new_trailing = self.highest_price - (atr_value * self.trailing_mult)

                # Only move trailing stop up (never down)
                if new_trailing > self.active_position.trailing_stop:
                    self.active_position.trailing_stop = new_trailing

            return self.active_position.trailing_stop

        elif self.active_position.direction == 'SHORT':
            # Update lowest price
            if current_price < self.lowest_price:
                self.lowest_price = current_price

                # Update trailing stop
                new_trailing = self.lowest_price + (atr_value * self.trailing_mult)

                # Only move trailing stop down (never up)
                if new_trailing < self.active_position.trailing_stop:
                    self.active_position.trailing_stop = new_trailing

            return self.active_position.trailing_stop

    def check_exit(self, current_price: float) -> Tuple[bool, Optional[str]]:
        """
        Check if position should be exited

        Args:
            current_price: Current market price

        Returns:
            (should_exit, exit_reason)
        """

        if self.active_position is None:
            return False, None

        if self.active_position.direction == 'LONG':
            # Check stop loss
            if current_price <= self.active_position.stop_loss:
                return True, 'STOP_LOSS'

            # Check take profit
            if current_price >= self.active_position.take_profit:
                return True, 'TAKE_PROFIT'

            # Check trailing stop
            if current_price <= self.active_position.trailing_stop:
                return True, 'TRAILING_STOP'

        elif self.active_position.direction == 'SHORT':
            # Check stop loss
            if current_price >= self.active_position.stop_loss:
                return True, 'STOP_LOSS'

            # Check take profit
            if current_price >= self.active_position.take_profit:
                return True, 'TAKE_PROFIT'

            # Check trailing stop
            if current_price >= self.active_position.trailing_stop:
                return True, 'TRAILING_STOP'

        return False, None

    def close_position(self):
        """Close active position and reset tracking"""
        self.active_position = None
        self.highest_price = None
        self.lowest_price = None

    def get_position_pnl(self, current_price: float) -> Optional[float]:
        """
        Calculate current P&L for active position

        Returns:
            P&L as percentage (or None if no position)
        """

        if self.active_position is None:
            return None

        if self.active_position.direction == 'LONG':
            pnl = (current_price - self.active_position.entry_price) / self.active_position.entry_price

        elif self.active_position.direction == 'SHORT':
            pnl = (self.active_position.entry_price - current_price) / self.active_position.entry_price

        return pnl

    def has_active_position(self) -> bool:
        """Check if there's an active position"""
        return self.active_position is not None

    def get_protection_summary(self) -> Optional[dict]:
        """Get summary of current protection levels"""

        if self.active_position is None:
            return None

        return {
            'direction': self.active_position.direction,
            'entry_price': self.active_position.entry_price,
            'stop_loss': self.active_position.stop_loss,
            'take_profit': self.active_position.take_profit,
            'trailing_stop': self.active_position.trailing_stop,
            'atr_value': self.active_position.atr_value,
            'stop_loss_distance': abs(self.active_position.entry_price - self.active_position.stop_loss),
            'take_profit_distance': abs(self.active_position.take_profit - self.active_position.entry_price),
            'risk_reward_ratio': abs(self.active_position.take_profit - self.active_position.entry_price) / abs(self.active_position.entry_price - self.active_position.stop_loss)
        }


if __name__ == "__main__":
    print("="*80)
    print("ATR PROFIT PROTECTION SYSTEM")
    print("="*80)

    # Example usage
    protection = ATRProtection(
        atr_period=14,
        stop_loss_atr_mult=2.0,
        take_profit_atr_mult=3.0,
        trailing_stop_atr_mult=1.5
    )

    # Simulate a long position
    print("\n[EXAMPLE] Long Position at $100,000, ATR = $500")
    levels = protection.set_protection_levels(
        entry_price=100000,
        atr_value=500,
        direction='LONG'
    )

    print(f"\nEntry Price:      ${levels.entry_price:,.2f}")
    print(f"Stop Loss:        ${levels.stop_loss:,.2f}  ({levels.stop_loss_atr_mult}x ATR)")
    print(f"Take Profit:      ${levels.take_profit:,.2f}  ({levels.take_profit_atr_mult}x ATR)")
    print(f"Trailing Stop:    ${levels.trailing_stop:,.2f}  ({levels.trailing_mult}x ATR)")
    print(f"Risk/Reward:      {abs(levels.take_profit - levels.entry_price) / abs(levels.entry_price - levels.stop_loss):.2f}")

    # Simulate price movement
    print("\n[SIMULATION] Price moves to $101,000")
    protection.update_trailing_stop(101000, 500)
    should_exit, reason = protection.check_exit(101000)
    print(f"Exit? {should_exit}, Reason: {reason}")
    print(f"New Trailing Stop: ${protection.active_position.trailing_stop:,.2f}")
    print(f"Current P&L: {protection.get_position_pnl(101000)*100:.2f}%")
