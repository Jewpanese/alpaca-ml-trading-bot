# risk_management.py - ATR-BASED PROFIT PROTECTION & UAM SYSTEM
# Ported from TopstepX ATR_profit_protection.py
# Adapted for BTC/USD crypto trading (24/7 sessions)

import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Position:
    """Represents an open trading position"""
    symbol: str
    side: str  # 'long' or 'short'
    entry_price: float
    size: float
    entry_time: datetime
    current_price: float
    atr: float
    peak_profit: float = 0.0
    scaled_out: float = 0.0  # Amount already scaled out


@dataclass
class SessionConfig:
    """Session-specific trading parameters"""
    name: str
    hours: Tuple[int, int]  # (start_hour, end_hour) in EST
    atr_multiplier: float
    confidence_threshold: float
    stop_loss_atr: float
    profit_target_atr: float


class ATRRiskManager:
    """
    ATR-Based Risk Management System (TopstepX Port)

    Features:
    - Dynamic stop-loss and profit targets based on ATR
    - Session-aware multipliers (ASIAN, LONDON, NY)
    - Profit protection with scaling (33%, 50% exits at profit levels)
    - Peak profit tracking with 1.0 ATR giveback allowance
    - UAM (Unrealized Account Movement) tracking
    """

    # Session profiles for crypto (24/7)
    SESSIONS = {
        'ASIAN': SessionConfig(
            name='ASIAN',
            hours=(18, 3),  # 18:00-03:00 EST
            atr_multiplier=1.6,  # Higher multiplier (lower volatility session)
            confidence_threshold=0.18,  # Moderate threshold
            stop_loss_atr=2.0,
            profit_target_atr=3.0
        ),
        'LONDON': SessionConfig(
            name='LONDON',
            hours=(3, 9),  # 03:00-09:00 EST
            atr_multiplier=1.2,  # Medium multiplier
            confidence_threshold=0.25,  # Higher threshold
            stop_loss_atr=2.0,
            profit_target_atr=3.0
        ),
        'NY_MORNING': SessionConfig(
            name='NY_MORNING',
            hours=(9, 16),  # 09:00-16:00 EST
            atr_multiplier=1.0,  # Normal volatility
            confidence_threshold=0.15,  # Lower threshold (more liquid)
            stop_loss_atr=2.0,
            profit_target_atr=3.0
        ),
        'NY_AFTERNOON': SessionConfig(
            name='NY_AFTERNOON',
            hours=(16, 18),  # 16:00-18:00 EST
            atr_multiplier=1.15,  # Slightly higher
            confidence_threshold=0.20,
            stop_loss_atr=2.0,
            profit_target_atr=3.0
        )
    }

    # Profit protection levels (ATR multiples)
    PROFIT_LEVELS = {
        1: {'atr_mult': 1.0, 'scale_out_pct': 0.33, 'trailing_atr': None},
        2: {'atr_mult': 1.5, 'scale_out_pct': 0.0, 'trailing_atr': 0.5},
        3: {'atr_mult': 2.5, 'scale_out_pct': 0.50, 'trailing_atr': 0.5},
        4: {'atr_mult': 3.5, 'scale_out_pct': 0.0, 'trailing_atr': 0.25},
        5: {'atr_mult': 5.0, 'scale_out_pct': 0.50, 'trailing_atr': 0.25}
    }

    # Peak profit giveback allowance (Dec 8, 2025 update: 1.0 ATR from 0.5 ATR)
    PEAK_DRAWDOWN_ATR = 1.0

    def __init__(self, tick_value: float = 1.0):
        """
        Initialize ATR Risk Manager

        Args:
            tick_value: Value of 1 tick in dollars (for crypto: $1 per $1 price move)
        """
        self.tick_value = tick_value
        self.position: Optional[Position] = None
        self.current_session: Optional[SessionConfig] = None

    def get_session(self, timestamp: datetime) -> SessionConfig:
        """
        Get current trading session based on timestamp

        Args:
            timestamp: Current time (EST timezone)

        Returns:
            SessionConfig for current session
        """
        hour = timestamp.hour

        # Check each session
        for session in self.SESSIONS.values():
            start, end = session.hours
            if start < end:  # Normal range
                if start <= hour < end:
                    return session
            else:  # Wraps midnight (like ASIAN 18-3)
                if hour >= start or hour < end:
                    return session

        # Default to NY_MORNING if no match
        return self.SESSIONS['NY_MORNING']

    def calculate_position_size(self, atr: float, account_size: float,
                                risk_pct: float = 0.02) -> float:
        """
        Calculate position size based on ATR and risk tolerance

        Args:
            atr: Current ATR value
            account_size: Total account value
            risk_pct: Risk percentage per trade (default: 2%)

        Returns:
            Position size in base currency
        """
        session = self.current_session or self.SESSIONS['NY_MORNING']

        # Risk amount = account * risk_pct
        risk_amount = account_size * risk_pct

        # Stop distance = stop_loss_atr * atr * session_multiplier
        stop_distance = session.stop_loss_atr * atr * session.atr_multiplier

        # Position size = risk_amount / stop_distance
        position_size = risk_amount / (stop_distance * self.tick_value)

        return position_size

    def open_position(self, symbol: str, side: str, entry_price: float,
                     size: float, atr: float, timestamp: datetime):
        """
        Open a new position

        Args:
            symbol: Trading symbol
            side: 'long' or 'short'
            entry_price: Entry price
            size: Position size
            atr: Current ATR
            timestamp: Entry timestamp
        """
        self.position = Position(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            size=size,
            entry_time=timestamp,
            current_price=entry_price,
            atr=atr,
            peak_profit=0.0,
            scaled_out=0.0
        )

        self.current_session = self.get_session(timestamp)

    def update_position(self, current_price: float, atr: float) -> Dict:
        """
        Update position and check for exit signals

        Args:
            current_price: Current market price
            atr: Current ATR value

        Returns:
            Dict with actions: {'stop_hit': bool, 'target_hit': bool,
                               'scale_out_pct': float, 'trailing_stop': float}
        """
        if not self.position:
            return {'stop_hit': False, 'target_hit': False,
                   'scale_out_pct': 0.0, 'trailing_stop': None}

        self.position.current_price = current_price
        self.position.atr = atr

        # Calculate unrealized P&L in ATR units
        if self.position.side == 'long':
            pnl = current_price - self.position.entry_price
        else:  # short
            pnl = self.position.entry_price - current_price

        pnl_atr = pnl / atr if atr > 0 else 0

        # Update peak profit
        if pnl_atr > self.position.peak_profit:
            self.position.peak_profit = pnl_atr

        # Check stop loss
        stop_distance = -self.current_session.stop_loss_atr * self.current_session.atr_multiplier
        if pnl_atr <= stop_distance:
            return {'stop_hit': True, 'target_hit': False,
                   'scale_out_pct': 0.0, 'trailing_stop': None,
                   'reason': f'Stop loss hit ({pnl_atr:.2f} ATR)'}

        # Check profit target
        target_distance = self.current_session.profit_target_atr * self.current_session.atr_multiplier
        if pnl_atr >= target_distance:
            return {'stop_hit': False, 'target_hit': True,
                   'scale_out_pct': 0.0, 'trailing_stop': None,
                   'reason': f'Profit target hit ({pnl_atr:.2f} ATR)'}

        # Check profit protection levels
        for level, config in self.PROFIT_LEVELS.items():
            level_atr = config['atr_mult'] * self.current_session.atr_multiplier

            if pnl_atr >= level_atr and config['scale_out_pct'] > 0:
                # Check if we've already scaled out at this level
                already_scaled = self.position.scaled_out
                if already_scaled < config['scale_out_pct']:
                    scale_amount = config['scale_out_pct'] - already_scaled
                    self.position.scaled_out += scale_amount
                    return {'stop_hit': False, 'target_hit': False,
                           'scale_out_pct': scale_amount,
                           'trailing_stop': config['trailing_atr'],
                           'reason': f'Profit protection Level {level} ({pnl_atr:.2f} ATR)'}

        # Check peak drawdown protection
        giveback = self.position.peak_profit - pnl_atr
        if giveback >= self.PEAK_DRAWDOWN_ATR:
            return {'stop_hit': False, 'target_hit': False,
                   'scale_out_pct': 0.0, 'trailing_stop': None,
                   'exit_all': True,
                   'reason': f'Peak drawdown exceeded ({giveback:.2f} ATR from peak {self.position.peak_profit:.2f} ATR)'}

        # No action needed
        return {'stop_hit': False, 'target_hit': False,
               'scale_out_pct': 0.0, 'trailing_stop': None}

    def close_position(self, exit_price: float) -> Dict:
        """
        Close position and return P&L

        Args:
            exit_price: Exit price

        Returns:
            Dict with P&L details
        """
        if not self.position:
            return {'pnl': 0.0, 'pnl_pct': 0.0, 'pnl_atr': 0.0}

        # Calculate P&L
        if self.position.side == 'long':
            pnl = (exit_price - self.position.entry_price) * self.position.size
        else:  # short
            pnl = (self.position.entry_price - exit_price) * self.position.size

        pnl_pct = pnl / (self.position.entry_price * self.position.size) * 100
        pnl_atr = pnl / (self.position.atr * self.position.size) if self.position.atr > 0 else 0

        result = {
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'pnl_atr': pnl_atr,
            'entry_price': self.position.entry_price,
            'exit_price': exit_price,
            'size': self.position.size,
            'side': self.position.side,
            'peak_profit_atr': self.position.peak_profit,
            'scaled_out': self.position.scaled_out
        }

        self.position = None
        return result

    def get_stop_loss_price(self) -> Optional[float]:
        """Get current stop loss price"""
        if not self.position:
            return None

        stop_distance = self.current_session.stop_loss_atr * self.position.atr * \
                       self.current_session.atr_multiplier

        if self.position.side == 'long':
            return self.position.entry_price - stop_distance
        else:  # short
            return self.position.entry_price + stop_distance

    def get_profit_target_price(self) -> Optional[float]:
        """Get current profit target price"""
        if not self.position:
            return None

        target_distance = self.current_session.profit_target_atr * self.position.atr * \
                         self.current_session.atr_multiplier

        if self.position.side == 'long':
            return self.position.entry_price + target_distance
        else:  # short
            return self.position.entry_price - target_distance

    def get_unrealized_pnl(self) -> float:
        """Get current unrealized P&L"""
        if not self.position:
            return 0.0

        if self.position.side == 'long':
            return (self.position.current_price - self.position.entry_price) * self.position.size
        else:  # short
            return (self.position.entry_price - self.position.current_price) * self.position.size


# ==================== TESTING & EXAMPLES ====================

if __name__ == '__main__':
    print("="*80)
    print("ATR RISK MANAGEMENT SYSTEM TEST")
    print("="*80)

    # Initialize risk manager
    rm = ATRRiskManager(tick_value=1.0)

    # Example: BTC trade
    print("\n[EXAMPLE] BTC/USD Long Trade")
    print("-"*80)

    # Open position
    entry_price = 50000.0
    atr = 500.0  # $500 ATR
    size = 0.1  # 0.1 BTC
    timestamp = datetime(2025, 12, 10, 20, 0)  # 8pm EST (ASIAN session)

    rm.open_position('BTC/USD', 'long', entry_price, size, atr, timestamp)

    print(f"Entry: ${entry_price:,.2f}")
    print(f"Size: {size} BTC")
    print(f"ATR: ${atr:.2f}")
    print(f"Session: {rm.current_session.name} (mult: {rm.current_session.atr_multiplier}×)")
    print(f"Stop Loss: ${rm.get_stop_loss_price():,.2f} ({rm.current_session.stop_loss_atr} ATR)")
    print(f"Profit Target: ${rm.get_profit_target_price():,.2f} ({rm.current_session.profit_target_atr} ATR)")

    # Simulate price movement
    print("\n[PRICE UPDATES]")
    test_prices = [50000, 50300, 50500, 50800, 51000, 51250, 51500, 50700]

    for price in test_prices:
        action = rm.update_position(price, atr)
        uam = rm.get_unrealized_pnl()

        print(f"\nPrice: ${price:,.2f} | UAM: ${uam:,.2f}")

        if action.get('scale_out_pct', 0) > 0:
            print(f"  ACTION: Scale out {action['scale_out_pct']*100:.0f}% - {action.get('reason')}")
        if action.get('exit_all'):
            print(f"  ACTION: Exit all - {action.get('reason')}")
            result = rm.close_position(price)
            print(f"  CLOSED: P&L ${result['pnl']:,.2f} ({result['pnl_atr']:.2f} ATR)")
            break
        if action['stop_hit']:
            print(f"  ACTION: Stop hit - {action.get('reason')}")
            result = rm.close_position(price)
            print(f"  CLOSED: P&L ${result['pnl']:,.2f} ({result['pnl_atr']:.2f} ATR)")
            break
        if action['target_hit']:
            print(f"  ACTION: Target hit - {action.get('reason')}")
            result = rm.close_position(price)
            print(f"  CLOSED: P&L ${result['pnl']:,.2f} ({result['pnl_atr']:.2f} ATR)")
            break

    print("\n" + "="*80)
