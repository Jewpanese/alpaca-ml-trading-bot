# loss_defense.py - Loss Clustering Defense
# BTC doesn't bleed - it clusters losses. This system stops death spirals.

from datetime import datetime, timedelta
from collections import deque
from enum import Enum


class DefenseState(Enum):
    """Trading state based on recent performance"""
    NORMAL = "NORMAL"            # Normal trading
    CAUTIOUS = "CAUTIOUS"        # Recent losses, reduce aggression
    PAUSED = "PAUSED"            # Too many losses, pause trading
    EMERGENCY = "EMERGENCY"      # Emergency stop, manual intervention needed


class LossClusterDefense:
    """
    Detects and defends against loss clustering.

    Loss patterns in crypto:
    - 2-3 losses in quick succession (< 30 min)
    - 5+ losses in a day
    - Increasing loss sizes

    Defense mechanisms:
    - Gradual threshold tightening
    - Cool-down periods
    - Position size reduction
    - Emergency stops
    """

    def __init__(self,
                 quick_loss_window_minutes=30,
                 quick_loss_threshold=2,
                 daily_loss_threshold=5,
                 cooldown_after_losses_minutes=30,
                 emergency_loss_threshold=8,
                 loss_size_escalation_factor=1.5
                 ):

        # Configuration
        self.quick_window = quick_loss_window_minutes
        self.quick_threshold = quick_loss_threshold
        self.daily_threshold = daily_loss_threshold
        self.cooldown_minutes = cooldown_after_losses_minutes
        self.emergency_threshold = emergency_loss_threshold
        self.escalation_factor = loss_size_escalation_factor

        # State tracking
        self.recent_trades = deque(maxlen=100)
        self.current_state = DefenseState.NORMAL
        self.cooldown_until = None
        self.state_changed_at = None

        print(f"[LOSS DEFENSE] Initialized:")
        print(f"               Quick Loss: {quick_loss_threshold} in {quick_loss_window_minutes}min")
        print(f"               Daily Loss: {daily_loss_threshold} per day")
        print(f"               Cooldown: {cooldown_after_losses_minutes}min after losses")
        print(f"               Emergency: {emergency_loss_threshold} losses total")

    def record_trade(self, pnl, timestamp):
        """Record a trade result"""
        self.recent_trades.append({
            'pnl': pnl,
            'timestamp': timestamp,
            'is_loss': pnl < 0
        })

        # Update state based on new trade
        self._update_state(timestamp)

    def _update_state(self, current_time):
        """Update defense state based on recent performance"""
        # Count recent losses
        quick_losses = self._count_quick_losses(current_time)
        daily_losses = self._count_daily_losses(current_time)
        total_losses = sum(1 for t in self.recent_trades if t['is_loss'])

        # Check for loss size escalation
        escalating = self._check_loss_escalation()

        # Determine new state
        old_state = self.current_state

        if total_losses >= self.emergency_threshold:
            new_state = DefenseState.EMERGENCY

        elif quick_losses >= self.quick_threshold or escalating:
            new_state = DefenseState.PAUSED
            # Set cooldown
            self.cooldown_until = current_time + timedelta(minutes=self.cooldown_minutes)

        elif daily_losses >= self.daily_threshold:
            new_state = DefenseState.CAUTIOUS

        else:
            # Check if still in cooldown
            if self.cooldown_until and current_time < self.cooldown_until:
                new_state = DefenseState.PAUSED
            else:
                new_state = DefenseState.NORMAL
                self.cooldown_until = None

        # Update state if changed
        if new_state != old_state:
            self.current_state = new_state
            self.state_changed_at = current_time
            print(f"\n[LOSS DEFENSE] State change: {old_state.value} -> {new_state.value}")
            print(f"               Time: {current_time}")
            print(f"               Quick losses: {quick_losses}")
            print(f"               Daily losses: {daily_losses}")
            print(f"               Total losses: {total_losses}")

    def _count_quick_losses(self, current_time):
        """Count losses within quick loss window"""
        cutoff = current_time - timedelta(minutes=self.quick_window)
        return sum(1 for t in self.recent_trades
                   if t['is_loss'] and t['timestamp'] > cutoff)

    def _count_daily_losses(self, current_time):
        """Count losses in last 24 hours"""
        cutoff = current_time - timedelta(hours=24)
        return sum(1 for t in self.recent_trades
                   if t['is_loss'] and t['timestamp'] > cutoff)

    def _check_loss_escalation(self):
        """Check if loss sizes are increasing"""
        if len(self.recent_trades) < 3:
            return False

        # Get last 3 losing trades
        recent_losses = [abs(t['pnl']) for t in list(self.recent_trades)[-5:]
                        if t['is_loss']]

        if len(recent_losses) < 3:
            return False

        # Check if losses are escalating
        last_loss = recent_losses[-1]
        prev_loss = recent_losses[-2]

        if last_loss > prev_loss * self.escalation_factor:
            return True

        return False

    def check_trading_allowed(self, current_time):
        """
        Check if trading is currently allowed

        Returns: (allowed, reason, position_scalar)
        """
        self._update_state(current_time)

        if self.current_state == DefenseState.EMERGENCY:
            return False, "EMERGENCY STOP - Manual intervention required", 0.0

        elif self.current_state == DefenseState.PAUSED:
            if self.cooldown_until:
                remaining = (self.cooldown_until - current_time).total_seconds() / 60
                return False, f"Cooldown active ({remaining:.0f}min remaining)", 0.0
            else:
                return False, "Paused due to loss clustering", 0.0

        elif self.current_state == DefenseState.CAUTIOUS:
            return True, "Trading cautiously after losses", 0.5

        else:  # NORMAL
            return True, "Normal trading", 1.0

    def get_threshold_adjustment(self):
        """
        Get signal threshold adjustment based on state.

        Returns multiplier for signal threshold (higher = more conservative)
        """
        adjustments = {
            DefenseState.NORMAL: 1.0,      # Normal threshold
            DefenseState.CAUTIOUS: 1.3,    # 30% higher threshold
            DefenseState.PAUSED: 999.0,    # Effectively no trading
            DefenseState.EMERGENCY: 999.0  # No trading
        }

        return adjustments.get(self.current_state, 1.0)

    def get_position_size_scalar(self):
        """
        Get position size scalar based on state.

        Returns: 0.0 to 1.0
        """
        scalars = {
            DefenseState.NORMAL: 1.0,      # Full size
            DefenseState.CAUTIOUS: 0.5,    # Half size
            DefenseState.PAUSED: 0.0,      # No trading
            DefenseState.EMERGENCY: 0.0    # No trading
        }

        return scalars.get(self.current_state, 1.0)

    def reset_emergency(self):
        """Manual reset of emergency state (requires human intervention)"""
        if self.current_state == DefenseState.EMERGENCY:
            print(f"[LOSS DEFENSE] Emergency state reset manually")
            self.current_state = DefenseState.NORMAL
            self.recent_trades.clear()
            self.cooldown_until = None
        else:
            print(f"[LOSS DEFENSE] Not in emergency state, no reset needed")

    def get_status(self):
        """Get current defense status"""
        quick_losses = self._count_quick_losses(datetime.now())
        daily_losses = self._count_daily_losses(datetime.now())
        total_losses = sum(1 for t in self.recent_trades if t['is_loss'])

        return {
            'state': self.current_state.value,
            'quick_losses': quick_losses,
            'daily_losses': daily_losses,
            'total_losses': total_losses,
            'in_cooldown': self.cooldown_until is not None,
            'threshold_multiplier': self.get_threshold_adjustment(),
            'size_scalar': self.get_position_size_scalar()
        }

    def print_status(self):
        """Print current status"""
        status = self.get_status()

        print(f"\n[LOSS DEFENSE STATUS]")
        print(f"  State: {status['state']}")
        print(f"  Quick Losses ({self.quick_window}min): {status['quick_losses']}/{self.quick_threshold}")
        print(f"  Daily Losses (24h): {status['daily_losses']}/{self.daily_threshold}")
        print(f"  Total Losses: {status['total_losses']}/{self.emergency_threshold}")
        print(f"  In Cooldown: {status['in_cooldown']}")
        print(f"  Threshold Multiplier: {status['threshold_multiplier']:.2f}x")
        print(f"  Size Scalar: {status['size_scalar']:.2f}x")

        if self.cooldown_until:
            remaining = (self.cooldown_until - datetime.now()).total_seconds() / 60
            if remaining > 0:
                print(f"  Cooldown Remaining: {remaining:.0f} minutes")


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("LOSS CLUSTER DEFENSE - TESTING")
    print("="*80)

    defense = LossClusterDefense(
        quick_loss_window_minutes=30,
        quick_loss_threshold=2,
        daily_loss_threshold=5,
        cooldown_after_losses_minutes=30
    )

    # Simulate trades
    current_time = datetime.now()

    print(f"\n[SIMULATION] Starting trades at {current_time}")

    # Scenario 1: Quick loss cluster
    print(f"\n[SCENARIO 1] Quick loss cluster (2 losses in 10 minutes)")

    defense.record_trade(-100, current_time)
    print(f"  Trade 1: -$100")
    defense.print_status()

    current_time += timedelta(minutes=5)
    defense.record_trade(-150, current_time)
    print(f"\n  Trade 2: -$150 (5 min later)")
    defense.print_status()

    # Check if trading allowed
    allowed, reason, scalar = defense.check_trading_allowed(current_time)
    print(f"\n  Trading Allowed: {allowed}")
    print(f"  Reason: {reason}")
    print(f"  Position Scalar: {scalar}")

    # Scenario 2: Wait out cooldown
    print(f"\n[SCENARIO 2] Wait out cooldown period")
    current_time += timedelta(minutes=35)  # Past cooldown
    allowed, reason, scalar = defense.check_trading_allowed(current_time)
    print(f"  After 35 minutes:")
    print(f"  Trading Allowed: {allowed}")
    print(f"  Reason: {reason}")

    # Scenario 3: Winning trade
    print(f"\n[SCENARIO 3] Winning trade")
    defense.record_trade(+200, current_time)
    print(f"  Trade: +$200")
    defense.print_status()

    # Scenario 4: Daily loss threshold
    print(f"\n[SCENARIO 4] Daily loss threshold (5 losses in a day)")
    for i in range(5):
        current_time += timedelta(hours=2)
        defense.record_trade(-100, current_time)
        print(f"  Loss {i+1}: -$100")

    defense.print_status()
    allowed, reason, scalar = defense.check_trading_allowed(current_time)
    print(f"\n  Trading Allowed: {allowed}")
    print(f"  Reason: {reason}")
    print(f"  Position Scalar: {scalar}")

    # Scenario 5: Loss escalation
    print(f"\n[SCENARIO 5] Loss size escalation")
    defense.recent_trades.clear()  # Reset

    defense.record_trade(-100, current_time)
    current_time += timedelta(minutes=10)
    defense.record_trade(-180, current_time)  # 1.8x larger
    print(f"  Loss escalation detected")
    defense.print_status()

    print(f"\n{'='*80}")
    print("Loss defense test complete")
    print(f"{'='*80}\n")
