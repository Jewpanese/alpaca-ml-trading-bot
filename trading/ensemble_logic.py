# ensemble_logic.py - Model Confidence & Disagreement Logic
# Turns ensemble chaos into structured decisions

import numpy as np
from enum import Enum


class EnsembleDecision(Enum):
    """Ensemble decision types"""
    STRONG_BUY = "STRONG_BUY"      # All agree bullish
    WEAK_BUY = "WEAK_BUY"          # Majority bullish
    HOLD = "HOLD"                  # Disagreement or neutral
    WEAK_SELL = "WEAK_SELL"        # Majority bearish
    STRONG_SELL = "STRONG_SELL"    # All agree bearish
    VETO = "VETO"                  # Too much disagreement


class EnsembleAggregator:
    """
    Aggregates predictions from multiple models with confidence weighting.

    Handles:
    - Model agreement/disagreement
    - Confidence decay over time
    - Veto logic when models conflict
    - Dynamic weight adjustment

    Models vote: -1 (SELL), 0 (HOLD), +1 (BUY)
    Each vote has confidence: 0.0 to 1.0
    """

    def __init__(self,
                 min_agreement_threshold=0.6,     # 60% agreement needed
                 veto_threshold=0.4,              # Below 40% agreement = veto
                 confidence_decay_per_hour=0.02,  # Confidence decays 2% per hour
                 min_confidence=0.3               # Don't trade below 30% confidence
                 ):

        self.min_agreement = min_agreement_threshold
        self.veto_threshold = veto_threshold
        self.decay_rate = confidence_decay_per_hour
        self.min_confidence = min_confidence

        print(f"[ENSEMBLE] Aggregator initialized:")
        print(f"           Min Agreement: {min_agreement_threshold*100}%")
        print(f"           Veto Threshold: <{veto_threshold*100}%")
        print(f"           Confidence Decay: {confidence_decay_per_hour*100}%/hour")
        print(f"           Min Confidence: {min_confidence*100}%")

    def aggregate_predictions(self, model_predictions, model_weights=None):
        """
        Aggregate predictions from multiple models.

        Args:
            model_predictions: List of (signal, confidence) tuples
                signal: -1 (SELL), 0 (HOLD), +1 (BUY)
                confidence: 0.0 to 1.0

            model_weights: Optional dict of model weights (default: equal)

        Returns:
            (decision, final_confidence, agreement_score, notes)
        """
        if not model_predictions or len(model_predictions) == 0:
            return EnsembleDecision.HOLD, 0.0, 0.0, "No predictions"

        # Parse predictions
        signals = []
        confidences = []

        for pred in model_predictions:
            if isinstance(pred, tuple) and len(pred) == 2:
                signal, confidence = pred
            else:
                signal, confidence = pred, 0.5

            signals.append(signal)
            confidences.append(confidence)

        signals = np.array(signals)
        confidences = np.array(confidences)

        # Apply model weights
        if model_weights is None:
            weights = np.ones(len(signals)) / len(signals)
        else:
            weights = np.array([model_weights.get(i, 1.0) for i in range(len(signals))])
            weights = weights / weights.sum()  # Normalize

        # Weighted average signal
        weighted_signal = np.sum(signals * weights * confidences) / np.sum(weights * confidences)

        # Calculate agreement (how aligned are the models?)
        # Agreement = 1.0 if all vote same direction, 0.0 if completely split
        if len(signals) > 1:
            # Standard deviation of signals (normalized)
            signal_std = np.std(signals)
            max_std = 1.0  # Max std when signals are [-1, +1]
            agreement_score = 1.0 - (signal_std / max_std)
        else:
            agreement_score = 1.0

        # Average confidence
        avg_confidence = np.mean(confidences)

        # Final confidence = agreement × average confidence
        final_confidence = agreement_score * avg_confidence

        # Decision logic
        if agreement_score < self.veto_threshold:
            decision = EnsembleDecision.VETO
            notes = f"Models disagree too much (agreement: {agreement_score:.2f})"

        elif final_confidence < self.min_confidence:
            decision = EnsembleDecision.HOLD
            notes = f"Confidence too low ({final_confidence:.2f})"

        else:
            # Determine direction
            if weighted_signal > 0.5:
                if agreement_score >= self.min_agreement:
                    decision = EnsembleDecision.STRONG_BUY
                    notes = "Strong buy signal"
                else:
                    decision = EnsembleDecision.WEAK_BUY
                    notes = "Weak buy signal"

            elif weighted_signal < -0.5:
                if agreement_score >= self.min_agreement:
                    decision = EnsembleDecision.STRONG_SELL
                    notes = "Strong sell signal"
                else:
                    decision = EnsembleDecision.WEAK_SELL
                    notes = "Weak sell signal"

            else:
                decision = EnsembleDecision.HOLD
                notes = "Neutral signal"

        return decision, final_confidence, agreement_score, notes

    def apply_confidence_decay(self, initial_confidence, hours_elapsed):
        """
        Apply time decay to confidence.

        Confidence decays over time as market conditions change.
        """
        decay_factor = (1.0 - self.decay_rate) ** hours_elapsed
        decayed_confidence = initial_confidence * decay_factor

        return max(decayed_confidence, 0.0)

    def should_exit_on_disagreement(self, current_position_type, new_predictions):
        """
        Check if we should exit current position due to model disagreement.

        Args:
            current_position_type: 'LONG' or 'SHORT'
            new_predictions: List of (signal, confidence) tuples

        Returns:
            (should_exit, reason)
        """
        decision, confidence, agreement, notes = self.aggregate_predictions(new_predictions)

        # Exit if strong opposite signal
        if current_position_type == 'LONG':
            if decision in [EnsembleDecision.STRONG_SELL, EnsembleDecision.WEAK_SELL]:
                return True, f"Opposite signal: {decision.value}"

        elif current_position_type == 'SHORT':
            if decision in [EnsembleDecision.STRONG_BUY, EnsembleDecision.WEAK_BUY]:
                return True, f"Opposite signal: {decision.value}"

        # Exit if models veto (too much disagreement)
        if decision == EnsembleDecision.VETO:
            return True, "Model disagreement veto"

        # Exit if confidence drops too low
        if confidence < self.min_confidence:
            return True, f"Confidence dropped to {confidence:.2f}"

        return False, "Hold position"

    def calculate_position_scalar(self, decision, confidence, agreement):
        """
        Calculate position size scalar based on ensemble decision.

        Returns: 0.0 to 1.0
        """
        if decision == EnsembleDecision.VETO:
            return 0.0

        if decision == EnsembleDecision.HOLD:
            return 0.0

        # Base scalar from confidence
        base_scalar = confidence

        # Boost for strong signals
        if decision in [EnsembleDecision.STRONG_BUY, EnsembleDecision.STRONG_SELL]:
            signal_boost = 1.2
        else:  # WEAK signals
            signal_boost = 0.8

        # Agreement boost
        agreement_boost = 0.5 + 0.5 * agreement

        final_scalar = base_scalar * signal_boost * agreement_boost

        # Cap at 1.0
        return min(final_scalar, 1.0)


def simulate_model_predictions(scenario="aligned"):
    """Generate test predictions for different scenarios"""

    scenarios = {
        "aligned": [
            (1, 0.8),   # Model 1: BUY, 80% confident
            (1, 0.7),   # Model 2: BUY, 70% confident
            (1, 0.9),   # Model 3: BUY, 90% confident
        ],

        "weak_aligned": [
            (1, 0.5),   # Model 1: BUY, 50% confident
            (1, 0.4),   # Model 2: BUY, 40% confident
            (0, 0.6),   # Model 3: HOLD, 60% confident
        ],

        "disagreement": [
            (1, 0.8),   # Model 1: BUY, 80% confident
            (-1, 0.7),  # Model 2: SELL, 70% confident
            (0, 0.5),   # Model 3: HOLD, 50% confident
        ],

        "strong_disagreement": [
            (1, 0.9),   # Model 1: BUY, 90% confident
            (-1, 0.9),  # Model 2: SELL, 90% confident
            (-1, 0.8),  # Model 3: SELL, 80% confident
        ],

        "neutral": [
            (0, 0.6),   # Model 1: HOLD
            (0, 0.5),   # Model 2: HOLD
            (0, 0.7),   # Model 3: HOLD
        ],

        "low_confidence": [
            (1, 0.2),   # Model 1: BUY, 20% confident
            (1, 0.3),   # Model 2: BUY, 30% confident
            (1, 0.1),   # Model 3: BUY, 10% confident
        ]
    }

    return scenarios.get(scenario, scenarios["aligned"])


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("ENSEMBLE AGGREGATOR - TESTING")
    print("="*80)

    aggregator = EnsembleAggregator()

    test_scenarios = [
        "aligned",
        "weak_aligned",
        "disagreement",
        "strong_disagreement",
        "neutral",
        "low_confidence"
    ]

    for scenario in test_scenarios:
        print(f"\n[TEST] Scenario: {scenario.upper()}")

        predictions = simulate_model_predictions(scenario)

        print(f"       Model Predictions:")
        for i, (signal, conf) in enumerate(predictions, 1):
            signal_str = {1: "BUY", 0: "HOLD", -1: "SELL"}[signal]
            print(f"         Model {i}: {signal_str:4s} @ {conf*100:.0f}% confidence")

        decision, confidence, agreement, notes = aggregator.aggregate_predictions(predictions)

        print(f"\n       Ensemble Decision: {decision.value}")
        print(f"       Final Confidence: {confidence:.2f}")
        print(f"       Agreement Score: {agreement:.2f}")
        print(f"       Notes: {notes}")

        scalar = aggregator.calculate_position_scalar(decision, confidence, agreement)
        print(f"       Position Scalar: {scalar:.2f}x")

    # Test confidence decay
    print(f"\n[TEST] Confidence Decay Over Time")
    initial_confidence = 0.8
    print(f"       Initial confidence: {initial_confidence:.2f}")

    for hours in [0, 1, 5, 10, 24, 48]:
        decayed = aggregator.apply_confidence_decay(initial_confidence, hours)
        print(f"       After {hours:2d} hours: {decayed:.3f} ({(1-decayed/initial_confidence)*100:+.1f}% decay)")

    # Test exit logic
    print(f"\n[TEST] Exit Logic for LONG Position")

    exit_scenarios = {
        "opposite_signal": simulate_model_predictions("strong_disagreement"),
        "veto": simulate_model_predictions("disagreement"),
        "low_confidence": simulate_model_predictions("low_confidence"),
        "hold": simulate_model_predictions("aligned")
    }

    for scenario_name, predictions in exit_scenarios.items():
        should_exit, reason = aggregator.should_exit_on_disagreement("LONG", predictions)
        print(f"       {scenario_name:20s}: Exit={str(should_exit):5s} | {reason}")

    print(f"\n{'='*80}")
    print("Ensemble aggregator test complete")
    print(f"{'='*80}\n")
