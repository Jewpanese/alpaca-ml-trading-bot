# regime_classifier.py - Volatility Regime Classification for BTC
# Determines market state BEFORE generating signals

import pandas as pd
import numpy as np
from enum import Enum


class VolatilityRegime(Enum):
    """Volatility states"""
    COMPRESSION = "COMPRESSION"  # Low volatility, consolidation
    NORMAL = "NORMAL"            # Average volatility
    EXPANSION = "EXPANSION"      # High volatility, breakout potential


class TrendRegime(Enum):
    """Trend states"""
    CHOPPY = "CHOPPY"           # Low ADX, no directional bias
    WEAK_TREND = "WEAK_TREND"   # Emerging trend
    STRONG_TREND = "STRONG_TREND"  # Clear directional move


class MarketRegime(Enum):
    """Combined market states"""
    NO_TRADE = "NO_TRADE"                    # Chop + low vol
    COMPRESSION_RANGE = "COMPRESSION_RANGE"  # Low vol + weak trend
    NORMAL_TREND = "NORMAL_TREND"            # Normal vol + trend
    EXPANSION_TREND = "EXPANSION_TREND"      # High vol + strong trend
    PANIC = "PANIC"                          # High vol + no trend (danger)
    SCALP_ONLY = "SCALP_ONLY"                # High vol + weak trend


class RegimeClassifier:
    """
    Classifies market regime based on volatility and trend strength.

    This determines WHAT strategy to use, not WHEN to trade.

    Regimes:
    - NO_TRADE: Compression + choppy (ADX < 15, ATR < 30th percentile)
    - COMPRESSION_RANGE: Low vol + weak trend (wait for breakout)
    - NORMAL_TREND: Normal vol + trend (ideal for trend following)
    - EXPANSION_TREND: High vol + strong trend (ride the wave)
    - PANIC: High vol + no trend (avoid or scalp very short)
    - SCALP_ONLY: High vol + weak trend (quick in/out only)
    """

    def __init__(self,
                 atr_compression_threshold=30,    # ATR percentile
                 atr_expansion_threshold=70,       # ATR percentile
                 adx_choppy_threshold=15,         # ADX value
                 adx_strong_threshold=25          # ADX value
                 ):

        self.atr_compression = atr_compression_threshold
        self.atr_expansion = atr_expansion_threshold
        self.adx_choppy = adx_choppy_threshold
        self.adx_strong = adx_strong_threshold

        print(f"[REGIME] Classifier initialized:")
        print(f"         ATR Compression: <{atr_compression_threshold}th percentile")
        print(f"         ATR Expansion: >{atr_expansion_threshold}th percentile")
        print(f"         ADX Choppy: <{adx_choppy_threshold}")
        print(f"         ADX Strong: >{adx_strong_threshold}")

    def classify_volatility(self, atr_percentile):
        """Classify volatility regime"""
        if atr_percentile < self.atr_compression:
            return VolatilityRegime.COMPRESSION
        elif atr_percentile > self.atr_expansion:
            return VolatilityRegime.EXPANSION
        else:
            return VolatilityRegime.NORMAL

    def classify_trend(self, adx):
        """Classify trend regime"""
        if adx < self.adx_choppy:
            return TrendRegime.CHOPPY
        elif adx > self.adx_strong:
            return TrendRegime.STRONG_TREND
        else:
            return TrendRegime.WEAK_TREND

    def classify_market(self, atr_percentile, adx):
        """
        Classify overall market regime

        Returns: (regime, trade_allowed, position_scalar, notes)
        """
        vol_regime = self.classify_volatility(atr_percentile)
        trend_regime = self.classify_trend(adx)

        # Decision matrix
        if vol_regime == VolatilityRegime.COMPRESSION:
            if trend_regime == TrendRegime.CHOPPY:
                return MarketRegime.NO_TRADE, False, 0.0, "Compression + Chop = No edge"
            else:
                return MarketRegime.COMPRESSION_RANGE, True, 0.5, "Wait for breakout, small size"

        elif vol_regime == VolatilityRegime.NORMAL:
            if trend_regime == TrendRegime.CHOPPY:
                return MarketRegime.NO_TRADE, False, 0.0, "Choppy market, no trend"
            elif trend_regime == TrendRegime.WEAK_TREND:
                return MarketRegime.NORMAL_TREND, True, 0.75, "Normal conditions, moderate size"
            else:  # STRONG_TREND
                return MarketRegime.NORMAL_TREND, True, 1.0, "Ideal: Normal vol + strong trend"

        else:  # EXPANSION
            if trend_regime == TrendRegime.CHOPPY:
                return MarketRegime.PANIC, False, 0.0, "High vol + no trend = Panic"
            elif trend_regime == TrendRegime.WEAK_TREND:
                return MarketRegime.SCALP_ONLY, True, 0.5, "High vol + weak trend = Quick scalps only"
            else:  # STRONG_TREND
                return MarketRegime.EXPANSION_TREND, True, 1.0, "Expansion + trend = Ride it"

    def get_strategy_rules(self, regime):
        """
        Get trading rules for each regime

        Returns: dict with strategy parameters
        """
        rules = {
            MarketRegime.NO_TRADE: {
                'allow_trade': False,
                'position_scalar': 0.0,
                'stop_multiplier': 1.0,
                'target_multiplier': 1.5,
                'max_hold_hours': 24,
                'notes': 'No trading - wait for regime change'
            },

            MarketRegime.COMPRESSION_RANGE: {
                'allow_trade': True,
                'position_scalar': 0.5,
                'stop_multiplier': 0.75,    # Tighter stops
                'target_multiplier': 1.2,    # Smaller targets
                'max_hold_hours': 12,
                'notes': 'Range trading only, expect breakout soon'
            },

            MarketRegime.NORMAL_TREND: {
                'allow_trade': True,
                'position_scalar': 1.0,
                'stop_multiplier': 1.0,
                'target_multiplier': 1.5,
                'max_hold_hours': 48,
                'notes': 'Ideal conditions - full size'
            },

            MarketRegime.EXPANSION_TREND: {
                'allow_trade': True,
                'position_scalar': 1.0,
                'stop_multiplier': 1.25,    # Wider stops for volatility
                'target_multiplier': 2.0,    # Bigger targets
                'max_hold_hours': 24,
                'notes': 'Strong move - ride the trend'
            },

            MarketRegime.PANIC: {
                'allow_trade': False,
                'position_scalar': 0.0,
                'stop_multiplier': 1.0,
                'target_multiplier': 1.5,
                'max_hold_hours': 0,
                'notes': 'Panic - stay flat or very short scalps'
            },

            MarketRegime.SCALP_ONLY: {
                'allow_trade': True,
                'position_scalar': 0.5,
                'stop_multiplier': 0.5,     # Very tight stops
                'target_multiplier': 0.8,    # Quick profits
                'max_hold_hours': 4,
                'notes': 'Scalp only - quick in/out'
            }
        }

        return rules.get(regime, rules[MarketRegime.NO_TRADE])

    def print_regime_analysis(self, current_bar):
        """Print current regime analysis"""
        atr_pct = current_bar.get('atr_percentile', 50)
        adx = current_bar.get('adx', 15)

        regime, allowed, scalar, notes = self.classify_market(atr_pct, adx)
        rules = self.get_strategy_rules(regime)

        print(f"\n[REGIME ANALYSIS]")
        print(f"  ATR Percentile: {atr_pct:.1f}")
        print(f"  ADX: {adx:.1f}")
        print(f"  Regime: {regime.value}")
        print(f"  Trading Allowed: {allowed}")
        print(f"  Position Scalar: {scalar:.2f}")
        print(f"  Notes: {notes}")
        print(f"\n  Strategy Rules:")
        for key, value in rules.items():
            print(f"    {key}: {value}")


def add_regime_features(df):
    """
    Add regime classification features to dataframe

    Requires: atr, adx columns
    """
    # ATR percentile (rolling 100 bars)
    if 'atr' in df.columns:
        df['atr_percentile'] = df['atr'].rolling(100, min_periods=20).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100 if len(x) > 0 else 50
        )
    else:
        df['atr_percentile'] = 50

    # Classify regimes
    classifier = RegimeClassifier()

    regimes = []
    for _, row in df.iterrows():
        atr_pct = row.get('atr_percentile', 50)
        adx = row.get('adx', 15)
        regime, _, _, _ = classifier.classify_market(atr_pct, adx)
        regimes.append(regime.value)

    df['regime'] = regimes

    return df


# Example usage and testing
if __name__ == "__main__":
    print("="*80)
    print("REGIME CLASSIFIER - TESTING")
    print("="*80)

    classifier = RegimeClassifier()

    # Test scenarios
    test_cases = [
        {"name": "Low vol + choppy", "atr_pct": 20, "adx": 10},
        {"name": "Low vol + trending", "atr_pct": 25, "adx": 28},
        {"name": "Normal vol + weak trend", "atr_pct": 50, "adx": 18},
        {"name": "Normal vol + strong trend", "atr_pct": 55, "adx": 30},
        {"name": "High vol + choppy (PANIC)", "atr_pct": 85, "adx": 12},
        {"name": "High vol + weak trend", "atr_pct": 75, "adx": 20},
        {"name": "High vol + strong trend", "atr_pct": 90, "adx": 35},
    ]

    for test in test_cases:
        print(f"\n[TEST] {test['name']}")
        print(f"       ATR Percentile: {test['atr_pct']}")
        print(f"       ADX: {test['adx']}")

        regime, allowed, scalar, notes = classifier.classify_market(
            test['atr_pct'], test['adx']
        )

        print(f"       --> Regime: {regime.value}")
        print(f"       --> Trade Allowed: {allowed}")
        print(f"       --> Position Scalar: {scalar:.2f}")
        print(f"       --> {notes}")

        rules = classifier.get_strategy_rules(regime)
        print(f"       --> Stop Mult: {rules['stop_multiplier']:.2f}x")
        print(f"       --> Target Mult: {rules['target_multiplier']:.2f}x")
        print(f"       --> Max Hold: {rules['max_hold_hours']}h")

    print(f"\n{'='*80}")
    print("Regime classifier test complete")
    print(f"{'='*80}\n")
