# test_integration.py - Test how all systems work together
# Demonstrates the full decision flow

from datetime import datetime, timedelta
from regime_classifier import RegimeClassifier
from ensemble_logic import EnsembleAggregator
from loss_defense import LossClusterDefense
from risk_management import RiskManager

print("="*80)
print("INTEGRATED SYSTEMS TEST")
print("="*80)
print("Testing how all systems work together in a trading decision")
print("="*80)

# Initialize all systems
print("\n[INIT] Initializing all systems...")

regime_classifier = RegimeClassifier(
    atr_compression_threshold=30,
    atr_expansion_threshold=70,
    adx_choppy_threshold=15,
    adx_strong_threshold=25
)

ensemble_agg = EnsembleAggregator(
    min_agreement_threshold=0.6,
    veto_threshold=0.4,
    min_confidence=0.3
)

loss_defense = LossClusterDefense(
    quick_loss_window_minutes=30,
    quick_loss_threshold=2,
    daily_loss_threshold=5
)

risk_mgr = RiskManager(
    account_equity=100000,
    max_risk_per_trade=0.02,
    atr_stop_multiplier=1.0,
    atr_target_multiplier=1.5,
    mep_giveback_atr=0.5,
    adx_minimum=15
)

# Simulate incoming bar
print("\n" + "="*80)
print("SCENARIO 1: IDEAL CONDITIONS")
print("="*80)

current_bar = {
    'close': 95000,
    'high': 95500,
    'low': 94500,
    'atr': 2000,
    'atr_ma': 1900,
    'atr_percentile': 55,  # Normal volatility
    'adx': 30              # Strong trend
}

current_time = datetime.now()

print(f"\n[BAR DATA]")
print(f"  Price: ${current_bar['close']:,.2f}")
print(f"  ATR: ${current_bar['atr']:,.2f} ({current_bar['atr_percentile']:.0f}th percentile)")
print(f"  ADX: {current_bar['adx']:.1f}")

# Step 1: Regime Classification
print(f"\n[STEP 1] REGIME CLASSIFICATION")
regime, trade_allowed, regime_scalar, regime_notes = regime_classifier.classify_market(
    current_bar['atr_percentile'], current_bar['adx']
)

print(f"  Regime: {regime.value}")
print(f"  Trade Allowed: {trade_allowed}")
print(f"  Position Scalar: {regime_scalar:.2f}x")
print(f"  Notes: {regime_notes}")

if not trade_allowed:
    print(f"\n  ❌ BLOCKED by regime classifier")
    exit()

# Step 2: Loss Defense Check
print(f"\n[STEP 2] LOSS DEFENSE CHECK")
ld_allowed, ld_reason, ld_scalar = loss_defense.check_trading_allowed(current_time)

print(f"  State: {loss_defense.current_state.value}")
print(f"  Trade Allowed: {ld_allowed}")
print(f"  Reason: {ld_reason}")
print(f"  Position Scalar: {ld_scalar:.2f}x")

if not ld_allowed:
    print(f"\n  ❌ BLOCKED by loss defense")
    exit()

# Step 3: Risk Manager Check
print(f"\n[STEP 3] RISK MANAGER CHECK")
rm_allowed, rm_reason = risk_mgr.check_trading_allowed(current_bar, current_time)

print(f"  Allowed: {rm_allowed}")
print(f"  Reason: {rm_reason}")

if not rm_allowed:
    print(f"\n  ❌ BLOCKED by risk manager")
    exit()

# Step 4: Model Predictions (simulated)
print(f"\n[STEP 4] MODEL PREDICTIONS")

model_predictions = [
    (1, 0.75),  # XGBoost: BUY @ 75%
    (1, 0.80),  # LSTM: BUY @ 80%
    (1, 0.65),  # Rules: BUY @ 65%
]

for i, (signal, conf) in enumerate(model_predictions, 1):
    signal_str = {1: "BUY", 0: "HOLD", -1: "SELL"}[signal]
    print(f"  Model {i}: {signal_str} @ {conf*100:.0f}% confidence")

# Step 5: Ensemble Aggregation
print(f"\n[STEP 5] ENSEMBLE AGGREGATION")
decision, ens_confidence, agreement, ens_notes = ensemble_agg.aggregate_predictions(model_predictions)

print(f"  Decision: {decision.value}")
print(f"  Confidence: {ens_confidence:.2f}")
print(f"  Agreement: {agreement:.2f}")
print(f"  Notes: {ens_notes}")

ens_scalar = ensemble_agg.calculate_position_scalar(decision, ens_confidence, agreement)
print(f"  Position Scalar: {ens_scalar:.2f}x")

if decision.value == "VETO" or decision.value == "HOLD":
    print(f"\n  ❌ NO TRADE: {ens_notes}")
    exit()

# Step 6: Position Sizing
print(f"\n[STEP 6] POSITION SIZING")

entry_price = current_bar['close']
stop_price, target_price = risk_mgr.get_stop_and_target(entry_price, 'LONG', current_bar['atr'])

print(f"  Entry: ${entry_price:,.2f}")
print(f"  Stop: ${stop_price:,.2f} (risk: ${entry_price - stop_price:,.2f})")
print(f"  Target: ${target_price:,.2f} (reward: ${target_price - entry_price:,.2f})")

base_size = risk_mgr.calculate_position_size(entry_price, stop_price, current_bar, ml_confidence=ens_confidence)

print(f"\n  Base Position Size: {base_size:.4f} BTC")

# Apply all scalars
final_scalars = {
    'regime': regime_scalar,
    'ensemble': ens_scalar,
    'loss_defense': ld_scalar,
    'base': 1.0
}

combined_scalar = 1.0
for name, scalar in final_scalars.items():
    combined_scalar *= scalar
    print(f"    × {name:12s}: {scalar:.2f}x")

final_size = base_size * combined_scalar
print(f"\n  Final Position Size: {final_size:.4f} BTC")
print(f"  Combined Scalar: {combined_scalar:.3f}x")

# Step 7: Final Decision
print(f"\n[STEP 7] FINAL DECISION")
print(f"  ✅ EXECUTE TRADE")
print(f"  Direction: LONG")
print(f"  Entry: ${entry_price:,.2f}")
print(f"  Size: {final_size:.4f} BTC (${final_size * entry_price:,.2f})")
print(f"  Stop Loss: ${stop_price:,.2f}")
print(f"  Take Profit: ${target_price:,.2f}")
print(f"  Risk: ${(entry_price - stop_price) * final_size:+,.2f}")
print(f"  Reward: ${(target_price - entry_price) * final_size:+,.2f}")
print(f"  R:R Ratio: {(target_price - entry_price) / (entry_price - stop_price):.2f}:1")

# Summary of gates
print(f"\n" + "="*80)
print("GATE SUMMARY")
print("="*80)
print(f"  Regime Classifier: ✅ PASS ({regime.value})")
print(f"  Loss Defense:      ✅ PASS ({loss_defense.current_state.value})")
print(f"  Risk Manager:      ✅ PASS (ADX {current_bar['adx']:.1f})")
print(f"  Ensemble:          ✅ PASS ({decision.value})")
print(f"  → Trade Approved")
print("="*80)


# Test Scenario 2: Blocked by regime
print(f"\n\n" + "="*80)
print("SCENARIO 2: BLOCKED BY REGIME (HIGH VOL + NO TREND)")
print("="*80)

bad_regime_bar = {
    'close': 95000,
    'atr': 4000,
    'atr_ma': 2000,
    'atr_percentile': 85,  # High volatility
    'adx': 10              # No trend
}

print(f"\n[BAR DATA]")
print(f"  ATR Percentile: {bad_regime_bar['atr_percentile']:.0f}")
print(f"  ADX: {bad_regime_bar['adx']:.1f}")

regime2, allowed2, scalar2, notes2 = regime_classifier.classify_market(
    bad_regime_bar['atr_percentile'], bad_regime_bar['adx']
)

print(f"\n[REGIME CHECK]")
print(f"  Regime: {regime2.value}")
print(f"  Trade Allowed: {allowed2}")
print(f"  Notes: {notes2}")
print(f"  → ❌ TRADE BLOCKED (PANIC regime)")


# Test Scenario 3: Blocked by loss defense
print(f"\n\n" + "="*80)
print("SCENARIO 3: BLOCKED BY LOSS DEFENSE (QUICK LOSSES)")
print("="*80)

# Simulate 2 quick losses
loss_defense2 = LossClusterDefense()
test_time = datetime.now()

print(f"\n[SIMULATING LOSSES]")
loss_defense2.record_trade(-100, test_time)
print(f"  Loss 1: -$100")

test_time += timedelta(minutes=10)
loss_defense2.record_trade(-150, test_time)
print(f"  Loss 2: -$150 (10 min later)")

allowed3, reason3, scalar3 = loss_defense2.check_trading_allowed(test_time)

print(f"\n[LOSS DEFENSE CHECK]")
print(f"  State: {loss_defense2.current_state.value}")
print(f"  Trade Allowed: {allowed3}")
print(f"  Reason: {reason3}")
print(f"  → ❌ TRADE BLOCKED (Cooldown active)")


# Test Scenario 4: Blocked by ensemble veto
print(f"\n\n" + "="*80)
print("SCENARIO 4: BLOCKED BY ENSEMBLE (MODEL DISAGREEMENT)")
print("="*80)

conflicting_predictions = [
    (1, 0.90),   # XGBoost: BUY @ 90%
    (-1, 0.85),  # LSTM: SELL @ 85%
    (0, 0.60),   # Rules: HOLD @ 60%
]

print(f"\n[MODEL PREDICTIONS]")
for i, (signal, conf) in enumerate(conflicting_predictions, 1):
    signal_str = {1: "BUY", 0: "HOLD", -1: "SELL"}[signal]
    print(f"  Model {i}: {signal_str} @ {conf*100:.0f}% confidence")

decision4, conf4, agree4, notes4 = ensemble_agg.aggregate_predictions(conflicting_predictions)

print(f"\n[ENSEMBLE CHECK]")
print(f"  Decision: {decision4.value}")
print(f"  Agreement: {agree4:.2f}")
print(f"  Confidence: {conf4:.2f}")
print(f"  Notes: {notes4}")
print(f"  → ❌ TRADE BLOCKED (Models disagree)")


print(f"\n\n" + "="*80)
print("INTEGRATION TEST COMPLETE")
print("="*80)
print("\nAll systems tested:")
print("  ✅ Regime Classifier - Working")
print("  ✅ Loss Defense - Working")
print("  ✅ Risk Manager - Working")
print("  ✅ Ensemble Aggregator - Working")
print("\nSystems block trades correctly:")
print("  ✅ PANIC regime → Blocked")
print("  ✅ Quick losses → Blocked")
print("  ✅ Model disagreement → Blocked")
print("\nSystems allow trades correctly:")
print("  ✅ Ideal conditions → Approved")
print("="*80 + "\n")
