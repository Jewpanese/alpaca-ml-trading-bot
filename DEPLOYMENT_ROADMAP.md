# Alpaca BTC Bot - Production Deployment Roadmap

**Status**: Infrastructure Complete → Data & Integration Required
**Timeline**: 8-12 weeks to real money
**Philosophy**: Survive → Validate → Scale

---

## Current State (Phase 0 Complete ✅)

### Assets
- ✅ Risk spine (ATR/ADX/MEP)
- ✅ Regime classifier
- ✅ Ensemble aggregator
- ✅ Loss defense
- ✅ Streaming infrastructure
- ✅ Paper trading account

### Proven Knowledge
- ✅ 8hr BTC has no edge (tested 5 approaches)
- ✅ Out-of-sample validation is mandatory
- ✅ Risk shaping > prediction accuracy
- ✅ Futures ensemble architecture works

### Critical Gaps
- ⚠️ No lower timeframe data (1m-15m)
- ⚠️ No slippage/spread modeling
- ⚠️ No time-based exits
- ⚠️ No drift detection
- ⚠️ Systems not integrated into single bot
- ⚠️ No comprehensive logging

---

## PHASE 1: Data & Execution Realism (Week 1-2)

**Goal**: Honest assumptions about data and execution

### 1.1 Download Lower Timeframe Data

**Script**: `scripts/download_alpaca_data.py`

```python
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta

def download_btc_data(months=6):
    client = CryptoHistoricalDataClient(api_key, secret_key)

    request = CryptoBarsRequest(
        symbol_or_symbols="BTC/USD",
        timeframe=TimeFrame.Minute,
        start=datetime.now() - timedelta(days=30*months),
        end=datetime.now()
    )

    bars = client.get_crypto_bars(request)
    # Save to data/raw/BTCUSD_1m.csv
```

**Deliverables**:
- [ ] `data/raw/BTCUSD_1m.csv` (6 months, ~260k bars)
- [ ] `data/raw/BTCUSD_5m.csv` (resampled)
- [ ] `data/raw/BTCUSD_15m.csv` (resampled)

**Success**: Clean data, no gaps, validated OHLCV

---

### 1.2 Build Execution Quality Filter

**File**: `trading/execution_quality.py`

**Must Include**:
```python
class ExecutionQualityFilter:
    def check_spread(self, bid, ask, atr):
        """Block if spread > 8% of ATR"""
        spread_ratio = (ask - bid) / atr
        return spread_ratio <= 0.08

    def estimate_slippage(self, order_size, volume, liquidity_pct):
        """
        Conservative slippage model

        Base: 0.1%
        Low liquidity (< 30th percentile): × 2.0
        Large orders: × size_ratio
        """
        base = 0.001
        liq_mult = 2.0 if liquidity_pct < 30 else 1.0
        # Implementation...
        return total_slippage

    def apply_slippage_to_backtest(self, entry, exit, side, slippage_pct):
        """Worsen both entry and exit"""
        if side == 'LONG':
            entry *= (1 + slippage_pct)
            exit *= (1 - slippage_pct)
        else:
            entry *= (1 - slippage_pct)
            exit *= (1 + slippage_pct)
        return entry, exit
```

**Deliverables**:
- [ ] Execution filter created
- [ ] Slippage model tested on historical data
- [ ] Backtests degraded by 10-20% (expected)

**Success**: If backtests don't get worse, model is lying

---

### 1.3 Add Time-Based Exits

**Extend**: `trading/risk_management.py`

```python
def check_time_based_exit(self, position, current_price, atr, current_time):
    """
    Rules:
    1. Max hold time exceeded → exit
    2. Time decay: Held > 50% max time + profit < 0.3 ATR → exit
    """
    duration_min = (current_time - position['entry_time']).seconds / 60

    # Hard max
    if duration_min > self.max_hold_minutes:
        return True, "Max hold time"

    # Time decay
    if duration_min > self.max_hold_minutes * 0.5:
        pnl_atr = calculate_pnl_in_atr(position, current_price, atr)
        if pnl_atr < 0.3:
            return True, f"Time decay: {duration_min:.0f}min, {pnl_atr:.2f}ATR"

    return False, ""
```

**Deliverables**:
- [ ] Time exits added to RiskManager
- [ ] Average trade duration reduced 20-40%
- [ ] No zombie positions (held > 8hr on 5m)

**Success**: Expectancy stable or improved

---

## PHASE 2: Lower TF Edge Validation (Week 3-4)

**Goal**: Prove edge exists before touching live markets

### 2.1 Regime Recalibration for Higher Frequency

**Update**: `trading/regime_classifier.py`

```python
REGIME_CONFIGS = {
    '5m': {
        'atr_compression': 25,    # Tighter
        'atr_expansion': 75,
        'adx_choppy': 18,         # Stricter
        'adx_strong': 28
    },
    '15m': {
        'atr_compression': 30,
        'atr_expansion': 70,
        'adx_choppy': 15,
        'adx_strong': 25
    }
}
```

**Deliverables**:
- [ ] Regime configs per timeframe
- [ ] 40-60% NO_TRADE on 5m (filter aggressively)
- [ ] PANIC explicitly blocks trading

---

### 2.2 Backtest on 5m Data

**Run**: `risk_managed_bot.py` on 5m with slippage

**Acceptable Results**:
```
Win Rate:        50-55%
Expectancy:      +0.10R to +0.25R
Max Drawdown:    -8% to -12%
Total Trades:    ≥30
Emergency Stops: 0
```

**If Negative**:
- [ ] Try 15m (less noise)
- [ ] Increase ADX minimum to 20
- [ ] Tighten regime filters
- [ ] Reduce position sizes

**Deliverables**:
- [ ] 5m backtest results documented
- [ ] Compared to 8hr (should be MUCH better)
- [ ] Trade distribution analyzed
- [ ] Exit reason breakdown

---

### 2.3 Walk-Forward Validation

**Method**:
```
Train: Jan-Feb 2025 → Test: Mar 2025
Train: Jan-Mar 2025 → Test: Apr 2025
Train: Jan-Apr 2025 → Test: May 2025
... rolling window
```

**Success Criteria**:
- [ ] ≥60% of windows profitable
- [ ] Worst window > -10%
- [ ] Mean expectancy > +0.10R

**Deliverables**:
- [ ] Walk-forward script (`scripts/walk_forward_validation.py`)
- [ ] 4-6 windows tested
- [ ] Consistency measured

**Critical**: This is where most bots die. Non-negotiable.

---

## PHASE 3: Production Integration (Week 5-6)

**Goal**: One bot, one decision flow, full observability

### 3.1 Unified Production Bot

**File**: `trading/production_bot.py`

**Decision Flow**:
```
Bar → Regime Check → Loss Defense → Risk Gates
    → Signal Generation → Execution Quality
    → Position Sizing → Entry/Exit
    → Logging → Drift Detection
```

**Key Methods**:
```python
class ProductionTradingBot:
    def on_bar(self, bar):
        """Single entry point for all decisions"""
        # 1. Log bar
        # 2. Check regime
        # 3. Check loss defense
        # 4. Check risk manager
        # 5. Manage position (if holding)
        # 6. Generate signal
        # 7. Check execution quality
        # 8. Enter position
        # 9. Check drift
```

**Deliverables**:
- [ ] Production bot created
- [ ] All systems integrated
- [ ] Config-driven (YAML)
- [ ] Historical parity with risk_managed_bot

---

### 3.2 Comprehensive Logging

**File**: `trading/trade_logger.py`

**Logs** (JSONL format):
- `logs/decisions.jsonl` - Every trading decision + reason
- `logs/trades.jsonl` - Completed trades + attribution
- `logs/performance.jsonl` - Rolling metrics

**Must Log**:
```json
{
  "timestamp": "2025-01-15T10:30:00",
  "decision": "NO_TRADE",
  "reason": "Blocked by regime",
  "regime": "PANIC",
  "atr_percentile": 85,
  "adx": 12,
  "bar": {...}
}
```

**Deliverables**:
- [ ] Logger created
- [ ] Can answer "why did this trade happen?" in <30s
- [ ] Regime performance separable
- [ ] Model performance separable

---

### 3.3 Drift Detection

**Add to**: `production_bot.py`

```python
def check_performance_drift(self):
    """
    Check last 20 trades

    Triggers:
    - PF < 1.0
    - Win rate < 45%
    - Loss clustering

    Actions:
    - Reduce size 50%
    - Increase threshold 1.5x
    - Disable ML if severe
    - Alert operator
    """
    recent = self.logger.get_recent_trades(20)

    if pf < 1.0:
        self._degrade_strategy(level=1)

    if win_rate < 0.45:
        self._degrade_strategy(level=2)
```

**Deliverables**:
- [ ] Drift detection working
- [ ] Degradation levels defined
- [ ] Alert system (email/webhook)
- [ ] Manual reset capability

---

## PHASE 4: Paper Trading (Week 7-9)

**Goal**: Validate live behavior, not profits

### 4.1 Connect WebSocket to Production Bot

**Update**: `trading/live_data_stream.py`

```python
class LiveTradingEngine:
    def __init__(self, bot, paper=True):
        self.bot = bot
        self.data_stream = CryptoDataStream(...)
        self.aggregator = BarAggregator(target_minutes=5)

    async def on_minute_bar(self, bar):
        five_min_bar = self.aggregator.add_bar(bar)
        if five_min_bar:
            self.bot.on_bar(five_min_bar)
```

**Deliverables**:
- [ ] Live streaming → production_bot
- [ ] 1m → 5m aggregation working
- [ ] Features calculated in real-time
- [ ] No look-ahead bias

---

### 4.2 Paper Trading Configuration

**Config**: `config/paper_trading.yaml`

```yaml
paper_trading:
  starting_equity: 10000
  position_size_btc: 0.001    # TINY
  max_daily_loss_pct: 1.5     # STRICT

  regime:
    adx_minimum: 20           # Higher than backtest

  loss_defense:
    quick_loss_threshold: 2
    daily_loss_threshold: 3   # Stricter
    cooldown_minutes: 30
```

**Expected Results** (realistic):
- Performance 20-40% worse than backtest (NORMAL)
- Win rate: 48-52% (vs 52-55% backtest)
- Trades: 5-15/week
- No emergency stops

**Red Flags** (stop if):
- Win rate < 40%
- PF < 0.7
- Daily loss > 3% more than 2x
- Loss clustering weekly

**Deliverables**:
- [ ] Paper trading 24/7 for ≥3 weeks
- [ ] Daily performance logs
- [ ] Weekly analysis reports
- [ ] Slippage reality vs model comparison

---

### 4.3 Iteration Based on Paper Results

**Questions to Answer**:
1. Which regime performs best?
2. Which exit reason most common?
3. Losses clustered by time of day?
4. Slippage worse than modeled?

**Iteration Loop**:
```
Paper 1 week → Analyze logs → Identify weakness
    → Adjust parameters → Backtest adjustment
    → Deploy to paper → Repeat
```

**Deliverables**:
- [ ] 3-5 iteration cycles
- [ ] Parameter adjustments documented
- [ ] Final "production-ready" config

---

## PHASE 5: Real Money Preparation (Week 10-11)

**Goal**: Final safety checks

### 5.1 Capital Governance Policy

**Document**: `docs/trading_policy.md`

```markdown
# Trading Policy - Non-Negotiable

## Capital Limits
- Start: $500 (until 3 months profitable)
- Max risk/trade: 1%
- Max daily loss: 1.5%
- Max weekly loss: 4%

## Circuit Breakers
1. Daily loss > 1.5% → Flat until next day
2. Weekly loss > 4% → Flat until next week
3. 3 consecutive losses → Pause 4 hours
4. Emergency stop → Manual review

## Scaling Rules
- Month 1 profitable → $1000
- Month 2 profitable → $2500
- Month 3 profitable → $5000
- Never > 2x per month

## Review Schedule
- Daily: Check logs
- Weekly: Analyze performance
- Monthly: Full audit
```

**Deliverables**:
- [ ] Policy documented
- [ ] Implemented in code (not just guidelines)
- [ ] Approved by operator

---

### 5.2 Pre-Flight Checklist

**Must be TRUE**:

**Performance**:
- [ ] 3+ weeks paper trading
- [ ] Positive expectancy
- [ ] No emergency stops
- [ ] Drawdown < 10%
- [ ] ≥30 trades

**Infrastructure**:
- [ ] All logs working
- [ ] Drift detection tested
- [ ] Circuit breakers tested
- [ ] Backup/recovery plan

**Operational**:
- [ ] Can explain every trade
- [ ] Understand worst-case
- [ ] Comfortable with losses
- [ ] Time for daily monitoring

**Psychological**:
- [ ] Prepared for 20-30% underperformance vs backtest
- [ ] Prepared for losing streaks
- [ ] Will NOT intervene emotionally
- [ ] Will follow policy strictly

---

### 5.3 Initial Real Money Config

```yaml
real_money:
  starting_equity: 500       # SMALL
  position_size_btc: 0.001   # TINY
  max_daily_loss_pct: 1.0    # STRICT

  regime:
    adx_minimum: 22          # More conservative

  loss_defense:
    quick_loss_threshold: 2
    daily_loss_threshold: 2  # Stricter
    cooldown_minutes: 60     # Longer
```

**First Week**:
- Monitor EVERY trade
- Review logs 2x daily
- Keep notes on surprises
- Ready to stop immediately

---

## PHASE 6: Monitoring & Scaling (Week 12+)

**Goal**: Systematic growth based on evidence

### 6.1 Weekly Metrics

```python
metrics = {
    'total_trades': ...,
    'win_rate': ...,
    'profit_factor': ...,
    'expectancy_r': ...,
    'sharpe_ratio': ...,

    # Attribution
    'best_regime': ...,
    'best_exit_reason': ...,
    'worst_time_of_day': ...
}
```

**Deliverables**:
- [ ] Performance dashboard
- [ ] Weekly review process
- [ ] Documented scaling criteria

---

### 6.2 Scaling Protocol

**Trigger**: 1 month profitable + all green

**Green Metrics**:
- Win rate ≥ 48%
- PF ≥ 1.2
- Expectancy ≥ +0.10R
- Max DD < 10%
- No emergency stops

**Scaling**:
- Month 1: $500 → $1000 (if profitable)
- Month 2: $1000 → $2500 (if profitable)
- Month 3: $2500 → $5000 (if profitable)
- Month 4+: Cap at $5k until 6 months proven

**Never**:
- Scale after losing month
- Double capital without doubling time
- Exceed $10k without 6+ months

---

### 6.3 Continuous Improvement

**Monthly Review**:
1. Best regimes? → Focus there
2. Dominant exit reasons? → Optimize
3. Drift detection working? → Adjust
4. Surprise failures? → Add protection
5. Market regime changed? → Adapt

**Quarterly**:
- Retrain models on fresh data
- Walk-forward on recent months
- Review ALL parameters
- Consider new features

---

## FAILURE PLAYBOOK

| Scenario | Action |
|----------|--------|
| Loses in paper | STOP → Fix → Restart paper |
| Paper wins, live loses | STOP → Slippage audit → Fix |
| Slow bleed (WR 45%, PF 0.9) | Reduce size 50% → Monitor 2 weeks → Stop if no improvement |
| Catastrophic loss (>5%/day) | EMERGENCY STOP → Investigate → Fix → Extensive testing → Restart from paper |

---

## ABSOLUTE HARD LIMITS (CODED, NO OVERRIDE)

```python
ABSOLUTE_LIMITS = {
    'max_position_size_btc': 0.01,
    'max_single_trade_loss_usd': 50,
    'max_daily_trades': 20,
    'emergency_stop_loss_pct': 0.05
}
```

---

## CRITICAL ADD-ONS (STRONGLY RECOMMENDED)

### 1. Time-of-Day Filter

```python
def is_low_liquidity_period(current_time):
    """
    Block trading during known low-liquidity periods

    Typically:
    - Weekend Sunday evening (low volume)
    - Major funding periods (volatility spikes)
    """
    hour = current_time.hour
    day = current_time.weekday()

    # Example: Block Sunday 22:00-01:00 UTC
    if day == 6 and hour >= 22:
        return True

    return False
```

**Why**: Even 24/7 markets have liquidity cycles

---

### 2. Trade Frequency Governor

```python
class FrequencyGovernor:
    """Prevent overtrading"""

    def __init__(self, max_trades_per_hour=5):
        self.max_per_hour = max_trades_per_hour
        self.recent_trades = deque(maxlen=100)

    def can_trade(self, current_time):
        # Count trades in last hour
        one_hour_ago = current_time - timedelta(hours=1)
        recent = sum(1 for t in self.recent_trades if t > one_hour_ago)

        return recent < self.max_per_hour
```

**Why**: Overtrading kills expectancy via commissions + slippage

---

### 3. Rule-Only Fallback Mode

```python
def get_signal(self, bar):
    """
    Signal priority:
    1. If drift detected → Rules only
    2. If models agree → Use ensemble
    3. If models disagree → Use rules as tiebreaker
    """
    if self.drift_detected:
        return self._simple_rules_signal(bar)

    ensemble_decision = self.ensemble.aggregate(...)

    if ensemble_decision == "VETO":
        return self._simple_rules_signal(bar)

    return ensemble_decision
```

**Why**: ML is advisory, rules are mandatory

---

## REALISTIC EXPECTATIONS

**Year 1**: Break-even to +10% (learning + validation)
**Year 2**: +15-30% (refinement + consistency)
**Year 3+**: +30-50% (compounding edge)

**This is a business, not a lottery.**

---

## TIMELINE SUMMARY

| Phase | Weeks | Key Milestone | Success Metric |
|-------|-------|---------------|----------------|
| **Phase 1** | 1-2 | Data + slippage model | 5m data ready, backtests degraded 10-20% |
| **Phase 2** | 3-4 | 5m edge validation | Expectancy > 0.0R, walk-forward positive |
| **Phase 3** | 5-6 | Production integration | All systems unified, logs comprehensive |
| **Phase 4** | 7-9 | Paper trading | 3 weeks live, positive expectancy |
| **Phase 5** | 10-11 | Real money prep | Policy approved, checklist passed |
| **Phase 6** | 12+ | Live + scale | Surviving → profitable → scaling |

---

## FINAL STATEMENT

**You are no longer building a "crypto bot."**

**You are deploying a risk-controlled decision system that happens to trade BTC.**

**Your edge is**:
- Better risk management than 99% of bots
- Regime awareness (most don't have)
- Loss defense (almost none have)
- Disciplined execution (rare)

**This plan gets you there systematically, safely, with evidence at every step.**

**Status**: Infrastructure complete. Execution roadmap defined.

**Next Action**: Phase 1, Task 1.1 - Download 1m BTC data from Alpaca.
