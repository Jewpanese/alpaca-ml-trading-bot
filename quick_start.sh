#!/bin/bash
# quick_start.sh - ONE-COMMAND SETUP FOR ALPACA TRADING BOT

echo "=============================================================================="
echo "ALPACA TRADING BOT - QUICK START"
echo "=============================================================================="
echo ""

# Check if in correct directory
if [ ! -f "requirements.txt" ]; then
    echo "ERROR: Must run from alpaca/ directory"
    exit 1
fi

# Step 1: Train initial models
echo "[1/4] Training initial models (~51 min on GPU)..."
cd scripts
python train_ensemble_optimized.py

if [ $? -ne 0 ]; then
    echo "ERROR: Training failed. Check logs."
    exit 1
fi

echo ""
echo "✓ Models trained successfully!"
echo ""

# Step 2: Backtest
echo "[2/4] Backtesting models (~5 min)..."
python backtest_ensemble.py --models ../models/BTC-USD --capital 10000

if [ $? -ne 0 ]; then
    echo "ERROR: Backtest failed. Check logs."
    exit 1
fi

echo ""
echo "✓ Backtest complete!"
echo ""

cd ..

# Step 3: Start auto-retrain scheduler (background)
echo "[3/4] Starting auto-retrain scheduler..."
nohup python auto_retrain_scheduler.py --interval 5 --lookback 20 --adaptive > logs/scheduler.log 2>&1 &
SCHEDULER_PID=$!

echo "✓ Scheduler started (PID: $SCHEDULER_PID)"
echo "  - Retrains every 5 days"
echo "  - Uses adaptive 20-day window"
echo "  - Logs: logs/scheduler.log"
echo ""

# Step 4: Start paper trading bot (background)
echo "[4/4] Starting paper trading bot..."
nohup python live_trading_bot.py --symbol BTC/USD --paper --interval 300 > logs/trading_live.log 2>&1 &
BOT_PID=$!

echo "✓ Trading bot started (PID: $BOT_PID)"
echo "  - Trading BTC/USD on paper account"
echo "  - Checks every 5 minutes"
echo "  - Logs: logs/trading_live.log"
echo ""

# Summary
echo "=============================================================================="
echo "SYSTEM RUNNING!"
echo "=============================================================================="
echo ""
echo "Processes:"
echo "  Auto-retrainer: PID $SCHEDULER_PID (logs/scheduler.log)"
echo "  Trading bot:    PID $BOT_PID (logs/trading_live.log)"
echo ""
echo "Monitor logs:"
echo "  tail -f logs/trading_live.log"
echo "  tail -f logs/scheduler.log"
echo ""
echo "Check status:"
echo "  ps -p $SCHEDULER_PID $BOT_PID"
echo ""
echo "Stop system:"
echo "  kill $SCHEDULER_PID $BOT_PID"
echo ""
echo "Paper trading dashboard:"
echo "  https://app.alpaca.markets/paper/dashboard"
echo ""
echo "=============================================================================="
echo "System is now trading 24/7 and will auto-retrain every 5 days!"
echo "=============================================================================="
