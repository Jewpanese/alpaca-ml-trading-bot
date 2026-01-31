# live_trading_bot.py - LIVE ALPACA TRADING BOT
# 5-Model Ensemble + ATR Risk Management + UAM System + Session-Aware Trading
# Uses 1-MINUTE data for crypto (trained on 1-minute bars)

import os
import sys
import argparse
import time
import logging
from datetime import datetime, timedelta
from collections import deque
from typing import Optional, Dict
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
from dotenv import load_dotenv

# Alpaca imports
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

# Local imports
from risk_management import ATRRiskManager, SessionConfig
from scripts.train_ensemble_optimized import (
    create_1min_features,
    MicrostructureCNNLSTM_Lean,
    VolatilityLSTM_Lean,
    TemporalFusionTransformer_Lean
)

# Load environment
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(f'logs/trading_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# GPU setup
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"[DEVICE] Using {DEVICE}")


class AlpacaTradingBot:
    """
    Live Alpaca Trading Bot with TopstepX 5-Model Ensemble

    Features:
    - 5-model ensemble (XGBoost, LightGBM, Momentum LSTM, Vol LSTM, TFT)
    - ATR-based risk management
    - Session-aware trading (ASIAN, LONDON, NY)
    - Real-time data feed from Alpaca
    - Position management with profit protection
    """

    # Model weights (TopstepX baseline for ES futures)
    # NOTE: Run scripts/optimize_ensemble_weights.py to find crypto-optimized weights
    # Crypto may need different weights due to higher volatility and 24/7 trading
    MODEL_WEIGHTS = {
        'xgboost': 0.20,           # Tree: Fresh execution signals
        'lightgbm': 0.20,          # Tree: Quick scalp detection
        'momentum_lstm': 0.25,     # Sequence: Regime/trend classification
        'volatility_lstm': 0.10,   # Sequence: Volatility regime detection
        'tft': 0.25                # Sequence: Temporal pattern recognition
    }

    def __init__(self, symbol: str, paper_trading: bool = True,
                 model_dir: str = 'models/BTC-USD'):
        """
        Initialize trading bot

        Args:
            symbol: Trading symbol (e.g., 'BTC/USD')
            paper_trading: Use paper trading account
            model_dir: Directory containing trained models
        """
        self.symbol = symbol
        self.paper_trading = paper_trading
        self.model_dir = model_dir

        # Initialize clients
        self._init_clients()

        # Load models
        self._load_models()

        # Initialize risk manager
        self.risk_manager = ATRRiskManager(tick_value=1.0)

        # State
        self.position_open = False
        self.daily_pnl = 0.0
        self.trade_count = 0
        self.daily_profit_target = 1000.0  # $1K daily target (TopstepX PDPT)
        self.max_daily_loss = -500.0  # $500 max loss

        # DUAL-PIPELINE ARCHITECTURE (TopstepX Professional)
        # Sequence models (LSTM/TFT) need LONG history for regime context
        # Tree models (LightGBM/XGBoost) need SHORT fresh features for execution
        self.sequence_history = deque(maxlen=120)  # 120 bars (2 hours) for LSTM/TFT regime detection
        self.tabular_history = deque(maxlen=75)    # 75 bars (1.25 hours) for tree model execution

        logger.info(f"[INIT] Trading bot initialized for {symbol}")
        logger.info(f"[INIT] Paper trading: {paper_trading}")
        logger.info(f"[INIT] Models loaded from: {model_dir}")
        logger.info(f"[INIT] Ensemble weights: XGB={self.MODEL_WEIGHTS['xgboost']}, "
                   f"LGB={self.MODEL_WEIGHTS['lightgbm']}, MOM={self.MODEL_WEIGHTS['momentum_lstm']}, "
                   f"VOL={self.MODEL_WEIGHTS['volatility_lstm']}, TFT={self.MODEL_WEIGHTS['tft']}")

    @staticmethod
    def load_optimized_weights(model_dir: str = 'models/BTC-USD') -> Dict[str, float]:
        """
        Load crypto-optimized weights from optimizer results

        Returns:
            Dict with optimized model weights
        """
        weights_file = f'{model_dir}/optimized_weights.txt'
        if not os.path.exists(weights_file):
            logger.warning(f"[WEIGHTS] No optimized weights found at {weights_file}")
            logger.warning("[WEIGHTS] Run scripts/optimize_ensemble_weights.py first")
            logger.warning("[WEIGHTS] Using TopstepX baseline weights")
            return {
                'xgboost': 0.20,
                'lightgbm': 0.20,
                'momentum_lstm': 0.25,
                'volatility_lstm': 0.10,
                'tft': 0.25
            }

        # Parse weights file
        weights = {}
        with open(weights_file, 'r') as f:
            for line in f:
                if "'" in line and ":" in line:
                    # Parse line like: 'xgboost': 0.30,
                    model = line.split("'")[1]
                    weight = float(line.split(':')[1].strip().rstrip(','))
                    weights[model] = weight

        logger.info(f"[WEIGHTS] Loaded optimized crypto weights from {weights_file}")
        return weights

    def _init_clients(self):
        """Initialize Alpaca API clients"""
        api_key = os.getenv('ALPACA_PAPER_API_KEY' if self.paper_trading else 'ALPACA_LIVE_API_KEY')
        secret_key = os.getenv('ALPACA_PAPER_SECRET_KEY' if self.paper_trading else 'ALPACA_LIVE_SECRET_KEY')

        # Trading client
        self.trading_client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=self.paper_trading
        )

        # Data client
        self.data_client = CryptoHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key
        )

        logger.info("[API] Clients initialized")

    def _load_models(self):
        """Load trained ensemble models"""
        logger.info("[MODELS] Loading ensemble models...")

        # Load XGBoost
        xgb_data = joblib.load(f'{self.model_dir}/xgboost_btc_lean.joblib')
        self.xgb_model = xgb_data['model']
        self.xgb_features = xgb_data['features']
        logger.info(f"[XGBoost] Loaded ({len(self.xgb_features)} features)")

        # Load LightGBM
        lgb_data = joblib.load(f'{self.model_dir}/lightgbm_btc_lean.joblib')
        self.lgb_model = lgb_data['model']
        self.lgb_features = lgb_data['features']
        logger.info(f"[LightGBM] Loaded ({len(self.lgb_features)} features)")

        # Load Momentum LSTM
        mom_data = joblib.load(f'{self.model_dir}/lstm_momentum_btc_lean_scaler.joblib')
        self.mom_scaler = mom_data['scaler']
        self.mom_features = mom_data['features']
        self.mom_model = MicrostructureCNNLSTM_Lean(len(self.mom_features), 128).to(DEVICE)
        self.mom_model.load_state_dict(torch.load(f'{self.model_dir}/lstm_momentum_btc_lean.pth', map_location=DEVICE))
        self.mom_model.eval()
        logger.info(f"[Momentum LSTM] Loaded ({len(self.mom_features)} features)")

        # Load Volatility LSTM
        vol_data = joblib.load(f'{self.model_dir}/lstm_volatility_btc_lean_scaler.joblib')
        self.vol_scaler = vol_data['scaler']
        self.vol_features = vol_data['features']
        self.vol_model = VolatilityLSTM_Lean(len(self.vol_features), 128).to(DEVICE)
        self.vol_model.load_state_dict(torch.load(f'{self.model_dir}/lstm_volatility_btc_lean.pth', map_location=DEVICE))
        self.vol_model.eval()
        logger.info(f"[Volatility LSTM] Loaded ({len(self.vol_features)} features)")

        # Load TFT
        tft_data = joblib.load(f'{self.model_dir}/tft_btc_lean_scaler.joblib')
        self.tft_scaler = tft_data['scaler']
        self.tft_features = tft_data['features']
        self.tft_model = TemporalFusionTransformer_Lean(len(self.tft_features), 128).to(DEVICE)
        self.tft_model.load_state_dict(torch.load(f'{self.model_dir}/tft_btc_lean.pth', map_location=DEVICE))
        self.tft_model.eval()
        logger.info(f"[TFT] Loaded ({len(self.tft_features)} features)")

        logger.info("[MODELS] All models loaded successfully")

    def _prep_sequence_input(self) -> pd.DataFrame:
        """
        DUAL-PIPELINE: Prepare sequence data for LSTM/TFT models

        Returns DataFrame with LONG context (120 bars) for regime detection
        """
        if len(self.sequence_history) < 75:  # Minimum for features
            logger.warning(f"[DUAL-PIPELINE] Sequence history too short: {len(self.sequence_history)}/75")
            return pd.DataFrame()

        # Convert deque to DataFrame
        seq_df = pd.DataFrame(list(self.sequence_history))

        # Set timestamp as index
        if 'timestamp' in seq_df.columns:
            seq_df = seq_df.set_index('timestamp')

        logger.debug(f"[DUAL-PIPELINE] Sequence input: {len(seq_df)} bars (for LSTM/TFT regime context)")
        return seq_df

    def _prep_tabular_input(self) -> pd.DataFrame:
        """
        DUAL-PIPELINE: Prepare tabular data for tree models (LightGBM/XGBoost)

        Returns DataFrame with SHORT fresh features (75 bars) for execution
        """
        if len(self.tabular_history) < 20:  # Minimum for features
            logger.warning(f"[DUAL-PIPELINE] Tabular history too short: {len(self.tabular_history)}/20")
            return pd.DataFrame()

        # Convert deque to DataFrame
        tab_df = pd.DataFrame(list(self.tabular_history))

        # Set timestamp as index
        if 'timestamp' in tab_df.columns:
            tab_df = tab_df.set_index('timestamp')

        logger.debug(f"[DUAL-PIPELINE] Tabular input: {len(tab_df)} bars (for tree model execution)")
        return tab_df

    def fetch_latest_bars(self, num_bars: int = 200) -> pd.DataFrame:
        """
        Fetch latest bars from Alpaca

        Args:
            num_bars: Number of 1-minute bars to fetch

        Returns:
            DataFrame with OHLCV data
        """
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=num_bars // 60 + 2)

        request = CryptoBarsRequest(
            symbol_or_symbols=self.symbol,
            timeframe=TimeFrame.Minute,
            start=start_time,
            end=end_time
        )

        bars = self.data_client.get_crypto_bars(request)
        df = bars[self.symbol].df
        df = df.reset_index()

        return df

    def generate_ensemble_signal(self) -> Dict:
        """
        DUAL-PIPELINE: Generate trading signal from 5-model ensemble

        Uses separate data buffers:
        - Sequence models (LSTM/TFT) → sequence_history (120 bars for regime context)
        - Tree models (XGBoost/LightGBM) → tabular_history (75 bars for fresh execution)

        Returns:
            Dict with signal, confidence, and individual model predictions
        """
        # DUAL-PIPELINE: Prepare SEPARATE inputs
        seq_df = self._prep_sequence_input()  # Long context for regime detection
        tab_df = self._prep_tabular_input()   # Fresh features for execution

        # Check if we have enough data in EITHER pipeline
        if seq_df.empty or len(seq_df) < 75:
            logger.warning(f"[DUAL-PIPELINE] Insufficient sequence data: {len(seq_df) if not seq_df.empty else 0}/75")
            return {'signal': 0, 'confidence': 0.0}

        if tab_df.empty or len(tab_df) < 20:
            logger.warning(f"[DUAL-PIPELINE] Insufficient tabular data: {len(tab_df) if not tab_df.empty else 0}/20")
            return {'signal': 0, 'confidence': 0.0}

        # Create features for SEQUENCE models (LSTM/TFT) - use full context
        seq_features = create_1min_features(seq_df)
        logger.debug(f"[DUAL-PIPELINE-SEQ] Sequence features: {len(seq_features)} bars")

        # Create features for TABULAR models (LightGBM/XGBoost) - use fresh data
        tab_features = create_1min_features(tab_df)
        logger.debug(f"[DUAL-PIPELINE-TAB] Tabular features: {len(tab_features)} bars (fresh for trees)")

        # ========== TABULAR PIPELINE: Tree Models (Fresh Features) ==========
        # XGBoost (20%) - Fresh execution signals
        X_xgb = tab_features[self.xgb_features].tail(1).values
        xgb_probs = self.xgb_model.predict_proba(X_xgb)[0]

        # LightGBM (20%) - Fresh execution signals
        X_lgb = tab_features[self.lgb_features].tail(1).values
        lgb_probs = self.lgb_model.predict_proba(X_lgb)[0]

        # ========== SEQUENCE PIPELINE: Deep Models (Long Context) ==========
        SEQ_LEN = 120
        if len(seq_features) < SEQ_LEN:
            logger.warning(f"[DUAL-PIPELINE] Not enough sequence data ({len(seq_features)} < {SEQ_LEN})")
            return {'signal': 0, 'confidence': 0.0}

        # Momentum LSTM (25%) - Regime detection
        X_mom = seq_features[self.mom_features].tail(SEQ_LEN).values
        X_mom_scaled = self.mom_scaler.transform(X_mom)
        X_mom_tensor = torch.tensor(X_mom_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            mom_logits = self.mom_model(X_mom_tensor)
            mom_probs = torch.softmax(mom_logits, dim=1)[0].cpu().numpy()

        # Volatility LSTM (10%) - Volatility regime
        X_vol = seq_features[self.vol_features].tail(SEQ_LEN).values
        X_vol_scaled = self.vol_scaler.transform(X_vol)
        X_vol_tensor = torch.tensor(X_vol_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            vol_logits = self.vol_model(X_vol_tensor)
            vol_probs = torch.softmax(vol_logits, dim=1)[0].cpu().numpy()

        # TFT (25%) - Temporal patterns
        X_tft = seq_features[self.tft_features].tail(SEQ_LEN).values
        X_tft_scaled = self.tft_scaler.transform(X_tft)
        X_tft_tensor = torch.tensor(X_tft_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            tft_logits = self.tft_model(X_tft_tensor)
            tft_probs = torch.softmax(tft_logits, dim=1)[0].cpu().numpy()

        # Ensemble weighted average (TopstepX weights: 25/10/20/20/25)
        ensemble_probs = (
            self.MODEL_WEIGHTS['xgboost'] * xgb_probs +
            self.MODEL_WEIGHTS['lightgbm'] * lgb_probs +
            self.MODEL_WEIGHTS['momentum_lstm'] * mom_probs +
            self.MODEL_WEIGHTS['volatility_lstm'] * vol_probs +
            self.MODEL_WEIGHTS['tft'] * tft_probs
        )

        # Get signal and confidence
        signal = np.argmax(ensemble_probs)  # 0=HOLD, 1=BUY, 2=SELL
        confidence = ensemble_probs[signal] - (1/3)  # Confidence above random (33%)

        return {
            'signal': signal,
            'confidence': confidence,
            'ensemble_probs': ensemble_probs,
            'xgb_probs': xgb_probs,
            'lgb_probs': lgb_probs,
            'mom_probs': mom_probs,
            'vol_probs': vol_probs,
            'tft_probs': tft_probs
        }

    def place_order(self, side: str, size: float, current_price: float, atr: float):
        """
        Place market order with ATR-based stop loss and take profit

        Args:
            side: 'buy' or 'sell'
            size: Position size
            current_price: Current market price
            atr: Current ATR value
        """
        # Place market order
        order_data = MarketOrderRequest(
            symbol=self.symbol,
            qty=size,
            side=OrderSide.BUY if side == 'buy' else OrderSide.SELL,
            time_in_force=TimeInForce.GTC
        )

        order = self.trading_client.submit_order(order_data)
        logger.info(f"[ORDER] {side.upper()} {size} {self.symbol} @ ${current_price:,.2f}")

        # Open position in risk manager
        self.risk_manager.open_position(
            symbol=self.symbol,
            side='long' if side == 'buy' else 'short',
            entry_price=current_price,
            size=size,
            atr=atr,
            timestamp=datetime.now()
        )

        self.position_open = True
        self.trade_count += 1

        # Log stop/target levels
        stop_price = self.risk_manager.get_stop_loss_price()
        target_price = self.risk_manager.get_profit_target_price()
        logger.info(f"[RISK] Stop: ${stop_price:,.2f} | Target: ${target_price:,.2f}")

    def run(self, check_interval: int = 300):
        """
        Main trading loop

        Args:
            check_interval: Seconds between signal checks (default: 300 = 5 min)
        """
        logger.info("[START] Trading bot started")
        logger.info(f"[PARAMS] Check interval: {check_interval}s (1-min bars)")
        logger.info(f"[PARAMS] Daily profit target: ${self.daily_profit_target}")
        logger.info(f"[PARAMS] Max daily loss: ${self.max_daily_loss}")

        while True:
            try:
                # Check daily P&L limits
                if self.daily_pnl >= self.daily_profit_target:
                    logger.info(f"[PDPT] Daily profit target hit: ${self.daily_pnl:,.2f}")
                    logger.info("[PDPT] Stopping for the day")
                    break

                if self.daily_pnl <= self.max_daily_loss:
                    logger.warning(f"[MLL] Max daily loss hit: ${self.daily_pnl:,.2f}")
                    logger.warning("[MLL] Stopping for the day")
                    break

                # Fetch latest data (1-minute bars)
                bars_1m = self.fetch_latest_bars(num_bars=200)

                # DUAL-PIPELINE: Update BOTH rolling windows
                for _, row in bars_1m.iterrows():
                    bar_dict = {
                        'timestamp': row['timestamp'],
                        'open': row['open'],
                        'high': row['high'],
                        'low': row['low'],
                        'close': row['close'],
                        'volume': row['volume']
                    }
                    self.sequence_history.append(bar_dict)  # Deep nets: long context
                    self.tabular_history.append(bar_dict)   # Trees: fresh features

                logger.debug(f"[DUAL-PIPELINE] Updated buffers: seq={len(self.sequence_history)}, tab={len(self.tabular_history)}")

                # Get current price and ATR (from sequence buffer for context)
                if len(self.sequence_history) > 0:
                    current_bar = self.sequence_history[-1]
                    current_price = current_bar['close']

                    # Calculate ATR from sequence buffer
                    if len(self.sequence_history) >= 14:
                        seq_df = pd.DataFrame(list(self.sequence_history))
                        temp_features = create_1min_features(seq_df.set_index('timestamp'))
                        atr = temp_features['atr_14'].iloc[-1]
                    else:
                        atr = current_price * 0.02  # Default 2% if not enough data

                    logger.info(f"[MARKET] Price: ${current_price:,.2f} | ATR: ${atr:.2f}")
                else:
                    logger.warning("[DUAL-PIPELINE] No data in buffers yet")
                    time.sleep(check_interval)
                    continue

                # Update existing position
                if self.position_open:
                    action = self.risk_manager.update_position(current_price, atr)

                    if action.get('stop_hit') or action.get('target_hit') or action.get('exit_all'):
                        # Close position
                        result = self.risk_manager.close_position(current_price)
                        self.daily_pnl += result['pnl']
                        self.position_open = False

                        logger.info(f"[CLOSE] {action.get('reason')}")
                        logger.info(f"[P&L] Trade: ${result['pnl']:,.2f} ({result['pnl_atr']:.2f} ATR)")
                        logger.info(f"[P&L] Daily: ${self.daily_pnl:,.2f}")

                # Generate signal if no position
                if not self.position_open:
                    signal_data = self.generate_ensemble_signal()  # DUAL-PIPELINE: Uses internal buffers

                    # Get session config
                    session = self.risk_manager.get_session(datetime.now())

                    logger.info(f"[SIGNAL] {['HOLD', 'BUY', 'SELL'][signal_data['signal']]} " +
                              f"(conf: {signal_data['confidence']:.3f}, threshold: {session.confidence_threshold})")

                    # Check if signal meets threshold
                    if signal_data['confidence'] >= session.confidence_threshold:
                        if signal_data['signal'] == 1:  # BUY
                            # Calculate position size
                            account = self.trading_client.get_account()
                            account_value = float(account.portfolio_value)
                            size = self.risk_manager.calculate_position_size(atr, account_value)

                            # Place order
                            self.place_order('buy', size, current_price, atr)

                        elif signal_data['signal'] == 2:  # SELL
                            account = self.trading_client.get_account()
                            account_value = float(account.portfolio_value)
                            size = self.risk_manager.calculate_position_size(atr, account_value)

                            self.place_order('sell', size, current_price, atr)

                # Sleep until next check
                logger.info(f"[SLEEP] Waiting {check_interval}s until next check...\n")
                time.sleep(check_interval)

            except KeyboardInterrupt:
                logger.info("[STOP] Bot stopped by user")
                break
            except Exception as e:
                logger.error(f"[ERROR] {e}", exc_info=True)
                time.sleep(60)  # Wait 1 min on error

        logger.info("[END] Trading bot stopped")
        logger.info(f"[SUMMARY] Trades: {self.trade_count} | Daily P&L: ${self.daily_pnl:,.2f}")


def main():
    parser = argparse.ArgumentParser(description='Alpaca Live Trading Bot')
    parser.add_argument('--symbol', type=str, default='BTC/USD', help='Trading symbol')
    parser.add_argument('--paper', action='store_true', help='Use paper trading')
    parser.add_argument('--models', type=str, default='models/BTC-USD', help='Model directory')
    parser.add_argument('--interval', type=int, default=300, help='Check interval (seconds)')

    args = parser.parse_args()

    # Initialize and run bot
    bot = AlpacaTradingBot(
        symbol=args.symbol,
        paper_trading=args.paper,
        model_dir=args.models
    )

    bot.run(check_interval=args.interval)


if __name__ == '__main__':
    main()
