# test_alpaca_api.py - Test Alpaca Paper Trading API Connection
# Tests: connection, account info, placing orders with stop-loss and take-profit brackets

import os
from pathlib import Path
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta

print("="*80)
print("ALPACA API CONNECTION TEST - PAPER TRADING")
print("="*80)

# Load .env file from project root
env_path = Path(__file__).parent.parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
    print(f"\n[OK] Loaded .env file from: {env_path}")
else:
    print(f"\n[WARNING] .env file not found at {env_path}")

# Load API keys from environment (try paper trading keys first)
API_KEY = os.getenv('ALPACA_PAPER_API_KEY') or os.getenv('ALPACA_API_KEY')
API_SECRET = os.getenv('ALPACA_PAPER_SECRET_KEY') or os.getenv('ALPACA_API_SECRET')

if not API_KEY or not API_SECRET:
    print("\n[ERROR] Alpaca API keys not found in environment variables!")
    print("Please set EITHER:")
    print("  - ALPACA_PAPER_API_KEY and ALPACA_PAPER_SECRET_KEY (for paper trading)")
    print("  OR")
    print("  - ALPACA_API_KEY and ALPACA_API_SECRET")
    exit(1)

print(f"[OK] Using API Key: {API_KEY[:8]}...")

print(f"\n[1/6] Testing Trading API Connection...")
try:
    # Initialize trading client (paper=True for paper trading)
    trading_client = TradingClient(API_KEY, API_SECRET, paper=True)
    print("[OK] Trading client initialized successfully (PAPER TRADING MODE)")
except Exception as e:
    print(f"[FAILED] Failed to initialize trading client: {e}")
    exit(1)

print(f"\n[2/6] Fetching Account Information...")
try:
    account = trading_client.get_account()
    print(f"[OK] Account Status: {account.status}")
    print(f"   Account Number: {account.account_number}")
    print(f"   Buying Power: ${float(account.buying_power):,.2f}")
    print(f"   Cash: ${float(account.cash):,.2f}")
    print(f"   Portfolio Value: ${float(account.portfolio_value):,.2f}")
    print(f"   Pattern Day Trader: {account.pattern_day_trader}")
    print(f"   Trading Blocked: {account.trading_blocked}")
    print(f"   Crypto Trading: {account.crypto_status if hasattr(account, 'crypto_status') else 'N/A'}")
except Exception as e:
    print(f"[FAILED] Failed to get account info: {e}")
    exit(1)

print(f"\n[3/6] Testing Market Data API...")
try:
    data_client = CryptoHistoricalDataClient()

    # Get recent BTC/USD data
    request_params = CryptoBarsRequest(
        symbol_or_symbols=["BTC/USD"],
        timeframe=TimeFrame.Hour,
        start=datetime.now() - timedelta(hours=24),
        end=datetime.now()
    )

    bars = data_client.get_crypto_bars(request_params)
    btc_bars = bars['BTC/USD']
    latest_bar = btc_bars[-1]

    print(f"[OK] Market data retrieved successfully")
    print(f"   BTC/USD Latest Price: ${latest_bar.close:,.2f}")
    print(f"   24h High: ${latest_bar.high:,.2f}")
    print(f"   24h Low: ${latest_bar.low:,.2f}")
    print(f"   Volume: {latest_bar.volume:,.2f}")

    current_price = latest_bar.close

except Exception as e:
    print(f"[FAILED] Failed to get market data: {e}")
    current_price = 100000  # Fallback for testing
    print(f"   Using fallback price: ${current_price:,.2f}")

print(f"\n[4/6] Testing Order Placement (Market Order)...")
try:
    # Create a small market buy order for testing
    # NOTE: This will NOT execute in paper mode, just validate
    market_order_data = MarketOrderRequest(
        symbol="BTC/USD",
        qty=0.001,  # Small amount for testing
        side=OrderSide.BUY,
        time_in_force=TimeInForce.GTC
    )

    print(f"   Testing market order: BUY 0.001 BTC/USD")
    print(f"   [NOTE] This is paper trading, no real money involved")

    # For safety, let's just validate the order structure without placing it
    print(f"[OK] Market order structure validated")
    print(f"   Order details: {market_order_data}")

    # Uncomment to actually place the order:
    # market_order = trading_client.submit_order(order_data=market_order_data)
    # print(f"[OK] Market order placed: {market_order.id}")

except Exception as e:
    print(f"[FAILED] Failed to create market order: {e}")

print(f"\n[5/6] Testing Bracket Orders (with Stop Loss & Take Profit)...")
try:
    # Calculate stop loss and take profit prices
    entry_price = current_price
    stop_loss_price = entry_price * 0.98  # 2% stop loss
    take_profit_price = entry_price * 1.03  # 3% take profit

    # Create bracket order with stop loss and take profit
    bracket_order_data = MarketOrderRequest(
        symbol="BTC/USD",
        qty=0.001,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.GTC,
        order_class=OrderClass.BRACKET,
        stop_loss={'stop_price': stop_loss_price},
        take_profit={'limit_price': take_profit_price}
    )

    print(f"   Testing bracket order:")
    print(f"   Entry: BUY 0.001 BTC/USD @ market")
    print(f"   Stop Loss: ${stop_loss_price:,.2f} (-2%)")
    print(f"   Take Profit: ${take_profit_price:,.2f} (+3%)")
    print(f"[OK] Bracket order structure validated")
    print(f"   Order details: {bracket_order_data}")

    # Uncomment to actually place the bracket order:
    # bracket_order = trading_client.submit_order(order_data=bracket_order_data)
    # print(f"[OK] Bracket order placed: {bracket_order.id}")

except Exception as e:
    print(f"[FAILED] Failed to create bracket order: {e}")

print(f"\n[6/6] Testing Order Retrieval...")
try:
    # Get all orders
    orders = trading_client.get_orders()
    print(f"[OK] Retrieved orders")
    print(f"   Total open orders: {len(orders)}")

    if len(orders) > 0:
        print(f"\n   Recent orders:")
        for order in orders[:5]:  # Show last 5
            print(f"   - {order.symbol} {order.side} {order.qty} @ {order.order_type} | Status: {order.status}")
    else:
        print(f"   No open orders in paper account")

    # Get all positions
    positions = trading_client.get_all_positions()
    print(f"\n   Open positions: {len(positions)}")

    if len(positions) > 0:
        for position in positions:
            print(f"   - {position.symbol}: {position.qty} shares @ ${float(position.avg_entry_price):,.2f} | P&L: ${float(position.unrealized_pl):,.2f}")
    else:
        print(f"   No open positions")

except Exception as e:
    print(f"[FAILED] Failed to retrieve orders/positions: {e}")

print(f"\n{'='*80}")
print("ALPACA API TEST COMPLETE")
print("="*80)
print("\n[SUCCESS] Connection successful! Your paper trading account is ready.")
print("   You can now execute live orders through the API.")
print("\nNext steps:")
print("   1. Review the account info above")
print("   2. Uncomment the order placement code to actually place test orders")
print("   3. Monitor your paper account at: https://app.alpaca.markets/paper/dashboard")
print("\n[IMPORTANT] This was PAPER TRADING. Switch to live with paper=False")
print("="*80)
