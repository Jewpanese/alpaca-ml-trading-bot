# test_alpaca.py - Pure CCXT (no alpaca-trade-api needed)
from dotenv import load_dotenv
import os
import ccxt

load_dotenv()

# Your custom .env keys
PAPER_KEY = os.getenv('ALPACA_PAPER_API_KEY')
PAPER_SECRET = os.getenv('ALPACA_PAPER_SECRET_KEY')
USE_PAPER = os.getenv('USE_PAPER_TRADING') == 'True'

print(f"Testing Alpaca Paper Connection...")
print(f"Key: {PAPER_KEY}")
print(f"Secret starts: {PAPER_SECRET[:10] if PAPER_SECRET else 'MISSING'}...")
print(f"Paper mode: {USE_PAPER}")

if not PAPER_KEY or not PAPER_SECRET:
    print("ERROR: Keys missing in .env!")
    exit()

exchange = ccxt.alpaca({
    'apiKey': PAPER_KEY,
    'secret': PAPER_SECRET,
    'enableRateLimit': True,
})
if USE_PAPER:
    exchange.set_sandbox_mode(True)
    print("PAPER MODE ACTIVE")

try:
    exchange.load_markets()
    print(f"Markets loaded: {len(exchange.markets)} symbols (BTC/USD should be there)")

    account = exchange.fetch_balance()
    print(f"CONNECTED! Paper Balance: {account['total'].get('USD', 0):,.2f} USD")
    print(f"BTC held: {account['total'].get('BTC', 0)}")

    ticker = exchange.fetch_ticker('BTC/USD')
    print(f"Current BTC/USD price: ${ticker['last']:,.2f}")
    print(f"Bid/Ask: {ticker['bid']}/{ticker['ask']}")

except Exception as e:
    print(f"Connection failed: {e}")