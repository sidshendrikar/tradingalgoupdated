#!/usr/bin/env python3
"""
test_batch_scanning.py - Test why batch scanning returns 0 stocks with data
"""

import config
from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest
import time
import traceback

# Initialize clients
trading_client = TradingClient(
    config.ALPACA_API_KEY,
    config.ALPACA_API_SECRET,
    paper=True
)

data_client = StockHistoricalDataClient(
    config.ALPACA_API_KEY,
    config.ALPACA_API_SECRET
)

print("=" * 60)
print("BATCH SCANNING DIAGNOSTIC")
print("=" * 60)

# Get some tradeable stocks
assets = trading_client.get_all_assets()
tradeable = []
for asset in assets:
    if asset.tradable and asset.status == 'active':
        tradeable.append(asset.symbol)
        if len(tradeable) >= 100:  # Get first 100 for testing
            break

print(f"\nTesting with {len(tradeable)} tradeable stocks")
print(f"First 10: {tradeable[:10]}")

# Test different batch sizes
print("\n1. TESTING DIFFERENT BATCH SIZES")
print("-" * 40)

for batch_size in [1, 5, 10, 50, 200]:
    batch = tradeable[:batch_size]
    print(f"\nBatch size {batch_size}: Testing {batch}")
    
    try:
        request = StockSnapshotRequest(symbol_or_symbols=batch)
        snapshots = data_client.get_stock_snapshot(request)
        
        count_with_data = 0
        for symbol in batch:
            if symbol in snapshots:
                snap = snapshots[symbol]
                # Check if we have any data
                has_data = False
                if snap:
                    if hasattr(snap, 'latest_trade') and snap.latest_trade:
                        has_data = True
                    elif hasattr(snap, 'daily_bar') and snap.daily_bar:
                        has_data = True
                        
                if has_data:
                    count_with_data += 1
                else:
                    print(f"   {symbol}: No data in snapshot")
        
        print(f"   Result: {count_with_data}/{batch_size} stocks have data")
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        traceback.print_exc()
    
    time.sleep(0.5)  # Delay between tests

# Test the exact method used in market_universe.py
print("\n2. TESTING MARKET_UNIVERSE SCAN_BATCH METHOD")
print("-" * 40)

def scan_batch_test(symbols):
    """Replicate the scan_batch method from market_universe.py"""
    opportunities = []
    
    try:
        # Get snapshots for all symbols in batch
        request = StockSnapshotRequest(symbol_or_symbols=symbols)
        snapshots = data_client.get_stock_snapshot(request)
        
        print(f"   Requested {len(symbols)} symbols")
        print(f"   Got snapshots for: {list(snapshots.keys())[:5]}...")  # Show first 5
        
        for symbol in symbols:
            try:
                if symbol not in snapshots:
                    print(f"   {symbol}: NOT in snapshots response")
                    continue
                
                snapshot = snapshots[symbol]
                
                # Basic data validation
                if not snapshot.latest_trade or not snapshot.daily_bar:
                    print(f"   {symbol}: Missing trade or bar data")
                    continue
                
                price = snapshot.latest_trade.price
                volume = snapshot.daily_bar.volume if snapshot.daily_bar else 0
                
                # Very basic filters - just to remove junk
                if price < 1.0 or price > 10000.0:
                    print(f"   {symbol}: Price out of range ({price})")
                    continue
                
                if volume < 100000:
                    print(f"   {symbol}: Volume too low ({volume})")
                    continue
                
                opportunities.append({
                    'symbol': symbol,
                    'price': price,
                    'volume': volume
                })
                
            except Exception as e:
                print(f"   {symbol}: Error processing - {e}")
                continue
        
    except Exception as e:
        print(f"   Batch scan error: {e}")
        traceback.print_exc()
    
    return opportunities

# Test with a batch
test_batch = tradeable[:50]
print(f"\nTesting batch of {len(test_batch)} stocks...")
results = scan_batch_test(test_batch)
print(f"\nResults: {len(results)} stocks passed all filters")

if results:
    print("\nFirst 5 results:")
    for r in results[:5]:
        print(f"   {r['symbol']}: ${r['price']:.2f}, Volume: {r['volume']:,}")

# Test specific problem stocks
print("\n3. TESTING SPECIFIC STOCKS FROM TRADEABLE LIST")
print("-" * 40)

test_symbols = tradeable[:5]  # First 5 from tradeable list
for symbol in test_symbols:
    try:
        request = StockSnapshotRequest(symbol_or_symbols=symbol)
        snapshot = data_client.get_stock_snapshot(request)
        
        if symbol in snapshot:
            snap = snapshot[symbol]
            print(f"\n{symbol}:")
            print(f"   Has snapshot: Yes")
            print(f"   Has latest_trade: {snap.latest_trade is not None}")
            print(f"   Has daily_bar: {snap.daily_bar is not None}")
            
            if snap.latest_trade:
                print(f"   Price: ${snap.latest_trade.price}")
            if snap.daily_bar:
                print(f"   Volume: {snap.daily_bar.volume}")
        else:
            print(f"{symbol}: Not in snapshot response")
            
    except Exception as e:
        print(f"{symbol}: Error - {e}")

print("\n" + "=" * 60)
print("DIAGNOSIS")
print("=" * 60)

if len(results) == 0:
    print("\n❌ The batch scanning is failing!")
    print("\nLikely causes:")
    print("1. Volume filter (100,000) is too high")
    print("2. Many stocks don't have daily_bar data")
    print("3. The snapshot request format might be wrong")
    print("\nRECOMMENDED FIX:")
    print("In market_universe.py, modify scan_batch to:")
    print("1. Remove or lower the volume filter")
    print("2. Don't require both latest_trade AND daily_bar")
    print("3. Use OR instead of AND for data validation")
else:
    print(f"\n✅ Found {len(results)} stocks with data")
    print("The scanning works but filters might be too strict")