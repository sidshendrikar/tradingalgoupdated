#!/usr/bin/env python3
"""
force_full_scan.py - Force a comprehensive market scan with dynamic position sizing
FIXED VERSION for $2,000 account
"""

import asyncio
import sys
import os
import logging
from datetime import datetime
from typing import List

# Add path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(message)s',
    datefmt='%H:%M:%S'
)

# OVERRIDE: Force correct account value
import config
REAL_ACCOUNT_VALUE = config.TOTAL_CAPITAL if hasattr(config, 'TOTAL_CAPITAL') else 2000.0

def get_account_value():
    '''Always return our real trading capital'''
    return REAL_ACCOUNT_VALUE

logger = logging.getLogger('FORCE_SCAN')

def calculate_position_sizes_small_account(stock_analyses: List, account_value: float = None):
    """
    Position sizing specifically for small accounts ($2000)
    
    Rules for $2000 account:
    - Max 4 positions
    - 25% max per position ($500)
    - Minimum $100 per position
    - Leave 10% cash reserve
    """
    if account_value is None or account_value > 10000:
        account_value = REAL_ACCOUNT_VALUE
    
    if not stock_analyses:
        return []
    
    # Sort by score
    sorted_stocks = sorted(stock_analyses, key=lambda x: x.score, reverse=True)
    
    # For $2000, take max 4 positions
    max_positions = 4
    stocks_to_trade = sorted_stocks[:max_positions]
    
    total_allocated = 0
    max_allocation = account_value * 0.90  # Keep 10% cash
    
    for stock in stocks_to_trade:
        # Skip if we've allocated enough
        if total_allocated >= max_allocation:
            stock.position_size = 0
            stock.position_value = 0
            continue
        
        # Position size based on score
        if stock.score >= 8.0:
            position_pct = 0.25  # 25% for high conviction
        elif stock.score >= 7.0:
            position_pct = 0.20  # 20% for good conviction
        else:
            position_pct = 0.15  # 15% for moderate conviction
        
        position_value = account_value * position_pct
        
        # Ensure we don't over-allocate
        remaining = max_allocation - total_allocated
        position_value = min(position_value, remaining)
        
        # Minimum position check
        if position_value < 100:
            stock.position_size = 0
            stock.position_value = 0
            continue
        
        # Calculate shares
        if stock.entry_price > 0 and stock.entry_price < position_value:  # Can afford at least 1 share
            shares = int(position_value / stock.entry_price)
            stock.position_size = shares
            stock.position_value = shares * stock.entry_price
            total_allocated += stock.position_value
        else:
            stock.position_size = 0
            stock.position_value = 0
        
        # Risk calculation
        if hasattr(stock, 'stop_loss') and stock.stop_loss > 0 and stock.entry_price > 0:
            risk_per_share = stock.entry_price - stock.stop_loss
            stock.position_risk = risk_per_share * stock.position_size
            stock.risk_percent = (stock.position_risk / account_value) * 100
        else:
            stock.position_risk = 0
            stock.risk_percent = 0
    
    # Filter out stocks with 0 position size
    tradeable_stocks = [s for s in stocks_to_trade if s.position_size > 0]
    
    # Log summary
    total_risk = sum(s.position_risk for s in tradeable_stocks)
    
    logger.info(f"\nSmall Account Position Sizing:")
    logger.info(f"  Account Value: ${account_value:,.2f}")
    logger.info(f"  Positions Taken: {len(tradeable_stocks)} (max 4)")
    logger.info(f"  Total Allocated: ${total_allocated:,.2f} ({(total_allocated/account_value)*100:.1f}%)")
    logger.info(f"  Total Risk: ${total_risk:,.2f} ({(total_risk/account_value)*100:.1f}%)")
    
    return tradeable_stocks

def calculate_position_sizes(stock_analyses: List, account_value: float = None):
    """
    Dynamic position sizing based on number of opportunities
    
    For small accounts ($2000): Use calculate_position_sizes_small_account instead
    For larger accounts: Original logic
    """
    # Force correct account value
    if account_value is None or account_value > 10000:
        account_value = REAL_ACCOUNT_VALUE
    
    # For small accounts, use specialized function
    if account_value <= 3000:
        return calculate_position_sizes_small_account(stock_analyses, account_value)
    
    if not stock_analyses:
        return []
    
    # Original logic for larger accounts
    sorted_stocks = sorted(stock_analyses, key=lambda x: x.score, reverse=True)
    
    num_opportunities = len(sorted_stocks)
    max_positions = 15
    
    if num_opportunities <= 10:
        base_allocation = 0.10  # 10% each
        stocks_to_trade = sorted_stocks
    elif num_opportunities <= 15:
        base_allocation = 1.0 / num_opportunities  
        stocks_to_trade = sorted_stocks
    else:
        base_allocation = 1.0 / 15  # ~6.67% each
        stocks_to_trade = sorted_stocks[:15]
        logger.info(f"Limiting to top 15 stocks out of {num_opportunities} opportunities")
    
    total_confidence = sum(s.confidence for s in stocks_to_trade)
    
    for stock in stocks_to_trade:
        confidence_weight = stock.confidence / total_confidence if total_confidence > 0 else 1.0 / len(stocks_to_trade)
        position_value = account_value * base_allocation * confidence_weight * len(stocks_to_trade)
        max_position_value = account_value * 0.15
        position_value = min(position_value, max_position_value)
        
        if stock.entry_price > 0:
            shares = int(position_value / stock.entry_price)
            stock.position_size = shares
            stock.position_value = shares * stock.entry_price
        else:
            stock.position_size = 0
            stock.position_value = 0
        
        if hasattr(stock, 'stop_loss') and stock.stop_loss > 0 and stock.entry_price > 0:
            risk_per_share = stock.entry_price - stock.stop_loss
            stock.position_risk = risk_per_share * stock.position_size
            stock.risk_percent = (stock.position_risk / account_value) * 100
        else:
            stock.position_risk = 0
            stock.risk_percent = 0
    
    tradeable_stocks = [s for s in stocks_to_trade if s.position_size > 0]
    
    total_allocated = sum(s.position_value for s in tradeable_stocks)
    total_risk = sum(s.position_risk for s in tradeable_stocks)
    
    logger.info(f"\nPosition Sizing Summary:")
    logger.info(f"  Account Value: ${account_value:,.2f}")
    logger.info(f"  Opportunities Found: {num_opportunities}")
    logger.info(f"  Positions Taken: {len(tradeable_stocks)}")
    logger.info(f"  Total Allocated: ${total_allocated:,.2f} ({(total_allocated/account_value)*100:.1f}%)")
    logger.info(f"  Total Risk: ${total_risk:,.2f} ({(total_risk/account_value)*100:.1f}%)")
    
    return tradeable_stocks

async def force_scan():
    """Force a comprehensive market scan"""
    try:
        print("\n" + "="*80)
        print("FORCING COMPREHENSIVE MARKET SCAN")
        print("="*80)
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Import here to avoid circular imports
        from analyzer_main import EnhancedResearchSystem
        
        # Initialize system
        print("\nInitializing research system...")
        system = EnhancedResearchSystem()
        
        # Check market status
        try:
            clock = system.trading_client.get_clock()
            if clock.is_open:
                print(f"✅ Market is OPEN")
            else:
                print(f"⚠️  Market is CLOSED (will scan anyway)")
                print(f"   Next open: {clock.next_open}")
        except:
            print("⚠️  Could not check market status")
            clock = None
        
        # Get account info
        try:
            account = system.trading_client.get_account()
            paper_account_value = float(account.portfolio_value)
            buying_power = float(account.buying_power)
            print(f"\n💰 Paper Account Status:")
            print(f"   Paper Portfolio Value: ${paper_account_value:,.2f}")
            print(f"   Paper Buying Power: ${buying_power:,.2f}")
            
            # IMPORTANT: Use configured capital for position sizing
            account_value = REAL_ACCOUNT_VALUE
            print(f"\n📊 Using Configured Trading Capital: ${account_value:,.2f}")
            print(f"   Max Position Size: ${account_value * 0.25:,.2f}")
            print(f"   Max Positions: 4")
            
        except:
            account_value = REAL_ACCOUNT_VALUE
            print(f"\n⚠️  Using configured account value: ${account_value:,.2f}")
        
        # Run the scan
        print(f"\n🔍 Starting scan of entire market...")
        print(f"   This will take approximately 12-15 minutes")
        print(f"   Phase 1: Technical analysis of all stocks")
        print(f"   Phase 2: Sentiment analysis of top 100")
        print(f"   Phase 3: Position sizing for final selection\n")
        
        results = await system.run_scheduled_scan("manual")
        
        if results:
            print(f"\n✅ Scan complete! Found {len(results)} opportunities")
            
            # Apply position sizing
            print("\n📊 Calculating optimal position sizes for ${:,.2f} account...".format(account_value))
            
            # Use appropriate sizing based on account size
            if account_value <= 3000:
                sized_positions = calculate_position_sizes_small_account(results, account_value)
            else:
                sized_positions = calculate_position_sizes(results, account_value)
            
            # Display results
            print(f"\n{'='*100}")
            print(f"{'Rank':<5} {'Symbol':<8} {'Score':<7} {'Entry':<10} {'Shares':<8} {'Value':<12} {'Risk%':<7} {'Stop':<10} {'Target':<10}")
            print(f"{'-'*100}")
            
            for i, stock in enumerate(sized_positions[:20], 1):
                # Get attributes safely
                entry_price = getattr(stock, 'entry_price', 0)
                position_size = getattr(stock, 'position_size', 0)
                position_value = getattr(stock, 'position_value', 0)
                risk_percent = getattr(stock, 'risk_percent', 0)
                stop_loss = getattr(stock, 'stop_loss', entry_price * 0.95)
                take_profit = getattr(stock, 'take_profit', entry_price * 1.15)
                
                print(f"{i:<5} {stock.symbol:<8} {stock.score:<7.2f} "
                      f"${entry_price:<9.2f} {position_size:<8} "
                      f"${position_value:<11,.0f} {risk_percent:<6.1f}% "
                      f"${stop_loss:<9.2f} ${take_profit:<9.2f}")
                
                # Show reasons for top positions
                if i <= 4 and hasattr(stock, 'reasons'):
                    reasons_str = ', '.join(stock.reasons[:3]) if stock.reasons else 'Technical signals'
                    print(f"      📍 {reasons_str}")
                    
                    # Show scores if available
                    scores = []
                    if hasattr(stock, 'technical_score'):
                        scores.append(f"Tech:{stock.technical_score:.1f}")
                    if hasattr(stock, 'ml_score'):
                        scores.append(f"ML:{stock.ml_score:.1f}")
                    if hasattr(stock, 'sentiment_score'):
                        scores.append(f"Sent:{stock.sentiment_score:.1f}")
                    
                    if scores:
                        print(f"      📈 {' '.join(scores)}")
            
            # Risk summary
            print(f"\n{'='*100}")
            print("RISK MANAGEMENT SUMMARY")
            print(f"{'-'*100}")
            
            total_positions = len(sized_positions)
            total_value = sum(getattr(s, 'position_value', 0) for s in sized_positions)
            total_risk = sum(getattr(s, 'position_risk', 0) for s in sized_positions)
            avg_score = sum(s.score for s in sized_positions) / len(sized_positions) if sized_positions else 0
            
            print(f"Total Positions: {total_positions}")
            print(f"Total Allocated: ${total_value:,.2f} ({(total_value/account_value)*100:.1f}% of portfolio)")
            print(f"Total Risk: ${total_risk:,.2f} ({(total_risk/account_value)*100:.1f}% of portfolio)")
            print(f"Average Score: {avg_score:.2f}")
            print(f"Remaining Cash: ${account_value - total_value:,.2f}")
            
            # Save to database
            try:
                await system.store_scan_results(sized_positions, "manual_scan")
                print(f"\n✅ Results saved to database")
            except Exception as e:
                print(f"\n⚠️  Could not save to database: {e}")
            
            # Trading recommendations
            print(f"\n{'='*100}")
            print("TRADING RECOMMENDATIONS")
            print(f"{'-'*100}")
            
            if account_value <= 3000:
                print("✅ Small Account Strategy Active")
                print(f"   • Maximum 4 positions (selected {total_positions})")
                print(f"   • Position sizes: ${100:.0f}-${account_value * 0.25:.0f}")
                print("   • Focus on highest conviction trades only")
                print("   • 10% cash reserve maintained")
            elif total_positions <= 10:
                print("✅ Market showing selective opportunities - LARGER position sizes")
                print("   • Using 10% allocation per position")
                print("   • Focus on high-conviction trades")
            else:
                print("✅ Market showing good opportunities - STANDARD position sizes")
                print("   • Diversified across positions")
                print("   • Balanced risk approach")
            
            # Exit if market closed
            if clock and not clock.is_open:
                print(f"\n⚠️  Market is closed. Orders will be queued for next session.")
            
            return sized_positions
            
        else:
            print("\n❌ Scan completed but no opportunities found")
            print("   This could mean:")
            print("   • Market conditions are unfavorable")
            print("   • All stocks below minimum score threshold")
            print("   • Data connection issues")
            return []
            
    except Exception as e:
        print(f"\n❌ Scan failed: {e}")
        import traceback
        traceback.print_exc()
        return []

async def main():
    """Main entry point"""
    try:
        # Run the scan
        results = await force_scan()
        
        if results:
            print(f"\n{'='*80}")
            print("SCAN COMPLETE")
            print(f"{'='*80}")
            print(f"Found {len(results)} tradeable positions")
            print("\nNext steps:")
            print("1. Review the positions above")
            print("2. Run executor to place trades: python trading_executor.py")
            print("3. Monitor positions throughout the day")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Scan interrupted by user")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("Starting forced scan...")
    print(f"Configured capital: ${REAL_ACCOUNT_VALUE:,.2f}")
    asyncio.run(main())