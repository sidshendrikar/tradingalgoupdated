"""
market_calendar.py - Market hours and holiday checking
"""

import pandas_market_calendars as mcal
import pandas as pd
from datetime import datetime, timedelta
import pytz

class MarketCalendar:
    """Check market hours and holidays"""
    
    def __init__(self):
        self.nyse = mcal.get_calendar('NYSE')
        self.et = pytz.timezone('US/Eastern')
    
    def is_market_open(self, dt=None):
        """Check if market is currently open"""
        if dt is None:
            dt = datetime.now(self.et)
        else:
            dt = dt.astimezone(self.et)
        
        # Check if it's a weekend
        if dt.weekday() >= 5:  # Saturday = 5, Sunday = 6
            return False, "Weekend"
        
        # Check for holidays
        date_str = dt.strftime('%Y-%m-%d')
        schedule = self.nyse.schedule(start_date=date_str, end_date=date_str)
        
        if schedule.empty:
            return False, "Market Holiday"
        
        # Check current time
        current_time = dt.time()
        market_open = datetime.strptime('09:30', '%H:%M').time()
        market_close = datetime.strptime('16:00', '%H:%M').time()
        
        if current_time < market_open:
            return False, "Pre-market"
        elif current_time > market_close:
            return False, "After-hours"
        else:
            return True, "Market Open"
    
    def next_market_open(self):
        """Get next market open time"""
        now = datetime.now(self.et)
        
        # Get next 5 trading days
        future = now + timedelta(days=10)
        schedule = self.nyse.schedule(
            start_date=now.strftime('%Y-%m-%d'),
            end_date=future.strftime('%Y-%m-%d')
        )
        
        if not schedule.empty:
            next_open = schedule.iloc[0]['market_open']
            if pd.Timestamp(next_open).tz_convert(self.et) > now:
                return pd.Timestamp(next_open).tz_convert(self.et)
            elif len(schedule) > 1:
                return pd.Timestamp(schedule.iloc[1]['market_open']).tz_convert(self.et)
        
        return None
    
    def is_holiday(self, date=None):
        """Check if date is a market holiday"""
        if date is None:
            date = datetime.now(self.et).date()
        
        date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
        schedule = self.nyse.schedule(start_date=date_str, end_date=date_str)
        
        return schedule.empty

# Global instance
market_calendar = MarketCalendar()

def check_market_status():
    """Quick check of market status"""
    is_open, status = market_calendar.is_market_open()
    
    if is_open:
        print(f"✅ Market is OPEN")
    else:
        print(f"❌ Market is CLOSED: {status}")
        next_open = market_calendar.next_market_open()
        if next_open:
            print(f"   Next open: {next_open.strftime('%Y-%m-%d %H:%M %Z')}")
    
    return is_open, status

if __name__ == "__main__":
    check_market_status()
