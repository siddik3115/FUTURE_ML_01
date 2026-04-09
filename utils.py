steamlit run appimport pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sample_data(num_days=730):
    """
    Generates synthetic daily sales data for a retail business.
    Includes trend, seasonality, and noise.
    """
    np.random.seed(42)
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_days)]
    
    # Base trend (slow growth)
    base = 100
    trend = np.linspace(0, 50, num_days)
    
    # Weekly seasonality (higher sales on Fridays and Saturdays)
    weekly_seasonality = []
    for d in dates:
        if d.weekday() == 4: # Friday
            weekly_seasonality.append(20)
        elif d.weekday() == 5: # Saturday
            weekly_seasonality.append(30)
        elif d.weekday() == 6: # Sunday
            weekly_seasonality.append(10)
        else:
            weekly_seasonality.append(0)
            
    # Yearly seasonality (Holiday peak in December, summer slump)
    yearly_seasonality = []
    for d in dates:
        month = d.month
        if month == 12:
            yearly_seasonality.append(40) # Holiday boom
        elif month == 11:
            yearly_seasonality.append(25) # Black Friday build up
        elif month in [1, 2]:
            yearly_seasonality.append(-10) # Post-holiday slump
        else:
            yearly_seasonality.append(0)
            
    # Noise
    noise = np.random.normal(0, 5, num_days)
    
    sales = base + trend + np.array(weekly_seasonality) + np.array(yearly_seasonality) + noise
    sales = np.maximum(sales, 0) # Ensure no negative sales
    
    df = pd.DataFrame({
        'ds': dates,
        'y': sales
    })
    
    return df

def get_kpis(df, forecast):
    """
    Calculates key metrics for the dashboard.
    """
    # Total historical sales
    total_sales = df['y'].sum()
    
    # Average daily sales last 30 days
    last_30_avg = df['y'].tail(30).mean()
    
    # Forecasted total for the next 30 days
    # (Assuming forecast starts where historical data ends)
    future_30 = forecast[forecast['ds'] > df['ds'].max()].head(30)
    forecast_total = future_30['yhat'].sum()
    
    # Trend direction (comparing last 30 days with previous 30 days)
    prev_30_avg = df['y'].iloc[-60:-30].mean()
    growth = ((last_30_avg - prev_30_avg) / prev_30_avg) * 100 if prev_30_avg > 0 else 0
    
    return {
        "Total Sales (Hist)": f"${total_sales:,.2f}",
        "30-Day Avg": f"${last_30_avg:.2f}",
        "Predicted Next Month": f"${forecast_total:,.2f}",
        "Growth Trend": f"{growth:+.1f}%"
    }
