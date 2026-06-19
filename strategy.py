import yfinance as yf
import pandas as pd

def run_strategy(symbol, period="1y", window=100):
    """Run SMA strategy on any stock"""
    try:
        data = yf.download(symbol, period=period, interval="1d", progress=False)
        
        if data.empty:
            return None
        
        if isinstance(data.columns, pd.MultiIndex):
            data = data.xs(symbol, axis=1, level=1)
        
        data['SMA'] = data['Close'].rolling(window=window).mean()
        data['Signal'] = data['Close'] > data['SMA']
        data['Position'] = data['Signal'].shift(1)
        
        data['Returns'] = data['Close'].pct_change() * data['Position']
        data['Strategy'] = (1 + data['Returns']).cumprod()
        
        data['BH_Returns'] = data['Close'].pct_change()
        data['Buy_Hold'] = (1 + data['BH_Returns']).cumprod()
        
        data_clean = data.dropna()
        
        if not data_clean.empty:
            strategy_return = data_clean['Strategy'].iloc[-1] - 1
            bh_return = data_clean['Buy_Hold'].iloc[-1] - 1
            return {
                'symbol': symbol,
                'strategy_return': strategy_return,
                'bh_return': bh_return,
                'difference': strategy_return - bh_return
            }
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None
    # Sharpe Ratio (Risk-adjusted return)
sharpe = data_clean['Returns'].mean() / data_clean['Returns'].std() * (252**0.5)

# Max Drawdown (Biggest loss)
cumulative = (1 + data_clean['Returns']).cumprod()
peak = cumulative.expanding().max()
drawdown = (cumulative - peak) / peak
max_drawdown = drawdown.min()