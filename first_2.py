import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def run_strategy(symbol, period="6mo", window=50, stop_loss=0.05):
    try:
        data = yf.download(symbol, period=period, interval="1d", progress=False)
        
        if data.empty:
            return None
        
        if isinstance(data.columns, pd.MultiIndex):
            data = data.xs(symbol, axis=1, level=1)
        
        # SMA
        data['SMA'] = data['Close'].rolling(window=window).mean()
        
        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        
        # Signal: SMA + RSI
        data['Signal'] = (data['Close'] > data['SMA']) & (data['RSI'] < 70)
        data['Position'] = data['Signal'].shift(1)
        
        # Stop-Loss
        data['Entry_Price'] = data['Close'].where(data['Position'] == 1).ffill()
        data['Stop_Loss_Price'] = data['Entry_Price'] * (1 - stop_loss)
        data['SL_Hit'] = (data['Close'] < data['Stop_Loss_Price']) & (data['Position'] == 1)
        data['Position'] = data['Position'] & ~data['SL_Hit'].shift(1).fillna(False)
        
        data['Returns'] = data['Close'].pct_change() * data['Position']
        data['Strategy'] = (1 + data['Returns']).cumprod()
        
        data['BH_Returns'] = data['Close'].pct_change()
        data['Buy_Hold'] = (1 + data['BH_Returns']).cumprod()
        
        data_clean = data.dropna()
        
        if not data_clean.empty:
            strategy_return = data_clean['Strategy'].iloc[-1] - 1
            bh_return = data_clean['Buy_Hold'].iloc[-1] - 1
            
            # Sharpe Ratio
            sharpe = data_clean['Returns'].mean() / data_clean['Returns'].std() * (252**0.5)
            
            # Max Drawdown
            cumulative = (1 + data_clean['Returns']).cumprod()
            peak = cumulative.expanding().max()
            drawdown = (cumulative - peak) / peak
            max_drawdown = drawdown.min()
            
            return {
                'symbol': symbol,
                'strategy_return': strategy_return,
                'bh_return': bh_return,
                'difference': strategy_return - bh_return,
                'sharpe': sharpe,
                'max_drawdown': max_drawdown,
                'data': data_clean
            }
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

# Multiple stocks
symbols = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"]
results = []

for symbol in symbols:
    result = run_strategy(symbol, period="6mo", window=50, stop_loss=0.05)
    if result:
        results.append(result)
        print(f"{result['symbol']}: {result['strategy_return']:.2%} vs {result['bh_return']:.2%} (Diff: {result['difference']:.2%}) | Sharpe: {result['sharpe']:.2f} | MaxDD: {result['max_drawdown']:.2%}")

print("\n" + "="*70)
print("📊 FINAL SUMMARY - SMA + RSI + Stop-Loss Strategy")
print("="*70)
print(f"{'Stock':<15} {'Strategy':<10} {'BuyHold':<10} {'Diff':<10} {'Sharpe':<8} {'MaxDD':<10}")
print("-"*70)

for r in results:
    print(f"{r['symbol']:<15} {r['strategy_return']:<10.2%} {r['bh_return']:<10.2%} {r['difference']:<10.2%} {r['sharpe']:<8.2f} {r['max_drawdown']:<10.2%}")

# Equity Curve
plt.figure(figsize=(12, 6))
for r in results:
    data_clean = r['data']
    plt.plot(data_clean.index, data_clean['Strategy'], label=r['symbol'], linewidth=2)

plt.xlabel('Date')
plt.ylabel('Equity Curve')
plt.title('Strategy Equity Curves with Stop-Loss')
plt.legend()
plt.grid(True)
plt.show()