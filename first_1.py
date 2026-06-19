import yfinance as yf
import pandas as pd

data = yf.download("RELIANCE.NS", period="1mo", interval="1d")
data = data.xs("RELIANCE.NS", axis=1, level=1)

data['SMA_20'] = data['Close'].rolling(window=20).mean()
data['Signal'] = data['Close'] > data['SMA_20']
data['Position'] = data['Signal'].shift(1)

# Strategy Returns
data['Returns'] = data['Close'].pct_change() * data['Position']
data['Strategy'] = (1 + data['Returns']).cumprod()

# Buy & Hold Returns
data['BH_Returns'] = data['Close'].pct_change()
data['Buy_Hold'] = (1 + data['BH_Returns']).cumprod()

data_clean = data.dropna()
print(data_clean[['Close', 'Strategy', 'Buy_Hold']].tail())

# Compare final
print("\n📊 Final Result:")
print(f"Strategy Return: {data_clean['Strategy'].iloc[-1] - 1:.2%}")
print(f"Buy & Hold Return: {data_clean['Buy_Hold'].iloc[-1] - 1:.2%}")