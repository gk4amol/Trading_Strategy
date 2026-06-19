import yfinance as yf
import pandas as pd  # Yeh line add karo

# Data download
data = yf.download("RELIANCE.NS", period="1mo", interval="1d")

# MultiIndex hatana
data = data.xs("RELIANCE.NS", axis=1, level=1)

# Moving Average
data['SMA_20'] = data['Close'].rolling(window=20).mean()

# Signal
data['Signal'] = data['Close'] > data['SMA_20']

# Drop NaN
data_clean = data.dropna()

# Result
print(data_clean[['Close', 'SMA_20', 'Signal']].tail())