import pandas as pd
import numpy as np
import pickle
import datetime
from finlab import backtest
from Finlab_output_2 import analyze_stocks

CACHE_FILE_RAW = r"C:\Users\chuny\finlab_cache_full.pkl"

with open(CACHE_FILE_RAW, "rb") as f:
    cached = pickle.load(f)

df_raw = cached["data"]
df_raw["日期"] = pd.to_datetime(df_raw["日期"])
print(f"讀取原始快取，總筆數: {len(df_raw)}")

# 將篩選好的資料轉成每日持股訊號 (1 = 買入, 0 = 不買)
df_signal = analyze_stocks(df_raw)
df_signal['signal'] = 1  # 符合條件 = 買入

# 建立每日 signal dataframe
signal_df = df_signal.pivot(index='日期', columns='symbol', values='signal').fillna(0)

# 設定回測參數
bt = backtest.BackTest(
    signal=signal_df,        # 每日持股信號
    price=df_raw.pivot(index='日期', columns='symbol', values='收盤價'),
    start=None,              # 開始日期，可設定如 datetime.date(2020,1,1)
    end=None,                # 結束日期
    hold=5                   # 持有 5 天
)

# 執行回測
result = bt.run()
print(result.performance)