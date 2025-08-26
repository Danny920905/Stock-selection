import pickle
import pandas as pd
import finlab
finlab.login('A26ST19qVRhWtn0vmpDy/tGMaAh8HCcaRZZXrayvn24Y/sFJ9UNEMBRF5w/M49kb#free')  # ← 請填入自己的 API key
from finlab import data


data.use_local_data_only = True
data.set_storage(data.FileStorage())
print("快取路徑:", data._storage._path)

'''# 你要檢查哪個快取檔就改這裡
CACHE_FILE = "finlab_cache_raw.pkl"   # 或 "finlab_cache_full.pkl"

with open(CACHE_FILE, "rb") as f:
    cached = pickle.load(f)

print("📦 這個快取檔裡的 keys：", cached.keys())
print("📅 日期：", cached.get("date", None))
print("🆚 版本：", cached.get("version", None))

df = cached["data"]

print("\n=== DataFrame 基本資訊 ===")
print(df.info())

print("\n=== 欄位名稱 ===")
print(df.columns.tolist())

print("\n=== 前 10 列資料 ===")
print(df.head(10))

print("\n=== index 資訊 ===")
print(df.index)
'''