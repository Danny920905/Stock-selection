# Finlab_collect_data_1.py
import os
import datetime
import pickle
import numpy as np
import pandas as pd

# 匯入管理 feather 的模組（注意：這個模組內已經處理好何時需要向 FinLab 下載）
# 請確保 input_Finlab_0.py 在同一資料夾，且其中有 update_all_datasets(...) 函式
from utils_0 import timing, FUNC_TIMINGS
from input_Finlab_0 import update_all_datasets

# 輸出 / 快取 設定
if os.environ.get("GITHUB_ACTIONS") == "true":
    # workflow 環境
    OUTPUT_DIR = "./database"
    SAVE_DIR = "./finlab_db/stock_pick"
else:
    # 本機環境
    OUTPUT_DIR = r"C:\Users\chuny\OneDrive - 國立中山大學\桌面\元大\test\database"
    SAVE_DIR = r"C:\Users\chuny\finlab_db\stock_pick"
    
CACHE_FILE_RAW = os.path.join(OUTPUT_DIR, "finlab_cache_raw.pkl")   # 原始合併資料快取（未計算技術指標）
CACHE_FILE_FULL = os.path.join(OUTPUT_DIR, "finlab_cache_full.pkl") # 含技術指標的完整快取
CACHE_VERSION = "v1"

# 可設定要保留幾年資料（合併 feather 時會用到）
DEFAULT_YEARS = 5

@timing
def _safe_merge_all(dict_of_dfs: dict) -> pd.DataFrame:
    """
    將 update_all_datasets 回傳的 dict{name: df_long} 合併成 single dataframe。
    每個 df_long 應該包含 ['日期','symbol', <value>]。
    若某些 dataset 欄位不存在，會略過，並在 console 印出提示。
    """
    dfs = []
    print("=== Debug datasets ===")
    for name, df in dict_of_dfs.items():
        if df is None:
            print(f"{name}: None (skip)")
            continue
        if df.empty:
            print(f"{name}: Empty (skip)")
            continue

        # 嘗試自動 rename 欄位
        df = df.rename(columns={c: '日期' if c.lower() in ('date', 'level_0') else c for c in df.columns})
        df = df.rename(columns={c: 'symbol' if c.lower() in ('level_1', 'symbol', 'ticker', 'stock_id') else c for c in df.columns})

        # 最後檢查必要欄位
        if '日期' not in df.columns or 'symbol' not in df.columns:
            print(f"⚠️ {name}: 缺少必要欄位，跳過。欄位 = {df.columns.tolist()}")
            continue

        print(f"{name}: OK, 欄位 = {df.columns.tolist()[:10]} ...")
        dfs.append(df)

    if not dfs:
        raise ValueError("❌ 沒有任何有效的 dataset，無法建立合併結果。")

    # 以第一個 dataframe 為 base，逐一以 outer merge 合併
    base = dfs[0].copy()
    for other in dfs[1:]:
        value_cols = [c for c in other.columns if c not in ('日期', 'symbol')]
        if not value_cols:
            continue
        base = pd.merge(base, other[['日期', 'symbol'] + value_cols], on=['日期', 'symbol'], how='outer')

    # 最終檢查
    if 'symbol' not in base.columns:
        raise ValueError("❌ 合併後的 DataFrame 缺少 'symbol' 欄位，請檢查 input_Finlab_0 的輸出格式")

    return base

@timing
def compute_technical_indicators(df: pd.DataFrame, ma_days=(5,10,20,60,120,240)) -> pd.DataFrame:
    """
    針對已合併的長表（columns 包含 '日期','symbol','收盤價','開盤價','成交股數','最高價','最低價' 等）
    計算移動平均、Kbar、VOL_MA5、Upline、Downline 以及均線差異等欄位。
    回傳含新欄位的 DataFrame。
    """
    df = df.copy()
    # 轉型
    if '日期' in df.columns:
        df['日期'] = pd.to_datetime(df['日期'])
    # 確保 symbol 為字串
    if 'symbol' in df.columns:
        df['symbol'] = df['symbol'].astype(str)

    # 將可能為字串的數值欄轉成數值
    num_cols = [c for c in df.columns if c not in ('日期','symbol')]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # groupby 計算
    def _apply(group):
        group = group.sort_values('日期').copy()
        if '收盤價' in group.columns:
            for n in ma_days:
                group[f"MA_{n}"] = group['收盤價'].rolling(n, min_periods=n).mean()
        else:
            for n in ma_days:
                group[f"MA_{n}"] = np.nan

        # Kbar (若開盤或收盤缺值則為 NaN)
        if ('收盤價' in group.columns) and ('開盤價' in group.columns):
            group['Kbar'] = np.abs(group['收盤價'] / group['開盤價'] - 1)
        else:
            group['Kbar'] = np.nan

        # Upline / Downline
        if ('最高價' in group.columns) and ('收盤價' in group.columns) and ('開盤價' in group.columns):
            group['Upline'] = group['最高價'] - np.maximum(group['收盤價'].fillna(-np.inf), group['開盤價'].fillna(-np.inf))
        else:
            group['Upline'] = np.nan

        if ('最低價' in group.columns) and ('收盤價' in group.columns) and ('開盤價' in group.columns):
            group['Downline'] = np.minimum(group['收盤價'].fillna(np.inf), group['開盤價'].fillna(np.inf)) - group['最低價']
        else:
            group['Downline'] = np.nan

        # VOL_MA5
        if '成交股數' in group.columns:
            group['VOL_MA5'] = group['成交股數'].rolling(5, min_periods=5).mean()
        else:
            group['VOL_MA5'] = np.nan

        # 均線差
        for a,b,name in [(5,10,'MA5-10'), (10,20,'MA10-20'), (20,60,'MA20-60'), (60,120,'MA60-120'), (120,240,'MA120-240')]:
            ma_a = f"MA_{a}"
            ma_b = f"MA_{b}"
            if ma_a in group.columns and ma_b in group.columns:
                group[name] = group[ma_a] - group[ma_b]
            else:
                group[name] = np.nan
        return group

    # 避免 group 太多時 memory 爆掉：使用 groupby.apply（已排序）
    df = df.sort_values(['symbol','日期'])
    df = df.groupby('symbol', group_keys=False).apply(_apply)
    df = df.reset_index(drop=True)
    return df

@timing
def fetch_price_and_t86_from_feather(save_dir: str = SAVE_DIR, years: int = DEFAULT_YEARS,
                                     auto_update: bool = False, force_update: bool = False,
                                     save_raw_cache: bool = True, save_full_cache: bool = True):
    """
    主要函式：從 feather 讀取所有 dataset（若 auto_update=True 則會先讓 input_Finlab_0 檢查並在必要時增量更新 feather），
    合併成單一 DataFrame、存 raw 快取、計算技術指標並存完整快取，最後回傳完整 DataFrame。

    參數:
      - save_dir: feather 存放路徑
      - years: 若指定，僅保留近 N 年資料（會傳給 update_all_datasets 與在合併時過濾）
      - auto_update: 是否允許 input_Finlab_0 去檢查/更新 feather（預設 False，避免不必要網路）
      - force_update: 若 True 則強制更新 feather（不建議常用，會向 FinLab 請求）
      - save_raw_cache / save_full_cache: 是否將快取寫入檔案
    """
    # 1) 取得所有 feather dataset（若 auto_update=True，input_Finlab_0 會在需要時向 FinLab 下載）
    all_data = update_all_datasets(save_dir, years=years, auto_update=auto_update, force_update=force_update)

    # 2) 合併成 single long dataframe
    merged = _safe_merge_all(all_data)

    # 若 years 指定，過濾日期
    if years and years > 0 and not merged.empty:
        cutoff = datetime.date.today() - datetime.timedelta(days=365 * years)
        merged = merged[merged['日期'].dt.date >= cutoff]

    # 3) 存 raw 快取（包含原始合併表，未計算技術指標）
    today = datetime.date.today()
    if save_raw_cache:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        try:
            with open(CACHE_FILE_RAW, 'wb') as f:
                pickle.dump({"date": today, "data": merged}, f)
            print(f"💾 原始快取已存：{CACHE_FILE_RAW} （筆數: {len(merged)}）")
        except Exception as e:
            print("⚠️ 存原始快取失敗：", e)

    # 4) 計算技術指標（若 merged 為空，仍會回傳空 DataFrame）
    try:
        df_with_ind = compute_technical_indicators(merged)
    except Exception as e:
        print("❌ 計算技術指標失敗：", e)
        # 若計算失敗則只回傳原始 merged（同時保留 raw 快取）
        raise

    # 5) 存完整快取（含技術指標）
    if save_full_cache:
        try:
            with open(CACHE_FILE_FULL, 'wb') as f:
                pickle.dump({"date": today, "data": df_with_ind, "version": CACHE_VERSION}, f)
            print(f"💾 完整快取已存：{CACHE_FILE_FULL} （筆數: {len(df_with_ind)}）")
        except Exception as e:
            print("⚠️ 存完整快取失敗：", e)

    return df_with_ind


# -------------------------
# 主程式／測試區塊
# -------------------------
if __name__ == "__main__":
    # 當直接執行時，我們允許 auto_update=True（會讓 input_Finlab_0 決定是否向 FinLab 下載）
    YEARS = 5  # 範例：只保留近 N 年資料
    print("🔍 從 feather 讀取/檢查資料（允許自動更新 feather，如有必要）...")
    df = fetch_price_and_t86_from_feather(save_dir=SAVE_DIR, years=YEARS, auto_update=True, force_update=False)

    # 確保輸出資料夾存在，並將結果存成 CSV（方便檢查）
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    today_str = datetime.date.today().strftime("%Y%m%d")
    csv_path = os.path.join(OUTPUT_DIR, f"twse_finlab_{today_str}.csv")
    df.to_csv(csv_path, encoding='utf-8-sig', index=False)
    print(f"\n📊 已存 CSV：{csv_path}")
    print(f"總筆數：{len(df)}；包含 {df['日期'].nunique() if '日期' in df.columns else 0} 個交易日")
    print("範例資料（前 10 列）：")
    print(df.head(10))
