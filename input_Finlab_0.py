# input_Finlab_0.py （新版，含 robust + feather 增量更新 + 自檢）
import os
import datetime
import pandas as pd
import finlab
from finlab import data
from utils_0 import timing, FUNC_TIMINGS

# 登入（換成你自己的 API key）
finlab.login('A26ST19qVRhWtn0vmpDy/tGMaAh8HCcaRZZXrayvn24Y/sFJ9UNEMBRF5w/M49kb#free')

# 啟用本地快取（避免每次都打 API）
data.set_storage(data.FileStorage())

# 預設 feather 存放路徑
if os.environ.get("GITHUB_ACTIONS") == "true":
    # workflow 環境 (Linux runner)
    SAVE_DIR = "./finlab_db/stock_pick"
else:
    # 本機環境
    SAVE_DIR = r"C:\Users\chuny\finlab_db\stock_pick"

# 定義要抓取的欄位
COLUMNS_TO_FETCH = {
    '收盤價': 'price:收盤價',
    '開盤價': 'price:開盤價',
    '最高價': 'price:最高價',
    '最低價': 'price:最低價',
    '成交股數': 'price:成交股數'
    #'外資買賣超': 'institutional_investors_trading_summary:外資自營商買賣超股數',
    #'投信買賣超': 'institutional_investors_trading_summary:投信買賣超股數',
    #'自營商買賣超': 'institutional_investors_trading_summary:自營商買賣超股數(自行買賣)'
}


# ---------- 工具函式 ----------
@timing
def _dataset_to_long_df(code: str, value_name: str) -> pd.DataFrame:
    """從 FinLab 取回資料並轉為 ['日期','symbol', value_name]"""
    raw = data.get(code)
    stacked = raw.stack().reset_index()
    cols = list(stacked.columns)

    # 嘗試找日期欄
    date_col = next((c for c in cols if pd.api.types.is_datetime64_any_dtype(stacked[c])), None)
    if date_col is None:
        candidates = ['date', 'level_0', '日期', 'index']
        for cand in candidates:
            for c in cols:
                if str(c).lower() == cand:
                    date_col = c
                    break
            if date_col: break
    if date_col is None:
        for c in cols:
            try:
                pd.to_datetime(stacked[c].iloc[:5])
                date_col = c
                break
            except: continue
    if date_col is None:
        raise ValueError(f"無法辨識日期欄 (code={code}, cols={cols})")

    # 找 symbol 欄
    symbol_col = next((c for c in cols if str(c).lower() in ('level_1', 'symbol', 'stock_id', 'ticker', '證券代號')), None)
    if symbol_col is None:
        for c in cols:
            if 'symbol' in str(c).lower() or 'level_1' in str(c).lower() or 'stock' in str(c).lower():
                symbol_col = c
                break
    if symbol_col is None:
        symbol_candidates = [c for c in cols if c != date_col]
        if len(symbol_candidates) >= 2:
            symbol_col = symbol_candidates[0]
        else:
            raise ValueError(f"無法辨識 symbol 欄 (code={code}, cols={cols})")

    # 找數值欄
    value_col = next((c for c in cols if c not in (date_col, symbol_col)), None)
    if value_col is None:
        raise ValueError(f"無法辨識數值欄 (code={code}, cols={cols})")

    # 統一格式
    long_df = stacked.rename(columns={date_col: '日期', symbol_col: 'symbol', value_col: value_name})
    if 'symbol' not in long_df.columns and '證券代號' in long_df.columns:
        long_df = long_df.rename(columns={'證券代號': 'symbol'})



@timing
def _read_feather_if_exists(path: str) -> pd.DataFrame | None:
    if os.path.exists(path):
        df = pd.read_feather(path)
        if '日期' in df.columns:
            df['日期'] = pd.to_datetime(df['日期'])
        return df
    return None

@timing
def _save_feather_sorted(df: pd.DataFrame, path: str) -> None:
    df = df.sort_values(['symbol', '日期']).reset_index(drop=True)
    df.to_feather(path)

@timing
def _last_date_in_feather(path: str) -> datetime.date | None:
    df = _read_feather_if_exists(path)
    if df is None or df.empty:
        return None
    return pd.to_datetime(df['日期']).max().date()


# ---------- API ----------
@timing
def init_feather_files(save_dir: str = SAVE_DIR, years: int | None = None):
    """初始化：全部抓取並存成 feather"""
    os.makedirs(save_dir, exist_ok=True)
    for name, code in COLUMNS_TO_FETCH.items():
        print(f"📥 初始化 {name} ...")
        df_long = _dataset_to_long_df(code, name)
        if years and years > 0:
            cutoff = datetime.date.today() - datetime.timedelta(days=365 * years)
            df_long = df_long[df_long['日期'].dt.date >= cutoff]
        path = os.path.join(save_dir, f"{name}.feather")
        _save_feather_sorted(df_long, path)
        print(f"✅ {name} 已建立 feather (筆數 {len(df_long)}, 最後日期 {df_long['日期'].max().date()})")

@timing
def update_single_dataset(name: str, code: str, save_dir: str = SAVE_DIR, years: int | None = None):
    """只更新單一 dataset（增量更新）"""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}.feather")
    last_date = _last_date_in_feather(path)
    today = datetime.date.today()

    if last_date and last_date >= today:
        print(f"✅ {name} 已是最新 ({last_date})")
        return

    print(f"📥 更新 {name} ...")
    df_all = _dataset_to_long_df(code, name)
    if years and years > 0:
        cutoff = today - datetime.timedelta(days=365 * years)
        df_all = df_all[df_all['日期'].dt.date >= cutoff]

    if last_date is None:
        _save_feather_sorted(df_all, path)
        print(f"✅ {name} 全量建立 (最後日期 {df_all['日期'].max().date()})")
        return

    df_old = _read_feather_if_exists(path)
    df_new = df_all[df_all['日期'].dt.date > last_date]
    if df_new.empty:
        print(f"⏭️ {name} 無新資料")
        return

    df_merged = pd.concat([df_old, df_new], ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=['日期', 'symbol'], keep='last')
    _save_feather_sorted(df_merged, path)
    print(f"✅ {name} 已更新 (新增 {len(df_new)}, 總 {len(df_merged)}, 最後日期 {df_merged['日期'].max().date()})")

@timing
def check_and_update_feather(save_dir: str = SAVE_DIR, years: int | None = None, force_update: bool = False):
    """自動檢查並更新所有 dataset"""
    today = datetime.date.today()
    now = datetime.datetime.now()
    cutoff_time = now.replace(hour=14, minute=0, second=0, microsecond=0)
    is_weekend = today.weekday() >= 5

    for name, code in COLUMNS_TO_FETCH.items():
        path = os.path.join(save_dir, f"{name}.feather")
        last = _last_date_in_feather(path)

        if last is None:
            print(f"⚠️ {name} 無本地資料，初始化...")
            update_single_dataset(name, code, save_dir, years)
            continue

        if force_update:
            update_single_dataset(name, code, save_dir, years)
            continue

        if is_weekend:
            print(f"✅ {name} 週末略過 (最後日期 {last})")
            continue
        if last >= today:
            print(f"✅ {name} 已是最新 (最後日期 {last})")
            continue
        if last == today - datetime.timedelta(days=1) and now < cutoff_time:
            print(f"⏸️ {name} 已有昨日資料 ({last})，暫不更新")
            continue

        update_single_dataset(name, code, save_dir, years)

@timing
def load_feather_files(save_dir: str = SAVE_DIR) -> dict:
    """讀取所有 feather 檔案"""
    all_data = {}
    for name in COLUMNS_TO_FETCH:
        path = os.path.join(save_dir, f"{name}.feather")
        df = _read_feather_if_exists(path)
        if df is not None:
            all_data[name] = df
    return all_data

@timing
def update_all_datasets(save_dir: str = SAVE_DIR, years: int | None = None, auto_update: bool = True, force_update: bool = False) -> dict:
    """外部統一介面"""
    if auto_update or force_update:
        check_and_update_feather(save_dir=save_dir, years=years, force_update=force_update)
    return load_feather_files(save_dir=save_dir)


# ------------------------------
# 自我檢查區塊
# ------------------------------
if __name__ == "__main__":
    YEARS = 5
    print("🔍 檢查 feather 狀態並更新...")
    check_and_update_feather(save_dir=SAVE_DIR, years=YEARS, force_update=False)

    print("\n📚 feather 狀態：")
    data_dict = load_feather_files(SAVE_DIR)
    for k, v in data_dict.items():
        print(f" - {k}: {len(v)} 筆, 最後日期 {v['日期'].max().date() if not v.empty else 'N/A'}")
        print(f"   欄位: {list(v.columns)}")
        print(v.head(3))   # <<< 加這行，輸出前三行方便檢查
        print()
