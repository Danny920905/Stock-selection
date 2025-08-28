# finlab_output_2.py
import pandas as pd
import numpy as np
from utils_0 import timing, FUNC_TIMINGS
from Finlab_collect_data_1 import fetch_price_and_t86_from_feather

@timing
def analyze_stocks(df: pd.DataFrame) -> pd.DataFrame:
    """
    接收 Finlab_collect_data_1.fetch_price_and_t86_from_feather() 回傳的單一合併 DataFrame，
    依條件挑出股票並回傳 signal DataFrame（symbol, signal）。
    """
    if df is None or df.empty:
        print("⚠️ 輸入的 DataFrame 為空，無法分析。")
        return pd.DataFrame(columns=["symbol", "signal"])

    # 確認必要欄位
    required_cols = {"symbol", "日期", "收盤價", "開盤價", "成交股數"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"⚠️ 缺少必要欄位: {missing}，輸入 df.columns = {list(df.columns)}")
        return pd.DataFrame(columns=["symbol", "signal"])

    # 基本欄位與排序
    if "日期" in df.columns:
        df["日期"] = pd.to_datetime(df["日期"])
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str)
    df = df.sort_values(by=["symbol", "日期"]).copy()

    # 若缺少衍生欄位，這裡補計一次（Finlab_collect_data_1 已計過就不動）
    if "Kbar" not in df.columns and {"收盤價", "開盤價"} <= set(df.columns):
        df["Kbar"] = (df["收盤價"] / df["開盤價"] - 1).abs()

    if "VOL_MA5" not in df.columns and "成交股數" in df.columns:
        df["VOL_MA5"] = (
            df.groupby("symbol")["成交股數"]
              .transform(lambda s: s.rolling(5, min_periods=5).mean())
        )

    results = []
    grouped = df.groupby("symbol", sort=False)

    for stock, g in grouped:
        g = g.reset_index(drop=True)

        # 若必要欄位缺少則略過該股
        need_cols = {"收盤價", "開盤價", "成交股數"}
        if not need_cols.issubset(g.columns):
            continue
        if len(g) == 0:
            continue

        # --- 條件 1 ---
        cond1 = False
        if len(g) >= 3:
            last3 = g["收盤價"].tail(3).values
            cond1 = all(x < y for x, y in zip(last3[:-1], last3[1:]))

        # --- 條件 2 ---
        cond2 = bool(g.iloc[-1]["收盤價"] > g.iloc[-1]["開盤價"])

        # --- 條件 3 ---
        cond3 = bool(g.iloc[-1]["成交股數"] > 20000)

        # --- 條件 4 ---
        cond4 = False
        if len(g) >= 11:
            last_close = g.iloc[-1]["收盤價"]
            close_5 = g.iloc[-6]["收盤價"]
            close_10 = g.iloc[-11]["收盤價"]
            cond4 = (last_close > close_5) and (last_close > close_10)

        """
        # --- 條件 5 ---
        cond5 = False
        t86_cols = ["外資買賣超", "投信買賣超", "自營商買賣超"]
        if all(col in g.columns for col in t86_cols) and len(g) >= 3:
            total_buy_sell = g[t86_cols].sum(axis=1)
            cond5 = bool((total_buy_sell.tail(3) > 0).all())"""

        # --- 條件 6 ---
        cond6 = False
        if "Kbar" in g.columns and not pd.isna(g.iloc[-1]["Kbar"]):
            cond6 = bool(g.iloc[-1]["Kbar"] > 0.05)

        # --- 條件 7 ---
        cond7 = False
        if "VOL_MA5" in g.columns and len(g) >= 3:
            last_vol = g["VOL_MA5"].tail(3).values
            # 若有 NaN，視為不通過
            if not np.isnan(last_vol).any():
                cond7 = all(last_vol[i] < last_vol[i + 1] for i in range(len(last_vol) - 1))

        # --- 條件 8 ---
        cond8 = False
        if len(g) >= 30:
            cond8 = bool(g.iloc[-30]["收盤價"] * 1.1 > g.iloc[-1]["收盤價"])

        if all([cond1, cond2, cond3, cond4,  cond6, cond7, cond8]):
            results.append(stock)

    # 回傳 DataFrame（方便後續回測 / 存檔）
    signal_df = pd.DataFrame({"symbol": results, "signal": 1})
    return signal_df


# -----------------------------
# 主程式
# -----------------------------
if __name__ == "__main__":
    # 這裡預設不自動連線更新（auto_update=False），僅使用既有 feather + 快取
    df = fetch_price_and_t86_from_feather(
        auto_update=False,      # 避免在這個模組觸發下載
        force_update=False,     # 不強制更新
        save_raw_cache=False,   # 這裡不重複存快取（Finlab_collect_data_1 會做）
        save_full_cache=False
    )

    signals = analyze_stocks(df)
    print("符合條件的股票代號：")
    print(signals)
