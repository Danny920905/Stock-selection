import datetime
import pandas as pd
import numpy as np

from utils_0 import timing, FUNC_TIMINGS
from Finlab_collect_data_1 import fetch_price_and_t86_from_feather
from Finlab_output_2 import analyze_stocks

@timing
def prepare_price_dict(df):
    """將 df 轉換為 {symbol: DataFrame(index=日期, 收盤價)}"""
    price_dict = {}
    for sym, g in df.groupby("symbol"):
        g = g.sort_values("日期")
        g = g.set_index("日期")[["收盤價"]]
        price_dict[sym] = g
    return price_dict

@timing
def get_nearest_trade_date_indexed(price_df, target_date):
    """用 searchsorted 找到 <= target_date 的最近日期"""
    dates = price_df.index
    pos = dates.searchsorted(target_date, side="right") - 1
    if pos < 0:
        return None
    return dates[pos]

@timing
def calculate_return(price_dict, symbol, start_date, offset, unit="days"):
    if symbol not in price_dict:
        return None
    price_df = price_dict[symbol]

    start_date = pd.to_datetime(start_date)
    if unit == "days":
        end_date = start_date + pd.Timedelta(days=offset)
    elif unit == "months":
        end_date = start_date + pd.DateOffset(months=offset)
    else:
        raise ValueError("unit 必須是 'days' 或 'months'")

    start_date = get_nearest_trade_date_indexed(price_df, start_date)
    end_date = get_nearest_trade_date_indexed(price_df, end_date)
    if start_date is None or end_date is None:
        return None

    try:
        start_price = price_df.loc[start_date, "收盤價"]
        end_price = price_df.loc[end_date, "收盤價"]
        return end_price / start_price - 1
    except KeyError:
        return None

@timing
def calculate_volatility(price_dict, symbol, start_date, offset, unit="days"):
    if symbol not in price_dict:
        return None
    price_df = price_dict[symbol]

    start_date = pd.to_datetime(start_date)
    if unit == "days":
        end_date = start_date + pd.Timedelta(days=offset)
    elif unit == "months":
        end_date = start_date + pd.DateOffset(months=offset)
    else:
        raise ValueError("unit 必須是 'days' 或 'months'")

    start_date = get_nearest_trade_date_indexed(price_df, start_date)
    end_date = get_nearest_trade_date_indexed(price_df, end_date)
    if start_date is None or end_date is None:
        return None

    df_price = price_df.loc[start_date:end_date]
    if len(df_price) < 2:
        return None

    log_ret = np.log(df_price["收盤價"] / df_price["收盤價"].shift(1)).dropna()
    return log_ret.std() * np.sqrt(len(log_ret))

@timing
def geo_mean(series):
    vals = [1 + x for x in series.dropna() if x is not None]
    if len(vals) == 0:
        return None
    return np.prod(vals) ** (1 / len(vals)) - 1

@timing
def backtest(df, today=None, n_periods=10, step_months=3, extra_symbols=None):
    if today is None:
        today = df['日期'].max()
    today = pd.to_datetime(today)

    # 先建立快取 dict
    price_dict = prepare_price_dict(df)
    results = []

    big_market = extra_symbols or []

    for i in range(1, n_periods + 1):
        target_date = today - pd.DateOffset(months=step_months * i)

        # 用大盤代表性股票 (0050) 找最近交易日
        if "0050" in price_dict:
            trade_date = get_nearest_trade_date_indexed(price_dict["0050"], target_date)
        elif len(price_dict) > 0:
            trade_date = get_nearest_trade_date_indexed(next(iter(price_dict.values())), target_date)
        else:
            print("⚠️ price_dict 為空，跳過本次迭代")
            continue

        if trade_date is None:
            continue

        snapshot = df[df['日期'] <= trade_date].copy()
        stocks = analyze_stocks(snapshot)

        # 所有符號 = 選股結果 + 大盤
        symbols = stocks['symbol'].tolist() + big_market

        for symbol in symbols:
            r5 = calculate_return(price_dict, symbol, trade_date, 5, "days")
            r10 = calculate_return(price_dict, symbol, trade_date, 10, "days")
            r20 = calculate_return(price_dict, symbol, trade_date, 20, "days")
            r1 = calculate_return(price_dict, symbol, trade_date, 1, "months")
            r2 = calculate_return(price_dict, symbol, trade_date, 2, "months")
            r3 = calculate_return(price_dict, symbol, trade_date, 3, "months")

            v5 = calculate_volatility(price_dict, symbol, trade_date, 5, "days")
            v10 = calculate_volatility(price_dict, symbol, trade_date, 10, "days")
            v20 = calculate_volatility(price_dict, symbol, trade_date, 20, "days")
            v1 = calculate_volatility(price_dict, symbol, trade_date, 1, "months")
            v2 = calculate_volatility(price_dict, symbol, trade_date, 2, "months")
            v3 = calculate_volatility(price_dict, symbol, trade_date, 3, "months")

            if all(r is not None for r in [r5, r10, r20, r1, r2, r3]):
                results.append([trade_date, symbol, r5, r10, r20, r1, r2, r3,
                                v5, v10, v20, v1, v2, v3])

    columns = ["起點日期","symbol","5D_return","10D_return","20D_return","1M_return","2M_return","3M_return",
               "5D_vol","10D_vol","20D_vol","1M_vol","2M_vol","3M_vol"]
    results_df = pd.DataFrame(results, columns=columns)

    results_geo = {}

    # 幾何平均
    for label, symbols_group in [("0050", ["0050"]), ("006208", ["006208"]),
                                 ("自訂選股策略", [s for s in results_df['symbol'].unique() if s not in ["0050","006208"]])]:
        df_group = results_df[results_df['symbol'].isin(symbols_group)]
        geo_returns = {col: geo_mean(df_group[col]) for col in ["5D_return","10D_return","20D_return","1M_return","2M_return","3M_return"]}
        geo_vols = {col: geo_mean(df_group[col]) for col in ["5D_vol","10D_vol","20D_vol","1M_vol","2M_vol","3M_vol"]}
        results_geo[label] = (geo_returns, geo_vols)


    # Print
    for label, (geo_returns, geo_vols) in results_geo.items():
        print(f"\n📊 {label} 幾何平均回測結果：")
        print("報酬率:")
        for k,v in geo_returns.items():
            print(f"  {k}: {v:.2%}" if v is not None else f"  {k}: 無法計算")
        print("波動率:")
        for k,v in geo_vols.items():
            print(f"  {k}: {v:.2%}" if v is not None else f"  {k}: 無法計算")

    return results_df, results_geo

@timing
def stock_specific_backtest(df, today=None, n_periods=10, step_months=3):
    if today is None:
        today = df["日期"].max()
    today = pd.to_datetime(today)

    # 準備快取字典
    price_dict = prepare_price_dict(df)

    snapshot = df[df["日期"] <= today].copy()
    today_stocks = analyze_stocks(snapshot)["symbol"].tolist()

    # 大盤
    big_market = ["0050", "006208"]
    all_symbols = big_market + today_stocks

    stock_results = {}

    for symbol in all_symbols:
        results = []
        for i in range(n_periods):
            target_date = today - pd.DateOffset(months=step_months * i)
            trade_date = get_nearest_trade_date_indexed(price_dict[symbol], target_date)
            if trade_date is None:
                continue

            r5 = calculate_return(price_dict, symbol, trade_date, 5, "days")
            r10 = calculate_return(price_dict, symbol, trade_date, 10, "days")
            r20 = calculate_return(price_dict, symbol, trade_date, 20, "days")
            r1 = calculate_return(price_dict, symbol, trade_date, 1, "months")
            r2 = calculate_return(price_dict, symbol, trade_date, 2, "months")
            r3 = calculate_return(price_dict, symbol, trade_date, 3, "months")

            v5 = calculate_volatility(price_dict, symbol, trade_date, 5, "days")
            v10 = calculate_volatility(price_dict, symbol, trade_date, 10, "days")
            v20 = calculate_volatility(price_dict, symbol, trade_date, 20, "days")
            v1 = calculate_volatility(price_dict, symbol, trade_date, 1, "months")
            v2 = calculate_volatility(price_dict, symbol, trade_date, 2, "months")
            v3 = calculate_volatility(price_dict, symbol, trade_date, 3, "months")

            if all(r is not None for r in [r5, r10, r20, r1, r2, r3]):
                results.append([trade_date, r5, r10, r20, r1, r2, r3,
                                v5, v10, v20, v1, v2, v3])

        df_res = pd.DataFrame(results, columns=["起點日期","5D","10D","20D","1M","2M","3M",
                                                "5D_vol","10D_vol","20D_vol","1M_vol","2M_vol","3M_vol"])
        geo_ret = {col: geo_mean(df_res[col]) for col in ["5D","10D","20D","1M","2M","3M"]}
        geo_vol = {col: geo_mean(df_res[col]) for col in ["5D_vol","10D_vol","20D_vol","1M_vol","2M_vol","3M_vol"]}

        stock_results[symbol] = (geo_ret, geo_vol)

    # Print 分類
    print("\n📌 個股/大盤回測結果：")
    for symbol, (geo_ret, geo_vol) in stock_results.items():
        category = "大盤" if symbol in big_market else "選股結果"
        print(f"\n💰{symbol} ({category})")
        print("幾何平均報酬率:")
        for k,v in geo_ret.items():
            print(f"  {k}: {v:.2%}" if v is not None else f"  {k}: 無法計算")
        print("幾何平均波動率:")
        for k,v in geo_vol.items():
            print(f"  {k}: {v:.2%}" if v is not None else f"  {k}: 無法計算")

    return stock_results


if __name__ == "__main__":
    df = fetch_price_and_t86_from_feather(auto_update=True, force_update=True)   ###本機跑要改False

    # 確保欄位名稱一致
    if "symbol" not in df.columns:
        if "證券代號" in df.columns:
            df = df.rename(columns={"證券代號": "symbol"})
        else:
            print("⚠️ df 沒有 'symbol' 或 '證券代號' 欄位，無法回測")
            exit(1)

    # 整體回測
    backtest_results, results_geo = backtest(df, n_periods=10, step_months=3, extra_symbols=["0050","006208"])

    # 個股回測
    stock_specific_backtest(df, n_periods=10, step_months=3)

    print("\n⏱️ 各函數耗時統計：")
    for func, elapsed in sorted(FUNC_TIMINGS.items(), key=lambda x: -x[1]):
        print(f"{func}: {elapsed:.2f} 秒")
