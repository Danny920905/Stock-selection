# Finlab_Backtest_3.py
import datetime
import pandas as pd
import numpy as np

from Finlab_collect_data_1 import fetch_price_and_t86_from_feather
from Finlab_output_2 import analyze_stocks


def get_nearest_trade_date(df, target_date):
    """若 target_date 不是交易日，就往前找最近的交易日。"""
    available_dates = sorted(df['日期'].unique())
    available_dates = pd.to_datetime(available_dates)

    target_date = pd.to_datetime(target_date)
    while target_date not in available_dates:
        target_date -= pd.Timedelta(days=1)
        if target_date < available_dates[0]:
            return None  # 沒找到
    return target_date


def calculate_return(df, symbol, start_date, offset, unit="days"):
    """
    計算標的從 start_date 到 offset 後的報酬率
    unit = "days" 或 "months"
    """
    start_date = pd.to_datetime(start_date)

    if unit == "days":
        end_date = start_date + pd.Timedelta(days=offset)
    elif unit == "months":
        end_date = start_date + pd.DateOffset(months=offset)
    else:
        raise ValueError("unit 必須是 'days' 或 'months'")

    start_date = get_nearest_trade_date(df, start_date)
    end_date = get_nearest_trade_date(df, end_date)

    if start_date is None or end_date is None:
        return None

    try:
        start_price = df[(df['symbol'] == symbol) & (df['日期'] == start_date)]['收盤價'].values[0]
        end_price = df[(df['symbol'] == symbol) & (df['日期'] == end_date)]['收盤價'].values[0]
        return end_price / start_price - 1
    except IndexError:
        return None


def geo_mean(series):
    """幾何平均"""
    vals = [1 + x for x in series.dropna() if x is not None]
    if len(vals) == 0:
        return None
    return np.prod(vals) ** (1 / len(vals)) - 1


def backtest(df, today=None, n_periods=10, step_months=3):
    """
    回測流程：
    - today: 模擬今天，預設為 df 最大日期
    - n_periods: 要往回推幾個起點
    - step_months: 每次往回推幾個月
    """
    if today is None:
        today = df['日期'].max()
    today = pd.to_datetime(today)

    results = []

    for i in range(1, n_periods + 1):  # 從1開始，避免抓到今天
        target_date = today - pd.DateOffset(months=step_months * i)
        trade_date = get_nearest_trade_date(df, target_date)
        if trade_date is None:
            continue

        snapshot = df[df['日期'] <= trade_date].copy()
        stocks = analyze_stocks(snapshot)

        for symbol in stocks['symbol']:
            r10 = calculate_return(df, symbol, trade_date, 10, "days")
            r20 = calculate_return(df, symbol, trade_date, 20, "days")
            r1 = calculate_return(df, symbol, trade_date, 1, "months")
            r2 = calculate_return(df, symbol, trade_date, 2, "months")
            r3 = calculate_return(df, symbol, trade_date, 3, "months")
            if all(r is not None for r in [r10, r20, r1, r2, r3]):
                results.append([trade_date, symbol, r10, r20, r1, r2, r3])

    results_df = pd.DataFrame(
        results,
        columns=["起點日期", "symbol", "10D_return", "20D_return", "1M_return", "2M_return", "3M_return"]
    )

    g10 = geo_mean(results_df["10D_return"])
    g20 = geo_mean(results_df["20D_return"])
    g1 = geo_mean(results_df["1M_return"])
    g2 = geo_mean(results_df["2M_return"])
    g3 = geo_mean(results_df["3M_return"])

    print("📊 回測結果（整體幾何平均）：")
    for label, g in zip(["10D", "20D", "1M", "2M", "3M"], [g10, g20, g1, g2, g3]):
        print(f"{label} 報酬: {g:.2%}" if g is not None else f"{label} 無法計算")

    return results_df, (g10, g20, g1, g2, g3)


def stock_specific_backtest(df, today=None, n_periods=10, step_months=3):
    """
    針對今天的選股結果，分別做回測
    """
    if today is None:
        today = df['日期'].max()
    today = pd.to_datetime(today)

    # 取得今天的選股結果
    snapshot = df[df['日期'] <= today].copy()
    today_stocks = analyze_stocks(snapshot)["symbol"].tolist()

    print("\n🎯 今日選股結果：", today_stocks)

    stock_results = {}

    for symbol in today_stocks:
        results = []
        for i in range(n_periods):
            target_date = today - pd.DateOffset(months=step_months * i)
            trade_date = get_nearest_trade_date(df, target_date)
            if trade_date is None:
                continue

            r10 = calculate_return(df, symbol, trade_date, 10, "days")
            r20 = calculate_return(df, symbol, trade_date, 20, "days")
            r1 = calculate_return(df, symbol, trade_date, 1, "months")
            r2 = calculate_return(df, symbol, trade_date, 2, "months")
            r3 = calculate_return(df, symbol, trade_date, 3, "months")
            if all(r is not None for r in [r10, r20, r1, r2, r3]):
                results.append([trade_date, r10, r20, r1, r2, r3])

        df_res = pd.DataFrame(results, columns=["起點日期", "10D", "20D", "1M", "2M", "3M"])

        g10 = geo_mean(df_res["10D"])
        g20 = geo_mean(df_res["20D"])
        g1 = geo_mean(df_res["1M"])
        g2 = geo_mean(df_res["2M"])
        g3 = geo_mean(df_res["3M"])

        stock_results[symbol] = (g10, g20, g1, g2, g3)

    print("\n📌 個股加權平均幾何報酬率：")
    for symbol, (g10, g20, g1, g2, g3) in stock_results.items():
        print(f"\n💰{symbol}")
        print(f"10D:{g10:.2%}")
        print(f"20D:{g20:.2%}")
        print(f"1M:{g1:.2%}")
        print(f"2M:{g2:.2%}")
        print(f"3M:{g3:.2%}")

    return stock_results


if __name__ == "__main__":
    df = fetch_price_and_t86_from_feather(auto_update=False, force_update=False)

    # 整體回測
    backtest_results, geo_results = backtest(df, n_periods=10, step_months=3)
    print("\n前 10 筆回測明細：")
    print(backtest_results.head(10))

    # 個股回測
    stock_specific_backtest(df, n_periods=10, step_months=3)
