import pandas as pd
from collect_data_1 import fetch_price_and_t86_last_30_days   # 換成你的第一個檔案的檔名

def analyze_stocks():
    
    df = fetch_price_and_t86_last_30_days()

    if "證券代號" not in df.columns:
        if "symbol" in df.columns:
            df = df.rename(columns={"symbol": "證券代號"})
        else:
            print("⚠️ df 沒有 '證券代號' 或 'symbol' 欄位，無法排序")
            exit(1)
    if "日期" not in df.columns:
        print("⚠️ df 沒有 '日期' 欄位，無法排序")
        exit(1)

    # -----------------------------
    # 將所有三大法人相關欄位轉成數值
    # -----------------------------
    legal_entities_cols = [
        "外陸資買進股數(不含外資自營商)",
        "外陸資賣出股數(不含外資自營商)",
        "外陸資買賣超股數(不含外資自營商)",
        "外資自營商買進股數",
        "外資自營商賣出股數",
        "外資自營商買賣超股數",
        "投信買進股數",
        "投信賣出股數",
        "投信買賣超股數",
        "自營商買賣超股數",
        "自營商買進股數(自行買賣)",
        "自營商賣出股數(自行買賣)",
        "自營商買賣超股數(自行買賣)",
        "自營商買進股數(避險)",
        "自營商賣出股數(避險)",
        "自營商買賣超股數(避險)",
        "三大法人買賣超股數"
    ]

    for col in legal_entities_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors='coerce')

    results = []

    # 確保日期排序
    df = df.sort_values(by=["證券代號", "日期"])

    grouped = df.groupby("證券代號")
    for stock, g in grouped:
        g = g.reset_index(drop=True)

        # 條件 1: 收盤價是否連續漲三天
        cond1 = False
        if len(g) >= 3:
            last3 = g["收盤價"].tail(3).values
            cond1 = all(x < y for x, y in zip(last3[:-1], last3[1:]))

        # 條件 2: 收盤價是否高於開盤價 (最近一天)
        cond2 = g.iloc[-1]["收盤價"] > g.iloc[-1]["開盤價"]

        # 條件 3: 成交筆數是否大於3000 (最近一天)
        cond3 = g.iloc[-1]["成交筆數"] > 3000

        # 條件 4: 最近收盤價是否高於5天前和10天前收盤價
        cond4 = False
        if len(g) >= 11:
            last_close = g.iloc[-1]["收盤價"]
            close_5 = g.iloc[-6]["收盤價"]
            close_10 = g.iloc[-11]["收盤價"]
            cond4 = (last_close > close_5) and (last_close > close_10)

        # 條件 5: 三大法人買賣超股數最近三天連續為正
        cond5 = False
        if "三大法人買賣超股數" in g.columns and len(g) >= 3:
            cond5 = all(g["三大法人買賣超股數"].tail(3) > 0)

        #條件 6: K棒夠大
        cond6 = g.iloc[-1]["Kbar"] > 0.05

        #條件 7: 量轉大
        cond7 = False
        if len(g) >= 3:
            last_vol = g["VOL_MA5"].tail(3).values
            cond7 = all(x < y for x, y in zip(last_vol[:-1], last_vol[1:]))
        
        # 條件 8: 尚未起漲
        cond8 = False
        if len(g) >= 30:  
            cond8 =  g.iloc[-30]["收盤價"] * 1.1 > g.iloc[-1]["收盤價"]

        #條件 9: 量夠大
        cond6 = g.iloc[-1]["VOL_MA5"] > 1000000

        # 如果全部條件都成立
        if all([cond1, cond2, cond3, cond4, cond5, cond6, cond7, cond8]):
            results.append(stock)

    return results


if __name__ == "__main__":
    passed_stocks = analyze_stocks()
    print("符合條件的股票代號：", passed_stocks)
