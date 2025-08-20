import pandas as pd
import requests
import io
import datetime
import os
import pickle

CACHE_FILE = "twse_30days.pkl"
CACHE_VERSION = "v2"
OUTPUT_DIR = r"C:\Users\chuny\OneDrive - 國立中山大學\桌面\元大\test"

# 可調整抓取的天數
NUM_DAYS = 30

def fetch_price_and_t86_last_30_days(force_refresh=False):
    """
    從證交所抓取最近 NUM_DAYS 個營業日的台股股價 + 三大法人資料
    並計算移動平均、Kbar、交易量移動平均、均線差異
    """
    today = datetime.date.today()

    # -----------------------------
    # 讀快取
    # -----------------------------
    if os.path.exists(CACHE_FILE) and not force_refresh:
        with open(CACHE_FILE, "rb") as f:
            cached = pickle.load(f)
            cache_date = cached.get("date")
            df = cached.get("data")
            version = cached.get("version", "v1")

        if version != CACHE_VERSION:
            print("⚠️ 快取版本不符，刪除並重新下載")
            os.remove(CACHE_FILE)
        elif cache_date == today:
            print("📦 使用快取資料")
            return df
        else:
            print("⚠️ 快取已過期，刪除並重新下載")
            os.remove(CACHE_FILE)

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0 Safari/537.36',
        'Referer': 'https://www.twse.com.tw/'
    }

    last_day = today - datetime.timedelta(days=1)
    all_data = []
    business_days = 0
    day_offset = 0

    while business_days < NUM_DAYS:
        check_day = last_day - datetime.timedelta(days=day_offset)
        date_str = check_day.strftime("%Y%m%d")

        try:
            # 1️⃣ 股價資料 (MI_INDEX)
            url_price = f'https://www.twse.com.tw/exchangeReport/MI_INDEX?response=csv&date={date_str}&type=ALLBUT0999'
            res = requests.get(url_price, headers=headers, timeout=10)
            lines = [l for l in res.text.split('\n') if len(l.split(',"')) >= 10]
            if not lines:
                day_offset += 1
                continue

            df_price = pd.read_csv(io.StringIO(','.join(lines)))
            df_price.columns = df_price.columns.str.strip()
            df_price = df_price.applymap(lambda s: str(s).replace('=', '').replace(',', '').replace('"', ''))
            df_price = df_price.set_index('證券代號')
            df_price = df_price.applymap(lambda s: pd.to_numeric(s, errors='coerce')).dropna(how='all', axis=1)
            df_price["日期"] = check_day
            df_price.reset_index(inplace=True)

            # 2️⃣ 三大法人資料 (T86)
            url_t86 = f'https://www.twse.com.tw/fund/T86?response=csv&date={date_str}&selectType=ALLBUT0999'
            res2 = requests.get(url_t86, headers=headers, timeout=10)
            lines2 = [l for l in res2.text.split('\n') if len(l.split(',"')) > 3]
            df_t86 = pd.read_csv(io.StringIO("\n".join(lines2)))
            df_t86 = df_t86.applymap(lambda x: str(x).replace(",", "").replace('"', ''))
            df_t86["日期"] = check_day

            # 轉換三大法人相關欄位為數值
            legal_entities_cols = [col for col in df_t86.columns if "股數" in col]
            for col in legal_entities_cols:
                df_t86[col] = pd.to_numeric(df_t86[col].astype(str), errors='coerce')

            # 3️⃣ 合併股價 + 法人
            df_merged = pd.merge(df_price, df_t86, on=["日期", "證券代號"], how="left")
            all_data.append(df_merged)

            business_days += 1
            print(f"✅ 抓到交易日 {date_str}, 已完成 {business_days}/{NUM_DAYS}")

        except Exception as e:
            print(f"⚠️ {date_str} 抓取失敗: {e}")

        day_offset += 1

    final_df = pd.concat(all_data, ignore_index=True)

    # -----------------------------
    # 計算技術指標
    # -----------------------------
    final_df["日期"] = pd.to_datetime(final_df["日期"], format="%Y/%m/%d")
    final_df = final_df.sort_values(by=["證券代號", "日期"])

    ma_days = [5, 10, 20, 30]

    def compute_tech_indicators(group):
        group = group.copy()
        for d in ma_days:
            group[f"MA_{d}"] = group["收盤價"].rolling(d).mean()
        group["Kbar"] = abs(group["收盤價"] / group["開盤價"] - 1)
        group["VOL_MA5"] = group["成交股數"].rolling(5).mean()
        # 均線差異
        group["MA5-10"] = group["MA_5"] - group["MA_10"]
        group["MA10-20"] = group["MA_10"] - group["MA_20"]
        group["MA20-30"] = group["MA_20"] - group["MA_30"]
        return group

    final_df = final_df.groupby("證券代號", group_keys=False).apply(compute_tech_indicators)

    # 存快取
    with open(CACHE_FILE, "wb") as f:
        pickle.dump({"date": today, "data": final_df, "version": CACHE_VERSION}, f)

    return final_df


if __name__ == "__main__":
    df = fetch_price_and_t86_last_30_days()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    today_str = datetime.date.today().strftime("%Y%m%d")
    file_path = os.path.join(OUTPUT_DIR, f"twse_price_t86_{NUM_DAYS}days_{today_str}.csv")

    # 刪舊檔
    for fname in os.listdir(OUTPUT_DIR):
        if fname.startswith(f"twse_price_t86_{NUM_DAYS}days_") and fname.endswith(".csv") and fname != f"twse_price_t86_{NUM_DAYS}days_{today_str}.csv":
            os.remove(os.path.join(OUTPUT_DIR, fname))
            print(f"🗑️ 刪除舊檔案: {fname}")

    # 存新檔
    df.to_csv(file_path, encoding="utf-8-sig", index=False)
    print(f"\n📊 已存檔至 {file_path}")
    print(f"總共 {len(df)} 筆資料，包含 {df['日期'].nunique()} 個交易日")
    print(df.head(10))
