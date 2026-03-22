import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ========== 1. 定义量化条件 ==========
OIL_GAIN_THRESHOLD = 0.03    # 石油近5日涨≥3%
GOLD_GAIN_THRESHOLD = 0.02   # 黄金近5日涨≥2%
PORK_DROP_THRESHOLD = 0.1    # 猪肉近30日跌≥10%
MARKET_VOL_THRESHOLD = 8000  # 沪市成交量≥8000亿
MARKET_3AVG_VOL = 7500       # 沪市3日均量≥7500亿

# ========== 2. 获取基础数据 ==========
def get_hist_data(start_date="2018-01-01", end_date="2026-03-22"):
    if not end_date:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    # 1. 原油ETF（161129）数据
    oil_df = ak.fund_etf_hist_em(symbol="161129", period="daily", start_date=start_date, end_date=end_date)
    oil_df["日期"] = pd.to_datetime(oil_df["日期"])
    oil_df = oil_df[["日期", "收盘"]].sort_values("日期").reset_index(drop=True)
    oil_df["5日涨幅"] = oil_df["收盘"].pct_change(5)  # 近5日涨幅
    
    # 2. 黄金ETF（518880）数据
    gold_df = ak.fund_etf_hist_em(symbol="518880", period="daily", start_date=start_date, end_date=end_date)
    gold_df["日期"] = pd.to_datetime(gold_df["日期"])
    gold_df = gold_df[["日期", "收盘"]].sort_values("日期").reset_index(drop=True)
    gold_df["5日涨幅"] = gold_df["收盘"].pct_change(5)
    
    # 3. 生猪价格指数
    pork_df = ak.livestock_pork_price_index()
    pork_df["日期"] = pd.to_datetime(pork_df["日期"])
    pork_df = pork_df[["日期", "生猪价格指数"]].sort_values("日期").reset_index(drop=True)
    pork_df["30日跌幅"] = (pork_df["生猪价格指数"].shift(30) - pork_df["生猪价格指数"]) / pork_df["生猪价格指数"].shift(30)
    
    # 4. 沪市成交量（上证指数000001）
    market_df = ak.stock_zh_a_hist(symbol="000001", period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
    market_df["日期"] = pd.to_datetime(market_df["日期"])
    market_df["成交量_亿"] = market_df["成交量"] / 10000  # 转换成亿
    market_df["3日均量"] = market_df["成交量_亿"].rolling(window=3).mean()
    
    # 合并所有条件数据
    merge_df = pd.merge(oil_df, gold_df, on="日期", suffixes=("_石油", "_黄金"))
    merge_df = pd.merge(merge_df, pork_df, on="日期", how="left")
    merge_df = pd.merge(merge_df, market_df[["日期", "成交量_亿", "3日均量"]], on="日期", how="left")
    
    # 填充缺失值（猪肉数据可能不全）
    merge_df = merge_df.fillna(method="ffill").dropna()
    return merge_df

# ========== 3. 筛选符合条件的日期 ==========
def filter_match_dates(df):
    # 满足所有条件的日期
    match_condition = (
        (df["5日涨幅_石油"] >= OIL_GAIN_THRESHOLD) &
        (df["5日涨幅_黄金"] >= GOLD_GAIN_THRESHOLD) &
        (df["30日跌幅"] >= PORK_DROP_THRESHOLD) &
        (df["成交量_亿"] >= MARKET_VOL_THRESHOLD) &
        (df["3日均量"] >= MARKET_3AVG_VOL)
    )
    match_dates = df[match_condition]["日期"].tolist()
    print(f"2018至今符合条件的日期数：{len(match_dates)}")
    print(f"符合条件的日期示例：{[d.strftime('%Y-%m-%d') for d in match_dates[:5]]}")
    return match_dates

# ========== 4. 统计这些日期后哪些股票涨得好 ==========
def stat_stock_performance(match_dates, look_ahead_days=10):
    """统计符合条件日期后N天的板块/股票涨幅"""
    # 1. 获取全市场行业板块数据（用申万一级行业）
    industry_df = ak.stock_board_industry_hist_em(symbol="申万一级行业", period="daily", start_date="2018-01-01")
    industry_df["日期"] = pd.to_datetime(industry_df["日期"])
    industry_df = industry_df.sort_values(["板块名称", "日期"]).reset_index(drop=True)
    
    # 2. 对每个符合条件的日期，计算后续N天各板块涨幅
    performance_dict = {}
    for match_date in match_dates:
        # 取匹配日期后N天的区间
        end_date = match_date + timedelta(days=look_ahead_days)
        # 筛选该区间的板块数据
        mask = (industry_df["日期"] > match_date) & (industry_df["日期"] <= end_date)
        period_df = industry_df[mask]
        
        if period_df.empty:
            continue
        
        # 按板块计算涨幅（区间涨跌幅）
        for board in period_df["板块名称"].unique():
            board_df = period_df[period_df["板块名称"] == board]
            if len(board_df) < 2:
                continue
            start_price = board_df.iloc[0]["收盘"]
            end_price = board_df.iloc[-1]["收盘"]
            gain = (end_price - start_price) / start_price
            
            if board not in performance_dict:
                performance_dict[board] = []
            performance_dict[board].append(gain)
    
    # 3. 统计各板块平均涨幅、胜率
    result_df = pd.DataFrame({
        "板块名称": performance_dict.keys(),
        "平均涨幅": [np.mean(v) for v in performance_dict.values()],
        "涨幅中位数": [np.median(v) for v in performance_dict.values()],
        "胜率": [np.sum(np.array(v) > 0) / len(v) for v in performance_dict.values()],
        "样本数": [len(v) for v in performance_dict.values()]
    })
    
    # 按平均涨幅排序（取前10）
    result_df = result_df.sort_values("平均涨幅", ascending=False).head(10)
    print("\n符合条件后10天涨幅前10的板块：")
    print(result_df.round(4))
    return result_df

# ========== 5. 主函数执行 ==========
if __name__ == "__main__":
    # 1. 获取历史数据
    hist_df = get_hist_data()
    # 2. 筛选符合条件的日期
    match_dates = filter_match_dates(hist_df)
    # 3. 统计板块表现（后续10天）
    if match_dates:
        stat_result = stat_stock_performance(match_dates, look_ahead_days=10)
        # 4. 提取涨幅最高的板块对应的ETF/股票
        top_boards = stat_result["板块名称"].tolist()
        print(f"\n建议关注的板块：{top_boards}")
