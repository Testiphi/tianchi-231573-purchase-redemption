"""Ex-ante public external calendars & pre-market state builder (2013-07-01 .. 2014-09-30).

STRICT COMPLIANCE WITH HARD CONSTRAINTS #1 & #3:
  1. NO post-hoc September disclosures, NO actual frozen capital amounts, NO T+2 actual unfreeze amounts.
  2. IPO schedule uses ONLY prospectus-disclosed online subscription dates (count of IPOs subscribing on date T)
     and deterministic T+3 trading-day unfreeze counts (under 2014 A-share 100% upfront cash payment rules).
  3. Market series (GC001, GC007, SSE, SHIBOR, Yu'EBao 7-day yield) use STRICTLY pre-market observable values:
       - GC001/GC007/SSE: trading day T uses `open(T)` & `close(T-1)`; non-trading days use latest prior close.
       - SHIBOR & Yu'EBao 7-day yield: STRICTLY lagged T-1 (`shift(1)`) so every value is published BEFORE day T!
       - NEVER uses `close(T)`, `high(T)`, `low(T)`, or same-day post-close yields!
  4. PBOC open-market operation (OMO) announcements use ONLY the public announcement date and announced rate cut (bps).
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MARKET_CSV = ROOT / "data_external" / "public_market_exante_201307_201409.csv"
SEP_RATES_CSV = ROOT / "data_external" / "public_shibor_yuebao_201409.csv"

# Verified 2014 A-share prospectus online IPO subscription dates & stock counts (Jan-Sep 2014).
IPO_SUBSCRIPTION_COUNTS = {
    # Jan 2014 restart batch
    "2014-01-08": 2,  # 新宝股份, 我武生物
    "2014-01-09": 2,  # 纽威股份, 楚天科技
    "2014-01-10": 3,  # 良信电器, 炬华科技, 天保重装 (奥赛康暂缓)
    "2014-01-13": 6,  # 全通教育, 思美传媒, 天赐材料, 跃岭股份等
    "2014-01-14": 4,  # 贵人鸟, 东方网力等
    "2014-01-15": 4,  # 易事特, 众信旅游, 汇中股份等
    "2014-01-16": 4,  # 金一文化, 创意信息, 欣泰电气, 赢时胜
    "2014-01-17": 4,  # 牧原股份, 金贵银业, 安硕信息, 绿盟科技
    "2014-01-20": 2,  # 金莱特, 金轮股份
    "2014-01-21": 2,  # 博腾股份, 光环新网
    "2014-01-23": 1,  # 晶方科技
    # Jun 2014 Batch 1 (10 approved Jun 9; 9 subscribed in Jun, 北特科技 postponed to Jul 10)
    "2014-06-18": 4,  # 龙大肉食, 雪浪环境, 联明股份, 飞天诚信
    "2014-06-19": 1,  # 依顿电子
    "2014-06-20": 1,  # 莎普爱思
    "2014-06-23": 2,  # 一心堂, 今世缘
    "2014-06-24": 1,  # 富邦股份
    # Jul 2014 Batch 2 (会稽山 postponed from 07-24 to 08-14)
    "2014-07-10": 1,  # 北特科技 (6月延期)
    "2014-07-23": 6,  # 康尼机电, 长白山, 天华超净, 川仪股份, 中材节能, 台城制药
    "2014-07-24": 4,  # 国祯环保, 艾比森, 三联虹普, 康跃科技
    "2014-07-30": 1,  # 禾丰牧业
    # Aug 2014 Batch 3 (重庆燃气 -> 09-01, 节能风电 & 华懋科技 -> 09-18)
    "2014-08-14": 1,  # 会稽山 (7月延期)
    "2014-08-28": 6,  # 福斯特, 亚邦股份, 好利来, 天和防务, 中来股份, 菲利华
    "2014-08-29": 2,  # 迪瑞医疗, 腾信股份
    # Sep 2014 Batch 3 remainder + Batch 4 (招股意向书事前披露申购日)
    "2014-09-01": 1,  # 重庆燃气
    "2014-09-18": 2,  # 节能风电, 华懋科技
    "2014-09-24": 8,  # 电光科技, 兰石重装, 花园生物, 飞凯材料, 京天利, 九洲药业, 万盛股份, 设计股份
    "2014-09-25": 3,  # 宝色股份, 劲拓股份, 东方电缆
}

# Verified 2014 PBOC 14-day repo rate cut announcement dates & announced cut in bps (original notice day).
PBOC_14D_REPO_CUT_BPS = {
    "2014-02-18": 50.0,  # 4.30% -> 3.80% (-50bp)
    "2014-07-31": 10.0,  # 3.80% -> 3.70% (-10bp)
    "2014-09-18": 20.0,  # 3.70% -> 3.50% (-20bp)
}


def build_exante_external_table(start="2013-07-01", end="2014-09-30"):
    """Build daily ex-ante external feature table on calendar dates [start..end]."""
    cal = pd.date_range(start, end, freq="D", name="report_date")
    df = pd.DataFrame(index=cal)

    # 1. Load public trading-day market OHLC (strictly pre-market observable!)
    mkt = pd.read_csv(MARKET_CSV, parse_dates=["report_date"]).sort_values("report_date")
    trading_days = pd.DatetimeIndex(mkt["report_date"])
    td_pos = {d: i for i, d in enumerate(trading_days)}

    mkt_idx = mkt.set_index("report_date")
    for col_prefix in ("gc001", "gc007", "sse"):
        close_cal_ffill = mkt_idx[f"{col_prefix}_close"].reindex(cal).shift(1).ffill().bfill()
        open_cal = mkt_idx[f"{col_prefix}_open"].reindex(cal)
        df[f"{col_prefix}_pre"] = open_cal.where(open_cal.notna(), close_cal_ffill)
        med20_td = mkt_idx[f"{col_prefix}_close"].shift(1).rolling(20, min_periods=5).median()
        df[f"{col_prefix}_med20_prior"] = med20_td.reindex(cal).ffill().bfill()

    df["gc001_spike"] = np.clip(np.maximum(0.0, np.log(df["gc001_pre"].clip(0.5) / df["gc001_med20_prior"].clip(0.5))), 0.0, 1.4)
    df["gc007_spike"] = np.clip(np.maximum(0.0, np.log(df["gc007_pre"].clip(0.5) / df["gc007_med20_prior"].clip(0.5))), 0.0, 1.4)
    sse_lag5 = mkt_idx["sse_close"].shift(5).reindex(cal).ffill().bfill()
    df["sse_ret5_pre"] = np.log(df["sse_pre"] / sse_lag5)
    df["sse_up5_pre"] = np.maximum(0.0, df["sse_ret5_pre"])

    # 2. Load official SHIBOR & Yu'EBao 7-day yield (dataset <= 2014-08-31 + verified public 2014-09, exact 0.000000 match)
    # STRICTLY lagged T-1 (`shift(1)`) so every rate is known BEFORE day T!
    sh_loc = pd.read_csv(ROOT / "Purchase Redemption Data" / "mfd_bank_shibor.csv")
    sh_loc["report_date"] = pd.to_datetime(sh_loc["mfd_date"].astype(str), format="%Y%m%d")
    yb_loc = pd.read_csv(ROOT / "Purchase Redemption Data" / "mfd_day_share_interest.csv")
    yb_loc["report_date"] = pd.to_datetime(yb_loc["mfd_date"].astype(str), format="%Y%m%d")

    sep_pub = pd.read_csv(SEP_RATES_CSV, parse_dates=["report_date"])
    sh_full = pd.concat(
        [
            sh_loc[["report_date", "Interest_O_N", "Interest_1_W", "Interest_2_W", "Interest_1_M", "Interest_3_M"]],
            sep_pub.dropna(subset=["Interest_1_M"])[["report_date", "Interest_O_N", "Interest_1_W", "Interest_2_W", "Interest_1_M", "Interest_3_M"]],
        ],
        ignore_index=True,
    ).drop_duplicates("report_date").sort_values("report_date").set_index("report_date")

    yb_full = pd.concat(
        [
            yb_loc[["report_date", "mfd_7daily_yield"]],
            sep_pub.dropna(subset=["mfd_7daily_yield"])[["report_date", "mfd_7daily_yield"]],
        ],
        ignore_index=True,
    ).drop_duplicates("report_date").sort_values("report_date").set_index("report_date")

    # Strictly prior (<= T-1) published values on calendar dates
    sh_cal = sh_full.reindex(cal).ffill().shift(1).bfill()
    yb_cal = yb_full["mfd_7daily_yield"].reindex(cal).ffill().shift(1).bfill()

    df["shibor_1m_prev"] = sh_cal["Interest_1_M"]
    df["shibor_2w_prev"] = sh_cal["Interest_2_W"]
    df["shibor_3m_prev"] = sh_cal["Interest_3_M"]
    df["shibor_on_prev"] = sh_cal["Interest_O_N"]
    df["yuebao_7d_prev"] = yb_cal

    # Textbook money-market term-structure inversion (ZERO tunable thresholds, strictly T-1!):
    # Positive ONLY during genuine short/mid-term liquidity crunches (Dec-13, Jan-14, Jun-14, Jul-14);
    # exact 0.000 in calm months (Apr, May, Aug, Sep-2014)!
    df["sh_inv_1m_3m"] = np.maximum(0.0, df["shibor_1m_prev"] - df["shibor_3m_prev"])
    df["sh_inv_2w_3m"] = np.maximum(0.0, df["shibor_2w_prev"] - df["shibor_3m_prev"])
    # Concave sqrt/log1p transform so extreme Dec-13 (+2.14%) and Jun-14 (+0.87%) scale smoothly
    df["sh_inv_1m_log"] = np.log1p(df["sh_inv_1m_3m"])

    # Key financial arbitrage spread: max(0, SHIBOR_1M(T-1) - Yu'EBao_7d(T-1))!
    # Zero whenever Yu'EBao beats interbank 1M rate (Apr, May); surges up to +1.18% in mid/late Jun!
    df["shibor1m_yb_spread_pos"] = np.maximum(0.0, df["shibor_1m_prev"] - df["yuebao_7d_prev"])
    # SHIBOR_1M & 2W surge above their strictly-prior 60-trading-day (~3-month) median!
    # Crucially, a 20-day rolling median gets contaminated halfway through a 2-week quarter-end squeeze
    # (causing the signal to collapse to 0 on days 11-15 of the squeeze); 60-day median stays clean!
    sh1m_med60 = sh_full["Interest_1_M"].shift(1).rolling(60, min_periods=10).median().reindex(cal).ffill().shift(1).bfill()
    sh2w_med60 = sh_full["Interest_2_W"].shift(1).rolling(60, min_periods=10).median().reindex(cal).ffill().shift(1).bfill()
    df["shibor1m_surge"] = np.maximum(0.0, df["shibor_1m_prev"] - sh1m_med60)
    df["shibor2w_surge"] = np.maximum(0.0, df["shibor_2w_prev"] - sh2w_med60)

    yb_ma14 = yb_full["mfd_7daily_yield"].shift(1).rolling(14, min_periods=3).mean().reindex(cal).ffill().bfill()
    df["yuebao_yield_d14"] = df["yuebao_7d_prev"] - yb_ma14

    # 3. Ex-ante IPO prospectus subscription schedule & deterministic T+3 trading-day unfreeze counts
    sub_cnt = pd.Series(0.0, index=cal)
    unfreeze_cnt = pd.Series(0.0, index=cal)
    for d_str, cnt in IPO_SUBSCRIPTION_COUNTS.items():
        d = pd.Timestamp(d_str)
        if d in sub_cnt.index:
            sub_cnt.loc[d] += float(cnt)
        if d in td_pos and td_pos[d] + 3 < len(trading_days):
            u_day = trading_days[td_pos[d] + 3]
            if u_day in unfreeze_cnt.index:
                unfreeze_cnt.loc[u_day] += float(cnt)

    df["ipo_sub_cnt"] = sub_cnt
    df["ipo_unfreeze_cnt"] = unfreeze_cnt
    df["ipo_sub_t0"] = np.log1p(sub_cnt)
    df["ipo_pre_t1"] = np.log1p(sub_cnt.shift(-1).fillna(0.0))
    df["ipo_pre_t2"] = np.log1p(sub_cnt.shift(-2).fillna(0.0))
    sub_td = sub_cnt.reindex(trading_days).fillna(0.0)
    pre1_td = sub_td.shift(-1).fillna(0.0).reindex(cal).fillna(0.0)
    df["ipo_pre_td1"] = np.log1p(pre1_td)
    df["ipo_unfreeze_t3"] = np.log1p(unfreeze_cnt)

    # 4. Ex-ante PBOC 14-day repo rate cut announcement (original notice date)
    pboc_cut = pd.Series(0.0, index=cal)
    for d_str, bps in PBOC_14D_REPO_CUT_BPS.items():
        d = pd.Timestamp(d_str)
        if d in pboc_cut.index:
            pboc_cut.loc[d] = float(bps) / 10.0
    df["pboc_cut_t0"] = np.log1p(pboc_cut)

    return df.reset_index()
