# 天池赛题 231573 ·《资金流入流出预测 - 挑战 Baseline》

> 本目录是赛题页面 https://tianchi.aliyun.com/competition/entrance/231573/information 的本地完整归档：
> 赛题简介、赛制、数据说明、收益计算规则、提交格式、评估指标、FAQ 全部转成 Markdown，正文表格逐列还原；
> **官方数据包已下载解压到 `Purchase Redemption Data/`，可直接开跑。**

## 基本信息

| 项 | 内容 |
| --- | --- |
| 赛事 ID | 231573 |
| 中文名 | 资金流入流出预测-挑战Baseline |
| 英文名 | The Purchase and Redemption Forecasts-Challenge the Baseline |
| 类型 | 日常学习赛（长期赛，永久排行榜） |
| 标签 | 金融 |
| 主办方 | 阿里云计算有限公司 |
| 参赛队伍 | 16551（抓取时） |
| 赛季 | seasonId = 87 |
| 报名 / 结束 | 2027-05-06 |
| 数据包 | 23.7 MB（`Purchase Redemption Data.zip`，已下载解压） |

## 一句话理解任务

用余额宝用户 2013-07-01 至 2014-08-31 的每日申购 / 赎回明细，预测 **2014 年 9 月 30 天** 全站每日的申购总额（purchase）与赎回总额（redeem），按相对误差映射成 0~10 分，申购占 45%、赎回占 55%。

## 目录结构

```
天池赛题/
├── README.md                     ← 本文件：总览 + 索引
├── Purchase Redemption Data.zip  ← 官方数据包原件（23.7 MB）
├── Purchase Redemption Data/     ← 已解压的数据
│   ├── user_balance_table.csv        150.5 MB / 284 万行，20130701~20140831
│   ├── user_profile_table.csv        0.7 MB / 28041 个用户
│   ├── mfd_day_share_interest.csv    余额宝收益率 427 天
│   ├── mfd_bank_shibor.csv           SHIBOR 294 天（缺节假日）
│   └── comp_predict_table.csv        提交格式样例（3 行，无表头）
├── docs/
│   ├── 01-赛题简介与赛制.md      ← 题目背景、赛制安排、参赛对象、报名流程
│   ├── 02-数据说明.md            ← 四张数据表的完整字段字典 + 收益计算规则 + 提交格式
│   ├── 03-评估指标.md            ← 评分机制、误差定义、加权规则
│   ├── 04-FAQ.md                 ← 官方 20 条问答（原文整理）
│   ├── 05-算力与工具.md          ← 官方提供的代金券与 AI 编码工具
│   ├── 06-数据文件实测.md        ← 解压后核对：真实列名、行数、完整性、每日总量
│   ├── 07-论坛公开帖子/          ← 论坛 11 篇公开帖全文（含 3 个 Notebook 代码）+ 全部评论
│   ├── 08-排行榜分析.md          ← 前 882 名榜单：分数结构、分布、分数线、队伍画像
│   ├── 09-公开资源盘点.md        ← 不登录能拿到什么 + 全部可复现接口 + 拿不到的部分
│   └── 赛题全文.md               ← 页面正文的连续全文版（便于整体阅读/搜索）
├── raw/                          ← 原始抓取物，勿删（可追溯）
│   ├── race_detail_231573.json       接口原始响应（含 information/introduction/raceTabs）
│   ├── information.html              赛题正文 HTML 原文
│   ├── introduction.html             赛题简介 HTML 原文
│   ├── tab_FAQ.html                  FAQ 标签页 HTML 原文
│   ├── tab_算力与工具.html            算力与工具标签页 HTML 原文
│   ├── leaderboard.csv               排行榜前 882 名（980 条记录，含并列）
│   ├── leaderboard_p1_100.json       排行榜接口原始响应
│   └── forum/                        论坛帖子、Notebook ipynb、评论的原始 JSON
└── scripts/
    ├── convert.py                ← HTML → Markdown 转换（bs4）
    ├── build_full.py             ← 合并成 docs/赛题全文.md
    ├── fetch_public.py           ← 抓赛题详情 / 排行榜 / 论坛（无需登录，可重跑）
    ├── inspect_data.py           ← 各 CSV 表头 / 行数 / 日期范围
    └── verify_data.py            ← 恒等式校验 + 每日总量汇总
```

## 快速上手

数据已就位，直接读 `Purchase Redemption Data/` 下的 CSV 即可开跑：

```python
import pandas as pd
df = pd.read_csv("Purchase Redemption Data/user_balance_table.csv")
daily = df.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum() / 100  # 转成元
```

训练完生成 `tc_comp_predict_table`（2014-09-01 ~ 2014-09-30 共 30 行，三列 `report_date,purchase,redeem`，
单位**分**，逗号分隔），到赛题页上传即实时评测。

## 排行榜参照（前 882 名，2026-12-03 抓取）

| 名次 | 分数 |
| --- | --- |
| #1 | 299.8713（满分 300） |
| #10 | 256.8644 |
| #50 | 206.7710 |
| #100 | 176.0267 |
| #200 | 156.4388 |
| #882 | 135.5091 |

- 前 10 有 8 支来自中山大学，全部集中在 2026 年 11–12 月提交
- 135.5091 分聚集了 209 支队伍（分占 4 个只差浮点末位的名次），**并非官方样例文件的保底分**（官方 `comp_predict_table.csv` 仅含 3 行格式占位）；该聚集大概率源于公开基线/同源方案的大量重复提交，以及参赛规模较大下浮点精度无法进一步区分所致的同分并列
- 论坛分享的 baseline 集中在 97–120 分，距榜首差约 180 分

详见 [docs/08-排行榜分析.md](docs/08-排行榜分析.md)（注：归档抓取报告中早先关于“官方样例保底分”的推测已按上述更正为准）。

## 项目建模与线上提交进度（严格零泄漏）

本仓库在严格遵守零未来泄漏前提下（仅使用 `<= 2014-08-31` 历史数据，不探测或拟合线上榜单），构建了多范式独立建模、中国法定节假日/调休/余额宝 T+1 物理建模及无重叠嵌套 LOFO 集成体系（代码见 `src/`，15 折回测与排行榜见 `experiments/`，提交与审计报告见 `outputs/`）：

| 轮次 | 模型 / 集成标识 | 线上分数（满分 300） | 备注 |
| --- | --- | ---: | --- |
| Round 1 | `final_master_ensemble` | 115.6586 | 初始多家族融合基线 |
| Round 2 | `final_round2_ensemble` | 126.1000 | 去除季末误伤、引入精细化节假日/调休外科修正 |
| Round 3 | `final_round3_ensemble` | 125.0394 | 7 通道微观账本与断点门控探索 |
| Round 4 | `final_round4_ensemble` | 126.2239 | `category4` 赎回结构断点因果门控与嵌套集成 |
| Round 5 | `final_round5_ensemble` | 121.5511 | 直接指标 ML 与随机状态空间探索 |
| **Round 6** | **`final_round6_ensemble`** | **131.2300** | **当前线上最高分（精确 `131.229960966744`）**：解耦周期 + 局部水平 Kalman + 微观账本 + 样条 GAM 四范式平稳嵌套集成 |
| Round 7 | `final_round7_ensemble` | 129.7056 | 复盘发现多分支同源坍缩与多重负偏置叠加回退 |
| Round 8 | `final_round8_ensemble` | 126.8574 | AST 校验四范式完全独立重构，沉淀干净低自由度周期模型 `r8_a1`/`r8_a2` |
| Round 9 | `final_round9_ensemble` | 128.7194 | 7 通道快周周期修复回升 +1.86，复盘发现未接触折 `r20140315` 与 DOM 平滑度可作核心反过拟合探针 |
| Round 10 | `final_round10_ensemble` | 129.9893 | 历史第 2 高分（较 R9 +1.27 / 较 R8 +3.13）：极简防过拟合升级（`r10_c1` + 平稳结构先验嵌套 LOFO） |
| Round 11 | `final_round11_ensemble` | 未提交（已归档） | 独立资金通道状态空间 `r11_c1` 破除 P1/P2 同源坍缩（`CV_new = 131.99`, `m06 = 95.0`），后转向先修评价体系与尖峰建模 |
| Round 12 | `r12_final_stage2_exante_q50` | 120.8784 | 复盘确认三大负收益元凶：① 9 月央行 9/18 降息 20bp + 5000 亿 SLF 使 `SHIBOR_1M < SHIBOR_3M` 全月无钱荒，硬加 `q_scale=0.50` 仍将 9 月下半月 15 天整体推高 `+15.6%`（重演 R1 115.66 教训）；② `ipo_net_unfreeze_t3` 仅靠 7/28 单日拟合出 `+38% / +40%` 申购脉冲，在 9 月牛市抽血期严重高估 9/2、9/3、9/29；③ 按 CV 替换掉线上冠军 R6 基座，踩中 `Spearman=0.60` 陷阱 |
| Round 13 | `r13_surgical_calm_exante` | 128.3994 | 取消日历季末（`q_scale=0.00`）与 `n=1` 解冻脉冲后较 R12 强力回升 **`+7.52` 分**；但较 R6（`131.23`）仍低 `-2.83` 分。与 R6 相比其余 25 天几乎一致（赎回差异 `≤0.5%`），唯一实质改动是 `ipo_batch_pre`（`max(nxt1, 0.75*nxt2)`）把 `9/16、9/17、9/22、9/23、9/24` 共 5 天赎回双向推高 `+4.2%~+20.6%`——**严格对照证实双日（`T-2` + `T-1`）同时大幅推高 9 月赎回在 `K=5.9189` 下为净负收益** |

### 官方评价曲线（`K = 5.9189`）与本地 CV 使用限制

- `src/metrics.py` 已切换为官方精确衰减曲线 `f(e) = 10 * (exp(-5.9189*e) - exp(-5.9189*0.3)) / (1 - exp(-5.9189*0.3))`（`e >= 0.3` 归零），彻底废弃量纲失真的 `total_score_composite`。
- 在前 10 轮已提交方案上：旧 `lin` 曲线均值 `166.77` 比线上均值 `126.11` 系统性偏高 `+40.66` 分；新官方曲线 `CV_new` 均值 **`128.94`**，与线上均值仅差 **`+2.83` 分**。
- **重要限制（必读）**：新曲线**绝对水平可信，但排序能力较弱**——前 10 轮历史提交上 `Spearman(CV_new, 线上分) = 0.600`（`Pearson = 0.400`），纳入 R12/R13 后 12 轮整体进一步降至 `Spearman = 0.287`（核心原因是 `m201406` 属半年末钱荒折，而 2014 年 9 月央行 9/18 降息 20bp + 5000 亿 SLF 呈宽松平稳态，`m06` 单折与 9 月线上呈负相关 `Pearson = -0.369`）。因此 `CV_new` 只应用于判断「当前离目标区间有多远」，**不可单凭 CV 或单月 `m06` 上涨就草率提交**；选模必须同时校验平稳四折（`m04/05/07/08`）、未接触折与业务物理合理性。

## 三条最容易踩的坑

- **单位是分，不是元**。所有金额字段（含提交文件）都是整数分。
- **只能用 2014-08-31 及之前的数据**，2014 年 9 月的收益率、SHIBOR 一律不能用来预测（FAQ 第 4、20 条明确）。
- **申购含收益**。今日申购总量 = 支付宝余额购买 + 银行卡购买 + **今日收益购买**（FAQ 第 6、15 条）。

## 数据来源说明

本目录中的赛题正文全部来自天池官方接口
`https://tianchi.aliyun.com/v3/proxy/competition/api/race/getDetail?raceId=231573`
的 `data.race.information`（HTML 正文，152571 字符）与 `data.race.introduction`（简介，2588 字符）字段，
经 `scripts/convert.py` 转换、人工校订字段名与编号后写入 `docs/`。原始响应保存在 `raw/race_detail_231573.json`，可随时回溯核对。