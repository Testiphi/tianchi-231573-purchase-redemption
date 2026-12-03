# -*- coding: utf-8 -*-
import os, csv, collections
P = r"E:/hzz/work/天池赛题/Purchase Redemption Data/user_balance_table.csv"
daily_p = collections.defaultdict(int)
daily_r = collections.defaultdict(int)
bad_bal = 0
empty_cat = 0
dup = 0
seen = set()
neg = 0
n = 0
with open(P, encoding="utf-8", errors="replace") as f:
    rd = csv.reader(f)
    hdr = next(rd)
    i = {c: k for k, c in enumerate(hdr)}
    for row in rd:
        n += 1
        d = row[i["report_date"]]
        tp = int(row[i["total_purchase_amt"]] or 0)
        tr = int(row[i["total_redeem_amt"]] or 0)
        tb = int(row[i["tBalance"]] or 0)
        yb = int(row[i["yBalance"]] or 0)
        ca = int(row[i["consume_amt"]] or 0)
        daily_p[d] += tp
        daily_r[d] += tr
        if tb != yb + tp - tr:
            bad_bal += 1
        if tb < 0 or yb < 0 or tp < 0 or tr < 0:
            neg += 1
        if ca == 0:
            cats = [row[i["category%d" % k]] for k in (1, 2, 3, 4)]
            if any(c.strip() for c in cats):
                empty_cat += 1
        key = (row[i["user_id"]], d)
        if key in seen:
            dup += 1
        else:
            seen.add(key)
print("rows", n, "unique(user,date)", len(seen), "dup", dup)
print("tBalance != yBalance+purchase-redeem :", bad_bal)
print("negative values :", neg)
print("consume_amt=0 but category non-empty :", empty_cat)
ds = sorted(daily_p)
print("days", len(ds), ds[0], ds[-1])
print()
print("date        purchase(元)      redeem(元)")
for d in ds[-10:]:
    print(d, "%16.2f %16.2f" % (daily_p[d] / 100.0, daily_r[d] / 100.0))
print()
print("2014-09 需预测；8月全月合计  purchase %.2f 亿元  redeem %.2f 亿元" % (sum(daily_p[d] for d in ds if d.startswith("201408")) / 100 / 1e8, sum(daily_r[d] for d in ds if d.startswith("201408")) / 100 / 1e8))
