# -*- coding: utf-8 -*-
import os, csv
BASE = r"E:/hzz/work/天池赛题/Purchase Redemption Data"
for fn in ["comp_predict_table.csv", "mfd_bank_shibor.csv", "mfd_day_share_interest.csv", "user_profile_table.csv"]:
    p = os.path.join(BASE, fn)
    lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
    print("=" * 60)
    print(fn, "lines:", len(lines))
    for l in lines[:4]:
        print("   ", l)
    if len(lines) > 4:
        print("   ...")
        print("   ", lines[-1])

print("=" * 60)
p = os.path.join(BASE, "user_balance_table.csv")
with open(p, encoding="utf-8", errors="replace") as f:
    r = csv.reader(f)
    hdr = next(r)
    print("user_balance_table header:", hdr, "ncols", len(hdr))
    n = 0
    dmin, dmax = "99999999", "00000000"
    users = set()
    for row in r:
        n += 1
        d = row[1]
        if d < dmin: dmin = d
        if d > dmax: dmax = d
        users.add(row[0])
    print("rows:", n, "date", dmin, "->", dmax, "users:", len(users))
