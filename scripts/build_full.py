# -*- coding: utf-8 -*-
"""把 docs/01、docs/02 拼成连续全文版（与分文件内容严格一致）。"""
import re, os
BASE = r"E:/hzz/work/天池赛题"
D = os.path.join(BASE, "docs")

def body(name):
    t = open(os.path.join(D, name), encoding="utf-8").read()
    t = re.sub(r"\A# [^\n]*\n", "", t)          # 去掉一级标题
    t = t.replace("\n---\n", "\n")             # 去掉分节线
    return t.strip()

s1 = body("01-赛题简介与赛制.md")
s2 = body("02-数据说明.md")

head = "\n".join([
    "# 《资金流入流出预测 - 挑战 Baseline》赛题全文",
    "",
    "> 本文件为赛题页 231573 正文的**连续全文版**，内容与 docs/01-赛题简介与赛制.md、docs/02-数据说明.md 严格一致，仅去掉分文件排版，便于整体阅读与全文检索。",
    "> 评估指标见 docs/03-评估指标.md，FAQ 见 docs/04-FAQ.md，原始 HTML 见 raw/information.html。",
    "",
    "---",
    "",
])

txt = head + s1 + "\n\n---\n\n" + s2 + "\n"
txt = re.sub(r"\n{3,}", "\n\n", txt)
open(os.path.join(D, "赛题全文.md"), "w", encoding="utf-8").write(txt)
print("len", len(txt))
for k in ["Interest_O_N", "Interest_1_Y", "表 5 简化后余额宝收益计算表", "tc_comp_predict_table"]:
    print(k, "->", txt.count(k))
