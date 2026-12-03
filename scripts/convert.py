
# -*- coding: utf-8 -*-
import re, os
from bs4 import BeautifulSoup

BASE = r"E:/hzz/work/天池赛题"
RAW = os.path.join(BASE, "raw")

def norm(s):
    s = s.replace("\xa0", " ").replace("\u200b", "").replace("\u3000", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    return s.strip()

def cell_text(td):
    t = norm(td.get_text(" ", strip=True))
    t = t.replace("|", "\\|")
    return t

def table_md(tb):
    rows = tb.find_all("tr")
    if not rows:
        return ""
    grid = []
    for r in rows:
        cells = r.find_all(["td", "th"])
        if not cells:
            continue
        grid.append([cell_text(c) for c in cells])
    if not grid:
        return ""
    ncol = max(len(r) for r in grid)
    grid = [r + [""] * (ncol - len(r)) for r in grid]
    out = ["| " + " | ".join(grid[0]) + " |", "|" + "|".join([" --- "] * ncol) + "|"]
    for r in grid[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out) + "\n"

BLOCK_TAGS = ["h1", "h2", "h3", "h4", "p", "table", "ul", "ol", "img"]

def convert(html, drop_headings=None):
    soup = BeautifulSoup(html, "lxml")
    blocks = [b for b in soup.find_all(BLOCK_TAGS)]
    # keep only outermost blocks
    keep = []
    for b in blocks:
        if any(p in keep for p in b.parents):
            continue
        keep.append(b)
    parts = []
    for b in keep:
        name = b.name
        if name in ("h1", "h2", "h3", "h4"):
            txt = norm(b.get_text(" ", strip=True))
            if not txt:
                continue
            if drop_headings and any(d in txt for d in drop_headings):
                continue
            level = {"h1": "##", "h2": "###", "h3": "####", "h4": "#####"}[name]
            parts.append(f"{level} {txt}\n")
        elif name == "p":
            txt = norm(b.get_text("\n", strip=True))
            txt = re.sub(r"\n+", " ", txt)
            if not txt:
                continue
            parts.append(txt + "\n")
        elif name == "table":
            md = table_md(b)
            if md:
                parts.append(md)
        elif name in ("ul", "ol"):
            for li in b.find_all("li", recursive=False):
                t = norm(li.get_text(" ", strip=True))
                if t:
                    parts.append(f"- {t}")
            parts.append("")
        elif name == "img":
            src = b.get("src", "")
            if src:
                parts.append(f"![]({src})\n")
    txt = "\n".join(parts)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip() + "\n"

def read(name):
    p = os.path.join(RAW, name)
    return open(p, encoding="utf-8").read()

if __name__ == "__main__":
    intro = convert(read("introduction.html"))
    info = convert(read("information.html"))
    faq = convert(read("tab_FAQ.html"))
    tool = convert(read("tab_算力与工具.html"))
    for n, t in [("intro", intro), ("info", info), ("faq", faq), ("tool", tool)]:
        print("==", n, len(t))
    os.makedirs(os.path.join(BASE, "docs"), exist_ok=True)
    open(os.path.join(BASE, "docs", "_intro.md"), "w", encoding="utf-8").write(intro)
    open(os.path.join(BASE, "docs", "_info.md"), "w", encoding="utf-8").write(info)
    open(os.path.join(BASE, "docs", "_faq.md"), "w", encoding="utf-8").write(faq)
    open(os.path.join(BASE, "docs", "_tool.md"), "w", encoding="utf-8").write(tool)
