# -*- coding: utf-8 -*-
"""
天池赛题 231573 公开资源抓取脚本（无需登录）。

用法：
    python scripts/fetch_public.py            # 抓全部（赛题详情 + 排行榜 + 论坛）
    python scripts/fetch_public.py rank       # 只抓排行榜
    python scripts/fetch_public.py forum      # 只抓论坛
    python scripts/fetch_public.py detail     # 只抓赛题详情

输出到 ../raw/ 与 ../raw/forum/，可重复运行覆盖。
"""
import json
import os
import sys
import time
import urllib.request

RACE_ID = 231573
BASE = "https://tianchi.aliyun.com"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
RAW_FORUM = os.path.join(RAW, "forum")


def get(url, referer=None, retries=3):
    """GET 并返回解码后的文本。"""
    headers = {"User-Agent": UA}
    if referer:
        headers["Referer"] = referer
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:                      # noqa: BLE001
            last = e
            time.sleep(1 + i)
    raise RuntimeError("GET failed: %s (%s)" % (url, last))


def get_json(url, referer=None):
    return json.loads(get(url, referer))


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- 赛题详情
def fetch_detail():
    url = "%s/v3/proxy/competition/api/race/getDetail?raceId=%d" % (BASE, RACE_ID)
    j = get_json(url)
    dump(os.path.join(RAW, "race_detail_%d.json" % RACE_ID), j)
    race = j["data"]["race"]
    dump(os.path.join(RAW, "information.html"), race.get("information", ""))
    dump(os.path.join(RAW, "introduction.html"), race.get("introduction", ""))
    for tab in j["data"].get("raceTabs") or []:
        name = tab.get("name") or tab.get("tabName") or "tab"
        dump(os.path.join(RAW, "tab_%s.html" % name), tab.get("content") or "")
    print("[detail] ok  information=%d chars" % len(race.get("information") or ""))


# ---------------------------------------------------------------- 排行榜
def fetch_rank(max_page=60):
    """匿名最多翻到 pageNum=49；超过后 list 为空，自动停止。"""
    rows, seen = [], set()
    page = 1
    referer = "%s/competition/entrance/%d/ranking" % (BASE, RACE_ID)
    while page <= max_page:
        url = "%s/v3/proxy/competition/api/race/rank/list?raceId=%d&pageNum=%d" % (
            BASE, RACE_ID, page)
        d = get_json(url, referer)["data"]
        lst = d.get("list") or []
        if not lst:
            print("[rank] page %d empty, stop (total=%s)" % (page, d.get("total")))
            break
        for it in lst:
            key = it.get("scoreId") or (it.get("teamId"), it.get("rank"))
            if key in seen:
                continue
            seen.add(key)
            rows.append(it)
        print("[rank] page %2d  +%2d  cum=%4d  rank<=%s" % (
            page, len(lst), len(rows), lst[-1].get("rank")))
        page += 1
        time.sleep(0.3)
    dump(os.path.join(RAW, "leaderboard_p1_100.json"), rows)
    write_rank_csv(rows)
    return rows


def write_rank_csv(rows):
    """输出 CSV，正确转义含逗号的机构名。"""
    import csv
    head = ["rank", "score", "teamName", "organization", "province",
            "submitCount", "gmtSubmit", "teamId", "teamLeaderNick"]
    path = os.path.join(RAW, "leaderboard.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in sorted(rows, key=lambda x: x.get("rank") or 0):
            leader = next((m for m in (r.get("teamMemberList") or [])
                           if m.get("isLeader")), {})
            w.writerow([
                r.get("rank"), r.get("score"), r.get("teamName"),
                r.get("teamLeaderOrganization"), r.get("teamLeaderProvince"),
                r.get("submitCount"), r.get("gmtSubmit"), r.get("teamId"),
                leader.get("nickName"),
            ])
    print("[rank] wrote leaderboard.csv (%d rows)" % len(rows))


# ---------------------------------------------------------------- 论坛
def fetch_forum():
    referer = "%s/competition/entrance/%d/forum" % (BASE, RACE_ID)
    url = ("%s/v3/proxy/forum/api/forum/post/list"
           "?requestCode=%d&pageNum=1&pageSize=50&requestType=race" % (BASE, RACE_ID))
    j = get_json(url, referer)
    posts = j["data"]["list"]
    dump(os.path.join(RAW_FORUM, "post_list.json"), j)
    print("[forum] %d posts" % len(posts))

    metas = []
    for p in posts:
        pid = p["id"]
        meta = {k: p.get(k) for k in
                ("id", "title", "nickName", "docType", "viewCount",
                 "commentCount", "upVote", "gmtCreate")}
        if p.get("docType") == "1":
            # Notebook：先拿 labId / notebookId，再取 ipynb cells
            lab = get_json("%s/api/notebook/getPostsLab?postId=%d&sec=false"
                           % (BASE, pid), referer)["data"]
            nl = lab.get("notebookLab") or {}
            nbs = lab.get("notebooks") or []
            meta.update(kind="notebook", labId=nl.get("id"),
                        notebookId=(nbs[0]["id"] if nbs else None),
                        forkCount=nl.get("forkCount"),
                        starCount=nl.get("starCount"),
                        language=nl.get("language"))
            if nbs:
                nb = get("%s/mas-notebook/api/content?lab=%s&id=%s"
                         % (BASE, nl["id"], nbs[0]["id"]), referer)
                dump(os.path.join(RAW_FORUM, "nb_%d.json" % pid), nb)
        else:
            meta["kind"] = "article"
            art = get("%s/forum/api/forum/post/details?postId=%d&seo=false"
                      % (BASE, pid), referer)
            dump(os.path.join(RAW_FORUM, "art_%d.json" % pid), art)
        # 评论
        cm = get("%s/forum/api/forum/comment/list?postId=%d&pageNum=1&pageSize=100"
                 % (BASE, pid), referer)
        dump(os.path.join(RAW_FORUM, "comments", "%d.json" % pid), cm)
        meta["commentGot"] = len((json.loads(cm).get("data") or {}).get("list") or [])
        metas.append(meta)
        print("  %-7s %-6s %s" % (pid, meta["kind"], meta["title"][:34]))
        time.sleep(0.3)

    dump(os.path.join(RAW_FORUM, "meta.json"), metas)
    print("[forum] done, %d posts" % len(metas))


# ---------------------------------------------------------------- main
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "detail"):
        fetch_detail()
    if what in ("all", "rank"):
        fetch_rank()
    if what in ("all", "forum"):
        fetch_forum()


if __name__ == "__main__":
    main()
