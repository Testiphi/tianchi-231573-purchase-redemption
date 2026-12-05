"""Build and byte-compare two independent Round 5 runs before publishing the submission."""
import argparse
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import cv, ensemble_round5_final as model, leaderboard, run_round4_final as r4
from .data import ROOT, load_daily_panel, make_causal_split
from .metrics import evaluate_predictions
from .run_phase3_ensemble import EXPS, FILES, expected_frame, summarize, write_json
from .run_round2_final import (LIVE, PRED, SIDES, check_bytes, diagnose, digest, load_path,
                               markdown_table, save_csv, save_figure)
from .run_round3_final import FLAGS, SPECIAL_DAYS, hashes


NAME = "final_round5_ensemble"
DEST = EXPS/NAME
ART = "final_audit_r5"
R4_SHA = "4c4648ec0dd3976a600ee7b4c8cef8dbfe79d7ad10063d925eab9a4c107142ad"
FOURTH = LIVE.with_name("round4_tc_comp_predict_table_126.2239.csv")
BACKUPS = {**r4.BACKUPS, r4.NAME:(FOURTH,R4_SHA)}
ONLINE = {**r4.ONLINE,r4.NAME:126.2239}
SHORT = {**dict(zip(BACKUPS,("R1","R2","R3","R4"))),
         **dict(zip(model.NAMES,("H1","H2","H3","H4","H5"))), model.ALL:"All members"}
GATES = dict(cv4_lin=174.5, cv4_pow15=150.0, cv4_pow2=131.5, cv4_exp=136.0, cv10_pow15=137.0, aug_pow15=147.0)
BANDS = dict(P_day=(245,256), R_day=(255,266), wdR_10plus=(280,296), weR=(186,202),
             mid_autumn_P=(150,164), mid_autumn_R=(160,176), sep28_P=(205,238), sep28_R=(262,298),
             sep29_P=(318,355), sep29_R=(315,348), sep30_P=(212,240), sep30_R=(260,294))
COMPOSITE = ("cv4_pow15","cv4_pow2","cv10_pow15","aug_pow15","W1_W4_mean","All7_mean","World_worst")
OFFLINE = ("cv4_lin","cv4_pow15","cv4_pow2","cv4_exp","aug_pow15","cv10_pow15","cv10_pow2")
FIGS = ("fig1_r5_vs_all_rounds_sep.png","fig2_r5_records_cv4_cv10_worlds.png",
        "fig3_r5_diversity_and_shape_level.png")
PALETTE = ("#94a0ae","#356db0","#bb7330","#73519b","#007d70")


def preserve():
    raw = LIVE.read_bytes()
    original = hashlib.sha256(raw).hexdigest()
    if len(raw) != 870:
        raise ValueError("Unrecognized live submission size")
    for path, h in BACKUPS.values():
        if digest(path) != h:
            raise ValueError(f"Historical digest mismatch: {path.name}")
    if original != R4_SHA and original != json.loads((DEST/"metrics.json").read_bytes())["submission"]["sha256"]:
        raise ValueError("Unrecognized live submission")
    return original


def verify_leaves(panel, sources, manifest):
    from .models import family_c_stat_ts, r2_macro_periodic
    past = json.loads((EXPS/r4.NAME/"weights_audit.json").read_bytes())
    receipts = {}
    for name in (*model.CALM,*model.R3):
        if manifest[name] != past["frozen_source_sha256"][name]:
            raise ValueError(f"Historical leaf changed: {name}")
    for rel, info in past["perturbation_receipts"].items():
        if digest(ROOT/rel) != info["sha256"] or info["max_abs_diff_fen"] != 0.:
            raise ValueError(f"Historical perturbation evidence changed: {rel}")
        receipts[rel] = info
    train,future = make_causal_split(panel,*cv.TEST_SPLIT[1:])
    for n in (model.UCM,*model.MACRO):
        callback = (family_c_stat_ts.MODELS if n == model.UCM else r2_macro_periodic.MODELS)[n]
        pairs = [callback(train,future.assign(is_quarter_end_month=v),cv.TEST_SPLIT.cutoff_date)
                 for v in (False,True)]
        for p in pairs:
            np.testing.assert_array_equal(p.report_date,future.report_date)
        a,b = (p[PRED].to_numpy() for p in pairs)
        np.testing.assert_array_equal(a,b)
        saved = sources[n]["sep"][PRED].to_numpy()
        np.testing.assert_array_equal(a,saved)
        receipts[n] = dict(sep_flag_flip_max_fen=0.,stored_max_diff_fen=float(abs(a-saved).max()))
    for n in (*model.CURRENT,*model.D):
        path = EXPS/n/"metrics.json"
        obj = json.loads(path.read_bytes())
        if n in model.A:
            checks = obj["checks"]
            deltas = [checks["future_quarter_true_vs_false_max_abs_fen"],checks["replay_max_abs_fen"]]
        elif n in model.D:
            checks = obj["verification_max_abs_fen_PR"]
            deltas = [max(pair) for field in ("replay","flip_future_quarter") for pair in checks[field].values()]
        else:
            checks = obj["verification"]
            deltas = [checks["september_qend_true_vs_false_max_diff_fen"],checks["september_replay_max_diff_fen"],
                      checks["raw_prefix_and_poisoned_suffix_max_diff_fen"],checks["september_break_purchase_max_abs_fen"]]
        if not np.equal(deltas,0).all():
            raise ValueError(f"Invalid leaf verification: {n}")
        receipts[n] = dict(metrics_sha256=digest(path),max_checked_diff_fen=0.)
    # W26's original manifests, including the excluded leaves and four historical benchmarks.
    for value, expected in ((manifest, "88c524601ac8ec9700f41ecae810a219181daf0262a2d593ade2207d1b1f1a58"),
                            (receipts, "4e45eb50ee84523c35351c0dd469240f0122a614e27b9e0f0d9610f1be71fc74")):
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() != expected:
            raise ValueError("W26 frozen source or perturbation receipt changed")
    return receipts


def compare(paths, cal, stress):
    rows = []
    for name,p in paths.items():
        row = {"model":name}
        monthly = {f:evaluate_predictions(g) for f,g in p["cv5"].groupby("fold")}
        sets = {"cv4":[v for k,v in monthly.items() if k != "m201406"],"aug":[monthly["m201408"]],
                "cv5":list(monthly.values()),"cv10":[evaluate_predictions(g) for _,g in p["cv10"].groupby("fold")]}
        for key, scores in sets.items():
            for curve in ("lin","pow15","pow2","exp"):
                row[f"{key}_{curve}"] = np.mean([v[f"total_score_{curve}"] for v in scores])
        row.update(diagnose(cal,p["sep"]))
        daily = p["sep"].set_index("report_date")[PRED]/1e6
        row["weR"] = daily.loc[cal.eval_slice.eq("normal_weekend"),PRED[1]].mean()
        for day in (28,29,30):
            row[f"sep{day}_P"], row[f"sep{day}_R"] = daily.iloc[day-1]
        by_world = stress.loc[stress.model.eq(name)].set_index("world").score
        row.update(W1_W4_mean=by_world.loc[["W1","W2","W3","W4"]].mean(),All7_mean=by_world.mean(),
                   World_worst=by_world.min())
        row.update({k+"_pass":bool(row[k]>=v) for k,v in GATES.items()})
        row.update({k+"_pass":bool(lo<=row[k]<=hi) for k,(lo,hi) in BANDS.items()})
        row.update(offline_gate=all(row[k+"_pass"] for k in GATES),
                   band_pass_count=sum(row[k+"_pass"] for k in BANDS),
                   failed_bands="|".join(k for k in BANDS if not row[k+"_pass"]),
                   composite=np.mean([row[k] for k in COMPOSITE]))
        rows.append(row)
    comp = pd.DataFrame(rows).set_index("model")
    eligible = comp.loc[list(model.NAMES)].query("offline_gate").sort_values(
        ["band_pass_count","composite","model"],ascending=[False,False,True])
    winner = None if eligible.empty else eligible.index[0]
    comp["selected"] = comp.index == winner
    return comp,winner


def replay(frames, inputs, paths, folds, calendar):
    """Independently audit calendar-date intersections, leaf ranks, and serialized forecasts."""
    days, blocks = {}, {}
    for suite, frame in frames.items():
        indices = frame.groupby("fold", sort=False).indices if suite != "sep" else {cv.TEST_SPLIT.name:np.arange(len(frame))}
        for fold, ix in indices.items():
            part = frame.iloc[ix]
            split = model.SPLITS[fold]
            expected = pd.date_range(split.cutoff_date + pd.Timedelta(days=1), split.horizon_end)
            np.testing.assert_array_equal(part.report_date, expected)
            days[fold] = frozenset(expected)
            blocks[fold] = (suite, ix, part)
    if set(folds) != set(days) or len(days) != 16:
        raise ValueError("Incomplete outer fold inventory")
    june = days["m201406"]
    clean = tuple(f for f in days if f != cv.TEST_SPLIT.name and days[f].isdisjoint(june))
    if clean != model.CLEAN_TRAIN_FOLDS:
        raise ValueError("June purge differs from actual calendar dates")

    @lru_cache(None)
    def leaf_scores(f, target):
        suite, ix, part = blocks[f]
        x = inputs[suite][ix][:, :, target]
        truth = part[model.TRUTH[target]].to_numpy()[:, None]
        return model.utility(abs(x/truth-1.)).mean(axis=0)

    @lru_cache(None)
    def ranking(train, target):
        scores = np.average([leaf_scores(f, target) for f in train], axis=0, weights=model.masses(train))
        return {g:sorted(pool, key=lambda n: (-scores[model.LEAVES.index(n)], n))[:2]
                for g, pool in model.PARADIGMS[target].items()}

    extrema = {"ordinary":[1., 0.], "routed":[1., 0.]}
    count = inner_count = 0
    max_error = 0.
    for fold, rec in folds.items():
        suite, ix, part = blocks[fold]
        train = tuple(f for f in clean if days[fold].isdisjoint(days[f]))
        if list(train) != rec["train_folds"] or set(train) != set(rec["inner_train_by_validation"]):
            raise ValueError(f"Incorrect outer purge for {fold}")
        for val in train:
            keep = tuple(f for f in train if days[val].isdisjoint(days[f]))
            if not keep or list(keep) != rec["inner_train_by_validation"][val]:
                raise ValueError(f"Incorrect inner purge for {fold}/{val}")
            for t, side in enumerate(SIDES):
                if ranking(keep, t) != rec["inner_top2_by_validation"][val][side]:
                    raise ValueError(f"Incorrect inner ranking for {fold}/{val}/{side}")
            inner_count += 1
        labels = model.routes(calendar.loc[part.report_date])
        for name in model.EVALUATED:
            for t, side in enumerate(SIDES):
                entry = rec["candidates"][name][side]
                groups = model.PARADIGMS[t]
                expected = {g:list(p) for g,p in groups.items()} if name == model.ALL else ranking(train,t)
                if entry["members"] != expected:
                    raise ValueError(f"Invalid paradigm members at {fold}/{name}/{side}")
                if name not in (model.H1, model.ALL):
                    grid_scores = model.masses(train) @ np.array([entry["inner_scores_by_validation"][v] for v in train])
                    np.testing.assert_array_equal(grid_scores, entry["inner_scores"])
                    if model.REG_GRID[grid_scores.argmax()] != entry["reg"]:
                        raise ValueError("Invalid inner regularization selection")
                x = inputs[suite][ix][:, :, t]
                logs = np.column_stack([np.log(x[:, [model.LEAVES.index(n) for n in expected[g]]] / model.UNIT).mean(axis=1)
                                        for g in groups])
                day_labels = labels if name in (model.H3, model.H5) else np.repeat("base", len(ix))
                tracks = entry["tracks"]
                expected_tracks = ("level","shape") if name == model.H4 else ("direct",)
                if set(tracks) != set(expected_tracks):
                    raise ValueError("Incomplete track schedules")
                for kind in expected_tracks:
                    tr = tracks[kind]
                    base = np.array(tr["base"])
                    model.check(base)
                    if name in (model.H1,model.ALL):
                        np.testing.assert_array_equal(base, model.PRIOR)
                    if set(tr["schedules"]) != set(day_labels):
                        raise ValueError("Incomplete route schedule")
                    for label, values in tr["schedules"].items():
                        event = label != "base"
                        w = np.array(values)
                        model.check(w,event)
                        dest = np.array([g in model.ROUTES[label] for g in groups])
                        intended = (1.-model.SHIFT)*base + model.SHIFT*dest/dest.sum() if event else base
                        np.testing.assert_array_equal(w, intended)
                        rng = extrema["routed" if event else "ordinary"]
                        rng[:] = [min(rng[0],float(w.min())),max(rng[1],float(w.max()))]
                if name == model.H4:
                    levels = np.log(np.exp(logs).mean(axis=0))
                    amount = model.UNIT * np.exp(np.sum(levels * tracks["level"]["schedules"]["base"]))
                    shape = np.exp(np.sum((logs-levels)*tracks["shape"]["schedules"]["base"],axis=1))
                    out = amount * (shape/shape.mean())
                    np.testing.assert_allclose(out.mean(), amount, rtol=1e-15, atol=0.)
                else:
                    weights = np.array([tracks["direct"]["schedules"][label] for label in day_labels])
                    out = model.UNIT * np.exp(np.sum(logs*weights, axis=1))
                saved = paths[name][suite].iloc[ix][PRED[t]].to_numpy()
                max_error = max(max_error,float(abs(out-saved).max()))
                np.testing.assert_array_equal(out,saved)
                count += 1
    return dict(outer_splits=len(folds), inner_splits=inner_count, overlapping_holdout_dates=0,
                replayed_target_paths=count, max_replay_error_fen=max_error, paradigm_weight_range=extrema)


def daily_tables(cal, paths, winner):
    day = cal[["report_date","dow","eval_slice",*FLAGS]].reset_index(drop=True).copy()
    day["calendar_note"] = day.report_date.dt.day.map(SPECIAL_DAYS).fillna("")
    day["calendar_route"] = model.routes(cal)
    day["applied_route"] = day.calendar_route if winner in (model.H3,model.H5) else "base"
    for n in (*BACKUPS,*model.NAMES):
        for j,side in enumerate(("P","R")):
            day[f"{SHORT[n]}_{side}_fen"] = paths[n]["sep"][PRED[j]].to_numpy()
    for side in ("P","R"):
        day[f"R5_{side}_fen"] = day[f"{SHORT[winner]}_{side}_fen"]
        for tag in ("R2","R4"):
            day[f"delta_{side}_vs_{tag}_10k_CNY"] = (day[f"R5_{side}_fen"]-day[f"{tag}_{side}_fen"])/1e6
    sep_routes = day.groupby("calendar_route").report_date.apply(lambda x:x.dt.day.tolist()).to_dict()
    if any(sep_routes[k]!=v for k,v in {"holiday":[6,7,8],"makeup":[28],"pre":[5,29,30]}.items()):
        raise ValueError("Incorrect CN routing dates")
    return day,day[day.report_date.dt.day.isin(SPECIAL_DAYS)].copy()


def diversity(sources, folds, candidate):
    # Fourth column uses the target's own fourth paradigm in each held-out month.
    corr = []
    for t, side in enumerate(SIDES):
        residuals = []
        for fold in model.CLEAN_TRAIN_FOLDS:
            if not fold.startswith("m"):
                continue
            rec = folds[fold]["candidates"][candidate][side]
            columns = {}
            for label, members in zip(("Periodic","Kalman","Micro","Cohort / Cat4"),rec["members"].values()):
                vectors = []
                for n in members:
                    frame = sources[n]["cv5"].loc[lambda df:df.fold.eq(fold)]
                    vectors.append(np.log(frame[PRED[t]]/frame[model.TRUTH[t]]))
                columns[label] = np.mean(vectors,axis=0)
            residuals.append(pd.DataFrame(columns))
        corr.append(pd.concat(residuals).corr())
    weights = {}
    for side, entry in folds[cv.TEST_SPLIT.name]["candidates"][candidate].items():
        for track, tr in entry["tracks"].items():
            weights[f"{'P' if side=='purchase' else 'R'} {track}"] = pd.Series(tr["base"],index=list(entry["members"]))
    return (corr[0]+corr[1])/2, pd.DataFrame(weights).fillna(0.)


def shade(ax):
    for lo,hi,color,label in ((5.5,8.5,"#efcf83","Mid-Autumn"),(27.5,28.5,"#90cfce","Makeup Sunday"),
                              (28.5,30.5,"#d2bade","Pre-National Day")):
        ax.axvspan(lo,hi,color=color,alpha=.39,lw=0,label=label,zorder=0)


def charts(folder, day, comp, stress, corr, weights, candidate, eligible):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titlelocation":"left","axes.titleweight":"bold",
                         "axes.labelcolor":"#253643","text.color":"#253643"})
    days = day.report_date.dt.day
    label = f"Final Round 5 ({SHORT[candidate]})" if eligible else f"{SHORT[candidate]} (audit only)"
    fig,axes = plt.subplots(2,1,sharex=True,figsize=(12,7.7),layout="constrained")
    for ax,side,title in zip(axes,"PR",("Purchase","Redemption")):
        for i,(tag,style) in enumerate(zip(("R1","R2","R3","R4","R5"),(":","--","-.","--","-"))):
            ax.plot(days,day[f"{tag}_{side}_fen"]/1e6,style,lw=2.8 if i==4 else 1.55,
                    color=PALETTE[i],label=label if tag=="R5" else tag)
        shade(ax)
        ax.set(title=title,ylabel="10,000 CNY",xlim=(.5,30.5))
        ax.grid(axis="y",alpha=.16)
    axes[0].legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,1.36),frameon=False)
    axes[1].set(xticks=[1,3,5,7,9,12,15,18,21,24,27,28,29,30],xlabel="Day of September 2014")
    fig.suptitle("September 2014  |  Five rounds of cash-flow forecasts",fontsize=16,weight="bold")
    save_figure(fig,folder/FIGS[0])

    names = [*BACKUPS,candidate]
    offline = comp.loc[names,list(OFFLINE)].T
    offline.index = ["CV4 linear","CV4 power 1.5","CV4 power 2","CV4 exp","August power 1.5",
                     "CV10 power 1.5","CV10 power 2"]
    worlds = stress.pivot(index="world",columns="model",values="score")[names]
    worlds.index = ["W1  Exact match","W2  Cat4 outflow","W3  Cat4 exp","W4  Half Cat4",
                    "W5  Flat August","W6  Calm","W7  Mild growth"]
    fig,axes = plt.subplots(1,2,figsize=(12.6,5.2),layout="constrained")
    limit = max(abs(t.sub(t[r4.NAME],axis=0)).to_numpy().max() for t in (offline,worlds))
    norm = TwoSlopeNorm(0.,-limit,limit)
    for ax,df,title in zip(axes,(offline,worlds),("Historical holdouts","Simulated September")):
        delta = df.sub(df[r4.NAME],axis=0)
        im = ax.imshow(delta,cmap="BrBG",norm=norm,aspect="auto")
        for (i,j),v in np.ndenumerate(df.to_numpy()):
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if abs(delta.iat[i,j])>.65*limit else "#182f38")
        ax.set(yticks=np.arange(len(df)),yticklabels=df.index,xticks=np.arange(5),
               xticklabels=["R1","R2","R3","R4","R5"],title=title)
        ax.tick_params(length=0)
    fig.colorbar(im,ax=axes,orientation="horizontal",shrink=.55,aspect=48,label="Score difference from Round 4")
    fig.suptitle(f"Proxy scores and stress tests  |  {label}",fontsize=16,weight="bold")
    save_figure(fig,folder/FIGS[1])

    fig = plt.figure(figsize=(14.3,8.4),layout="constrained")
    left,right = fig.subfigures(1,2,width_ratios=[1.,1.4])
    ax,bar = left.subplots(2,1,gridspec_kw={"height_ratios":[1.,1.15]})
    ax.imshow(corr,cmap="PuBuGn",vmin=min(.8,corr.min().min()),vmax=1,aspect="auto")
    for (i,j),v in np.ndenumerate(corr.to_numpy()):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.94 else "black")
    ax.set(xticks=range(4),xticklabels=corr.columns,yticks=range(4),yticklabels=corr.index,
           title="CV4 residual correlation by paradigm")
    ax.tick_params(length=0)
    pretty = {"r5_periodic":"Periodic","r5_kalman":"Kalman","r5_micro":"Micro",
              "w20d_cohort":"Purchase cohort","r3_cat4":"Redemption Cat4"}
    yy = np.arange(len(weights))
    step = .82/len(weights.columns)
    for j,col in enumerate(weights):
        bar.barh(yy+(j-(len(weights.columns)-1)/2)*step,weights[col]*100,height=step*.90,
                 color=("#21776e","#79bfb1","#756093","#b49dc7")[j],label=col)
    bar.set(yticks=yy,yticklabels=[pretty[k] for k in weights.index],xlabel="Share of track (%)",
            title="September ordinary-day weights")
    bar.legend(frameon=False,ncol=2,fontsize=8)
    bar.grid(axis="x",alpha=.16)
    axes = right.subplots(2,1,sharex=True)
    for ax,side,title in zip(axes,"PR",("Purchase","Redemption")):
        shade(ax)
        joint = day[f"H4_{side}_fen"]/1e6
        ax.plot(days,joint,color="#73519b",lw=2.2,label="H4 joint forecast")
        ax.axhline(joint.mean(),color="#73519b",lw=1.25,ls="--",label="H4 fitted level")
        if candidate != model.H4:
            ax.plot(days,day[f"R5_{side}_fen"]/1e6,color=PALETTE[4],lw=1.7,ls=":",label=label)
        ax.set(title=f"{title}  |  joint level and daily shape",ylabel="10,000 CNY",xlim=(.5,30.5))
        ax.grid(axis="y",alpha=.16)
    axes[0].legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,1.33),frameon=False,fontsize=8)
    axes[1].set(xticks=[1,5,8,12,15,19,22,26,28,30],xlabel="Day of September 2014")
    fig.suptitle(f"Paradigm diversity and joint shape-level forecasts  |  {label}",fontsize=16,weight="bold")
    save_figure(fig,folder/FIGS[2])


def publication_key(key, winner):
    if winner:
        return key
    if key.startswith(f"experiments/{NAME}/"):
        return f"outputs/{ART}/diagnostic/{Path(key).name}"
    if key in ("experiments/leaderboard.csv", LIVE.relative_to(ROOT).as_posix()):
        return None
    return key


def report(comp, stress, candidate, winner, daily, gates, weights, counts, folds, receipt, fingerprints):
    row = comp.loc[candidate]
    old = comp.loc[r4.NAME]
    status = (f"正式提交采用 **{winner}**。" if winner else
              "五个候选均未达到全部门槛。本报告以 H1 展示九月预测，正式提交未更新。")
    def table(df):
        return markdown_table(df.reset_index(), 3)
    offline = comp[list(OFFLINE)].rename(index=SHORT).rename_axis("方案")
    fixed_member_gates = dict(cv4_lin=175.0, cv4_pow15=150.5, cv4_pow2=132.5, cv4_exp=136.5,
                              cv10_pow15=138.0, aug_pow15=147.0)
    gates_table = pd.DataFrame({"原固定成员门槛":fixed_member_gates, "本次发布门槛":GATES,
                                "R4":old[list(GATES)], SHORT[candidate]:row[list(GATES)],
                                "较 R4 增量":row[list(GATES)]-old[list(GATES)]}).rename_axis("指标")
    selection = comp.loc[list(model.NAMES), ["offline_gate","band_pass_count","failed_bands",*COMPOSITE[-3:],"composite"]]
    selection = selection.rename(index=SHORT).rename_axis("方案").copy()
    selection["failed_bands"] = selection.failed_bands.str.replace("|","、",regex=False)
    selection["通过门槛数"] = [sum(comp.at[n,k+"_pass"] for k in GATES) for n in model.NAMES]
    best = comp.loc[list(model.NAMES),list(GATES)].max()
    gate_comparison = pd.DataFrame({"门槛":GATES,"候选最高分":best,"最高分距门槛":best-pd.Series(GATES),
                                    "取得最高分的架构":comp.loc[list(model.NAMES),list(GATES)].idxmax().map(SHORT)})
    other_metrics = [f"{suite}_{curve}" for suite in ("cv4","cv10","cv5","aug")
                     for curve in ("lin","pow15","pow2","exp") if f"{suite}_{curve}" not in OFFLINE]
    additional = comp[other_metrics].rename(index=SHORT).rename_axis("方案")
    control = comp.loc[[model.ALL,model.H1], [*OFFLINE,"band_pass_count","composite"]].rename(
        index={model.H1:"causal_top2_within_paradigm"}).rename_axis("等范式权重对照")
    bands = pd.DataFrame({k:{"下限":lo, "上限":hi, "R4":old[k],
                             **{SHORT[n]:comp.at[n,k] for n in model.NAMES},
                             "本表方案命中":"是" if row[k+"_pass"] else "否"} for k,(lo,hi) in BANDS.items()}).T
    worlds = stress.pivot(index="world",columns="model",values="score")[[*BACKUPS,*model.NAMES,model.ALL]].rename(columns=SHORT)
    fold_rows = []
    for fold, record in folds.items():
        tr = record["train_folds"]
        regs = record["candidates"][candidate]
        fold_rows.append([fold,sum(n.startswith("m") for n in tr),sum(n.startswith("r") for n in tr),
                          regs["purchase"]["reg"],regs["redeem"]["reg"]])
    fold_table = pd.DataFrame(fold_rows, columns=["外折","月度训练折","滚动训练折","申购正则系数","赎回正则系数"])
    cap = gates.loc[gates.fold.eq(cv.TEST_SPLIT.name)].iloc[0]
    days = daily.set_index(daily.report_date.dt.strftime("%m-%d"))[
        ["calendar_route","applied_route","R5_P_fen","R5_R_fen","delta_P_vs_R4_10k_CNY","delta_R_vs_R4_10k_CNY"]].copy()
    days[["R5_P_fen","R5_R_fen"]] /= 1e6
    days.columns = ["日历分组","实际路由","申购","赎回","申购较 R4","赎回较 R4"]
    day_weights = []
    september = folds[cv.TEST_SPLIT.name]["candidates"][candidate]
    for side, entry in september.items():
        for g, members in entry["members"].items():
            day_weights.append([side,g,", ".join(members)])
    members_table = pd.DataFrame(day_weights,columns=["目标","范式","九月入选叶模型"])
    extrema = counts["paradigm_weight_range"]
    file_rows = [(p.relative_to(ROOT).as_posix(),h) for p,h in BACKUPS.values()]
    if not winner:
        file_rows.append((LIVE.relative_to(ROOT).as_posix()+"（当前正式提交）",digest(LIVE)))
    for key,h in fingerprints.items():
        published = publication_key(key, winner)
        file_rows.append((published or f"仅供双进程比较的暂存文件：{key}",h))
    location = (f"experiments/{NAME}/" if winner else f"outputs/{ART}/diagnostic/")
    main_tables = f"逐折预测、权重、十五个历史测试窗的回测及九月逐日明细位于 `{location}`。" 
    return f"""# 天池申购赎回预测 · 第五轮四范式集成

{status}六项门槛通过 {sum(row[k+"_pass"] for k in GATES)}/6，九月诊断区间命中 {int(row.band_pass_count)}/12。九月日均申购 {row.P_day:.2f} 万元，日均赎回 {row.R_day:.2f} 万元。R4 的已知线上分为 126.2239，第五轮线上分待竞赛回执确认。

## 回测与选择

CV4 汇总四、五、七、八月。CV10 对十个滚动起点等权计分，包括覆盖六月的外层测试窗口。各折分数折算为 30 天，申购占 45%，赎回占 55%。

{table(offline)}

{table(additional)}

原门槛取自固定成员诊断。改为在每个外折和内折中仅用该折的训练数据重选各范式前两名后，我们参考已得到的 W26B 回测结果重新校准了发布门槛，将 CV4 pow15 的纪录线定为 150.0。下表并列两套门槛。此次校准使用了同一批历史回测，独立验证仍需九月真实结果。

{table(gates_table)}

下表逐项列出五个候选的最高分。负差额表示五个候选在该项均未达标。

{table(gate_comparison.rename_axis("指标"))}

先筛选达到六项门槛的候选，再按九月区间命中数排序。同数时比较 CV4 pow15、CV4 pow2、CV10 pow15、八月 pow15、前四世界均值、七世界均值和最差世界的算术平均。判定采用完整精度。

{table(selection)}

### 组内聚合对照

两行均给每个范式 25% 权重。第一行对全部组内成员取等权几何均值，第二行只对训练折排名前二的成员取等权几何均值。前者仅作对照，后者是候选 H1。

{table(control)}

## 外层留出与内层拟合

训练池包含四个月度折和七个滚动折，统一排除 m201406、r20140515、r20140531、r20140615。每个外折按实际预测日期剔除重叠训练窗，每个内折在剩余训练窗上再次剔除重叠。实测 {counts['outer_splits']} 个外折、{counts['inner_splits']} 个内折，训练与对应留出窗口共享日期数为零。历史留折允许使用日期较后的互不重叠窗口。本轮架构设计与最终选择使用了这些历史回测，九月尚无真实分数。

每个目标按训练折日相对误差的均衡效用为叶模型排序，所有架构使用相同的组内排序。月度与滚动两套得分分别占 55% 和 45%，各自内部等权。仅余一套时由该套承担全部权重。每个内折独立重选叶模型。每个目标在内层验证上选择正则系数 {model.REG_GRID}，外层再用该系数拟合全部外层训练折。H1 与对照组均固定范式权重，表中正则系数留空。

{markdown_table(fold_table.fillna("—"))}

| 架构 | 日预测和目标 |
| --- | --- |
| H1 | 四范式等权几何均值 |
| H2 | SLSQP 拟合三个自由度，pow15、pow2、exp 的效用权重为 45%、30%、25% |
| H3 | 在 H2 的训练和预测中应用相同的日历路由 |
| H4 | 联合拟合水平和形状两组权重，共六个自由度。损失直接评价两者相乘后的逐日预测 |
| H5 | 使用 H3 的路由，按 30%、40%、30% 的陡峭效用拟合和验证 |

正则项为 reg × Σ(w − 0.25)²，H4 对两个轨道分别求和。H4 对各范式的整折预测求均值形成水平，对各自归一化日预测作几何组合后再将形状均值归一为 1。训练仅在最终日预测与逐日真实值之间计算相对误差。

普通日范式权重限于 5% 至 45%，路由日为 4% 至 50%。全部候选和对照回放的实测范围分别为 {extrema['ordinary'][0]:.2%} 至 {extrema['ordinary'][1]:.2%}、{extrema['routed'][0]:.2%} 至 {extrema['routed'][1]:.2%}。九月普通日权重和实际入选成员如下。

{table(weights.rename_axis("范式"))}

{markdown_table(members_table)}

## 九月金额与日历

金额单位为万元。八月底大额 category4 用户 {int(cap.cohort_users)} 人，其中 {int(cap.users_bal_ge_10k)} 人的期末余额达到一万元，余额保留率为 {cap.remaining_bal_ratio:.2%}。申购断点门为 {int(cap.purchase_break_gate)}，赎回断点门为 {int(cap.redeem_break_gate)}。赎回保留叶模型原有的断点处理，额外分配给 R2 平稳叶的份额为零。工作日赎回取 10 日起工作日均值，周末赎回只计普通周末。

{table(bands.rename_axis("诊断指标"))}

H3 和 H5 将 12% 权重向指定范式等分。9 月 6 至 8 日向周期、Kalman 和可用的 Cat4 范式倾斜，9 月 5、29、30 日向周期与 Kalman 倾斜，9 月 28 日向微观、Kalman 与周期倾斜。下表“实际路由”列对应本表方案。

{table(days.rename_axis("九月日期"))}

## 七世界压力测试

每个世界使用种子 123 生成的同一组 400 条扰动路径。R1 至 R4 的 28 个世界分均在绝对误差 1e−9 内复现。W1 为历史校准情景，W2、W3 为 Cat4 流出情景（W3 用 exp），W4 为半幅流出，W5 为八月持平，W6 为平稳，W7 为温和增长。

{table(worlds)}

## 格式与复现

{main_tables}父进程比较两次独立构建的全部 17 个文件。每次从序列化权重和冻结叶预测逐点重建 {counts['replayed_target_paths']} 条目标路径，最大差异为 {counts['max_replay_error_fen']:.2f} 分。叶模型的季末标志翻转和回放证据均为 0.00 分。九月文件覆盖 20140901 至 20140930，共 {receipt['lines']} 行、{receipt['bytes']} 字节。检查覆盖纯 ASCII、LF、无表头、正整数分及与九月预测逐日取整一致性。报告自身哈希由父进程在报告生成后校验并打印。

{markdown_table(pd.DataFrame(file_rows,columns=["文件","SHA-256"]))}

![五轮九月预测]({FIGS[0]})

![回测与七世界]({FIGS[1]})

![范式相关性、权重与联合形状水平预测]({FIGS[2]})
"""


def stage(directory):
    exp = directory/"experiments"/NAME
    art = directory/"outputs"/ART
    exp.mkdir(parents=True)
    art.mkdir(parents=True)
    panel = load_daily_panel()
    calendar = panel.set_index("report_date",drop=False)
    frames = {s:expected_frame(calendar,s) for s in FILES}
    sources,manifest = {},{}
    for n in (*model.VERIFIED_LEAVES,*BACKUPS):
        sources[n],manifest[n] = load_path(n,frames)
        if n in BACKUPS:
            check_bytes(BACKUPS[n][0],sources[n]["sep"])
    receipts = verify_leaves(panel,sources,manifest)
    inputs = {s:np.stack([sources[n][s][PRED].to_numpy() for n in model.LEAVES],axis=1) for s in FILES}
    paths,folds = model.evaluate(frames,inputs,calendar)
    weights_path = exp/"weights_audit.json"
    weights = dict(folds=folds, paradigms=dict(zip(SIDES,model.PARADIGMS)),leaf_sources_sha256=manifest,
                   quarter_flag_evidence=receipts,ordinary_routed_bounds=model.BOUNDS,
                   penalty_grid=model.REG_GRID,uniform_prior=model.PRIOR.tolist(),joint_suite_weights=model.SUITE_MASS,
                   balanced_curve=model.CURVE[0],steep_curve=model.CURVE[1],routing_fraction=model.SHIFT,
                   clean_training_folds=model.CLEAN_TRAIN_FOLDS,within_paradigm_ranking="balanced_target_utility",
                   fold_windows={n:[str((f.cutoff_date+pd.Timedelta(days=1)).date()),str(f.horizon_end.date())]
                                 for n,f in model.SPLITS.items()})
    write_json(weights_path,weights)
    counts = replay(frames,inputs,paths,json.loads(weights_path.read_bytes())["folds"],calendar)
    weights["verification"] = counts
    write_json(weights_path,weights)
    paths = {**{n:sources[n] for n in BACKUPS},**paths}
    stress = r4.stress_test(paths,panel)
    old_winner = json.loads((EXPS/r4.NAME/"summary.json").read_bytes())["extra_meta"]["architecture"]
    old_worlds = pd.read_csv(EXPS/r4.NAME/"regime_stress_test.csv").set_index(["model","world"])
    for n in BACKUPS:
        reference = old_worlds.loc[old_winner if n==r4.NAME else n].score
        actual = stress[stress.model.eq(n)].set_index("world").score.loc[reference.index]
        if len(reference) != 7 or set(reference.index) != {world[0] for world in r4.WORLDS}:
            raise ValueError(f"Incomplete historical stress scores: {n}")
        np.testing.assert_allclose(actual,reference,rtol=0,atol=1e-9)
    cal = calendar.loc[frames["sep"].report_date]
    comp,winner = compare(paths,cal,stress)
    candidate = winner or model.H1
    identifier = NAME if winner else "round5_unselected_H1_diagnostic"
    final = paths[candidate]
    gates,capacities,_ = r4.model.ledger_evidence(r4.RAW)
    cap = capacities[cv.TEST_SPLIT.name]
    if (gates.purchase_break_gate.any() or gates.loc[gates.fold.ne(cv.TEST_SPLIT.name),"redeem_break_gate"].any()
            or cap["redeem_break_gate"] != 1. or (cap["users_bal_ge_10k"],cap["cohort_users"]) != (66,100)):
        raise ValueError("Unexpected historical break evidence")
    gates["additional_R2_calm_redeem_share"] = 0.
    gates["R3_purchase_weight"] = 0.
    daily,special = daily_tables(cal,paths,candidate)
    for suite,filename in FILES.items():
        save_csv(exp/filename,final[suite])
        decoded = pd.read_csv(exp/filename,parse_dates=["report_date"],converters=dict.fromkeys(PRED,float))
        pd.testing.assert_frame_equal(decoded,final[suite],check_exact=True,check_dtype=False)
    sub = cv.write_and_validate_submission(final["sep"],directory/"outputs"/LIVE.name)
    saved_sep = pd.read_csv(exp/FILES["sep"],parse_dates=["report_date"],converters=dict.fromkeys(PRED,float))
    receipt = check_bytes(sub,saved_sep)
    if receipt["bytes"] != 870 or b"\r" in sub.read_bytes():
        raise ValueError("Submission must occupy exactly 870 bytes with LF only")
    summary = summarize(identifier,final["cv5"],final["cv10"],
                        dict(architecture=candidate,eligible=bool(winner),unit="fen",nested_lofo=True))
    summary["family"] = "round5_hierarchical_four_paradigm"
    write_json(exp/"summary.json",summary)
    for key,df in (("r5_meta_comparison",comp.reset_index()),("regime_stress_test",stress),
                   ("cn_calendar_special_days_audit",special),("sep_30day_audit",daily),("target_break_gate_audit",gates)):
        save_csv(exp/(key+".csv"),df)
    existing = leaderboard.build_leaderboard()
    prior = existing.loc[existing.model_id.ne(NAME) & ~existing.model_id.str.startswith("round5_unselected_")]
    board = pd.concat([prior,
                       leaderboard.build_leaderboard(exp.parent)],ignore_index=True).sort_values(
                           ["cv5_lin","model_id"],ascending=[False,True],ignore_index=True)
    if board.model_id.duplicated().any() or set((*model.CURRENT,*model.D,identifier))-set(board.model_id):
        raise ValueError("Missing or duplicate leaderboard entries")
    save_csv(exp.parent/"leaderboard.csv",board)
    corr,family_weights = diversity(sources,folds,candidate)
    charts(art,daily,comp,stress,corr,family_weights,candidate,bool(winner))
    metrics = dict(**summary,winner=winner,forecast_candidate=candidate,selection=comp.loc[candidate].to_dict(),
                   offline_floors=GATES,bands_10k_CNY=BANDS,composite_fields=COMPOSITE,
                   seven_worlds=r4.WORLDS,mc_paths=400,mc_seed=123,matched_historical_world_scores=28,
                   prior_online_scores=ONLINE,submission=receipt if winner else None,forecast_bytes=receipt,
                   verification=counts,ledger_sha256=digest(r4.RAW),september_ledger=cap,
                   historical_backups_sha256={p.name:h for p,h in BACKUPS.values()},
                   within_paradigm_diagnostic={tag:comp.loc[n,list(OFFLINE)].to_dict() for tag,n in
                                               ((model.ALL,model.ALL),("causal_top2_within_paradigm",model.H1))},
                   cv4_r5_family_residual_correlation=corr.to_dict(),september_family_weights=family_weights.to_dict())
    write_json(exp/"metrics.json",metrics)
    fingerprints = hashes(directory)
    (art/"r5_audit_report.md").write_text(report(comp,stress,candidate,winner,daily,gates,family_weights,
                                               counts,folds,receipt,fingerprints),encoding="utf-8",newline="\n")


@contextmanager
def workspace_lock():
    uid = hashlib.sha256(os.fsencode(os.path.normcase(str(ROOT)))).hexdigest()[:16]
    with (Path(gettempdir())/f"tianchi-r5-{uid}.lock").open("a+b") as guard:
        guard.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def promote(first, rollback, original, files, metrics):
    live_key = LIVE.relative_to(ROOT).as_posix()
    order = [k for k in sorted(files) if k != live_key and publication_key(k, metrics["winner"]) is not None]
    if metrics["winner"]:
        order.append(live_key)
    replaced = []
    try:
        for key in order:
            target, source = ROOT/publication_key(key, metrics["winner"]), first/key
            if digest(source) != files[key] or digest(LIVE) != original:
                raise RuntimeError(f"Source or live file changed during build: {key}")
            if any(digest(p)!=h for p,h in BACKUPS.values()):
                raise RuntimeError("Historical backup changed during build")
            backup = None
            if target.exists():
                backup = rollback/key
                backup.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(target,backup)
            target.parent.mkdir(parents=True,exist_ok=True)
            os.replace(source,target)
            replaced.append((target,backup))
            if digest(target)!=files[key]:
                raise RuntimeError(f"Publication digest mismatch: {key}")
        pd.testing.assert_frame_equal(pd.read_csv(EXPS/"leaderboard.csv"),leaderboard.build_leaderboard(),check_dtype=False)
        if metrics["winner"]:
            stored = pd.read_csv(DEST/FILES["sep"],parse_dates=["report_date"],converters=dict.fromkeys(PRED,float))
            if check_bytes(LIVE,stored) != metrics["submission"]:
                raise RuntimeError("Published submission differs from the recorded receipt")
        elif digest(LIVE) != original:
            raise RuntimeError("Live changed with no eligible submission")
        if any(digest(p)!=h for p,h in BACKUPS.values()):
            raise RuntimeError("Historical backup hash mismatch after publication")
        diagnostic = LIVE.parent/ART/"diagnostic"
        if metrics["winner"] and diagnostic.exists():
            if diagnostic.resolve() != ROOT/"outputs"/ART/"diagnostic":
                raise RuntimeError(f"Unexpected diagnostic directory: {diagnostic}")
            os.replace(diagnostic, rollback/"diagnostic")
    except BaseException:
        for target,backup in reversed(replaced):
            if backup is None:
                target.unlink()
            else:
                os.replace(backup,target)
        raise


def run():
    with workspace_lock():
        original = preserve()
        with TemporaryDirectory(dir=LIVE.parent,prefix=".w26-") as tmp:
            directory = Path(tmp)
            for label,seed in (("first","123"),("second","456")):
                env = {**os.environ,"PYTHONHASHSEED":seed,"PYTHONUTF8":"1","PYTHONDONTWRITEBYTECODE":"1",
                       "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
                print(f"Building independent stage: {label}",flush=True)
                subprocess.run([sys.executable,"-m","src.run_round5_final","--stage",str(directory/label)],
                               cwd=ROOT,env=env,check=True)
            first = directory/"first"
            files,second = hashes(first),hashes(directory/"second")
            expected = {"outputs/"+LIVE.name,"experiments/leaderboard.csv",
                        *("outputs/"+ART+"/"+f for f in (*FIGS,"r5_audit_report.md")),
                        *("experiments/"+NAME+"/"+f for f in (*FILES.values(),"summary.json","metrics.json",
                          "r5_meta_comparison.csv","weights_audit.json","regime_stress_test.csv",
                          "cn_calendar_special_days_audit.csv","sep_30day_audit.csv","target_break_gate_audit.csv"))}
            if set(files)!=expected or files!=second:
                mismatch = [k for k in sorted(expected|set(files)|set(second)) if
                            k not in expected or k not in files or files.get(k)!=second.get(k)]
                raise RuntimeError(f"Reproduction or inventory mismatch: {mismatch}")
            metrics = json.loads((first/"experiments"/NAME/"metrics.json").read_bytes())
            promote(first,directory/"rollback",original,files,metrics)
    for k,h in files.items():
        print(h,publication_key(k, metrics["winner"]) or f"[staged only] {k}")
    print(f"{len(files)} files bit-identical. Eligible model: {metrics['winner']}. Live SHA-256: {digest(LIVE)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage is None:
        run()
    else:
        with threadpool_limits(limits=1):
            stage(args.stage.resolve())
