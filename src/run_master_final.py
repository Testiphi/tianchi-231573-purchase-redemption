"""Build the W19 ensemble, regenerate the strict folds and write the official CSV."""

import hashlib
import io
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import ensemble_master_final as em
from src.cv import PREDICTIONS, write_and_validate_submission
from src.data import CACHE, ROOT, TARGETS, load_daily_panel
from src.leaderboard import build_leaderboard
from src.metrics import CURVES, WEIGHTS
from src.run_phase3_ensemble import (EXPS, FILES, SCHEMES, TRUTH, expected_frame, summarize,
                                     with_preds, write_json)

FINAL = EXPS / "final_master_ensemble"
TARGET_NAMES = ("purchase", "redeem")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs(panel):
    frames = {s: expected_frame(panel, s) for s in FILES}
    manifest, catalog, inputs, ignored = {}, {}, {s: {} for s in FILES}, []
    for folder in sorted(p for p in EXPS.iterdir() if p.is_dir()):
        if folder.name.startswith(("ens_", "final_")):
            continue
        found = [(folder / file).is_file() for file in FILES.values()]
        if not any(found):
            ignored.append(folder.name)
            continue
        if not all(found):
            raise ValueError(f"Incomplete prediction triplet at {folder}")
        raw = (folder / "summary.json").read_bytes()
        summary = json.loads(raw)
        name = summary["model_id"]
        if name in catalog:
            raise ValueError(f"Duplicate model ID {name}")
        catalog[name] = summary
        manifest[folder.name] = {"model_id": name, "summary.json": digest(raw)}
        for s, filename in FILES.items():
            raw = (folder / filename).read_bytes()
            manifest[folder.name][filename] = digest(raw)
            df = pd.read_csv(io.BytesIO(raw), parse_dates=["report_date"])
            ref = frames[s]
            keys = ["fold", "report_date"] if s in SCHEMES else ["report_date"]
            if len(df) != len(ref) or df.isna().any().any() or df.duplicated(keys).any():
                raise ValueError(f"Invalid rows in {folder}/{filename}")
            aligned = ref[keys].merge(df, on=keys, how="left", validate="one_to_one")
            pd.testing.assert_frame_equal(aligned[ref.columns], ref, check_dtype=False, check_exact=True)
            values = aligned[PREDICTIONS].to_numpy()
            if not np.isfinite(values).all() or not (values > 0).all():
                raise ValueError(f"Invalid amounts in {folder}/{filename}")
            inputs[s][name] = values
            if s in SCHEMES:
                scores = em.daily_target_score(values, ref[TRUTH].to_numpy()) @ WEIGHTS
                np.testing.assert_allclose(em.fold_masses(ref.fold) @ scores,
                                           summary[s+"_mean"]["total_score_composite"], atol=1e-8, rtol=0)
    if len(catalog) != 78 or len(set(sum(em.PARADIGMS_W35.values(), []))) != 28:
        raise ValueError("Unexpected model population")
    counts = {s: len(v) for s, v in frames.items()}
    if counts != dict(cv5=153, cv10=300, sep=30):
        raise ValueError(counts)
    write_json(FINAL / "source_manifest.json", dict(validated_base_models=len(catalog), row_counts=counts,
               models=manifest, report_folders=ignored, paradigms=em.PARADIGMS_W35, gpu=em.GPU,
               checks="Exact fold/date/metadata/truth against the cached daily panel; finite positive forecasts."))
    return frames, inputs, catalog, manifest


class Evaluation:
    def __init__(self, frames, logs, truths, gpu=False):
        self.frames, self.logs, self.truths, self.gpu = frames, logs, truths, gpu
        self.cache = {}

    def fit(self, s, ix):
        key = s, tuple(ix)
        if key not in self.cache:
            self.cache[key] = em.fit(self.logs[s][ix], self.truths[s][ix],
                                     self.frames[s].fold.to_numpy()[ix], self.gpu)
        return self.cache[key]

    def crossfit(self, s, ix):
        pred = {n: np.full_like(self.truths[s], np.nan) for n in em.NAMES}
        lineage = {}
        frame = self.frames[s]
        for fold, tr, va in em.splits(frame, ix):
            fitted = self.fit(s, tr)
            for n, v in fitted.predict(self.logs[s][va]).items():
                pred[n][va] = v
            lineage[fold] = dict(train_folds=frame.fold.iloc[tr].unique().tolist(),
                                 train_rows=len(tr), validation_rows=len(va),
                                 purged_other_rows=len(ix)-len(tr)-len(va))
        return pred, lineage

    def score(self, s, ix, pred):
        weights = em.fold_masses(self.frames[s].fold.to_numpy()[ix])
        return {n: float(weights @ (em.daily_target_score(p[ix], self.truths[s][ix]) @ WEIGHTS))
                for n, p in pred.items()}

    def select(self, allowed, use_deployment=False):
        scores, lineage = {}, {}
        for s, ix in allowed.items():
            pred, lineage[s] = self.crossfit(s, ix)
            scores[s] = self.score(s, ix, pred)
        fit = self.fit("cv5", allowed["cv5"])
        # An outer audit must also withhold September base predictions, which
        # were themselves prepared after the last historical fold.
        deployment = fit.predict(self.logs["sep"]) if use_deployment else None
        winner, decision = em.choose({n: [scores[s][n] for s in SCHEMES] for n in em.NAMES},
                                     deployment, fit.breadth())
        return winner, {**decision, "inner_composites": scores, "inner_splits": lineage}


def selection_replay(engine, outer, complete, calendar):
    rows, ledger = [], {}
    for s in SCHEMES:
        frame = engine.frames[s]
        selected = np.full_like(engine.truths[s], np.nan)
        choices = np.empty(len(frame), dtype=object)
        ledger[s] = {}
        for fold, train, val in em.splits(frame, complete[s]):
            held = frame.report_date.iloc[val]
            allowed = {k: em.keep_disjoint(engine.frames[k], ix, held) for k, ix in complete.items()}
            chosen, detail = engine.select(allowed)
            choices[val] = chosen
            selected[val] = outer[s][chosen][val]
            # Rebuild both levels from fresh objects after poisoning the full blocked
            # origins in BOTH schemes, including their non-overlapping tails.
            poisoned, blocked = {}, {}
            for k, ix in complete.items():
                excluded = np.setdiff1d(ix, allowed[k])
                poisoned[k] = engine.truths[k].copy()
                poisoned[k][excluded] *= [7.19, .13]
                blocked[k] = engine.frames[k].fold.iloc[excluded].unique().tolist()
                assert not set(engine.frames[k].report_date.iloc[allowed[k]]) & set(held)
            fresh = Evaluation(engine.frames, engine.logs, poisoned)
            repeated, poisoned_detail = fresh.select(allowed)
            pred = fresh.fit(s, train).predict(engine.logs[s][val])
            deltas = {n: float(abs(pred[n]-outer[s][n][val]).max()) for n in em.NAMES}
            if repeated != chosen or detail != poisoned_detail or max(deltas.values()) != 0:
                raise AssertionError(f"Perturbation changed {fold}")
            ledger[s][fold] = dict(chosen=chosen, blocked_folds=blocked, **detail)
            rows.append(dict(scheme=s, fold=fold, held_dates=[str(held.min().date()), str(held.max().date())],
                             rows_poisoned={k: len(complete[k])-len(allowed[k]) for k in SCHEMES},
                             train_rows=len(train), shared_dates=0, selector_unchanged=True,
                             max_abs_change_by_strategy_fen=deltas, max_abs_change_fen=max(deltas.values())))
        out = with_preds(frame, selected)
        out["selected_strategy"] = choices
        out.to_csv(FINAL / f"selection_audit_oof_{s}.csv", index=False)
        ledger[s]["outer_composite"] = engine.score(s, complete[s], {"selector": selected})["selector"]
        ledger[s]["pre_long_holiday_1_rows"] = int(calendar.loc[frame.report_date, "is_pre_long_holiday_1"].sum())
    write_json(FINAL/"selection_audit.json", ledger)
    write_json(FINAL/"leakage_replay.json", dict(perturbation="P x7.19, R x0.13, all blocked origins in both schemes",
               scope="Fresh frozen-base meta fits and nested strategy re-selection", folds=rows,
               max_abs_change_fen=max(row["max_abs_change_fen"] for row in rows)))
    return ledger


def comparison_row(name, summary, pred, breadth):
    row = {"strategy": name, "effective_paradigms": breadth}
    comps = []
    for s in SCHEMES:
        metrics = summary[s+"_mean"]
        row.update({s+"_"+k: v for k, v in metrics.items()})
        comps.append(metrics["total_score_composite"])
        folds = summary[s+"_folds"]
        weakest = min(folds, key=lambda f: folds[f]["total_score_composite"])
        aug = "m201408" if s == "cv5" else "r20140801"
        for label, f in (("min", weakest), ("aug", aug)):
            row.update({f"{s}_{label}_fold": f, f"{s}_{label}_composite": folds[f]["total_score_composite"],
                        f"{s}_{label}_lin": folds[f]["total_score_lin"]})
    row["AvgComp"] = np.mean(comps)
    for i in (27, 28, 29):
        for t, name in enumerate(TARGET_NAMES):
            row[f"sep{i+1}_{name}_fen"] = pred[i, t]
    return row


def paired_statistics(frames, outer, inputs, champion, singles):
    rows = []
    joint = {}
    for s in SCHEMES:
        frame = frames[s]
        truth = frame[TRUTH].to_numpy()
        pred = outer[s][champion]
        mass = em.fold_masses(frame.fold)
        dates, inv = np.unique(frame.report_date.dt.strftime("%Y-%m-%d"), return_inverse=True)
        rng = np.random.default_rng(231573)
        size = len(dates)
        starts = rng.integers(size, size=(10000, (size+6)//7))
        draw = ((starts[:, :, None]+np.arange(7)) % size).reshape(len(starts), -1)[:, :size]
        references = {n: outer[s][n] for n in (em.SAVED, em.STRICT)}
        references.update({n: inputs[s][n] for n in singles})
        for ref, values in references.items():
            score_diff = (em.daily_target_score(pred, truth)-em.daily_target_score(values, truth)) @ WEIGHTS
            linear = 30*(CURVES["lin"](abs(pred/truth-1))-CURVES["lin"](abs(values/truth-1))) @ WEIGHTS
            wmape = (abs(pred/truth-1)-abs(values/truth-1)) @ WEIGHTS
            diffs = pd.DataFrame(dict(delta_composite=score_diff, delta_linear=linear, delta_wmape=wmape))
            common = dict(scheme=s, reference=ref)
            for (fold, day), r in zip(zip(frame.fold, frame.report_date.dt.strftime("%Y-%m-%d")), diffs.to_dict("records")):
                rows.append(dict(**common, level="origin_day", fold=fold, report_date=day, **r))
            for fold, r in diffs.groupby(frame.fold).mean().iterrows():
                rows.append(dict(**common, level="fold", fold=fold, **r.to_dict()))
            den = np.bincount(inv, weights=mass)
            for date, r in diffs.groupby(inv).mean().iterrows():
                rows.append(dict(**common, level="calendar_day", report_date=dates[date], **r.to_dict()))
            agg = dict(**common, level="fold_mean", scheme_days=size, bootstrap_reps=len(draw), block_days=7)
            date_scores = pd.DataFrame({"mass": den}, index=dates)
            for col in diffs:
                numerator = np.bincount(inv, weights=mass*diffs[col])
                date_scores[col] = numerator
                boot = numerator[draw].sum(axis=1)/den[draw].sum(axis=1)
                agg[col] = float(mass @ diffs[col])
                agg[col+"_ci_low"], agg[col+"_ci_high"] = np.quantile(boot, [.025, .975])
            rows.append(agg)
            joint.setdefault(ref, {})[s] = date_scores
    # Both schemes use many of the same calendar dates. Reuse the same block
    # draw for both schemes and normalize each by its own retained date mass.
    for ref, by_scheme in joint.items():
        dates = by_scheme["cv5"].index.union(by_scheme["cv10"].index).sort_values()
        size = len(dates)
        offsets = np.random.default_rng(231573).integers(size, size=(10000, (size+6)//7))
        draw = ((offsets[:, :, None]+np.arange(7)) % size).reshape(len(offsets), -1)[:, :size]
        avg = dict(scheme="AvgComp", reference=ref, level="fold_mean", scheme_days=size,
                   bootstrap_reps=len(draw), block_days=7)
        for col in ("delta_composite", "delta_linear", "delta_wmape"):
            samples, point = [], []
            for scores in by_scheme.values():
                scores = scores.reindex(dates, fill_value=0.)
                samples.append(scores[col].to_numpy()[draw].sum(axis=1)/scores.mass.to_numpy()[draw].sum(axis=1))
                point.append(scores[col].sum()/scores.mass.sum())
            avg[col] = np.mean(point)
            avg[col+"_ci_low"], avg[col+"_ci_high"] = np.quantile(np.mean(samples,axis=0), [.025,.975])
        rows.append(avg)
    pd.DataFrame(rows).to_csv(FINAL/"paired_significance.csv", index=False)


def september(panel, frames, logs, deployment, winner):
    dates = frames["sep"].report_date
    audit = panel.loc[dates, ["report_date", "dow", "eval_slice", "holiday_name", "is_makeup_workday",
                              "is_pre_long_holiday_1", "is_pre_long_holiday_2", "is_payday_exact",
                              "is_post_holiday_workday_1"]].reset_index(drop=True)
    audit["weekday"] = dates.dt.day_name().str[:3]
    def tag(row):
        tags = [row.eval_slice]
        if row.holiday_name != "none":
            tags.append(row.holiday_name)
        tags.extend(k for k in ("is_payday_exact", "is_pre_long_holiday_1", "is_pre_long_holiday_2") if row[k])
        return " / ".join(t.removeprefix("is_") for t in tags)
    audit["tag"] = audit.apply(tag, axis=1)
    ref = panel.loc["2014-08-01":"2014-08-31"].groupby("dow")[list(TARGETS)].mean()
    for t, target in enumerate(TARGET_NAMES):
        audit[target+"_fen"] = np.rint(deployment[winner][:, t]).astype("int64")
        audit["w15_"+target+"_fen"] = deployment[em.SAVED][:, t]
        reps = []
        for g, names in em.PARADIGMS_W35.items():
            col = g+"_"+target+"_fen"
            audit[col] = np.exp(logs["sep"][:, [em.MODELS.index(m) for m in names], t].mean(axis=1))
            reps.append(col)
        quant = audit[reps].quantile([0, .25, .5, .75, 1], axis=1).T
        for q, stat in zip(quant, ("min", "q25", "median", "q75", "max")):
            audit[target+"_"+stat+"_fen"] = quant[q]
        audit[target+"_iqr_pct"] = 100*(quant[.75]-quant[.25])/quant[.5]
        audit["aug_same_dow_"+target+"_fen"] = audit.dow.map(ref[TARGETS[t]])
        audit[target+"_vs_aug_dow_ratio"] = audit[target+"_fen"]/audit["aug_same_dow_"+target+"_fen"]
    opening = int(panel.at[pd.Timestamp("2014-08-31"), "tBalance"])
    assert opening == 20_098_150_321
    audit["net_flow_fen"] = audit.purchase_fen-audit.redeem_fen
    audit["aug31_actual_aum_fen"] = opening
    audit["implied_tBalance_fen"] = opening+audit.net_flow_fen.cumsum()
    audit.to_csv(FINAL/"september_day_by_day_audit.csv", index=False)


def main():
    if not CACHE.is_file():
        raise FileNotFoundError(CACHE)
    FINAL.mkdir(exist_ok=True)
    panel = load_daily_panel().set_index("report_date", drop=False)
    frames, inputs, catalog, manifest = load_inputs(panel)
    logs = {s: np.log(np.stack([inputs[s][m] for m in em.MODELS], axis=1)) for s in FILES}
    truths = {s: frames[s][TRUTH].to_numpy() for s in SCHEMES}
    complete = {s: np.arange(len(frames[s])) for s in SCHEMES}
    engine = Evaluation(frames, logs, truths)
    outer, lineage = {}, {}
    for s in SCHEMES:
        outer[s], lineage[s] = engine.crossfit(s, complete[s])
    full = engine.fit("cv5", complete["cv5"])
    deployment = full.predict(logs["sep"])
    winner, decision = engine.select(complete, use_deployment=True)
    # Load M0 directly with an identical key/truth check, preserving the archival OOF.
    for s, file in FILES.items():
        df = pd.read_csv(EXPS/"final_ensemble"/file, parse_dates=["report_date"])
        pd.testing.assert_frame_equal(df[frames[s].columns], frames[s], check_dtype=False, check_exact=True)
        (outer[s] if s in SCHEMES else deployment)[em.SAVED] = df[PREDICTIONS].to_numpy()
    oldmeta = json.loads((EXPS/"final_ensemble/summary.json").read_bytes())
    assert oldmeta["extra_meta"]["champion"] == "ens_2_trimmed_geom_pool"
    np.testing.assert_allclose(deployment[em.SAVED], deployment[em.STRICT], rtol=0, atol=1e-4)
    np.testing.assert_allclose(outer["cv5"][em.SAVED], outer["cv5"][em.STRICT], rtol=0, atol=1e-4)
    breadth = full.breadth()
    breadth[em.SAVED] = breadth[em.STRICT]
    rows = []
    for n in (em.SAVED, *em.NAMES):
        oofs = [with_preds(frames[s], outer[s][n]) for s in SCHEMES]
        summary = summarize(n, *oofs, None)
        rows.append(comparison_row(n, summary, deployment[n], breadth[n]))
        if n == winner:
            for s, df in zip(SCHEMES, oofs):
                df.to_csv(FINAL/FILES[s], index=False)
    compare = pd.DataFrame(rows)
    compare.to_csv(FINAL/"strategy_comparison.csv", index=False)
    print(compare[["strategy", "AvgComp", "cv5_total_score_lin", "cv10_total_score_lin",
                   "sep30_purchase_fen", "sep30_redeem_fen"]].to_string(index=False), flush=True)
    print("Selected", winner, flush=True)
    selection = selection_replay(engine, outer, complete, panel)
    single = max(catalog, key=lambda n: catalog[n]["cv5_mean"]["total_score_lin"])
    best_single_avg = max(catalog, key=lambda n: np.mean([catalog[n][s+"_mean"]["total_score_composite"]
                                                         for s in SCHEMES]))
    paired_statistics(frames, outer, inputs, winner, (single, best_single_avg))
    # Use each unique CV5 day once. Stack paired signed log residuals over P/R.
    residuals = {g: (logs["cv5"][:, [em.MODELS.index(n) for n in fam]].mean(axis=1)
                     - np.log(truths["cv5"])).ravel() for g, fam in em.PARADIGMS_W35.items()}
    pd.DataFrame(residuals).corr().to_csv(FINAL/"paradigm_correlations.csv", index_label="paradigm")
    gpu = Evaluation(frames, logs, truths, gpu=True)
    ablation = {}
    for s in SCHEMES:
        extra, _ = gpu.crossfit(s, complete[s])
        a = engine.score(s, complete[s], outer[s])
        b = gpu.score(s, complete[s], extra)
        ablation[s] = {n: dict(eight=a[n], with_micro=b[n], delta=b[n]-a[n]) for n in em.NAMES}
    delta = {n: np.mean([ablation[s][n]["delta"] for s in SCHEMES]) for n in em.NAMES}
    write_json(FINAL/"gpu_micro_ablation.json", dict(reference="Same folds, rule and K; all-family rules include P9",
               candidate=em.GPU, schemes=ablation, AvgComp_delta=delta, champion=winner))
    # Counterfactual fixed by model lineage; report it separately from the selected forecast.
    alt = logs["sep"].copy()
    mask = panel.loc[frames["sep"].report_date, "is_pre_long_holiday_1"].to_numpy()
    swaps = {fam[1]: fam[0] for g, fam in em.PARADIGMS_W35.items() if g[:2] in {"P3", "P5", "P6", "P7"}}
    for old, new in swaps.items():
        alt[mask, em.MODELS.index(old)] = alt[mask, em.MODELS.index(new)]
    counter = full.predict(alt)
    replacements = {n: dict(unmodified_fen=deployment[n][-1].tolist(),
                            substituted_fen=counter[n][-1].tolist()) for n in em.NAMES}
    september(panel, frames, logs, deployment, winner)
    test = with_preds(frames["sep"], deployment[winner])
    test.to_csv(FINAL/FILES["sep"], index=False)
    write_json(FINAL/"fold_members.json", {s: {f: engine.fit(s, tr).trace()
               for f, tr, _ in em.splits(frames[s], complete[s])} for s in SCHEMES})
    meta = dict(champion=winner, source_models=78, base_pool=em.PARADIGMS_W35, best_single=single,
                best_single_AvgComp=best_single_avg, deployment_training="full CV5",
                decision=decision, deployment_members=full.trace(), deployment_breadth=breadth,
                outer_purges=lineage, training_only_selection={s: selection[s]["outer_composite"] for s in SCHEMES})
    summary = summarize(FINAL.name, *(with_preds(frames[s], outer[s][winner]) for s in SCHEMES), meta)
    write_json(FINAL/"summary.json", summary)
    board = build_leaderboard()
    board.to_csv(EXPS/"leaderboard.csv", index=False)
    rank = int(board.index[board.model_id.eq(FINAL.name)][0])+1
    write_and_validate_submission(test)
    for directory, record in manifest.items():
        for filename, checksum in record.items():
            if filename != "model_id" and digest((EXPS/directory/filename).read_bytes()) != checksum:
                raise RuntimeError(f"Base input changed: {directory}/{filename}")
    write_json(FINAL/"verification.json", dict(champion=winner, leaderboard_rank=rank, leaderboard_size=len(board),
               source_hashes_rechecked=4*len(manifest), gpu_AvgComp_delta=delta[winner],
               gpu_composite_deltas={s: ablation[s][winner]["delta"] for s in SCHEMES},
               strict_vs_saved_w15_max_abs_fen={s: float(abs(outer[s][em.STRICT]-outer[s][em.SAVED]).max())
                                                for s in SCHEMES},
               holiday_swaps=swaps, substitution_dates=frames["sep"].report_date[mask].dt.strftime("%Y-%m-%d").tolist(),
               individual_sep30_fen={n: inputs["sep"][n][-1].tolist() for n in [*swaps, *swaps.values()]},
               holiday_counterfactual=replacements, holiday_override_applied=False))
    print(f"Rank {rank}/{len(board)}. Outer selector: {meta['training_only_selection']}", flush=True)


if __name__ == "__main__":
    main()
