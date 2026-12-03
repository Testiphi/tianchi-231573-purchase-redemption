"""W19 log-space estimators. Fits receive only training predictions and labels."""

from dataclasses import dataclass

import numpy as np

from . import ensemble_phase3 as w15
from .metrics import CURVES, WEIGHTS


PARADIGMS_W35 = {
    "P1_EB_Periodic": ["w35_a1_eb_half_fb_500k", "w3_a1_eb_fastdow_500k",
                       "w2_a1_whale_eb_periodic", "w25_a_unified_eb_500k", "w2_a3_user_yield_eb"],
    "P2_Components": ["w35_b1_comp_segqend_500k", "w25_b_comp_segqend_simshare", "w2_b1_comp_eb_simshare"],
    "P3_Stat_TS": ["w35_c1_sarimax_prelong_champ", "w25_c_sarimax_segqend_500k",
                   "w3_c1_sarimax_fastdow_asymq", "w2_c2_kalman_ucm_qend_yield"],
    "P4_GBDT": ["w35_d3_xgb_segqend_500k", "w35_d1_lgbm_segqend_500k", "w35_d2_catboost_segqend_500k",
                "w2_d1_lgbm_resid_l1", "w2_d4_catboost_comp_simshare"],
    "P5_Spline_GAM": ["w35_e1_gam_prelong_champ", "w25_e_gam_segqend_500k", "w2_e1_spline_gam_qend_whale"],
    "P6_Tier_BottomUp": ["w35_f2_tier_prelong_champ", "w25_f2_tier_segqend_whale", "w3_f2_tier_fastdow_asymq"],
    "P7_City_BottomUp": ["w35_f1_city_prelong_champ", "w25_f1_city_segqend_whale", "w3_f1_city_fastdow_asymq"],
    "P8_Direct_Metric": ["w25_g1_metric_segqend_500k", "w2_g3_metric_end2end_comp"],
}
GPU = "gpu_u1_user_horizon_xgb_cuda"
SAVED = "M0_w15_champion"
STRICT = "M0_w15_whole_fold_refit"
M1 = "M1_hier8_zero_param_median"
M2 = "M2_hier8_zero_param_trim20_med"
M3 = "M3_lofo_cap2fam_joint_k12"
M4 = "M4_lofo_cap2fam_decoupled_k12"
M5 = "M5_lofo_hier8_decoupled_top2_p6"
M6 = "M6_lofo_hier8_decoupled_top2_all8"
M7 = "M7_meta_consensus_m4_m5_m6"
PAIR = "M7_meta_consensus_m4_m5"
TRIM = {M3: M3+"_trim20_med", M4: M4+"_trim20_med", M5: M5+"_trim1_med", M6: M6+"_trim20_med"}
NAMES = (STRICT, M1, M2, M3, TRIM[M3], M4, TRIM[M4], M5, TRIM[M5], M6, TRIM[M6], PAIR, M7)
MODELS = tuple(dict.fromkeys([m for fam in PARADIGMS_W35.values() for m in fam] + [GPU, *w15.MODELS]))
RULE = ("Take strategies within 0.15 points of the highest AvgComp. Prefer an unmodified full-CV5 "
        "September 30 forecast in both prescribed bands. Remove strategies dominated on both CV composites "
        "within the retained set. Prefer higher effective family count, then smaller worst-scheme regret, "
        "then higher AvgComp, then lexical ID. Effective count is the inverse sum of squared family "
        "nomination shares, averaged over targets; it describes inputs before daily order statistics.")


def daily_target_score(pred, truth):
    error = abs(pred / truth - 1)
    return 30 * sum(curve(error) for curve in CURVES.values()) / len(CURVES)


def fold_masses(labels):
    _, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1 / (len(counts) * counts[inv])


def keep_disjoint(frame, indices, held_dates):
    sub = frame.iloc[indices]
    blocked = sub.loc[sub.report_date.isin(held_dates), "fold"].unique()
    return indices[~sub.fold.isin(blocked).to_numpy()]


def splits(frame, indices):
    sub = frame.iloc[indices]
    for fold in sub.fold.unique():
        val = indices[sub.fold.eq(fold).to_numpy()]
        train = keep_disjoint(frame, indices, frame.report_date.iloc[val])
        if not len(train):
            raise ValueError(f"No disjoint training origins for {fold}")
        yield fold, train, val


def robust_logs(x, trim):
    median = np.median(x, axis=1)
    if not trim:
        return median
    k = x.shape[1] // 5
    central = np.sort(x, axis=1)[:, k:x.shape[1]-k]
    return (median + central.mean(axis=1)) / 2


@dataclass
class Fit:
    families: list
    groups: dict   # strategy -> target -> groups of model indices; one group per vote
    legacy: list

    def predict(self, logs):
        result = {STRICT: w15.robust(logs, self.legacy, .5)}
        log_preds = {}
        for name, targets in self.groups.items():
            votes = [np.column_stack([logs[:, ids, t].mean(axis=1) for ids in groups])
                     for t, groups in enumerate(targets)]
            log_preds[name] = np.column_stack([robust_logs(v, False) for v in votes])
            trimmed = M2 if name == M1 else TRIM[name]
            log_preds[trimmed] = np.column_stack([robust_logs(v, True) for v in votes])
        log_preds[PAIR] = (log_preds[M4] + log_preds[M5]) / 2
        log_preds[M7] = (log_preds[M4] + log_preds[M5] + log_preds[M6]) / 3
        return {**result, **{k: np.exp(v) for k, v in log_preds.items()}}

    def breadth(self):
        # Nomination mass, before the day-specific median/trim reweights the votes.
        memberships = {i: j for j, fam in enumerate(self.families) for i in fam}
        shares = {}
        for name, targets in self.groups.items():
            rows = np.zeros((2, len(self.families)))
            for t, groups in enumerate(targets):
                for group in groups:
                    for i in group:
                        rows[t, memberships[i]] += 1 / (len(groups) * len(group))
            shares[name] = shares[M2 if name == M1 else TRIM[name]] = rows
        shares[PAIR] = (shares[M4]+shares[M5])/2
        shares[M7] = (shares[M4]+shares[M5]+shares[M6])/3
        legacy_counts = np.unique([w15.GROUP[MODELS[i]] for i in self.legacy], return_counts=True)[1]
        result = {k: float(np.mean(1 / np.sum(v*v, axis=1))) for k, v in shares.items()}
        result[STRICT] = float(1 / np.sum((legacy_counts / 10)**2))
        return result

    def trace(self):
        return {name: [[[MODELS[i] for i in group] for group in groups] for groups in targets]
                for name, targets in self.groups.items()} | {STRICT: [MODELS[i] for i in self.legacy]}


def fit(logs, truth, labels, gpu=False):
    families = [[MODELS.index(m) for m in members] for members in PARADIGMS_W35.values()]
    if gpu:
        families.append([MODELS.index(GPU)])
    mass = fold_masses(labels)
    def scores(x):
        return np.einsum("n,nmt->mt", mass, daily_target_score(np.exp(x), truth[:, None, :]))

    member = scores(logs)
    def capped(values):
        # Rank stably within family, then globally rank the surviving two per family.
        eligible = [i for fam in families for i in sorted(fam, key=lambda i: -values[i])[:2]]
        return [[i] for i in sorted(eligible, key=lambda i: -values[i])[:12]]

    joint = capped(member @ WEIGHTS)
    groups = {M1: [families, families], M3: [joint, joint],
              M4: [capped(member[:, t]) for t in range(2)], M5: [], M6: []}
    for t in range(2):
        pairs = [sorted(fam, key=lambda i: -member[i, t])[:2] for fam in families]
        design = np.column_stack([logs[:, pair, t].mean(axis=1) for pair in pairs])
        family_score = mass @ daily_target_score(np.exp(design), truth[:, [t]])
        groups[M5].append([pairs[i] for i in np.argsort(-family_score, kind="stable")[:6]])
        groups[M6].append(pairs)
    # W15's actual trained rule ranks secondary candidates on a four-curve utility
    # pooled over training rows. Preserve its eight anchors and its original tie order.
    old = [MODELS.index(m) for m in w15.MODELS]
    secondary = w15.utility(np.exp(logs[:, old[8:], :] - np.log(truth[:, None, :]))).mean(axis=0) @ WEIGHTS
    chosen = [old[i+8] for i in np.argsort(-secondary, kind="stable")[:2]]
    return Fit(families, groups, old[:8]+chosen)


def choose(scores, deployment, breadth):
    avg = {n: np.mean(scores[n]) for n in NAMES}
    near = [n for n in NAMES if avg[n] >= max(avg.values()) - .15]
    physical = [] if deployment is None else [
        n for n in near if 200e6 <= deployment[n][-1, 0] <= 225e6
        and 260e6 <= deployment[n][-1, 1] <= 300e6]
    pool = physical or near
    front = [n for n in pool if not any(all(np.array(scores[m]) >= scores[n])
             and any(np.array(scores[m]) > scores[n]) for m in pool)]
    ideal = np.max([scores[n] for n in pool], axis=0)
    winner = min(front, key=lambda n: (-round(breadth[n], 12), max(ideal-scores[n]), -avg[n], n))
    return winner, dict(near=near, within_physical_band=physical, pareto=front,
                        deployment_inputs_used=deployment is not None,
                        highest_avg=max(avg, key=avg.get), rule=RULE)
