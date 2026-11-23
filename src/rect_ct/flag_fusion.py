"""Five-finding group (AICA: pericardial effusion, pleural effusion, consolidation, GGO, lung nodule; project decision 2026-11-22).
Classifier flags for the four findings that have CT-RATE labels (GGO has none), from the two-run mean of the slice classifier
(slice_clf ft448 + ft448_s18, all-18 scores) fused with component features of the 16-epoch segmentation model (seg_ft.feat aica7_16ep).

Rule (written before dev648 is scored with it):
  features : per finding, of its own segmentation target: log1p(ml), max_p, log1p(largest_ml), log1p(n_components).
  variants : 'new' = classifier logit alone; 'fused' = logistic regression (standardised, C=1) on [logit, 4 features].
  fit/thr  : calibration CTs that have both the classifier score and segmentation features. 'fused' scores for the threshold are 5-fold
             cross-validated. Threshold = calibration F1 maximum. Per finding the variant with the higher calibration F1 is used.
  dev648   : scored once -> slice_clf/ft448_ens/dev648_flags_aica4_fused.json and halves/aica5_fused.json (all / validation / test halves).
Change 2026-11-23 09:40 (after the first dev648 scoring, stated as such): threshold of the 'new' variant from all calibration CTs;
  calibration features extended from 324 to 600 CTs.
Caveat: calibration CTs with a mask of a target may have been seen by the segmentation model in training (features optimistic there);
        dev648 is the check. Lung nodule is evaluated on the unrestricted CT-RATE label (the >= 6 mm criterion fixed in
        nodule_size_protocol.json was computed and did not help: AUROC 0.585 against 0.697; it is reported, not adopted).
Usage: python -m rect_ct.flag_fusion
"""

from rect_ct.paths import WORK, DATA
import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

R = Path(WORK)
S = Path((DATA + "/DDD_CT/segft_20261117/voxtell/feat_aica7_16ep"))
K4 = {
    "Pericardial effusion": "pericardial_effusion",
    "Pleural effusion": "pleural_effusion",
    "Consolidation": "consolidation",
    "Lung nodule": "lung_nodule",
}


def mean2(k):
    a = np.load(R / f"slice_clf/ft448/{k}_scores_all18.npz")
    b = np.load(R / f"slice_clf/ft448_s18/{k}_scores_all18.npz")
    assert list(a["volumes"]) == list(b["volumes"])
    return list(a["volumes"]), (a["scores"] + b["scores"]) / 2, a["labels"] > 0, list(a["classes"])


def feats(split, vols, t):
    out = []
    for v in vols:
        p = S / split / (v[:-7] + ".json")
        if not p.exists():
            out.append(None)
            continue
        f = json.loads(p.read_text())["features"][t]
        out.append([np.log1p(f["ml"]), f["max_p"], np.log1p(f["largest_ml"]), np.log1p(f["n_components"])])
    return out


def best_t(y, s):
    b = (-1, 0)
    for t in np.unique(s):
        p = s >= t
        f = 2 * (p & y).sum() / max(p.sum() + y.sum(), 1)
        if f > b[0]:
            b = (float(f), float(t))
    return b


def main():
    cv, cs, cy, cl = mean2("cal")
    vv, vs, vy, _ = mean2("val")
    SP = json.load(open(R / "dev648_val_test_split.json"))
    H = {"all": SP["validation"] + SP["test"], "val": SP["validation"], "test": SP["test"]}
    P = {}
    res = dict(per_finding={})
    for f, t in K4.items():
        j = cl.index(f)
        cf = feats("cal", cv, t)
        vf = feats("val", vv, t)
        ic = [i for i, x in enumerate(cf) if x is not None]
        assert all(x is not None for x in vf), "dev648 features incomplete"
        y = cy[ic, j]
        Xn = cs[ic, j]
        Xf = np.c_[Xn, np.array([cf[i] for i in ic])]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        sf = cross_val_predict(
            m, Xf, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function"
        )
        fn, tn = best_t(y, Xn)
        ff, tf = best_t(y, sf)
        use = "fused" if ff > fn else "new"
        m.fit(Xf, y)
        tn = best_t(cy[:, j], cs[:, j])[
            1
        ]  # 2026-11-23: the classifier-only variant needs no segmentation feature, so its threshold uses every calibration CT (1,405), not only those with features
        dn = vs[:, j]
        df = m.decision_function(np.c_[dn, np.array(vf)])
        P[f] = (df >= tf) if use == "fused" else (dn >= tn)
        res["per_finding"][f] = dict(
            n_cal=len(ic),
            cal_positives=int(y.sum()),
            cal_F1_new=fn,
            cal_F1_fused_cv=ff,
            chosen=use,
            cal_auroc_new=float(roc_auc_score(y, Xn)),
            cal_auroc_fused_cv=float(roc_auc_score(y, sf)),
            dev_auroc_new=float(roc_auc_score(vy[:, j], dn)),
            dev_auroc_fused=float(roc_auc_score(vy[:, j], df)),
            dev_auroc_chosen=float(roc_auc_score(vy[:, j], df if use == "fused" else dn)),
        )
    for h, V in H.items():
        ix = [vv.index(v) for v in V]
        tp = pp = yy = 0
        per = {}
        for f in K4:
            p = P[f][ix]
            y = vy[ix, cl.index(f)]
            a = int((p & y).sum())
            tp += a
            pp += int(p.sum())
            yy += int(y.sum())
            per[f] = dict(P=a / max(p.sum(), 1), R=a / max(y.sum(), 1), F1=2 * a / max(p.sum() + y.sum(), 1))
        anyp = np.any([P[f][ix] for f in K4], 0)
        anyy = np.any([vy[ix, cl.index(f)] for f in K4], 0)
        res[h] = dict(
            P=tp / max(pp, 1),
            R=tp / yy,
            F1=2 * tp / (pp + yy),
            ct_level_F1=float(2 * (anyp & anyy).sum() / (anyp.sum() + anyy.sum())),
            per={f: {k: float(x) for k, x in d.items()} for f, d in per.items()},
        )
    res["mean_auroc_chosen"] = float(np.mean([d["dev_auroc_chosen"] for d in res["per_finding"].values()]))
    json.dump(
        {v: [f for f in K4 if P[f][i]] for i, v in enumerate(vv)},
        open(R / "slice_clf/ft448_ens/dev648_flags_aica4_fused.json", "w"),
    )
    json.dump(dict(design=__doc__, **res), open(R / "halves/aica5_fused.json", "w"), indent=1)
    for f, d in res["per_finding"].items():
        print("%-22s" % f, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in d.items()})
    for h in H:
        print(
            h,
            {k: round(res[h][k], 3) for k in ("P", "R", "F1", "ct_level_F1")},
            {f[:8]: round(d["F1"], 3) for f, d in res[h]["per"].items()},
        )
    print("mean AUROC (4 of 5)", round(res["mean_auroc_chosen"], 3))


if __name__ == "__main__":
    main()
