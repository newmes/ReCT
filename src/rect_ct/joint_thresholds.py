"""Five-finding flags, joint threshold variant (rule written before the evaluation set is scored with it).
Same scores as flag_fusion (per finding the variant chosen there by calibration F1). Difference: the four thresholds are chosen
together to maximise the MICRO F1 over the four findings on the calibration CTs that have segmentation features (coordinate ascent
from the per-finding optimum, until no threshold changes). Reason: the reported metric is micro F1; a per-finding optimum lets a
rare, low-precision finding add many false positives. the evaluation set is scored once; halves printed for comparison with flag_fusion.
Usage: python -m rect_ct.joint_thresholds"""

import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rect_ct.flag_fusion import R, K4, mean2, feats, best_t


def main():
    cv, cs, cy, cl = mean2("cal")
    vv, vs, vy, _ = mean2("val")
    SP = json.load(open(R / "dev648_val_test_split.json"))
    H = {"all": SP["validation"] + SP["test"], "val": SP["validation"], "test": SP["test"]}
    C = {}
    D = {}
    Y = {}
    T = {}
    for f, t in K4.items():
        j = cl.index(f)
        cf = feats("cal", cv, t)
        vf = feats("val", vv, t)
        ic = [i for i, x in enumerate(cf) if x is not None]
        y = cy[ic, j]
        Xn = cs[ic, j]
        Xf = np.c_[Xn, np.array([cf[i] for i in ic])]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        sf = cross_val_predict(
            m, Xf, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function"
        )
        fn, tn = best_t(y, Xn)
        ff, tf = best_t(y, sf)
        m.fit(Xf, y)
        if ff > fn:
            C[f] = sf
            D[f] = m.decision_function(np.c_[vs[:, j], np.array(vf)])
            T[f] = tf
        else:
            C[f] = Xn
            D[f] = vs[:, j]
            T[f] = tn
        Y[f] = y
    micro = (
        lambda T: 2
        * sum(((C[f] >= T[f]) & Y[f]).sum() for f in K4)
        / sum((C[f] >= T[f]).sum() + Y[f].sum() for f in K4)
    )
    T0 = dict(T)
    print("calibration micro F1 at per-finding thresholds", round(micro(T), 4))
    for _ in range(20):
        ch = False
        for f in K4:
            b = (micro(T), T[f])
            for t in np.unique(C[f]):
                x = micro({**T, f: float(t)})
                if x > b[0] + 1e-12:
                    b = (x, float(t))
            if b[1] != T[f]:
                T[f] = b[1]
                ch = True
        if not ch:
            break
    print(
        "calibration micro F1 at joint thresholds",
        round(micro(T), 4),
        {f[:9]: (round(T0[f], 3), round(T[f], 3)) for f in K4},
    )
    res = {}
    for nm, TT in (("per_finding", T0), ("joint", T)):
        P = {f: D[f] >= TT[f] for f in K4}
        res[nm] = {}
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
                per[f] = round(2 * a / max(p.sum() + y.sum(), 1), 3)
            res[nm][h] = dict(P=tp / max(pp, 1), R=tp / yy, F1=2 * tp / (pp + yy), per=per)
            print(nm, h, {k: round(x, 3) for k, x in res[nm][h].items() if k != "per"}, per)
        if nm == "joint":
            json.dump(
                {v: [f for f in K4 if P[f][i]] for i, v in enumerate(vv)},
                open(R / "slice_clf/ft448_ens/dev648_flags_aica4_joint.json", "w"),
            )
    json.dump(
        dict(design=__doc__, thresholds=dict(per_finding=T0, joint=T), **res),
        open(R / "halves/aica5_joint.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    main()
