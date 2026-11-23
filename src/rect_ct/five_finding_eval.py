"""Five-finding flags and report correction with the classifier that has a ground-glass output (2026-11-23).
Rules below were written before dev648 was scored with them.

Scores    : slice_clf runs ft448_g19 and ft448_g19_s18 (19 outputs, mean of the two runs) = source 'g19'.
            Source 'all4' = for the four findings with a CT-RATE label, the mean of four runs (ft448, ft448_s18 and the two g19 runs);
            ground-glass opacity (GGO) always comes from the two g19 runs.
Flags     : per finding the variant 'new' (classifier logit) or 'fused' (logistic regression on [logit, 4 segmentation features],
            5-fold cross-validated on the calibration CTs that have features) is chosen by calibration F1, as in slice_fuse5.
            Thresholds 'per' = calibration F1 maximum of each finding; 'joint' = coordinate ascent on the calibration micro F1 over
            the five findings, as in slice_fuse5_joint.
Selection : of the four combinations (source x threshold) the one with the highest VALIDATION-half micro F1 of the flags over the
            five findings is used. The test half takes no part in the selection; the other combinations are printed for the record.
Reports   : report_postprocess.edit with the selected flags on the reports that were already generated (no regeneration).
            Findings edited: the five findings and Cardiomegaly (its flag is kept from dev648_flags_six_aica5.json; it is not one of
            the five). The GGO sentence is the ground-glass sentence report_postprocess already had. The 'Lung opacity' flag is not used.
Score     : RadBERT labeler on the text against CT-RATE labels for four findings; for GGO the text rule (a sentence mentions ground
            glass without a negation word) on the generated report against the same rule on the reference report. Micro F1 over five.
Usage     : python -m rect_ct.five_finding_eval score <jsonl> <name>   (scores an existing corrected-report file, no new flags)
            python -m rect_ct.five_finding_eval run"""

from rect_ct.paths import CT_RATE
import csv, json, re, sys
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from rect_ct.flag_fusion import R, feats, best_t

G = "Ground-glass opacity"
K5 = {
    "Pericardial effusion": "pericardial_effusion",
    "Pleural effusion": "pleural_effusion",
    "Consolidation": "consolidation",
    G: "ground_glass_opacity",
    "Lung nodule": "lung_nodule",
}
NEG = r"\b(no|not|without|absent|normal|natural)\b"


def ggo_rule(t):
    return any(
        re.search(r"ground[- ]?glass", x, re.I) and not re.search(NEG, x, re.I)
        for x in re.split(r"(?<=[.;])\s+", t.replace("\n", " "))
    )


def ggo_truth():
    return {
        r["VolumeName"]: ggo_rule((r.get("Findings_EN") or "") + " " + (r.get("Impressions_EN") or ""))
        for r in csv.DictReader(open((CT_RATE + "/radiology_text_reports/validation_reports.csv")))
    }


def halves():
    SP = json.load(open(R / "dev648_val_test_split.json"))
    return {"all": SP["validation"] + SP["test"], "val": SP["validation"], "test": SP["test"]}


def setup_edit():
    from rect_ct import report_correction as rp
    from rect_ct import (
        report_correction_five as report_post5,
    )  # noqa: F401  (adds the Consolidation and Lung nodule entries to report_postprocess)

    rp.F = ["Cardiomegaly", "Pericardial effusion", "Pleural effusion", "Consolidation", G, "Lung nodule"]
    rp.MENTION[G] = r"ground[- ]?glass"
    rp.TOPIC[G] = r"ground[- ]?glass"
    rp.FIND[G] = rp.FIND["Lung opacity"]
    rp.IMP[G] = rp.IMP["Lung opacity"]
    rp.DENY[G] = []
    return rp


def score_texts(texts, rp=None, lab=None):
    """texts: {volume: report}. Returns per half P, R, micro F1 over five findings, per-finding F1 and text metrics."""
    from rect_ct.decode_sweep import text_scores

    rp = rp or setup_edit()
    if lab is None:
        lab, _ = rp.labeler()
    a = np.load(R / "slice_clf/ft448/val_scores_all18.npz")
    cl = list(a["classes"])
    Y = {v: a["labels"][i] > 0 for i, v in enumerate(a["volumes"])}
    gt = ggo_truth()
    norm = lambda t: " ".join(re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", t.lower()))
    ref = {
        r["volume"]: norm(r["answer"])
        for r in json.load(open(R / "target_sft_v2/reports.json"))
        if r["split"] == "val"
    }
    lab.ensure(list(texts.values()))
    L = {v: lab.get(texts[v])["labels"] for v in texts}
    out = {}
    for h, V in halves().items():
        tp = pp = yy = 0
        per = {}
        for f in K5:
            if f == G:
                p = np.array([ggo_rule(texts[v]) for v in V])
                y = np.array([gt[v] for v in V])
            else:
                p = np.array([bool(L[v][lab.labels.index(f)]) for v in V])
                y = np.array([Y[v][cl.index(f)] for v in V])
            a_ = int((p & y).sum())
            tp += a_
            pp += int(p.sum())
            yy += int(y.sum())
            per[f] = dict(
                P=float(a_ / max(p.sum(), 1)),
                R=float(a_ / max(y.sum(), 1)),
                F1=float(2 * a_ / max(p.sum() + y.sum(), 1)),
                positives=int(y.sum()),
            )
        t = text_scores({v: ref[v] for v in V}, {v: norm(texts[v]) for v in V})
        out[h] = dict(
            P=tp / max(pp, 1),
            R=tp / yy,
            F1=2 * tp / (pp + yy),
            per=per,
            BLEU_4=t["BLEU_4"],
            ROUGE_L=t["ROUGE_L"],
        )
    return out


def show(name, res):
    for h in ("val", "test", "all"):
        print(
            name,
            h,
            {k: round(res[h][k], 3) for k in ("P", "R", "F1", "BLEU_4", "ROUGE_L")},
            {f[:9]: round(d["F1"], 3) for f, d in res[h]["per"].items()},
            flush=True,
        )


def load(run, k, n):
    a = np.load(R / f"slice_clf/{run}/{k}_scores_all{n}.npz")
    return list(a["volumes"]), a["scores"], a["labels"] > 0, list(a["classes"])


def sources(k):
    v, s1, y, c19 = load("ft448_g19", k, 19)
    v2, s2, _, _ = load("ft448_g19_s18", k, 19)
    assert v == v2
    g = (s1 + s2) / 2
    w, o1, _, c18 = load("ft448", k, 18)
    w2, o2, _, _ = load("ft448_s18", k, 18)
    assert w == w2 == v, "volume order differs between runs"
    a4 = g.copy()
    for f in K5:
        if f != G:
            a4[:, c19.index(f)] = (
                s1[:, c19.index(f)] + s2[:, c19.index(f)] + o1[:, c18.index(f)] + o2[:, c18.index(f)]
            ) / 4
    return v, {"g19": g, "all4": a4}, y, c19


def flags():
    cv, CS, cy, cl = sources("cal")
    vv, VS, vy, _ = sources("val")
    H = halves()
    res = {}
    P = {}
    for src in ("g19", "all4"):
        cs = CS[src]
        vs = VS[src]
        C = {}
        D = {}
        Y = {}
        T = {}
        info = {}
        for f, t in K5.items():
            j = cl.index(f)
            cf = feats("cal", cv, t)
            vf = feats("val", vv, t)
            ic = [i for i, x in enumerate(cf) if x is not None]
            assert all(x is not None for x in vf)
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
            use = "fused" if ff > fn else "new"
            if use == "fused":
                C[f] = sf
                D[f] = m.decision_function(np.c_[vs[:, j], np.array(vf)])
                T[f] = tf
            else:
                C[f] = Xn
                D[f] = vs[:, j]
                T[f] = tn
            Y[f] = y
            info[f] = dict(
                chosen=use,
                n_cal=len(ic),
                cal_positives=int(y.sum()),
                cal_F1_new=fn,
                cal_F1_fused_cv=ff,
                cal_auroc=float(roc_auc_score(y, C[f])),
                dev_auroc=float(roc_auc_score(vy[:, j], D[f])),
            )
        micro = (
            lambda T_: 2
            * sum(((C[f] >= T_[f]) & Y[f]).sum() for f in K5)
            / sum((C[f] >= T_[f]).sum() + Y[f].sum() for f in K5)
        )
        TJ = dict(T)
        for _ in range(20):
            ch = False
            for f in K5:
                b = (micro(TJ), TJ[f])
                for t in np.unique(C[f]):
                    x = micro({**TJ, f: float(t)})
                    if x > b[0] + 1e-12:
                        b = (x, float(t))
                if b[1] != TJ[f]:
                    TJ[f] = b[1]
                    ch = True
            if not ch:
                break
        for thr, TT in (("per", T), ("joint", TJ)):
            p = {f: D[f] >= TT[f] for f in K5}
            P[(src, thr)] = p
            r = dict(
                cal_micro_F1=float(micro(TT)),
                thresholds={f: float(x) for f, x in TT.items()},
                per_finding=info,
            )
            for h, V in H.items():
                ix = [vv.index(v) for v in V]
                tp = pp = yy = 0
                per = {}
                for f in K5:
                    q = p[f][ix]
                    y = vy[ix, cl.index(f)]
                    a = int((q & y).sum())
                    tp += a
                    pp += int(q.sum())
                    yy += int(y.sum())
                    per[f] = float(2 * a / max(q.sum() + y.sum(), 1))
                r[h] = dict(P=tp / max(pp, 1), R=tp / yy, F1=2 * tp / (pp + yy), per=per)
            res[f"{src}/{thr}"] = r
            print(
                "flags",
                src,
                thr,
                "cal",
                round(r["cal_micro_F1"], 3),
                "val",
                round(r["val"]["F1"], 3),
                "| test (not used for selection)",
                round(r["test"]["F1"], 3),
                {f[:9]: round(x, 3) for f, x in r["test"]["per"].items()},
                flush=True,
            )
    best = max(res, key=lambda k: res[k]["val"]["F1"])
    src, thr = best.split("/")
    print("selected on the validation half:", best, flush=True)
    for f, d in res[best]["per_finding"].items():
        print("  %-22s" % f, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in d.items()})
    return vv, P[(src, thr)], dict(selected=best, combinations=res)


def run():
    vv, P, fres = flags()
    six = json.load(open(R / "slice_clf/ft448_ens/dev648_flags_six_aica5.json"))
    fl = {
        v: [f for f in K5 if P[f][i]] + (["Cardiomegaly"] if "Cardiomegaly" in six[v] else [])
        for i, v in enumerate(vv)
    }
    (R / "slice_clf/ft448_g19_ens").mkdir(exist_ok=True)
    json.dump(fl, open(R / "slice_clf/ft448_g19_ens/dev648_flags_five.json", "w"))
    rp = setup_edit()
    lab, _ = rp.labeler()
    rows = [json.loads(l) for l in open(R / "report_postprocess/ctx_v2_post5.jsonl")]
    before = {r["volume"]: r["generated_before"] for r in rows}
    prev = {r["volume"]: r["generated"] for r in rows}
    post = {}
    ins = {}
    for v, t in before.items():
        post[v], ins[v] = rp.edit(t, fl[v])
    out = dict(
        design=__doc__,
        flags=fres,
        inserted={f: sum(f in x for x in ins.values()) for f in rp.F},
        uncorrected=score_texts(before, rp, lab),
        previous_correction=score_texts(prev, rp, lab),
        new_correction=score_texts(post, rp, lab),
    )
    for k in ("uncorrected", "previous_correction", "new_correction"):
        show(k, out[k])
    (R / "report_postprocess/ctx_g19_post5.jsonl").write_text(
        "".join(
            json.dumps(
                dict(volume=v, generated=post[v], generated_before=before[v], inserted=ins[v], flags=fl[v])
            )
            + "\n"
            for v in post
        )
    )
    json.dump(out, open(R / "halves/report_five_g19.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        r = score_texts({json.loads(l)["volume"]: json.loads(l)["generated"] for l in open(sys.argv[2])})
        show(sys.argv[3], r)
        json.dump(r, open(R / f"halves/report_five_{sys.argv[3]}.json", "w"), indent=1)
    else:
        run()
