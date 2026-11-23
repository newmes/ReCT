"""Five-finding group (project decision 2026-11-22): classifier-consistency correction of generated reports extended to Consolidation and
Lung nodule (same rule as report_postprocess.edit: a flagged finding that the Findings section does not state is written in, and
sentences denying it are removed). Flags: slice_clf/ft448_ens/dev648_flags_six_aica5.json (thresholds from calibration CTs).
Wording of the two new sentences is fixed here before scoring. Scores: RadBERT labeler on the text against CT-RATE labels, for the
four of the five findings that have a label (GGO has none), all / validation / test halves; text metrics in the normalised convention.
Usage: python -m rect_ct.report_correction_five <source jsonl with generated_before> <name>"""

from rect_ct.paths import WORK
import json, re, sys
import numpy as np
from pathlib import Path
from rect_ct import report_correction as rp
from rect_ct.decode_sweep import text_scores

R = Path(WORK)
K4 = ["Pericardial effusion", "Pleural effusion", "Consolidation", "Lung nodule"]
rp.F = rp.F + ["Consolidation", "Lung nodule"]
rp.MENTION.update({"Consolidation": r"consolidat", "Lung nodule": r"nodul"})
rp.TOPIC.update({"Consolidation": r"consolidat", "Lung nodule": r"nodul"})
rp.FIND.update(
    {
        "Consolidation": "Consolidation is observed in the lung parenchyma.",
        "Lung nodule": "Nodules are observed in the lung parenchyma.",
    }
)
rp.IMP.update({"Consolidation": "Consolidation in the lung parenchyma.", "Lung nodule": "Pulmonary nodules."})
rp.DENY.update({"Consolidation": [], "Lung nodule": []})


def main(src, name):
    rows = [json.loads(l) for l in open(src)]
    flags = json.load(open(R / "slice_clf/ft448_ens/dev648_flags_six_aica5.json"))
    lab, _ = rp.labeler()
    a = np.load(R / "slice_clf/ft448/val_scores_all18.npz")
    cl = list(a["classes"])
    Y = {v: a["labels"][i] > 0 for i, v in enumerate(a["volumes"])}
    norm = lambda t: " ".join(re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", t.lower()))
    ref = {
        r["volume"]: norm(r["answer"])
        for r in json.load(open(R / "target_sft_v2/reports.json"))
        if r["split"] == "val"
    }
    SP = json.load(open(R / "dev648_val_test_split.json"))
    H = {"all": SP["validation"] + SP["test"], "val": SP["validation"], "test": SP["test"]}
    before = {r["volume"]: r.get("generated_before", r["generated"]) for r in rows}
    post = {}
    ins = {}
    for v, t in before.items():
        post[v], ins[v] = rp.edit(t, flags[v])
    res = dict(
        design=__doc__,
        source=str(src),
        reports_edited=sum(bool(x) for x in ins.values()),
        inserted={f: sum(f in x for x in ins.values()) for f in rp.F},
    )
    lab.ensure(list(before.values()) + list(post.values()))
    for st, g in (("before", before), ("after", post)):
        P = {v: lab.get(g[v])["labels"] for v in g}
        res[st] = {}
        for h, V in H.items():
            tp = pp = yy = 0
            per = {}
            anyp = []
            anyy = []
            for f in K4:
                p = np.array([bool(P[v][lab.labels.index(f)]) for v in V])
                y = np.array([Y[v][cl.index(f)] for v in V])
                tp += (p & y).sum()
                pp += p.sum()
                yy += y.sum()
                per[f] = float(2 * (p & y).sum() / max(p.sum() + y.sum(), 1))
                anyp.append(p)
                anyy.append(y)
            ap = np.any(anyp, 0)
            ay = np.any(anyy, 0)
            t = text_scores({v: ref[v] for v in V}, {v: norm(g[v]) for v in V})
            res[st][h] = dict(
                P=float(tp / max(pp, 1)),
                R=float(tp / yy),
                F1=float(2 * tp / (pp + yy)),
                ct_F1=float(2 * (ap & ay).sum() / (ap.sum() + ay.sum())),
                per=per,
                BLEU_1=t["BLEU_1"],
                BLEU_4=t["BLEU_4"],
                ROUGE_L=t["ROUGE_L"],
                length_ratio=t["length_ratio"],
            )
            print(
                name,
                st,
                h,
                {k: round(x, 3) for k, x in res[st][h].items() if k != "per"},
                {f[:8]: round(x, 3) for f, x in per.items()},
                flush=True,
            )
    (R / "report_postprocess" / f"{name}_post5.jsonl").write_text(
        "".join(
            json.dumps(
                dict(volume=v, generated=post[v], generated_before=before[v], inserted=ins[v], flags=flags[v])
            )
            + "\n"
            for v in post
        )
    )
    json.dump(res, open(R / f"halves/report_aica5_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
