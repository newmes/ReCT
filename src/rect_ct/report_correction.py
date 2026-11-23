"""Classifier-consistency post-processing of generated reports (project decision 2026-11-17), DDD_CT four findings.

What  : after generation, for each of Cardiomegaly / Pericardial effusion / Pleural effusion / Lung opacity that the
        auxiliary classifier flagged (third fused classifier, the same flags given as the hint; model predictions, no
        labels, no reference text) but the report does not state, (1) the template sentence denying that finding is
        removed or rewritten, (2) one fixed sentence stating it is inserted in Findings, (3) one fixed sentence is added
        to Impression. Reports are never changed for unflagged findings. The inserted sentences carry no location, size
        or severity: they restate the classifier flag in report wording and are not image-derived descriptions.
Fixed : sentences and denial patterns were taken from TRAIN reports (most frequent wording) and checked on train-split
        generations (mode sanity: provider train labels used as stand-in flags only to verify that the RadBERT labeler
        reads the inserted sentence). Nothing is fitted on dev648; dev648 is processed once (mode apply).
Scope : this is a rule-based edit driven by the classifier, the same family as flag-conditioned text the project declined on
        2026-11-15; requested explicitly on 2026-11-17. Report it as 'generation + classifier post-processing', never
        as the generator's own score. Agreement with automatic labels only; not clinical accuracy.
modes : sanity | apply
"""

from rect_ct.paths import WORK
import csv, json, os, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(WORK)
OUT = ROOT / "report_postprocess"
F = ["Cardiomegaly", "Pericardial effusion", "Pleural effusion", "Lung opacity"]
MENTION = {
    "Cardiomegaly": r"cardiomegal|heart size[^.]*increas|cardiothoracic (index|ratio)[^.]*increas|CTO[^.]*increas",
    "Pericardial effusion": r"pericardial[^.]*(effusion|fluid)",
    "Pleural effusion": r"pleural[^.]*(effusion|fluid)",
    "Lung opacity": r"ground.?glass|opacit|density increase|infiltrat|consolidat",
}
NEGWORD = r"\b(no|not|without|absent|normal|natural)\b"
FIND = {
    "Cardiomegaly": "Heart size increased.",
    "Pericardial effusion": "Pericardial effusion is observed.",
    "Pleural effusion": "Pleural effusion is observed.",
    "Lung opacity": os.environ.get(
        "RP_OPACITY", "Ground glass density increases are observed in the lung parenchyma."
    ),
}
IMP = {
    "Cardiomegaly": "Cardiomegaly.",
    "Pericardial effusion": "Pericardial effusion.",
    "Pleural effusion": "Pleural effusion.",
    "Lung opacity": "Ground glass densities in the lung parenchyma.",
}
# denial templates (train wording): (pattern, replacement); replacement keeps the unrelated part of the sentence
DENY = {
    "Cardiomegaly": [
        (
            r"Mediastinal main vascular structures, heart contour, size are normal\.",
            "Mediastinal main vascular structures are normal.",
        ),
        (
            r"(Findings:\s*)?(CTO|The cardiothoracic index) is (normal|natural|within (the )?normal (range|limits))\.",
            "",
        ),
        (r"Heart (size|contour)[^.]*(normal|natural)\.", ""),
    ],
    "Pericardial effusion": [
        (r"Pericardial effusion-thickening was not (observed|detected)\.", ""),
        (r"Pericardial effusion was not (observed|detected)\.", ""),
        (r"No pleural or pericardial effusion was detected\.", "No pleural effusion was detected."),
        (r"There is no pleural or pericardial effusion\.", "There is no pleural effusion."),
        (r"Pericardial, pleural effusion was not detected\.", "Pleural effusion was not detected."),
    ],
    "Pleural effusion": [
        (r"Pleural effusion-thickening was not detected( in both hemithorax)?\.", ""),
        (r"No pleural effusion was detected\.", ""),
        (r"No pleural or pericardial effusion was detected\.", "Pericardial effusion was not detected."),
        (r"There is no pleural or pericardial effusion\.", "There is no pericardial effusion."),
        (r"Pericardial, pleural effusion was not detected\.", "Pericardial effusion was not detected."),
    ],
    "Lung opacity": [
        (
            r"Aeration of both lung parenchyma is normal and no nodular or infiltrative lesion is detected in the lung parenchyma\.",
            "",
        ),
        (
            r"(Apart from this, )?[Nn]o mass( lesion)?( or |-)(active )?infiltrati(ve lesion|on)( with distinguishable borders)? was detected in both lungs\.",
            "",
        ),
        (r"No active infiltration or mass lesion was detected in both lungs\.", ""),
        (r"No pneumonic infiltration or consolidation area was detected in the lung parenchyma\.", ""),
    ],
}
sents = lambda t: [s for s in re.split(r"(?<=[.;])\s+", t) if s.strip()]


TOPIC = {
    "Cardiomegaly": r"heart (contour|size)|heart[^.]*sizes?\b|cardiothoracic|\bCTO\b|\bCTR\b",
    "Pericardial effusion": r"pericardial[^.]*(effusion|fluid)",
    "Pleural effusion": r"pleural[^.]*(effusion|fluid)",
    "Lung opacity": r"infiltrat|consolidat|ground.?glass|aeration of both lung",
}
MARK = "\x00"


def stated(findings, f):
    """The Findings section states the finding without a negation word in the same sentence (Impression is not counted)."""
    return any(
        re.search(MENTION[f], s, re.I) and not re.search(NEGWORD, s, re.I)
        for s in sents(findings.replace("\n", " "))
    )


def edit(text, flags):
    """v2 (09:58): the sentence is put where the denial stood (else at the start of Findings), and every remaining Findings
    sentence that denies the flagged finding is removed, so the report does not contradict itself."""
    added = []
    for f in F:
        m = re.search(r"\n\s*Impression\s*:", text, re.I)
        fi, im = (text[: m.start()], text[m.start() :]) if m else (text, "")
        if f not in flags or stated(fi, f):
            continue
        for pat, rep in DENY[f]:
            fi = re.sub(pat, lambda _: (rep + " " + MARK).strip(), fi)
        head = re.match(r"\s*Findings\s*:\s*", fi, re.I)
        h = fi[: head.end()] if head else ""
        body = fi[len(h) :]
        keep = []
        for sn in sents(body.replace("\n", " ")):
            if MARK not in sn and re.search(TOPIC[f], sn, re.I) and re.search(NEGWORD, sn, re.I):
                keep.append(MARK)
                continue
            keep.append(sn)
        body = " ".join(keep)
        body = body.replace(MARK, FIND[f], 1).replace(MARK, "") if MARK in body else FIND[f] + " " + body
        fi = h + re.sub(r"[ \t]{2,}", " ", body).strip()
        if im:
            ib = im[re.search(r"Impression\s*:", im, re.I).end() :].strip()
            if re.fullmatch(r"(Thoracic|Thorax|Chest) CT (examination )?within normal limits\.?", ib, re.I):
                ib = ""
            if not re.search(MENTION[f], ib, re.I):
                ib = (ib + (" " if ib and ib[-1:] in ".;" else ". " if ib else "") + IMP[f]).strip()
            im = "\n\nImpression:\n" + ib
        else:
            im = "\n\nImpression:\n" + IMP[f]
        text = fi + im
        added.append(f)
    return text, added


def labeler():
    from rect_ct import radbert_labeler as core

    OUT.mkdir(exist_ok=True)
    core.OUT = OUT
    return core.Labeler(), core


def four(lab, truth_rows, texts, vols):
    idx = [lab.labels.index(f) for f in F]
    T = np.array([[int(truth_rows[v][f]) for f in F] for v in vols], bool)
    P = np.array([[lab.get(texts[v])["labels"][i] for i in idx] for v in vols], bool)
    tp = (T & P).sum(0)
    fp = (~T & P).sum(0)
    fn = (T & ~P).sum(0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return dict(
        precision=float(tp.sum() / max(tp.sum() + fp.sum(), 1)),
        recall=float(tp.sum() / max(tp.sum() + fn.sum(), 1)),
        micro_F1=float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)),
        macro_F1=float(f1.mean()),
        per_finding={
            f: dict(
                precision=float(tp[i] / max(tp[i] + fp[i], 1)),
                recall=float(tp[i] / max(tp[i] + fn[i], 1)),
                f1=float(f1[i]),
                positives=int(T[:, i].sum()),
            )
            for i, f in enumerate(F)
        },
    )


def sanity():
    """Train-split greedy generations of the decoding sweep; provider TRAIN labels as stand-in flags. Checks the labeler reads the inserted text."""
    import glob

    lab, core = labeler()
    prov = {r["VolumeName"]: r for r in csv.DictReader(open(str(core.LABELS).replace("valid_", "train_")))}
    gen = {}
    [
        gen.update({json.loads(l)["volume"]: json.loads(l)["generated"]})
        for f in glob.glob(str(ROOT / "decode_sweep/train_greedy_*of*.jsonl"))
        for l in open(f)
    ]
    vols = sorted(gen)
    post = {v: edit(gen[v], [f for f in F if int(prov[v][f])])[0] for v in vols}
    lab.ensure(list(gen.values()) + list(post.values()))
    res = dict(
        n=len(vols),
        opacity_sentence=FIND["Lung opacity"],
        before=four(lab, prov, gen, vols),
        after_with_true_labels_as_flags=four(lab, prov, post, vols),
    )
    print(json.dumps(res, indent=1))
    json.dump(
        res,
        open(
            OUT
            / f"sanity_{'alt' if os.environ.get('RP_OPACITY') else 'main'}{os.environ.get('RP_TAG','')}.json",
            "w",
        ),
        indent=1,
    )


def apply():
    from rect_ct.decode_sweep import text_scores

    lab, core = labeler()
    prov = {r["VolumeName"]: r for r in csv.DictReader(core.LABELS.open())}
    val = {
        r["volume"]: r["answer"]
        for r in json.loads((core.TRAIN / "reports.json").read_text())
        if r["split"] == "val"
    }
    flags = {
        json.loads(l)["volume"]: json.loads(l)["auxiliary_predicted_flags"]
        for l in open(ROOT / "fused_hint_report/third_hint_inputs.jsonl")
    }
    src = {
        "our_SFT_third_hint": {
            json.loads(l)["volume"]: json.loads(l)["generated"]
            for l in open(ROOT / "fused_hint_report/third_hint_generated.jsonl")
        },
        "MedGemma_SigLIP_third_hint": {
            c["volume"]: c["generated"]
            for c in json.load(open(ROOT / "multi_llm/siglip_medgemma/trained_third_hint_reports.json"))[
                "cases"
            ]
        },
    }
    if os.environ.get("RP_FLAGS"):
        flags = json.load(open(os.environ["RP_FLAGS"]))  # other operating point of the same classifier

    def _load(q):
        if q.endswith(".json"):
            return {c["volume"]: c["generated"] for c in json.load(open(q))["cases"]}
        return {json.loads(l)["volume"]: json.loads(l)["generated"] for l in open(q)}

    if os.environ.get("RP_SRC"):
        src = {
            n: _load(q) for n, q in json.loads(os.environ["RP_SRC"]).items()
        }  # other generations, same flags and rules
    vols = sorted(val)
    res = {}
    for name, gen in src.items():
        assert set(gen) >= set(vols)
        ed = {v: edit(gen[v], flags[v]) for v in vols}
        post = {v: ed[v][0] for v in vols}
        lab.ensure([gen[v] for v in vols] + list(post.values()))
        (OUT / f"{name}_postprocessed{os.environ.get('RP_TAG','')}.jsonl").write_text(
            "".join(
                json.dumps(
                    dict(
                        volume=v,
                        generated=post[v],
                        generated_before=gen[v],
                        inserted=ed[v][1],
                        flags=flags[v],
                        reference_fed_to_generation=False,
                        ground_truth_labels_fed_to_generation=False,
                    )
                )
                + "\n"
                for v in vols
            )
        )
        res[name] = dict(
            before=dict(four=four(lab, prov, gen, vols), text=text_scores(val, gen)),
            after=dict(four=four(lab, prov, post, vols), text=text_scores(val, post)),
            reports_edited=sum(bool(ed[v][1]) for v in vols),
            sentences_inserted=sum(len(ed[v][1]) for v in vols),
        )
        for k in ("before", "after"):
            print(
                name,
                k,
                {a: round(b, 3) for a, b in res[name][k]["four"].items() if a != "per_finding"},
                {a: round(b, 3) for a, b in res[name][k]["text"].items()},
                flush=True,
            )
    json.dump(
        dict(design=__doc__, results=res),
        open(OUT / f"results{os.environ.get('RP_TAG','')}.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    dict(sanity=sanity, apply=apply)[sys.argv[1]]()
