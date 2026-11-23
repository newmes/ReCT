"""MedGemma + SigLIP report model trained on all train reports with cached slices (project decision 2026-11-17: keep trying to raise
BLEU / ROUGE / micro-F1, re-tuning the model is allowed).

Why    : the report model so far saw 5,000 train reports; 13,887 train reports (target_sft_v2/reports.json split 'train',
         slice cache present) are available. Hypothesis (not shown): more reports raise text overlap; trained with the hint
         it will be given at inference, the model states flagged findings itself.
Start  : multi_llm/siglip_medgemma/stage2.pt; projector + LoRA r128 trainable, lr 2e-5, effective batch 32, 3 % warmup +
         cosine, 1 epoch (434 steps). Order: sha256 of the volume name.
MB_MODE: plain  = the plain report prompt (inference later with and without the hint).
         hint3  = the six-class hint prompt of the 'Ours + hint' row (fused_hint_report/third_hint_inputs.jsonl wording).
                  No held-out classifier output exists for most train CT, so flags are SIMULATED from the CT-RATE train labels
                  with per-class sensitivity / false-positive rate measured on the 2,018 train patients that have held-out
                  scores (classifier_ensemble_candidate/fused_train_scores.npz) at the stored thresholds of
                  classification_fused/val_scores.npz (thresholds only; no dev648 score or label is read).
                  Limit: simulated errors are independent of the image; the dev648 flags come from the fused variant.
Target : the original train report. dev648 never read here.
Output : multi_llm/siglip_medgemma_big_<mode>/{stage2.pt, metrics.jsonl, train_info.json}
"""

from rect_ct.paths import CT_RATE
import csv, hashlib, json, math, os, random, sys, time
import numpy as np
from rect_ct import vlm as V
import torch

MODE = os.environ.get("MB_MODE", "plain")
OUT = (
    V.D / f"siglip_medgemma_big_{MODE}{os.environ.get('MB_TAG','')}"
)  # MB_SUBSET=json with 'volumes' (e.g. central_subset.json) restricts the training reports; MB_TAG names the run
hint = (
    lambda flags: V.PROMPT
    + "\nAuxiliary CT classifier flags (may be incorrect): "
    + ("; ".join(flags) if flags else "No positive flags")
    + ". Use the CT image when assessing these flags. An unflagged finding is not proven absent. This auxiliary classifier does not assess ground-glass opacity. Do not mention the classifier in the report."
)


def context():
    """MB_CTX=1 (project decision 2026-11-20: use both fields): the Clinical information and Technique fields of the CT-RATE report record
    are given as input text before the prompt. They are not part of the generation target (Findings + Impression). Measured on dev648 without
    any image: predicting the wording style from these two fields and emitting that style's typical train report gives BLEU-4 0.343 /
    ROUGE-L 0.509 (most frequent style: 0.224 / 0.408), i.e. the gain comes from the template wording that the Technique sentence reveals,
    not from image content. Must be stated wherever a result with this input is reported; models without this input are not comparable.
    """
    c = {}
    for f in ("train_reports.csv", "validation_reports.csv"):
        for r in csv.DictReader(open((CT_RATE + "/radiology_text_reports/") + f)):
            c[r["VolumeName"]] = (
                f"Clinical information: {(r['ClinicalInformation_EN'] or 'Not given.').strip()}\nTechnique: {(r['Technique_EN'] or 'Not given.').strip()}\n"
            )
    return c


def rates():
    d = np.load(V.ROOT / "classifier_ensemble_candidate/fused_train_scores.npz", allow_pickle=True)
    T = np.load(V.ROOT / "classification_fused/val_scores.npz", allow_pickle=True)["thresholds"]
    C = [str(c) for c in d["classes"]]
    P = d["scores"] >= T
    Y = d["labels"] > 0.5
    return C, {c: (float(P[Y[:, i], i].mean()), float(P[~Y[:, i], i].mean())) for i, c in enumerate(C)}


def train():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(17)
    rep = [
        r
        for r in json.loads((V.ROOT / "target_sft_v2/reports.json").read_text())
        if r["split"] == "train" and (V.SL / (r["volume"].removesuffix(".nii.gz") + ".npz")).exists()
    ]
    rep = sorted(rep, key=lambda r: hashlib.sha256(("mb" + r["volume"]).encode()).hexdigest())
    sub = set(json.load(open(os.environ["MB_SUBSET"]))["volumes"]) if os.environ.get("MB_SUBSET") else None
    rep = [r for r in rep if sub is None or r["volume"] in sub]
    info = dict(design=__doc__, mode=MODE, n=len(rep), subset=os.environ.get("MB_SUBSET"))
    if MODE == "hint3":
        old = [json.loads(l)["question"] for l in open(V.ROOT / "fused_hint_report/third_hint_inputs.jsonl")]
        fl0 = [
            json.loads(l)["auxiliary_predicted_flags"]
            for l in open(V.ROOT / "fused_hint_report/third_hint_inputs.jsonl")
        ]
        assert all(
            hint(f) == q for f, q in zip(fl0, old)
        ), "hint template differs from third_hint_inputs"  # wording check only (prompt text, no labels)
        C, R = rates()
        lab = {
            r["VolumeName"]: r
            for r in csv.DictReader(open((CT_RATE + "/multi_abnormality_labels/train_predicted_labels.csv")))
        }
        stat = {c: [0, 0, 0, 0] for c in C}
        data = []
        for r in rep:
            g = random.Random(int(hashlib.sha256(("mbh" + r["volume"]).encode()).hexdigest()[:8], 16))
            fl = []
            for c in C:
                y = int(lab[r["volume"]][c])
                on = g.random() < R[c][0 if y else 1]
                stat[c][2 * y + on] += 1
                if on:
                    fl.append(c)
            data.append(dict(volume=r["volume"], question=hint(fl), answer=r["answer"]))
        info.update(rates_sens_fpr=R, flag_counts_tn_fp_fn_tp=stat)
    else:
        data = [dict(volume=r["volume"], question=V.PROMPT, answer=r["answer"]) for r in rep]
    if os.environ.get("MB_CTX"):
        C_ = context()
        data = [dict(d, question=C_[d["volume"]] + d["question"]) for d in data]
        info.update(context=context.__doc__, example_question=data[0]["question"])
    json.dump(info, open(OUT / "train_info.json", "w"), indent=1)
    print({k: v for k, v in info.items() if k != "design"}, flush=True)
    # MG_BASE=medgemma27 (project decision 2026-11-20: MedGemma 27B on one H100): google/medgemma-27b-it, no earlier stage checkpoint (MB_START=none), LoRA rank SV_LORA_R, lr MB_LR
    proc, model = V.load(os.environ.get("MG_BASE", "medgemma"))
    sd = (
        {}
        if os.environ.get("MB_START") == "none"
        else torch.load(V.D / "siglip_medgemma/stage2.pt", map_location="cpu", weights_only=True)
    )
    P = dict(model.named_parameters())
    for k, v in sd.items():
        P[k].data.copy_(v)
    pn = set(V.projector_names(model))
    for n, p in model.named_parameters():
        p.requires_grad_(n in pn or "lora_" in n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(os.environ.get("MB_LR", "2e-5")), weight_decay=0.0)
    total = math.ceil(len(data) / 32)
    warm = max(1, round(0.03 * total))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda k: (
            (k + 1) / warm
            if k < warm
            else 0.5 * (1 + math.cos(math.pi * min(1, (k - warm) / max(1, total - warm))))
        ),
    )
    model.train()
    t0 = time.time()
    log = open(OUT / "metrics.jsonl", "a")
    for step, k in enumerate(range(0, len(data), 32), 1):
        g = data[k : k + 32]
        gl = 0.0
        for e in g:
            b = V.encode(proc, V.images(e["volume"]), e["question"], e["answer"]).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**b).loss / len(g)
            loss.backward()
            gl += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        r = dict(
            step=step,
            total=total,
            loss=gl,
            lr=sch.get_last_lr()[0],
            mem_gb=torch.cuda.max_memory_allocated() / 2**30,
            elapsed_s=time.time() - t0,
            eta_s=(time.time() - t0) / step * (total - step),
        )
        log.write(json.dumps(r) + "\n")
        log.flush()
        if step % 5 == 0 or step <= 3:
            print(r, flush=True)
        if step % 40 == 0 or step == total:
            torch.save(
                {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                OUT / "stage2.pt",
            )
    log.write(json.dumps(dict(event="complete", time=time.strftime("%F %T"))) + "\n")


if __name__ == "__main__":
    train()
