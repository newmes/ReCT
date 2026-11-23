"""End-to-end slice classifier for the four DDD_CT findings (2026-11-22).

Why   : the current classifier is an MLP on frozen CT-CLIP features; its best possible dev648 micro-F1 at any threshold is 0.74
        (diagnostic). slice_clf_probe: a head on frozen MedGemma-SigLIP slice features already beats it on Lung opacity
        (held-out calibration AUROC 0.80 vs 0.74), so the encoder is fine-tuned here.
Input : the 8 cached axial slices per CT (ct_slice_cache: lung range, lung/mediastinal/wide windows as RGB, 512^2), resized to
        SC_RES (448) -> MedGemma 1.5 SigLIP vision tower with interpolated position embeddings (all layers trained).
Head  : slice-position embedding, one attention query per label over all 8 x (RES/14)^2 tokens -> 18 logits (the 18 CT-RATE
        labels as auxiliary targets; only the four findings are evaluated).
Fit   : train CTs with cached slices whose patient is NOT among the 2,018 calibration patients. Provider labels.
Cal   : calibration CTs with cached slices (held out): used later for fusion coefficients and thresholds only.
dev648: scores are stored after every epoch; the epoch is chosen by calibration AUROC only, dev648 is not used for any choice.
Train : SC_EPOCHS (2), batch 4 CT, AdamW, tower lr 2e-5, head lr 5e-4, 5 % warmup + cosine, bf16 autocast, crop-scale augmentation.
Output: slice_clf/<tag>/{train.jsonl, cal_scores.npz, val_scores.npz, model.pt}. Agreement with automatic labels, not expert truth.
Usage : python -m rect_ct.classifier bench|train
"""

from rect_ct.paths import WORK, CT_RATE, MODELS
import csv, glob, json, os, sys, time
import numpy as np, torch
from pathlib import Path

R = Path(WORK)
SL = R / "multi_llm/slices"
TAG = os.environ.get("SC_TAG", "ft448")
O = R / "slice_clf" / TAG
RES = int(os.environ.get("SC_RES", "448"))
EPOCHS = int(os.environ.get("SC_EPOCHS", "2"))
B = 4
F = ["Cardiomegaly", "Pericardial effusion", "Pleural effusion", "Lung opacity"]
CSV = CT_RATE + "/multi_abnormality_labels/%s_predicted_labels.csv"


def labels():
    out = {}
    cols = None
    for s in ("train", "valid"):
        for r in csv.DictReader(open(CSV % s)):
            cols = cols or [c for c in r if c != "VolumeName"]
            out[r["VolumeName"]] = [int(r[c]) for c in cols]
    if os.environ.get(
        "SC_GGO"
    ):  # 2026-11-23: 19th target 'Ground-glass opacity' from the report text (CT-RATE has no such label):
        # positive = a sentence of Findings/Impressions mentions ground glass without a negation word (same rule as the evaluation label)
        import re

        NEG = r"\b(no|not|without|absent|normal|natural)\b"
        g = {}
        for s_ in ("train", "validation"):
            for r in csv.DictReader(open((CT_RATE + "/radiology_text_reports/%s_reports.csv") % s_)):
                t = (r.get("Findings_EN") or "") + " " + (r.get("Impressions_EN") or "")
                g[r["VolumeName"]] = int(
                    any(
                        re.search(r"ground[- ]?glass", x, re.I) and not re.search(NEG, x, re.I)
                        for x in re.split(r"(?<=[.;])\s+", t.replace("\n", " "))
                    )
                )
        out = {v: l + [g.get(v, 0)] for v, l in out.items()}
        cols = cols + ["Ground-glass opacity"]
        print("GGO label rate", sum(g.values()) / len(g), "missing", sum(v not in g for v in out), flush=True)
    return out, cols


def splits():
    d = np.load(R / "classifier_ensemble_candidate/fused_train_scores.npz", allow_pickle=True)
    calp = set(d["patient_keys"])
    pk = lambda v: "_".join(v.split("_")[:2])
    vols = sorted(os.path.basename(f)[:-4] + ".nii.gz" for f in glob.glob(str(SL / "*.npz")))
    tr = [v for v in vols if v.startswith("train_")]
    return (
        [v for v in tr if pk(v) not in calp],
        [v for v in tr if pk(v) in calp],
        [v for v in vols if v.startswith("valid_")],
    )


class DS(torch.utils.data.Dataset):
    def __init__(s, vols, lab, aug):
        s.v = vols
        s.l = lab
        s.aug = aug

    def __len__(s):
        return len(s.v)

    def __getitem__(s, i):
        with np.load(SL / (s.v[i][:-7] + ".npz")) as f:
            x = torch.from_numpy(f["images"]).permute(0, 3, 1, 2).float() / 255  # 8,3,512,512
        if s.aug:
            k = int(512 * np.random.uniform(0.85, 1))
            a, b = np.random.randint(0, 512 - k + 1, 2)
            x = x[:, :, a : a + k, b : b + k]
        x = torch.nn.functional.interpolate(
            x, size=(RES, RES), mode="bilinear", antialias=True, align_corners=False
        )
        return (x - 0.5) / 0.5, torch.tensor(s.l[s.v[i]]).float()


class Net(torch.nn.Module):
    def __init__(s, nout):
        super().__init__()
        from transformers import AutoModelForImageTextToText

        m = AutoModelForImageTextToText.from_pretrained((MODELS + "/medgemma-1.5-4b-it"), dtype=torch.float32)
        vt = m.model.vision_tower if hasattr(m, "model") else m.vision_tower
        s.vt = vt
        del m
        h = 1152
        s.pos = torch.nn.Parameter(torch.zeros(8, 1, h))
        s.n = torch.nn.LayerNorm(h)
        s.q = torch.nn.Parameter(torch.randn(nout, h) * 0.02)
        s.o = torch.nn.Linear(h, 1)
        s.d = torch.nn.Dropout(0.1)

    def forward(s, x):
        b = x.shape[0]
        z = s.vt(pixel_values=x.flatten(0, 1), interpolate_pos_encoding=True).last_hidden_state  # b*8,T,h
        z = s.n((z + s.pos.repeat(b, 1, 1)).reshape(b, -1, z.shape[-1]).float())
        a = torch.softmax(z @ s.q.T / z.shape[-1] ** 0.5, 1)
        return s.o(s.d(torch.einsum("btc,bth->bch", a, z)))[..., 0]


def score(net, vols, lab):
    dl = torch.utils.data.DataLoader(DS(vols, lab, False), batch_size=8, num_workers=8)
    out = []
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in dl:
            out.append(net(x.cuda()).float().cpu())
    net.train()
    return torch.cat(out).numpy()


def main(mode):
    from sklearn.metrics import roc_auc_score

    lab, cols = labels()
    fit, cal, val = splits()
    fi = [cols.index(f) for f in F]
    O.mkdir(parents=True, exist_ok=True)
    SEED = int(os.environ.get("SC_SEED", "17"))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(len(fit), len(cal), len(val), flush=True)
    net = Net(len(cols)).cuda()
    net.train()
    dl = torch.utils.data.DataLoader(
        DS(fit, lab, True), batch_size=B, shuffle=True, num_workers=8, drop_last=True, persistent_workers=True
    )
    total = EPOCHS * len(dl) if mode == "train" else 40
    head = [p for n, p in net.named_parameters() if not n.startswith("vt.")]
    opt = torch.optim.AdamW(
        [dict(params=net.vt.parameters(), lr=2e-5), dict(params=head, lr=5e-4)], weight_decay=0.05
    )
    warm = max(1, int(0.05 * total))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm)))
        ),
    )
    log = open(O / f"{mode}.jsonl", "a")
    t0 = time.time()
    step = 0
    run = []
    for ep in range(EPOCHS):
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(x.cuda())
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lg.float(), y.cuda())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            step += 1
            run.append(float(loss))
            if step % 50 == 0 or step in (1, 10, 40):
                r = dict(
                    step=step,
                    total=total,
                    loss=float(np.mean(run)),
                    lr=sch.get_last_lr()[0],
                    elapsed_s=time.time() - t0,
                    eta_s=(time.time() - t0) / step * (total - step),
                    mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                )
                run = []
                log.write(json.dumps(r) + "\n")
                log.flush()
                print(r, flush=True)
            if step >= total:
                break
        if mode == "bench":
            return
        s = score(net, cal, lab)
        y = np.array([lab[v] for v in cal])
        r = dict(
            event="cal",
            epoch=ep + 1,
            auroc={f: float(roc_auc_score(y[:, j], s[:, j])) for f, j in zip(F, fi)},
            elapsed_s=time.time() - t0,
        )
        log.write(json.dumps(r) + "\n")
        log.flush()
        print(r, flush=True)
        np.savez(
            O / f"cal_scores_ep{ep+1}.npz",
            volumes=np.array(cal),
            scores=s[:, fi],
            labels=y[:, fi],
            classes=np.array(F),
        )
        s = score(net, val, lab)
        y = np.array([lab[v] for v in val])
        np.savez(
            O / f"val_scores_ep{ep+1}.npz",
            volumes=np.array(val),
            scores=s[:, fi],
            labels=y[:, fi],
            classes=np.array(F),
        )  # stored per epoch; the epoch is chosen on calibration only
    torch.save(net.state_dict(), O / "model.pt")
    s = score(net, val, lab)
    y = np.array([lab[v] for v in val])
    np.savez(
        O / "val_scores.npz", volumes=np.array(val), scores=s[:, fi], labels=y[:, fi], classes=np.array(F)
    )
    print("done", round(time.time() - t0), flush=True)


def rescore():
    """All 18 label scores of a trained run on calibration and dev648 CTs (2026-11-22: five-finding group needs Consolidation, Lung nodule)."""
    lab, cols = labels()
    fit, cal, val = splits()
    net = Net(len(cols))
    net.load_state_dict(torch.load(O / "model.pt", map_location="cpu"))
    net.cuda()
    for k, vv in (("cal", cal), ("val", val)):
        s = score(net, vv, lab)
        np.savez(
            O / f"{k}_scores_all{len(cols)}.npz",
            volumes=np.array(vv),
            scores=s,
            labels=np.array([lab[v] for v in vv]),
            classes=np.array(cols),
        )
        print(k, s.shape, flush=True)


if __name__ == "__main__":
    rescore() if sys.argv[1] == "rescore" else main(sys.argv[1])
