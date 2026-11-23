"""Decoding-only sweep for the trained MedGemma 1.5 4B + SigLIP report model (multi_llm/siglip_medgemma/stage2.pt); the
MedGemma counterpart of decode_sweep.py (project decision 2026-11-17: compare our SFT + hint with MedGemma + SigLIP + hint).

Select: SEL=160 train-split CT (seeded; with a slice cache), plain report prompt, six decoding configs (decode_sweep.CFG;
        min_new_tokens = 10th percentile of train-target token length with this tokenizer). These CT were in the training
        data, so only the ranking is used. dev648 is not used for selection. Limit: selection runs without hints (no
        classifier hints exist for train CT); the chosen setting is then applied to the hint prompt.
Apply : chosen config, dev648, third fused classifier hint prompt (fused_hint_report/third_hint_inputs.jsonl), once.
modes : sel <shard> <n> | score | apply <config> <shard> <n> | merge <config>
"""

from rect_ct.paths import CT_RATE
import glob, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from rect_ct import vlm as V
from rect_ct.decode_sweep import CFG, text_scores

ROOT = V.ROOT
OUT = ROOT / "decode_sweep_medgemma"
SEL = 160


def rows(split):
    allr = json.loads((ROOT / "target_sft_v2/reports.json").read_text())
    tr = [r for r in allr if r["split"] == "train"]
    if split == "train":
        rr = [
            r
            for r in sorted(tr, key=lambda r: hashlib.sha256(("decode" + r["volume"]).encode()).hexdigest())
            if (V.SL / (r["volume"].removesuffix(".nii.gz") + ".npz")).exists()
        ][: int(os.environ.get("DS_SEL", SEL))]
        if os.environ.get(
            "DS_TRAIN_HINT"
        ):  # 2026-11-20: selection with the hint prompt (dev648 is decoded with it). Flags are simulated from train labels as in mg_big_train (hint3): same seed per CT, classifier sensitivity / false-positive rate; no dev648 data.
            import csv, random
            from rect_ct import train_report_model as MB

            C, RT = MB.rates()
            lab = {
                r["VolumeName"]: r
                for r in csv.DictReader(
                    open((CT_RATE + "/multi_abnormality_labels/train_predicted_labels.csv"))
                )
            }
            out = []
            for r in rr:
                g = random.Random(int(hashlib.sha256(("mbh" + r["volume"]).encode()).hexdigest()[:8], 16))
                out.append(
                    dict(
                        r,
                        question=MB.hint(
                            [c for c in C if g.random() < RT[c][0 if int(lab[r["volume"]][c]) else 1]]
                        ),
                    )
                )
            return out, tr
        return [dict(r, question=V.PROMPT) for r in rr], tr
    q = {
        json.loads(l)["volume"]: json.loads(l)["question"]
        for l in open(ROOT / "fused_hint_report" / os.environ.get("DS_INPUTS", "third_hint_inputs.jsonl"))
    }
    out = [dict(r, question=q[r["volume"]]) for r in allr if r["split"] == "val"]
    if os.environ.get(
        "DS_CTX"
    ):  # Clinical information + Technique fields before the prompt (mg_big_train.context; project decision 2026-11-20)
        from rect_ct import train_report_model as MB

        C_ = MB.context()
        out = [dict(r, question=C_[r["volume"]] + r["question"]) for r in out]
    return out, tr


def run(split, configs, k, n):
    import torch

    OUT.mkdir(exist_ok=True)
    rr, tr = rows(split)
    rr = [r for i, r in enumerate(rr) if i % n == k][: int(os.environ.get("DS_LIMIT", "100000"))]
    proc, model = V.load(os.environ.get("MG_BASE", "medgemma"))
    sd = torch.load(
        V.D / os.environ.get("MG_CKPT", "siglip_medgemma") / "stage2.pt",
        map_location="cpu",
        weights_only=True,
    )
    P = dict(model.named_parameters())
    for x, v in sd.items():
        P[x].data.copy_(v)
    print("footprint_gb", model.get_memory_footprint() / 2**30, flush=True)
    model.eval()
    TL = [len(proc.tokenizer.encode(r["answer"], add_special_tokens=False)) for r in tr[::20]]
    mn = int(np.percentile(TL, 10))
    print("min_new_tokens", mn, flush=True)
    for name in configs:
        c = dict(CFG[name])
        use_min = c.pop("min", False)
        q = c.pop("minq", None)
        mn = int(np.percentile(TL, q)) if q else mn
        use_min = use_min or bool(q)
        f = OUT / f"{split}{os.environ.get('DS_TAG','')}_{name}_{k}of{n}.jsonl"
        done = {json.loads(l)["volume"] for l in f.read_text().splitlines()} if f.exists() else set()
        for i, r in enumerate(rr):
            if r["volume"] in done:
                continue
            t0 = time.time()
            batch = proc.apply_chat_template(
                [V.messages(V.images(r["volume"]), r["question"])],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            with torch.inference_mode():
                o = model.generate(
                    **batch,
                    max_new_tokens=1024,
                    do_sample=False,
                    **c,
                    **(dict(min_new_tokens=mn) if use_min else {}),
                )
            m = batch["input_ids"].shape[1]
            with f.open("a") as s:
                s.write(
                    json.dumps(
                        dict(
                            volume=r["volume"],
                            patient_key=r["patient_key"],
                            question=r["question"],
                            generated=proc.decode(o[0][m:], skip_special_tokens=True).strip(),
                            generated_tokens=int(o.shape[1] - m),
                            config=name,
                            min_new_tokens=mn if use_min else None,
                            reference_fed_to_generation=False,
                            ground_truth_labels_fed_to_generation=False,
                            seconds=time.time() - t0,
                        )
                    )
                    + "\n"
                )
            if i % 20 == 0:
                print(name, k, i, len(rr), round(time.time() - t0, 1), flush=True)


def score():
    rr, _ = rows("train")
    ref = {r["volume"]: r["answer"] for r in rr}
    res = {}
    tag = os.environ.get("DS_TAG", "")
    for name in (os.environ["DS_CFGS"].split(",") if os.environ.get("DS_CFGS") else CFG):
        gen = {}
        [
            gen.update({json.loads(l)["volume"]: json.loads(l)["generated"]})
            for f in glob.glob(str(OUT / f"train{tag}_{name}_*of*.jsonl"))
            for l in open(f)
        ]
        if len(gen) != len(ref):
            print(name, "partial", len(gen))
            continue
        res[name] = text_scores(ref, gen)
        print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
    json.dump(dict(design=__doc__, results=res), open(OUT / f"selection{tag}.json", "w"), indent=1)


def merge(name):
    rr, _ = rows("val")
    rows_ = [json.loads(l) for f in sorted(glob.glob(str(OUT / f"val_{name}_*of*.jsonl"))) for l in open(f)]
    assert len({r["volume"] for r in rows_}) == 648 == len(rows_)
    (OUT / f"dev648_{name}_generated.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_))
    s = text_scores({r["volume"]: r["answer"] for r in rr}, {r["volume"]: r["generated"] for r in rows_})
    print(name, "dev648", {k: round(v, 3) for k, v in s.items()})
    json.dump(s, open(OUT / f"dev648_{name}_text.json", "w"), indent=1)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "sel":
        run(
            "train",
            os.environ["DS_CFGS"].split(",") if os.environ.get("DS_CFGS") else list(CFG),
            int(sys.argv[2]),
            int(sys.argv[3]),
        )
    elif m == "score":
        score()
    elif m == "apply":
        run("val", [sys.argv[2]], int(sys.argv[3]), int(sys.argv[4]))
    else:
        merge(sys.argv[2])
