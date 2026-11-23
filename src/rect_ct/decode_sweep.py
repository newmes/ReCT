"""Decoding-only sweep for report BLEU-4 / ROUGE-L (project decision 2026-11-17). No retraining; frozen our-SFT checkpoint
(target_sft_v2/sft_final.pt, step 5732), plain report prompt, no hint, no reference or label fed to generation.

Why   : the greedy reports are 0.71x the reference length (BLEU brevity penalty 0.67).
Select: settings are compared on SEL=160 TRAIN-split CT (seeded sample; dev648 is not used for selection). Limit: these CT
        were in the SFT training set (1 epoch), so absolute scores on them are optimistic; only the ranking is used.
Apply : the chosen setting is then run once on dev648 (mode apply) and scored with the common scorer.
Configs: greedy (current) | beam4 | beam4_lp2 (length_penalty 2.0) | greedy_min / beam4_min / beam4_lp2_min
        (min_new_tokens = 10th percentile of the train-target token length; the end token is blocked before that).
modes : sel <shard> <n> | score | apply <config> <shard> <n> | merge <config>
"""

from rect_ct.paths import WORK
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(WORK)
BASE = ROOT / "target_sft_v2"
OUT = ROOT / "decode_sweep"
SEL = 160
CFG = {
    "greedy": dict(),
    "beam4": dict(num_beams=4),
    "beam4_lp2": dict(num_beams=4, length_penalty=2.0),
    "greedy_min": dict(min=True),
    "beam4_min": dict(num_beams=4, min=True),
    "beam4_lp2_min": dict(num_beams=4, length_penalty=2.0, min=True),
    # 2026-11-18: greedy output loops on one sentence until the token limit in 86-157 of 648 dev reports (no Impression is reached). Anti-repetition settings, selected on train CTs:
    "nr8": dict(no_repeat_ngram_size=8),
    # 2026-11-19: nr8 reports are 0.72x the reference length -> BLEU brevity penalty 0.68 (BLEU-4 0.253; 0.373 without the penalty).
    # Length control: EOS is not allowed before the q-th percentile of TRAIN report token lengths (minq).
    "nr8_min25": dict(no_repeat_ngram_size=8, minq=25),
    "nr8_min50": dict(no_repeat_ngram_size=8, minq=50),
    "nr8_min75": dict(no_repeat_ngram_size=8, minq=75),
    "nr16": dict(no_repeat_ngram_size=16),
    "rp110": dict(repetition_penalty=1.1),
}


def rows(split):
    from rect_ct import radbert_labeler as core

    rr = [r for r in json.loads((core.TRAIN / "reports.json").read_text()) if r["split"] == split]
    if split == "train":
        rr = sorted(rr, key=lambda r: hashlib.sha256(("decode" + r["volume"]).encode()).hexdigest())[:SEL]
    return rr, [r for r in json.loads((core.TRAIN / "reports.json").read_text()) if r["split"] == "train"]


def run(split, configs, k, n):
    import torch
    from ctclip_llama_report.model import load_model
    from ctchat_two_stage.dataset import cached_feature

    OUT.mkdir(exist_ok=True)
    rr, tr = rows(split)
    rr = [r for i, r in enumerate(rr) if i % n == k]
    cfg = json.loads((BASE / "plan.json").read_text())
    model = load_model(cfg)
    state = torch.load(BASE / "sft_final.pt", map_location="cpu", weights_only=False)
    assert state["stage"] == "sft" and state["step"] == 5732
    expected = {x for x, _ in model.named_parameters() if x.startswith("projector.") or "lora_" in x}
    ld = model.load_state_dict(state["state"], strict=False)
    assert not ld.unexpected_keys and not (set(ld.missing_keys) & expected)
    del state
    model.eval()
    lens = [len(model.tokenizer.encode(r["answer"], add_special_tokens=False)) for r in tr[::20]]
    mn = int(np.percentile(lens, 10))
    print("min_new_tokens", mn, flush=True)
    if (
        split == "val"
    ):  # dev648 application uses the third fused classifier hint prompt (model predictions, no labels), as our_SFT_third_hint
        q = {
            json.loads(l)["volume"]: json.loads(l)["question"]
            for l in open(ROOT / "fused_hint_report" / os.environ.get("DS_INPUTS", "third_hint_inputs.jsonl"))
        }
        rr = [dict(r, question=q[r["volume"]]) for r in rr]
    for name in configs:
        c = dict(CFG[name])
        use_min = c.pop("min", False)
        f = OUT / f"{split}{os.environ.get('DS_TAG','')}_{name}_{k}of{n}.jsonl"
        done = {json.loads(l)["volume"] for l in f.read_text().splitlines()} if f.exists() else set()
        for i, r in enumerate(rr):
            if r["volume"] in done:
                continue
            t0 = time.time()
            feat = cached_feature(r["feature_path"], r["volume"])[None].cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                packed, _, _ = model.pack(feat, [r["question"]])
                tok = model.lm.get_base_model().generate(
                    **packed,
                    max_new_tokens=1024,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=model.tokenizer.pad_token_id,
                    eos_token_id=[128001, 128008, model.eot],
                    **c,
                    **(dict(min_new_tokens=mn) if use_min else {}),
                )
            with f.open("a") as s:
                s.write(
                    json.dumps(
                        dict(
                            volume=r["volume"],
                            patient_key=r["patient_key"],
                            question=r["question"],
                            generated=model.tokenizer.decode(tok[0], skip_special_tokens=True),
                            generated_tokens=int(tok.shape[1]),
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


def text_scores(ref, gen):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge

    gt = {i: [" ".join(ref[v].split())] for i, v in enumerate(sorted(ref))}
    pr = {i: [" ".join(gen[v].split())] for i, v in enumerate(sorted(ref))}
    b = Bleu(4).compute_score(gt, pr, verbose=0)[0]
    return dict(
        BLEU_1=b[0],
        BLEU_2=b[1],
        BLEU_3=b[2],
        BLEU_4=b[3],
        ROUGE_L=float(Rouge().compute_score(gt, pr)[0]),
        length_ratio=sum(len(x[0].split()) for x in pr.values())
        / sum(len(x[0].split()) for x in gt.values()),
        mean_words=float(np.mean([len(x[0].split()) for x in pr.values()])),
    )


def score():
    import glob

    rr, _ = rows("train")
    ref = {r["volume"]: r["answer"] for r in rr}
    res = {}
    for name in CFG:
        gen = {}
        [
            gen.update({json.loads(l)["volume"]: json.loads(l)["generated"]})
            for f in glob.glob(str(OUT / f"train_{name}_*of*.jsonl"))
            for l in open(f)
        ]
        if len(gen) != len(ref):
            print(name, "partial", len(gen))
            continue
        res[name] = text_scores(ref, gen)
        print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
    json.dump(
        dict(design=__doc__, selection_set="160 train CT (in SFT training data)", results=res),
        open(OUT / "selection.json", "w"),
        indent=1,
    )


def merge(name):
    import glob

    rr, _ = rows("val")
    rows_ = [json.loads(l) for f in sorted(glob.glob(str(OUT / f"val_{name}_*of*.jsonl"))) for l in open(f)]
    assert len({r["volume"] for r in rows_}) == 648 == len(rows_)
    (OUT / f"dev648_{name}_generated.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_))
    ref = {r["volume"]: r["answer"] for r in rr}
    s = text_scores(ref, {r["volume"]: r["generated"] for r in rows_})
    print(name, "dev648", {k: round(v, 3) for k, v in s.items()})
    json.dump(s, open(OUT / f"dev648_{name}_text.json", "w"), indent=1)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "sel":
        run("train", list(CFG), int(sys.argv[2]), int(sys.argv[3]))
    elif m == "score":
        score()
    elif m == "apply":
        run("val", [sys.argv[2]], int(sys.argv[3]), int(sys.argv[4]))
    else:
        merge(sys.argv[2])
