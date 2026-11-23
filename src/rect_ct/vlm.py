"""MedGemma 1.5 4B / Gemma 4 E4B with their own vision encoders (project decision), CT as 8 windowed axial slices.

Input: ct_slice_cache.py images (8 x 512^2 RGB) passed through the model's own processor and vision tower, i.e. the
native image path (image boundary tokens, image token-type ids for bidirectional image attention).
Vision tower frozen. Stage 1: multimodal projector only, lr 1e-4. Stage 2: projector + LoRA r128/alpha256 on the
language model, lr 2e-5. Effective batch 32 (micro 1 x 32), 3% warmup + cosine. Data sizes are set by env and
recorded. zero-shot mode generates without any training. dev648 never used for training.
Usage: python -m rect_ct.vlm <medgemma|gemma4> zeroshot|train|generate|smoke
"""

from rect_ct.paths import WORK, MODELS, HF_CACHE
import glob, hashlib, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(WORK)
D = ROOT / "multi_llm"
SL = D / "slices"
MODELS = {
    "medgemma": (MODELS + "/medgemma-1.5-4b-it"),
    "medgemma27": (MODELS + "/medgemma-27b-it"),
    "gemma4": (glob.glob((HF_CACHE + "/hub/models--google--gemma-4-E4B-it/snapshots/*")) or [""])[0],
}
PROMPT = "Generate a radiology report for the provided chest CT. Include Findings and Impression."
SIX = [
    "Cardiomegaly",
    "Lung opacity",
    "Pleural effusion",
    "Pericardial effusion",
    "Consolidation",
    "Lung nodule",
]


def images(volume):
    from PIL import Image

    with np.load(SL / (volume.removesuffix(".nii.gz") + ".npz")) as f:
        ims = f["images"]
    if os.environ.get("SV_GRAY"):
        ims = np.repeat(
            ims[..., :1], 3, -1
        )  # 05:10 grayscale variant: lung-window channel replicated (RGB windows looked like PET/CT to Gemma 4)
    return [Image.fromarray(x) for x in ims]


def messages(imgs, q, answer=None):
    content = []
    for i, im in enumerate(imgs):
        content += [{"type": "text", "text": f"SLICE {i+1}:"}, {"type": "image", "image": im}]
    content.append({"type": "text", "text": q})
    m = [{"role": "user", "content": content}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def load(name, lora=True):
    from transformers import AutoProcessor, AutoModelForImageTextToText

    if (
        name == "gemma4"
    ):  # E4B-it snapshot has no processor_config.json: image/audio processing from the base E4B snapshot, tokenizer + chat template from -it
        from transformers import AutoTokenizer

        base = glob.glob((HF_CACHE + "/hub/models--google--gemma-4-E4B/snapshots/*"))[0]
        proc = AutoProcessor.from_pretrained(base)
        proc.tokenizer = AutoTokenizer.from_pretrained(MODELS[name])
        proc.chat_template = open(MODELS[name] + "/chat_template.jinja").read()
    else:
        proc = AutoProcessor.from_pretrained(MODELS[name])
    proc.tokenizer.padding_side = "left"
    if os.environ.get(
        "SV_4BIT"
    ):  # speed/size benchmark only (2026-11-20): 4-bit NF4 weights for the language model and vision tower
        from transformers import BitsAndBytesConfig

        model = AutoModelForImageTextToText.from_pretrained(
            MODELS[name],
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            ),
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            MODELS[name], dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda()
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=int(os.environ.get("SV_LORA_R", "128")),
                lora_alpha=2 * int(os.environ.get("SV_LORA_R", "128")),
                lora_dropout=0.0,
                target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return proc, model


def projector_names(model):
    keys = ("multi_modal_projector", "embed_vision")
    return [n for n, _ in model.named_parameters() if any(k in n for k in keys) and "lora_" not in n]


def encode(proc, imgs, q, answer):
    full = proc.apply_chat_template(
        messages(imgs, q, answer), tokenize=True, return_dict=True, return_tensors="pt"
    )
    pre = proc.apply_chat_template(
        messages(imgs, q), tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    n = pre["input_ids"].shape[1]
    lab = full["input_ids"].clone()
    lab[:, :n] = -100
    assert torch.equal(full["input_ids"][:, :n], pre["input_ids"]), "prompt prefix mismatch"
    full["labels"] = lab
    return full


def gen(proc, model, vols, bs=4, maxnew=1024):
    out = []
    for i in range(0, len(vols), bs):
        b = vols[i : i + bs]
        batch = proc.apply_chat_template(
            [messages(images(v), PROMPT) for v in b],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        ).to("cuda")
        with torch.inference_mode():
            o = model.generate(**batch, max_new_tokens=maxnew, do_sample=False)
        n = batch["input_ids"].shape[1]
        out += [proc.decode(x[n:], skip_special_tokens=True).strip() for x in o]
    return out


def val_rows():
    v = [r for r in json.loads((ROOT / "target_sft_v2/reports.json").read_text()) if r["split"] == "val"]
    return sorted(v, key=lambda e: hashlib.sha256(("ctchat-val-v1-" + e["volume"]).encode()).hexdigest())


def write_reports(path, rows, texts, name):
    json.dump(
        dict(
            cases=[
                dict(
                    volume=r["volume"],
                    patient_key=r["patient_key"],
                    reference=r["answer"],
                    generated=t,
                    reference_fed_to_generation=False,
                )
                for r, t in zip(rows, texts)
            ],
            model=name,
            clinical_reviewed=False,
        ),
        open(path, "w"),
    )


def zeroshot(name):
    out = D / f"siglip_{name}"
    out.mkdir(exist_ok=True)
    proc, model = load(name, lora=False)
    model.eval()
    rows = val_rows()
    texts = []
    path = out / ("zeroshot_gray_reports.json" if os.environ.get("SV_GRAY") else "zeroshot_reports.json")
    for i in range(0, 648, 32):
        texts += gen(proc, model, [r["volume"] for r in rows[i : i + 32]])
        write_reports(path, rows[: len(texts)], texts, name + "_zeroshot")
        print("gen", len(texts), flush=True)


def zeroshot_hint(name):
    """04:35: zero-shot + the third-application fused classifier hint (same prompt text as fused_hint_reports third_hint), and the permuted control."""
    trained = bool(os.environ.get("SV_TRAINED"))  # 09:10: trained (stage2) model + hints
    out = D / f"siglip_{name}"
    proc, model = load(name, lora=trained)
    if trained:
        sd = torch.load(out / "stage2.pt", map_location="cpu", weights_only=True)
        P = dict(model.named_parameters())
        for k, v in sd.items():
            P[k].data.copy_(v)
    model.eval()
    rows = val_rows()
    pre = "trained_" if trained else "zeroshot_"
    for arm in ("third_hint", "third_permuted"):
        q = {
            json.loads(l)["volume"]: json.loads(l)["question"]
            for l in open(ROOT / f"fused_hint_report/{arm}_inputs.jsonl")
        }
        texts = []
        path = out / f"{pre}{arm}_reports.json"
        for i in range(0, 648, 4):
            b = rows[i : i + 4]
            batch = proc.apply_chat_template(
                [messages(images(r["volume"]), q[r["volume"]]) for r in b],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            ).to("cuda")
            with torch.inference_mode():
                o = model.generate(**batch, max_new_tokens=1024, do_sample=False)
            n = batch["input_ids"].shape[1]
            texts += [proc.decode(x[n:], skip_special_tokens=True).strip() for x in o]
            if len(texts) % 64 == 0:
                write_reports(path, rows[: len(texts)], texts, name + "_" + arm)
                print(arm, len(texts), flush=True)
        write_reports(path, rows, texts, name + "_" + arm)


def train_data():
    if (
        os.environ.get("SV_DATA", "findingqa") == "findingqa"
    ):  # project decision: same data as the CT-CLIP three-LLM comparison (ctchat_findingqa/examples.json)
        ex = json.loads((ROOT / "ctchat_findingqa/examples.json").read_text())["train"]
        clean = lambda q: q.replace(" <report_generation>", "").replace(" <short_answer>", "")
        rep = [
            dict(volume=e["volume"], question=PROMPT, answer=e["answer"]) for e in ex if e["kind"] == "report"
        ]
        qa = [
            dict(volume=e["volume"], question=clean(e["question"]), answer=e["answer"])
            for e in ex
            if e["kind"] != "report"
        ]
        assert len(rep) == 5000 and len(qa) == 7500
        return rep, qa
    rep = [
        r
        for r in json.loads((ROOT / "target_sft_v2/reports.json").read_text())
        if r["split"] == "train" and (SL / (r["volume"].removesuffix(".nii.gz") + ".npz")).exists()
    ]
    have = {r["volume"] for r in rep}
    pools = {(t, a): [] for t in SIX for a in ("yes", "no")}
    for line in open(ROOT / "target_sft_v2/qa_train.jsonl"):
        d = json.loads(line)
        if d["volume"] not in have or d["answer"] not in ("yes", "no"):
            continue
        t = [t for t in SIX if t in d["question"]]
        if len(t) == 1:
            pools[(t[0], d["answer"])].append(
                dict(volume=d["volume"], question=d["question"], answer=d["answer"])
            )
    per = int(os.environ.get("SV_QA_PER", "2000"))
    qa = []
    for k, v in pools.items():
        qa += sorted(
            v, key=lambda e: hashlib.sha256(("sv" + e["volume"] + e["question"]).encode()).hexdigest()
        )[:per]
    nrep = int(os.environ.get("SV_REPORTS", "19801"))
    rep = sorted(rep, key=lambda e: hashlib.sha256(("svr" + e["volume"]).encode()).hexdigest())[:nrep]
    return [dict(volume=r["volume"], question=PROMPT, answer=r["answer"]) for r in rep], qa


def train(name):
    out = D / (f"siglip_{name}" + os.environ.get("SV_SUFFIX", ""))
    out.mkdir(exist_ok=True)
    torch.manual_seed(17)
    rng = random.Random(17)
    proc, model = load(name)
    rep, qa = train_data()
    log = open(out / "metrics.jsonl", "a")
    pn = set(projector_names(model))
    info = dict(
        event="start", reports=len(rep), qa=len(qa), projector_params=len(pn), time=time.strftime("%F %T")
    )
    print(info, flush=True)
    log.write(json.dumps(info) + "\n")
    cutoff = os.environ.get("SV_CUTOFF", "99:99")
    for st, data, lr in ((1, rep, 1e-4), (2, rep + qa, 2e-5)):
        for n, p in model.named_parameters():
            p.requires_grad_(n in pn or (st == 2 and "lora_" in n))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        order = data[:]
        rng.shuffle(order)
        total = math.ceil(len(order) / 32)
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
        step = 0
        for k in range(0, len(order), 32):
            g = order[k : k + 32]
            gl = 0.0
            for e in g:
                b = encode(proc, images(e["volume"]), e["question"], e["answer"]).to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    real = model(**b).loss
                    loss = real / len(g)
                    if os.environ.get(
                        "SV_MARGIN"
                    ):  # 04:40 aux: same text with another training CT's slices must be at least 0.1 worse
                        other = order[int(rng.random() * len(order))]["volume"]
                        if other != e["volume"]:
                            sw = model(
                                **encode(proc, images(other), e["question"], e["answer"]).to("cuda")
                            ).loss
                            loss = loss + torch.relu(0.1 + real - sw) / len(g)
                loss.backward()
                gl += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            r = dict(
                stage=st,
                step=step,
                total=total,
                loss=gl,
                elapsed_s=time.time() - t0,
                eta_s=(time.time() - t0) / step * (total - step),
            )
            log.write(json.dumps(r) + "\n")
            log.flush()
            if step % 10 == 0 or step <= 3:
                print(r, flush=True)
            if time.strftime("%H:%M") >= cutoff and time.strftime("%H:%M") < "12:00":
                print("cutoff", flush=True)
                break
        torch.save(
            {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
            out / f"stage{st}.pt",
        )
    log.write(json.dumps(dict(event="complete", time=time.strftime("%F %T"))) + "\n")
    log.close()


def generate(name):
    out = D / (f"siglip_{name}" + os.environ.get("SV_SUFFIX", ""))
    proc, model = load(name)
    sd = torch.load(out / "stage2.pt", map_location="cpu", weights_only=True)
    params = dict(model.named_parameters())
    for n, v in sd.items():
        params[n].data.copy_(v)
    model.eval()
    rows = val_rows()
    texts = []
    for i in range(0, 648, 32):
        texts += gen(proc, model, [r["volume"] for r in rows[i : i + 32]])
        write_reports(out / "trained_reports.json", rows[: len(texts)], texts, name + "_trained")
        print("gen", len(texts), flush=True)


def smoke(name):
    proc, model = load(name)
    print("projector params", len(projector_names(model)), projector_names(model)[:3], flush=True)
    vs = [r["volume"] for r in val_rows() if (SL / (r["volume"].removesuffix(".nii.gz") + ".npz")).exists()][
        :2
    ]
    v = vs[0]
    b = encode(proc, images(v), PROMPT, "Findings: test.").to("cuda")
    print({k: tuple(x.shape) for k, x in b.items()}, flush=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l = model(**b).loss
    l.backward()
    print("loss", float(l), "peak", torch.cuda.max_memory_allocated() / 1e9, flush=True)
    t = time.time()
    print(gen(proc, model, vs, bs=2, maxnew=60), round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    {
        "zeroshot": zeroshot,
        "zeroshot_hint": zeroshot_hint,
        "train": train,
        "generate": generate,
        "smoke": smoke,
    }[sys.argv[2]](sys.argv[1])
