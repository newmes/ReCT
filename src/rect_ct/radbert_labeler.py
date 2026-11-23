"""CPU-only official RadBERT report-derived labels, distinct from image QA.

Frozen checkpoints, fixed 0.5 threshold, no training or test-cohort access.
GGO is not a separate output of the official 18-label classifier.
"""

from rect_ct.paths import WORK, CT_RATE, MODELS, DATA
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse
import ast
import csv
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from unittest.mock import patch
import numpy as np
from scipy.special import expit
import torch
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer
from ctchat_two_stage.prepare import save, sha

ROOT = Path(WORK)
OUT = ROOT / "report_radbert"
ASSET = Path((MODELS + "/RadBERT-CT-official"))
OFFICIAL = Path((DATA + "/model_sources/CT-CLIP/text_classifier"))
TRAIN = Path((DATA + "/DDD_CT/ctchat_two_stage_20261114"))
OLD = Path((DATA + "/DDD_CT/official_valid_seven_report_compare_20261113"))
LABELS = Path((CT_RATE + "/multi_abnormality_labels/valid_predicted_labels.csv"))
SIX = [
    "Cardiomegaly",
    "Lung opacity",
    "Pleural effusion",
    "Pericardial effusion",
    "Consolidation",
    "Lung nodule",
]
RUNS = {
    "constant_report": ROOT / "constant_report_baseline/reports.json",
    "public_CTCHAT": OLD / "public_reports.json",
    "previous_Llama": OLD / "current_reports.json",
    "alignment": TRAIN / "generated_alignment.json",
    "SFT": ROOT / "target_sft_v2/generated_sft.json",
    "SFT_budget": ROOT / "target_sft_v2/generated_sft_budget.json",
}


def labels_in_official_order():
    assignments = [
        n
        for n in ast.parse((OFFICIAL / "infer.py").read_text()).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "label_cols" for t in n.targets)
    ]
    assert len(assignments) == 1
    labels = ast.literal_eval(assignments[0].value)
    assert len(labels) == len(set(labels)) == 18 and set(SIX) <= set(labels)
    return labels


def load_official():
    torch.set_num_threads(2)
    labels = labels_in_official_order()
    checkpoint = ASSET / "models/RadBertClassifier.pth"
    provenance = json.loads((ASSET / "provenance.json").read_text())
    assert sha(checkpoint) == provenance["files_sha256"]["models/RadBertClassifier.pth"]
    config = AutoConfig.from_pretrained(ASSET / "backbone_config", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        ASSET / "backbone_config", do_lower_case=True, local_files_only=True
    )
    spec = importlib.util.spec_from_file_location("official_ct_rate_radbert", OFFICIAL / "classifier.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Build the author's exact module without downloading redundant base weights:
    # the full fine-tuned state must overwrite EVERY parameter (strict=True).
    with (
        patch.object(module.AutoConfig, "from_pretrained", return_value=config),
        patch.object(
            module.AutoModel,
            "from_pretrained",
            side_effect=lambda *a, **kw: AutoModel.from_config(kw["config"]),
        ),
    ):
        model = module.RadBertClassifier(n_classes=18)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Older Transformers saved this deterministic buffer; current releases mark
    # it non-persistent. Verify its exact value, then restore persistence only.
    # Do not drop unmatched learned parameters or use permissive state loading.
    legacy_buffer = "model.embeddings.position_ids"
    buffer_compatibility = None
    if set(state) - set(model.state_dict()) == {legacy_buffer}:
        embeddings = model.model.embeddings
        assert torch.equal(state[legacy_buffer], embeddings.position_ids)
        embeddings.register_buffer("position_ids", embeddings.position_ids, persistent=True)
        buffer_compatibility = dict(
            name=legacy_buffer,
            exact_value_equal=True,
            action="Restored persistence of deterministic position IDs; forward unchanged",
        )
    assert isinstance(state, dict) and set(state) == set(model.state_dict())
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()
    assert not model.training and next(model.parameters()).device.type == "cpu"
    config_record = dict(
        checkpoint=provenance,
        official_source_sha256={
            n: sha(OFFICIAL / n) for n in ["classifier.py", "dataset.py", "infer.py", "model_trainer.py"]
        },
        labels=labels,
        threshold=0.5,
        max_length=512,
        padding="max_length",
        truncation=True,
        do_lower_case=True,
        dtype="float32",
        device="cpu",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        attention_implementation=model.model.config._attn_implementation,
        sigmoid="scipy.special.expit on float64 logits, matching official infer concatenation",
        exact_module=True,
        full_state_strictly_loaded=True,
        checkpoint_items=len(state),
        legacy_buffer_compatibility=buffer_compatibility,
        initialization="Author module, config-only initialization followed by full strict checkpoint loading",
    )
    config_record["fingerprint"] = hashlib.sha256(
        json.dumps(config_record, sort_keys=True).encode()
    ).hexdigest()
    save(OUT / "labeler_provenance.json", config_record)
    return model, tokenizer, labels, config_record


def metrics(truth, prediction, labels):
    truth = np.asarray(truth, bool)
    prediction = np.asarray(prediction, bool)
    assert truth.shape == prediction.shape and truth.ndim == 2 and truth.shape[1] == len(labels)
    tp = (truth & prediction).sum(0)
    fp = (~truth & prediction).sum(0)
    fn = (truth & ~prediction).sum(0)
    tn = (~truth & ~prediction).sum(0)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(labels), float), where=denom > 0)
    total = int(denom.sum())
    return dict(
        n=len(truth),
        macro_F1=float(f1.mean()),
        micro_F1=float(2 * tp.sum() / total) if total else 0.0,
        classes={
            name: dict(
                tp=int(tp[i]),
                fp=int(fp[i]),
                fn=int(fn[i]),
                tn=int(tn[i]),
                positives=int(truth[:, i].sum()),
                f1=float(f1[i]),
            )
            for i, name in enumerate(labels)
        },
        zero_denominator_policy="F1=0 when both reference and prediction have no positives",
    )


class Labeler:
    def __init__(self):
        self.model, self.tokenizer, self.labels, self.provenance = load_official()
        self.cache = OUT / "text_cache" / self.provenance["fingerprint"]
        self.cache.mkdir(parents=True, exist_ok=True)

    def path(self, text):
        return self.cache / (hashlib.sha256(text.encode()).hexdigest() + ".json")

    @torch.inference_mode()
    def ensure(self, texts):
        texts = list(dict.fromkeys(texts))
        pending = [t for t in texts if not self.path(t).exists()]
        start = time.time()
        for i in range(0, len(pending), 8):
            batch = pending[i : i + 8]
            counts = [
                len(self.tokenizer(t, add_special_tokens=True, truncation=False)["input_ids"]) for t in batch
            ]
            encoded = self.tokenizer(
                batch, return_tensors="pt", max_length=512, padding="max_length", truncation=True
            )
            logits = self.model(encoded["input_ids"], encoded["attention_mask"])
            assert logits.shape == (len(batch), 18) and torch.isfinite(logits).all()
            probs = expit(logits.numpy().astype(np.float64))
            for text, prob, n in zip(batch, probs, counts):
                save(
                    self.path(text),
                    dict(
                        text=text,
                        probabilities=prob.tolist(),
                        labels=(prob >= 0.5).astype(int).tolist(),
                        tokens_before_truncation=n,
                        truncated=n > 512,
                        reference_fed_to_generation=False,
                        note="Post-generation text labeling only; no feedback into the generator",
                    ),
                )
            save(
                OUT / "status.json",
                dict(
                    state="CPU_text_labeling",
                    completed=min(i + 8, len(pending)),
                    new_texts=len(pending),
                    seconds=time.time() - start,
                    pid=os.getpid(),
                    updated=time.strftime("%F %T"),
                ),
            )

    def get(self, text):
        d = json.loads(self.path(text).read_text())
        assert d["text"] == text
        return d


def run(labeler):
    rows = [r for r in json.loads((TRAIN / "reports.json").read_text()) if r["split"] == "val"]
    assert len(rows) == len({r["patient_key"] for r in rows}) == len({r["volume"] for r in rows}) == 648
    val = {r["volume"]: r for r in rows}
    provider = {r["VolumeName"]: r for r in csv.DictReader(LABELS.open())}
    labeler.ensure([r["answer"] for r in rows])
    y = np.array([[int(provider[r["volume"]][t]) for t in labeler.labels] for r in rows])
    assert np.isin(y, [0, 1]).all()
    inferred = np.array([labeler.get(r["answer"])["labels"] for r in rows])
    six = [labeler.labels.index(t) for t in SIX]
    reference_audit = dict(
        all18=metrics(y, inferred, labeler.labels),
        six=metrics(y[:, six], inferred[:, six], SIX),
        truncated=sum(labeler.get(r["answer"])["truncated"] for r in rows),
        note="Classifier output on our stored reference text versus provider CSV; disagreement may involve text formatting, source scope, or classifier error. Not independent clinical accuracy.",
        input_sha256=sha(TRAIN / "reports.json"),
        provider_csv_sha256=sha(LABELS),
    )
    save(OUT / "reference_audit.json", reference_audit)
    summaries = {}
    for name, path in RUNS.items():
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        cases = [c for c in raw["cases"] if c["volume"] in val]
        assert len(cases) == len({c["volume"] for c in cases})
        if not cases:
            continue
        for c in cases:
            assert c["reference_fed_to_generation"] is False
            assert " ".join(c["reference"].split()) == " ".join(val[c["volume"]]["answer"].split())
        labeler.ensure([c["generated"] for c in cases])
        pred = np.array([labeler.get(c["generated"])["labels"] for c in cases])
        truth = np.array([[int(provider[c["volume"]][t]) for t in labeler.labels] for c in cases])
        text_truth = np.array([labeler.get(val[c["volume"]]["answer"])["labels"] for c in cases])
        result = dict(
            model=name,
            n=len(cases),
            full_fixed_val=len(cases) == 648,
            vs_provider_labels=dict(
                all18=metrics(truth, pred, labeler.labels), six=metrics(truth[:, six], pred[:, six], SIX)
            ),
            vs_reference_text_labeler=dict(
                all18=metrics(text_truth, pred, labeler.labels),
                six=metrics(text_truth[:, six], pred[:, six], SIX),
            ),
            truncated_generated=sum(labeler.get(c["generated"])["truncated"] for c in cases),
            empty_generated=sum(not c["generated"].strip() for c in cases),
            input_sha256=sha(path),
            labeler_fingerprint=labeler.provenance["fingerprint"],
            source=str(path),
            GGO_separate_label_available=False,
            cases=[
                dict(
                    volume=c["volume"],
                    generated_labels=p.tolist(),
                    provider_labels=t.tolist(),
                    reference_text_labels=u.tolist(),
                )
                for c, p, t, u in zip(cases, pred, truth, text_truth)
            ],
            caveat="Report-derived automated label agreement, not image QA, segmentation or expert clinical verification. GGO is not separately scored. Unequal cohorts cannot establish model superiority.",
        )
        save(OUT / f"{name}.json", result)
        summaries[name] = {k: v for k, v in result.items() if k != "cases"}
    save(
        OUT / "summary.json",
        dict(
            updated=time.strftime("%F %T"),
            fixed_val=648,
            runs=summaries,
            references=reference_audit,
            GGO_supported=False,
            clinical_reviewed=False,
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true")
    p.add_argument("--wait-assets-pid", type=int)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "This evaluator is CPU only"
    if not (ASSET / "provenance.json").exists():
        from .transition_native_metrics import identity, same_live

        assert args.wait_assets_pid, "Official model download not completed"
        downloader = identity(args.wait_assets_pid)
        assert downloader and same_live(downloader)
        while not (ASSET / "provenance.json").exists():
            assert same_live(downloader), "Downloader terminated without completion; no restart attempted"
            save(
                OUT / "status.json",
                dict(
                    state="waiting_official_checkpoint_download",
                    downloader_pid=args.wait_assets_pid,
                    pid=os.getpid(),
                    updated=time.strftime("%F %T"),
                ),
            )
            time.sleep(15)
    save(
        OUT / "status.json",
        dict(state="loading_official_labeler", pid=os.getpid(), updated=time.strftime("%F %T")),
    )
    labeler = Labeler()
    last_signature = None
    while True:
        signature = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in RUNS.values() if p.exists()]
        if signature != last_signature:
            run(labeler)
            last_signature = signature
        save(
            OUT / "status.json",
            dict(
                state="waiting_new_generated_reports" if args.watch else "complete",
                pid=os.getpid(),
                updated=time.strftime("%F %T"),
            ),
        )
        if not args.watch or datetime.now(ZoneInfo("Asia/Seoul")) >= datetime(
            2026, 11, 16, tzinfo=ZoneInfo("Asia/Seoul")
        ):
            break
        time.sleep(60)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        save(
            OUT / "status.json",
            dict(state="failed", error=repr(exc), pid=os.getpid(), updated=time.strftime("%F %T")),
        )
        raise
