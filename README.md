# Re-CT: question-answer data and training code for 3D chest CT

This repository holds (1) the part of the Re-CT question-answer data that can be published, and (2) the code used to train
and evaluate a chest-CT report generation model and a finding classifier. Model weights are not included.

Re-CT is built on top of [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE). The CT volumes, reports and
labels are **not** in this repository; obtain them from CT-RATE under its terms.

## Contents

| Path | What it is |
|---|---|
| `data/location_qa/` | 170,767 questions asking for the 3D bounding box of a finding, with the box as the answer (4 files) |
| `data/label_qa_recipe/` + `scripts/rebuild_label_qa.py` | recipe that rebuilds 953,572 yes/no questions from your own copy of the CT-RATE labels |
| `data/question_templates.json` | every question template used in Re-CT |
| `src/rect_ct/` | Python package: report model training and decoding, slice classifier, flag fusion, report correction, scoring |
| `DATA_CARD.md` | how each file was made, coordinate conventions, known limitations, what was left out and why |

## Rebuilding the label QA

```
python scripts/rebuild_label_qa.py <CT-RATE>/dataset/multi_abnormality_labels out/
```

The output was checked to be identical to the original Re-CT files.

## Code

```
src/rect_ct/
  paths.py                  directories, set through environment variables
  classifier.py             slice-based finding classifier (SigLIP vision tower, 448 px)
  vlm.py                    report model: MedGemma 1.5 4B with a SigLIP vision encoder, 8 windowed axial slices per CT
  train_report_model.py     LoRA training of the report model
  generate_reports.py       report decoding
  decode_sweep.py           decoding settings and text metrics (BLEU, ROUGE-L)
  flag_fusion.py            finding flags from classifier scores and segmentation features
  joint_thresholds.py       thresholds chosen jointly for micro F1
  report_correction.py      classifier-consistent report correction
  report_correction_five.py the same for the five-finding group
  five_finding_eval.py      five-finding flags, correction and scoring
  radbert_labeler.py        report labelling with the RadBERT labeler of CT-RATE / CT-CLIP
```

Install the requirements and set the directories (see `src/rect_ct/paths.py`):

```
pip install -e .
export CT_RATE_DIR=/path/to/CT-RATE/dataset
export RECT_CT_MODELS=/path/to/models        # medgemma-1.5-4b-it, RadBERT-CT-official
export RECT_CT_WORK=/path/to/work
python -m rect_ct.classifier        # each module documents its modes in the docstring
```

The code is the research code as it was run, with module names and formatting cleaned up. Intermediate files
(slice caches, splits, segmentation features) are produced by steps that are not all part of this repository, so the
modules do not run end to end from a fresh CT-RATE download. The RadBERT labeler and its weights are not included.

## Limitations

All boxes come from automatic segmentation (TotalSegmentator and related models) and were not reviewed by a radiologist.
This is research data and code, not a medical device, and must not be used for diagnosis.

## License

- Code (`src/`, `scripts/`): Apache License 2.0, see `LICENSE`.
- Data (`data/`): CC BY-NC-SA 4.0, see `LICENSE-DATA.txt`. The data is derived from CT-RATE, so non-commercial use only and the
  CT-RATE terms apply.
