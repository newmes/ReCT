# Data card

## Source

All volume names refer to CT-RATE (50,188 reconstructions, train and validation). CT-RATE is released under
CC BY-NC-SA 4.0 with additional terms, among them: "Redistribution of the dataset or any portion thereof is not allowed.
Sharing derived data must respect the privacy and confidentiality terms set forth." This repository therefore contains no
CT volume, no report text and no CT-RATE label.

## Files

### `data/location_qa/*_3d_bbox_qa.json.gz`

Fields: `Volume Name`, `class_name`, `Question`, `Answer`. The answer is a list of six integers in voxel indices of the
CT-RATE volume. Eight question templates per file.

| File | Rows | Volumes | Box |
|---|---|---|---|
| `pleural_effusion` | 30,228 | 11,861 | one box per connected component of the automatic pleural-effusion mask |
| `pericardial_effusion` | 116,905 | 42,004 | one box per connected component of the automatic pericardial-effusion mask |
| `cardiomegaly` | 5,335 | 5,335 | one box of the automatic heart mask, for volumes labelled cardiomegaly |
| `lung_opacity` | 18,299 | 18,299 | one box per volume (see limitations) |

**Coordinate order differs between files** (checked on 40 volumes per file against the masks):

- `pleural_effusion`, `pericardial_effusion`: values are `[z1, y1, x1, z2, y2, x2]` with respect to the NIfTI array axes
  `(x, y, z)`, although the question text says `[x1, y1, z1, x2, y2, z2]`.
- `cardiomegaly`: values are `[x1, y1, z1, x2, y2, z2]`.
- The upper bound is exclusive (last voxel index + 1).

`excluded_no_heart_label_298.txt` lists the cardiomegaly volumes without a heart mask.

### `data/label_qa_recipe/`

`label_yesno` (903,384 rows = 50,188 volumes x 18 CT-RATE labels) and `abnormality_yes_or_no` (50,188 rows). The answers
equal the CT-RATE multi-abnormality labels (checked: 0 mismatches), so only the row order and template ids are published;
`scripts/rebuild_label_qa.py` writes the full files from the user's own CT-RATE label files.

## Limitations

- Masks are automatic (TotalSegmentator pleural/pericardial effusion and heart) and unreviewed. A box can be wrong where
  the mask is wrong. 42,004 of 50,188 volumes have a pericardial-effusion box, far more than the CT-RATE label prevalence;
  small components of the automatic mask are included without a size filter.
- `lung_opacity`: the script that produced these boxes is no longer available. On 25 checked volumes the box is close to,
  but mostly not identical with, the bounding box of the lungs; it is not a box of the opacity itself.
- `class_name` is written with an underscore inside the question text (for example `pleural_effusion`).

## Not included

| Part of Re-CT | Rows | Reason |
|---|---|---|
| RadGenome-ChestCT VQA (`merged_qa_pairs.csv`) | 1,440,584 | 79 % of the rows are RadGenome-ChestCT rows unchanged; its terms do not allow redistribution. Obtain it from RadGenome-ChestCT. |
| Detailed description / reasoning QA | 21,907 | answers are generated from CT-RATE report text, and most contain generation artefacts (`</think>` in 21,849 answers) |
| Multiple-choice and single-answer classification QA | 100,376 | encode the CT-RATE labels; a recipe is not yet written |
