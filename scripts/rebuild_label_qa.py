"""Rebuild the label-based QA files of Re-CT from your own copy of the CT-RATE labels.

The CT-RATE terms do not allow redistributing the dataset or any portion of it, and these two QA files encode the CT-RATE
multi-abnormality label table one to one. This repository therefore ships only a recipe (volume order and question-template id
per row, no label) and this script, which reads the labels from the CT-RATE files you obtained under the CT-RATE terms.

  python scripts/rebuild_label_qa.py <dir with train_predicted_labels.csv and valid_predicted_labels.csv> <output dir>

Output: label_yesno_revised.json (903,384 rows) and abnormality_yes_or_no.json (50,188 rows)."""
import csv,gzip,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent/'data/label_qa_recipe'


def rel(v):
    p=v.split('_');return f"{p[0]}_{p[1]}/{p[0]}_{p[1]}_{p[2]}/{v}"


def main(labels,out):
    lab={}
    for s in ('train','valid'):
        for r in csv.DictReader(open(Path(labels)/f'{s}_predicted_labels.csv')):lab[r['VolumeName']]=r
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    r=json.load(gzip.open(HERE/'label_yesno.recipe.json.gz'));n=len(r['classes']);rows=[]
    for i,v in enumerate(r['volumes']):
        for j,c in enumerate(r['classes']):
            rows.append({'Volume Name':v,'Volume Path':rel(v),'Question':r['templates'][int(r['template_ids'][i*n+j])].replace('{}',c),'Answer':'yes' if lab[v][c]=='1' else 'no','Class':c})
    json.dump(rows,open(out/'label_yesno_revised.json','w'),ensure_ascii=False);print('label_yesno_revised.json',len(rows))
    r=json.load(gzip.open(HERE/'abnormality_yes_or_no.recipe.json.gz'))
    rows=[{'Volume Name':v,'Volume Path':rel(v),'Question':r['templates'][int(t)],'Answer':'yes' if any(x=='1' for k,x in lab[v].items() if k!='VolumeName') else 'no'} for v,t in zip(r['volumes'],r['template_ids'])]
    json.dump(rows,open(out/'abnormality_yes_or_no.json','w'),ensure_ascii=False);print('abnormality_yes_or_no.json',len(rows))


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
