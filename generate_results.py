"""Create labeled real test-photo comparisons using an existing trained checkpoint.

This script never uses training photographs, only the official held-out test split.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from deepmood.data import list_images
from deepmood.inference import load_model, apply_mood
from deepmood.viz import comparison


def make_examples(checkpoint='checkpoints/deepmood_color_500.pt',dataset='data/imagenette_500',
                  output='outputs/test_examples',num=5,seed=2026):
    paths=list_images(Path(dataset)/'test')
    if len(paths)<num*2:raise ValueError('Dataset test split is missing or too small.')
    rng=random.Random(seed)
    picks=rng.sample(paths,num*2)
    model,device,meta=load_model(checkpoint,device='auto')
    outdir=Path(output);outdir.mkdir(parents=True,exist_ok=True)
    entries=[]
    for i in range(num):
        c,r=picks[i],picks[num+i]
        with Image.open(c) as x, Image.open(r) as y:
            original,reference,prediction=apply_mood(model,x,y,intensity=0.85,max_size=320,device=device)
        name=f'case_{i+1:02d}'
        path=outdir/(name+'.png')
        comparison(original,reference,prediction).save(path)
        entries.append({'case':name,'content_test_photo':str(c),'reference_test_photo':str(r),
                        'output':str(path),'checkpoint_epoch':meta['epoch']})
    summary={'source':'never-seen held-out test image pairs','cases':entries,'note':'Impressions of warmth or atmosphere are qualitative; metrics in comparison file are RGB proxies only.'}
    (outdir/'manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='checkpoints/deepmood_color_500.pt')
    p.add_argument('--data',default='data/imagenette_500')
    p.add_argument('--out',default='outputs/test_examples')
    p.add_argument('--count',type=int,default=5)
    a=p.parse_args()
    print(json.dumps(make_examples(a.checkpoint,a.data,a.out,a.count),indent=2))
