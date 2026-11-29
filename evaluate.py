"""Evaluate trained checkpoint on disjoint validation images, including a no-change baseline; test set is kept separate from training.

Split is reconstructed using original seed and image directory, so don't change
folder contents between training and evaluation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from deepmood.data import PairDataset,split_images,list_images,split_images_stratified
from deepmood.inference import load_model
from deepmood.targets import palette_target
from deepmood.metrics import batch_metrics


def evaluate_model(checkpoint, data, size=96, seed=2026, batch_size=8, device='auto', subset='test'):
    net, where, meta=load_model(checkpoint,device)
    method=meta.get('split_method','random')
    if method == 'folders':
        if subset not in ('val','test'):
            raise ValueError('--subset must be val or test for folders split')
        paths = list_images(Path(data) / subset)
        if subset=='val' and len(paths)!=meta['val_images']:
            raise ValueError('Validation image count differs from training; verify dataset and seed.')
    else:
        # Legacy random-split checkpoint: evaluate against the split used in training.
        _,paths=(split_images_stratified(list_images(data),seed=seed) if method=='stratified' else split_images(list_images(data),seed=seed))
        if len(paths)!=meta['val_images']:
            raise ValueError('Validation image count differs from training; verify dataset and seed.')
    loader=DataLoader(PairDataset(paths,size=size,training=False,seed=seed+99),batch_size=batch_size)
    sums={}
    total=0
    group_sums={}
    group_counts={}
    offset=0
    for c,r in loader:
        c,r=c.to(where),r.to(where)
        with torch.no_grad():
            target=palette_target(c,r)
            out=net(c,r).clamp(0,1)
            m=batch_metrics(c,r,out,target)
            m['baseline_no_change_mae']=float((c-target).abs().mean())
            m['model_target_mae']=m['mae_to_pseudo_target']
            n=c.size(0)
            for k,v in m.items():
                sums[k]=sums.get(k,0.)+v*n
            # Per-source-collection evaluation to expose the 25x25 face-crop bias.
            for j in range(n):
                group=paths[offset+j].parent.name
                one=batch_metrics(c[j:j+1],r[j:j+1],out[j:j+1],target[j:j+1])
                one['baseline_no_change_mae']=float((c[j:j+1]-target[j:j+1]).abs().mean())
                one['model_target_mae']=one['mae_to_pseudo_target']
                accum=group_sums.setdefault(group,{})
                for key,value in one.items():accum[key]=accum.get(key,0.)+value
                group_counts[group]=group_counts.get(group,0)+1
            total+=n
            offset+=n
    summary={'count':total,'checkpoint':str(checkpoint),'trained_epoch':meta['epoch'],
             'metrics':{k:v/total for k,v in sums.items()},
             'group_metrics':{g:{'count':group_counts[g], **{k:v/group_counts[g] for k,v in vals.items()}} for g,vals in group_sums.items()},
             'split_method':method,'evaluated_subset':(subset if method=='folders' else 'val'),
             'limitations':'Validation is against artificial RGB-statistics pseudo-labels; not an independently measured human mood score.'}
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='checkpoints/deepmood_color_500.pt')
    p.add_argument('--data',default='data/imagenette_500')
    p.add_argument('--size',type=int,default=96)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--output',default='experiments/heldout_test_results.json')
    p.add_argument('--subset',choices=['val','test'],default='test')
    a=p.parse_args()
    result=evaluate_model(a.checkpoint,a.data,a.size,a.seed,a.batch_size,a.device,a.subset)
    dest=Path(a.output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
