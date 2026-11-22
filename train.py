"""Train the DeepMood CNN from scratch on a folder of real photographs.

For the 500-color-image dataset, run:
  python train.py --data data/imagenette_500 --split folders --epochs 25 --batch-size 16 --size 96 --width 12 --repeats 2 --seed 2026 --output checkpoints/deepmood_color_500.pt
No pretrained model parameters are used. RGB matching targets are pseudo-labels.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from deepmood.data import PairDataset, list_images, split_images, split_images_stratified
from deepmood.inference import choose_device
from deepmood.model import MoodTransferNet, model_parameters
from deepmood.targets import palette_target, training_loss
from deepmood.metrics import batch_metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default='data/imagenette_500', help='Image directory, recursively scanned')
    parser.add_argument('--output', default='checkpoints/deepmood_color_500.pt')
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--size', type=int, default=96)
    parser.add_argument('--width', type=int, default=12)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--repeats', type=int, default=2, help='Training pairs per source per epoch')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--split', choices=['folders','random','stratified'], default='folders', help='folders uses explicit train/val subdirectories; recommended')
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--threads', type=int, default=2)
    return parser.parse_args()


def train(cfg) -> dict:
    for flag, value in (('epochs', cfg.epochs), ('batch-size',cfg.batch_size),('size',cfg.size),('width',cfg.width),('repeats',cfg.repeats),('threads',cfg.threads)):
        if value < 1:
            raise ValueError(f'--{flag} must be positive')
    if cfg.size < 32:
        raise ValueError('--size should be at least 32')
    if cfg.lr <= 0:
        raise ValueError('--lr must be positive')
    torch.set_num_threads(cfg.threads)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    where = choose_device(cfg.device)
    if cfg.split == 'folders':
        train_paths = list_images(Path(cfg.data) / 'train')
        val_paths = list_images(Path(cfg.data) / 'val')
        if len(train_paths) < 10 or len(val_paths) < 2:
            raise ValueError('Expected at least 10 training and 2 validation photos in data/train and data/val; run prepare_imagenette.py first.')
        if {p.resolve() for p in train_paths} & {p.resolve() for p in val_paths}:
            raise ValueError('Training and validation images overlap!')
    else:
        images = list_images(cfg.data)
        train_paths, val_paths = (split_images_stratified(images, seed=cfg.seed) if cfg.split == 'stratified' else split_images(images, seed=cfg.seed))
    train_ds = PairDataset(train_paths, size=cfg.size, training=True,seed=cfg.seed,repeats=cfg.repeats)
    val_ds = PairDataset(val_paths, size=cfg.size, training=False,seed=cfg.seed+99)
    train_loader = DataLoader(train_ds,batch_size=cfg.batch_size,shuffle=True,num_workers=0)
    val_loader = DataLoader(val_ds,batch_size=cfg.batch_size,shuffle=False,num_workers=0)
    net = MoodTransferNet(width=cfg.width).to(where)
    opt = torch.optim.Adam(net.parameters(),lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg.epochs,eta_min=cfg.lr * .1)
    checkpoint = Path(cfg.output)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    history_path=checkpoint.with_suffix('.history.csv')
    manifest_path=checkpoint.with_suffix('.manifest.json')
    best=float('inf')
    history=[]
    print(f'Device: {where}; training: {len(train_paths)} images, validation: {len(val_paths)} disjoint images')
    print(f'Learnable parameters: {model_parameters(net):,}; pretrained weights: NONE')
    for epoch in range(1,cfg.epochs+1):
        net.train()
        train_ds.set_epoch(epoch)
        train_total=0.0
        train_samples=0
        for content, reference in train_loader:
            content, reference=content.to(where), reference.to(where)
            target=palette_target(content,reference)
            output=net(content,reference)
            loss,_=training_loss(output,target,content)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss detected; reduce learning rate.')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            n=content.shape[0]
            train_total+=loss.item()*n
            train_samples+=n
        net.eval()
        val_total=0.0
        val_samples=0
        metrics_sums={k:0. for k in ['mae_to_pseudo_target','mood_distance_before','mood_distance_after','content_mae']}
        with torch.no_grad():
            for content,reference in val_loader:
                content,reference=content.to(where),reference.to(where)
                target=palette_target(content,reference)
                prediction=net(content,reference)
                loss,_=training_loss(prediction,target,content)
                n=content.shape[0]
                val_total+=loss.item()*n
                val_samples+=n
                met=batch_metrics(content,reference,prediction.clamp(0,1),target)
                for k in metrics_sums:
                    metrics_sums[k]+=met[k]*n
        row={'epoch':epoch,'train_loss':train_total/train_samples,'val_loss':val_total/val_samples,
             **{f'val_{k}':v/val_samples for k,v in metrics_sums.items()},
             'learning_rate':opt.param_groups[0]['lr']}
        history.append(row)
        scheduler.step()
        if row['val_loss'] < best:
            best=row['val_loss']
            torch.save({'architecture':'MoodTransferNet-v1','state_dict':net.state_dict(),
                        'width':cfg.width,'epoch':epoch,'val_loss':best,'seed':cfg.seed,
                        'train_images':len(train_paths),'val_images':len(val_paths),
                        'trained_from_scratch':True, 'split_method':cfg.split,
                        'supervision':'deterministic palette matching pseudo-labels, not human mood scores'},checkpoint)
        print(f"Epoch {epoch:02d}/{cfg.epochs}: train={row['train_loss']:.4f} val={row['val_loss']:.4f} mood_before={row['val_mood_distance_before']:.4f} mood_after={row['val_mood_distance_after']:.4f}",flush=True)
    with history_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    manifest={'method':'paired pseudo-supervision; randomly selected distinct reference images',
              'architecture':'MoodTransferNet-v1','trained_from_scratch':True,
              'training_images':len(train_paths),'validation_images':len(val_paths),
              'train_val_disjoint':True,'split_method':cfg.split,
              'train_files':[str(x.relative_to(cfg.data)) for x in train_paths],
              'validation_files':[str(x.relative_to(cfg.data)) for x in val_paths],
              'dataset_path':str(cfg.data),'seed':cfg.seed,
              'epochs_completed':cfg.epochs,'best_val_loss':best,'best_epoch':min(history,key=lambda r:r['val_loss'])['epoch'],
              'parameters':model_parameters(net),'config':{k:v for k,v in vars(cfg).items()},
              'history_csv':str(history_path),'checkpoint':str(checkpoint),
              'warning':'The trained model imitates a fixed RGB palette pseudo-target. Mood distance is not a human score. All results must be evaluated on the held-out test split.'}
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Best checkpoint: {checkpoint} | history: {history_path} | manifest: {manifest_path}')
    return manifest


if __name__ == '__main__':
    train(parse_args())
