"""One-command, fully reproducible training from scratch on 500 genuine color photos.

Usage (Windows Powershell or Mac/Linux terminal):
    python run_full_pipeline.py --train
or for a shorter, smaller practice run:
    python run_full_pipeline.py --train --count 250 --epochs 12

The complete 500-photo experiment requires ~100MB source download and CPU/GPU
compute. The 500-photo model is saved only AFTER this pipeline succeeds.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(args):
    root=Path(__file__).resolve().parent
    data=root/'data'/f'imagenette_{args.count}'
    checkpoint=root/'checkpoints'/f'deepmood_color_{args.count}.pt'
    def command(*pieces):
        call=[sys.executable,*map(str,pieces)]
        print('\n>>>',' '.join(call),flush=True)
        subprocess.run(call,cwd=root,check=True)
    if not (data/'dataset_manifest.json').exists():
        command('prepare_imagenette.py','--count',args.count,'--output',data)
    m=json.loads((data/'dataset_manifest.json').read_text(encoding='utf-8'))
    if m['images_total']!=args.count:
        raise ValueError('Dataset size mismatch. Delete the directory and regenerate it.')
    if args.train or not checkpoint.is_file():
        command('train.py','--data',data,'--split','folders','--epochs',args.epochs,
                '--size',args.size,'--batch-size',args.batch_size,'--width',12,
                '--repeats',2,'--seed',2026,'--threads',args.threads,'--output',checkpoint)
    command('evaluate.py','--checkpoint',checkpoint,'--data',data,'--subset','test',
            '--size',args.size,'--seed',2026,
            '--output',root/'experiments'/f'color_{args.count}_heldout_test.json')
    history = checkpoint.with_suffix('.history.csv')
    if history.is_file():
        command('plot_training.py', '--history', history,
                '--out', root/'experiments'/f'color_{args.count}_learning_curves.png')
    else:
        print('Skipping learning curves because the training history CSV is unavailable.')
    command('generate_results.py','--checkpoint',checkpoint,'--data',data,
            '--out',root/'outputs'/f'color_{args.count}_test_examples')
    command('-m','pytest','-q')
    print('\nCOMPLETE. Trained model:',checkpoint,flush=True)
    print('Experiments:',root/'experiments')
    return str(checkpoint)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=500,choices=[250,500])
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--size',type=int,default=96)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--train',action='store_true',help='Retrain even if an existing checkpoint exists')
    a=p.parse_args();run(a)
