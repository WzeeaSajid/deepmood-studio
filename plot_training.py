"""Plot a saved training history CSV (real run only; never fabricate data)."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(src: str, dest: str):
    with open(src,newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Training history is empty.')
    e=[int(x['epoch']) for x in rows]
    tr=[float(x['train_loss']) for x in rows]
    va=[float(x['val_loss']) for x in rows]
    fig,ax=plt.subplots(figsize=(8,4.7))
    ax.plot(e,tr,label='Training loss',linewidth=2)
    ax.plot(e,va,label='Validation loss',linewidth=2)
    ax.set(title='DeepMood: recorded learning curves',xlabel='Epoch',ylabel='Total loss')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout()
    path=Path(dest);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150);plt.close(fig)
    return str(path)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--history',default='checkpoints/deepmood_color_500.history.csv')
    p.add_argument('--out',default='experiments/color_500_learning_curves.png')
    a=p.parse_args();print(plot(a.history,a.out))
