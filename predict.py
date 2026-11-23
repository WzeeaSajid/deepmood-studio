"""Use a checkpoint to transfer mood between two images."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from PIL import Image
import torch
from deepmood.inference import apply_mood, load_model, tensor_from_pil
from deepmood.metrics import batch_metrics
from deepmood.targets import palette_target
from deepmood.viz import comparison


def predict(checkpoint, content_path, reference_path, output_path, intensity=.85, size=512, device='auto'):
    net,where,meta=load_model(checkpoint,device)
    with Image.open(content_path) as inp, Image.open(reference_path) as ref:
        content,reference,out=apply_mood(net,inp,ref,intensity=intensity,max_size=size,device=where)
    dest=Path(output_path)
    dest.parent.mkdir(parents=True,exist_ok=True)
    out.save(dest)
    comparison(content,reference,out).save(dest.with_name(dest.stem+'_comparison.png'))
    a=tensor_from_pil(content,torch.device('cpu'))
    b=tensor_from_pil(reference,torch.device('cpu'))
    z=tensor_from_pil(out,torch.device('cpu'))
    with torch.no_grad():
        m=batch_metrics(a,b,z,palette_target(a,b))
    report={'checkpoint':str(checkpoint),'trained_epoch':meta['epoch'],'intensity':intensity,'metrics':m,
            'note':'Pseudo-label MAE and color stats quantify proxy targets, not human-perceived emotional mood.'}
    dest.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('Image:',dest,'Metrics:',json.dumps(m,indent=2),sep='\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='checkpoints/deepmood_color_500.pt')
    p.add_argument('--content',required=True)
    p.add_argument('--reference',required=True)
    p.add_argument('--output',default='outputs/prediction.png')
    p.add_argument('--intensity',type=float,default=.85)
    p.add_argument('--size',type=int,default=512)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=p.parse_args()
    predict(args.checkpoint,args.content,args.reference,args.output,args.intensity,args.size,args.device)


if __name__=='__main__':
    main()
