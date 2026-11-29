import random
from pathlib import Path
import pytest
import torch
import numpy as np
from PIL import Image
from deepmood.data import split_images, PairDataset, list_images
from deepmood.inference import apply_mood,load_model
from deepmood.model import MoodTransferNet


def test_split_does_not_leak():
    files=[Path(f'test{i}.png') for i in range(25)]
    train,val=split_images(files,seed=7)
    assert not set(train).intersection(set(val))
    assert split_images(files,seed=7)==(train,val)


def test_dataset(tmp_path):
    for i in range(12):
        Image.new('RGB',(40,35),color=(i*12,110,200)).save(tmp_path/f'{i}.png')
    tr,vl=split_images(list_images(tmp_path))
    ds=PairDataset(tr,size=32,training=True)
    a,b=ds[0]
    assert a.shape==b.shape==(3,32,32)
    assert torch.all((a>=0)&(a<=1))
    assert torch.all((b>=0)&(b<=1))


def test_load_and_predict(tmp_path):
    ck=tmp_path/'check.pt'
    net=MoodTransferNet(width=8)
    torch.save({'architecture':'MoodTransferNet-v1','state_dict':net.state_dict(),
                'width':8,'epoch':1,'trained_from_scratch':True},ck)
    loaded,device,meta=load_model(ck,'cpu')
    content,ref,out=apply_mood(loaded,Image.new('RGB',(40,90),(120,220,80)),
                                   Image.new('RGB',(60,60),(50,50,130)),max_size=80)
    assert out.size==content.size
    assert ref.size==(60,60)
    _,_,identity=apply_mood(loaded,content,ref,intensity=0,max_size=80)
    assert np.array_equal(np.asarray(identity), np.asarray(content))
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path/'missing.pt')
