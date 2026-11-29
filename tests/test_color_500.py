"""Offline verifications for the 500-photo dataset preparation pipeline."""
import io
import tarfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from deepmood.data import list_images
from prepare_imagenette import CLASSES, build_dataset, eligible_color_photo


def test_reject_tiny_and_grayscale():
    assert not eligible_color_photo(Image.new('RGB',(25,25),(240,10,10)))
    assert not eligible_color_photo(Image.new('L',(180,180),50))
    assert eligible_color_photo(Image.new('RGB',(160,160),(240,20,20)))


def test_imagenette_strict_split_folders(tmp_path):
    """Synthetic images are TEST FIXTURES ONLY, never bundled as photo training data."""
    archive=tmp_path/'fixture.tgz'
    with tarfile.open(archive,'w:gz') as tar:
        for class_idx,identifier in enumerate(CLASSES):
            for partition,n in [('train',3),('val',3)]:
                for j in range(n):
                    arr=np.zeros((105,120,3),dtype=np.uint8)
                    arr[:,:,0]=(class_idx*15+j*12+80)%255
                    arr[:,:,1]=(35+j*18+(0 if partition=='train' else 53))%255
                    arr[:,:,2]=min(255,200+j*5)
                    file=io.BytesIO()
                    Image.fromarray(arr).save(file,format='JPEG')
                    by=file.getvalue()
                    name=f'imagenette2-160/{partition}/{identifier}/sample_{j}_{class_idx}.jpg'
                    item=tarfile.TarInfo(name);item.size=len(by)
                    tar.addfile(item,io.BytesIO(by))
    dest=tmp_path/'created'
    info=build_dataset(archive,dest,seed=2026,train_per_class=2,val_per_class=1,test_per_class=1)
    assert info['counts']=={'train':20,'val':10,'test':10}
    checksums=[i['sha256'] for i in info['entries']]
    assert len(checksums)==len(set(checksums))
    for subset,n in [('train',20),('val',10),('test',10)]:
        assert len(list_images(dest/subset))==n
    assert len(list_images(dest))==40
    with pytest.raises(FileExistsError):
        build_dataset(archive,dest)
