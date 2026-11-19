"""Download and build a reproducible, balanced 500-photo COLOR dataset.

Source: fastai Imagenette 160 (subset of ImageNet); this script does not use any
pretrained weights. Images are chosen from 10 broad visual classes. 400 training,
50 validation, and 50 test images, with no file overlap.

Run: python prepare_imagenette.py --count 500

Downloading the ~100 MB source archive requires internet and is not necessary to
launch the included demo checkpoint. Third-party photograph rights may vary.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import random
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

SOURCE_URL = 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz'
CLASSES = {
    'n01440764': 'tench_fish', 'n02102040': 'springer_dog',
    'n02979186': 'cassette_player', 'n03000684': 'chainsaw',
    'n03028079': 'church', 'n03394916': 'french_horn',
    'n03417042': 'garbage_truck', 'n03425413': 'gas_pump',
    'n03445777': 'golf_ball', 'n03888257': 'parachute',
}


def download_archive(archive: Path, url: str = SOURCE_URL) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists() and archive.stat().st_size > 20_000_000:
        print('Using existing source archive:', archive)
        return
    partial = archive.with_suffix('.partial')
    print('Downloading original Imagenette 160 archive (~100 MB):', url, flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as stream, open(partial,'wb') as file:
            size = 0
            while True:
                chunk = stream.read(1024*1024)
                if not chunk: break
                file.write(chunk)
                size += len(chunk)
                if size % (20*1024*1024) < len(chunk):
                    print(f'  Downloaded {size/(1024*1024):.0f} MB', flush=True)
        if partial.stat().st_size < 20_000_000:
            raise RuntimeError('Unexpectedly small archive; source may be unavailable.')
        partial.replace(archive)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def eligible_color_photo(img: Image.Image) -> bool:
    # Strictly avoid the prior tiny grayscale-face limitation.
    if min(img.size) < 96: return False
    img = ImageOps.exif_transpose(img).convert('RGB')
    hsv = img.resize((64,64), Image.Resampling.BILINEAR).convert('HSV')
    saturation = np.asarray(hsv.getchannel('S'), dtype=np.uint8)
    return float(saturation.mean()) >= 17 and float((saturation > 24).mean()) >= 0.20


def build_dataset(archive: Path, dest: Path, seed: int = 2026, train_per_class: int = 40,
                  val_per_class: int = 5, test_per_class: int = 5) -> dict:
    """Select candidates randomly, then read gzip members in ARCHIVE order for speed.

    Tar.gz files are not efficient at random access: selecting 500 random members and
    extracting each independently may decompress the entire archive repeatedly.
    Preselect generous candidate lists per category and traverse by offset instead.
    """
    if min(train_per_class, val_per_class, test_per_class) <= 0:
        raise ValueError('Every split requires at least one image per class.')
    if dest.exists() and any(dest.rglob('*.jpg')):
        raise FileExistsError(f'Destination is nonempty: {dest}; choose a new --output to avoid mixing splits.')
    rng=random.Random(seed)
    selected=[]
    with tarfile.open(archive, 'r:gz') as tar:
        candidates=defaultdict(list)
        for item in tar.getmembers():
            if not item.isfile() or not item.name.lower().endswith(('.jpeg','.jpg')):continue
            parts=Path(item.name).parts
            if len(parts)<4 or parts[1] not in ('train','val') or parts[2] not in CLASSES:continue
            candidates[(parts[1],parts[2])].append(item)
        quotas={}
        reading=[]
        for class_id,cls in CLASSES.items():
            for source_split, need in [('train',train_per_class),('val',val_per_class+test_per_class)]:
                group=(source_split,class_id)
                entries=candidates.get(group,[]).copy()
                if len(entries)<need:
                    raise RuntimeError(f'Not enough source photographs in {source_split}/{cls}')
                rng.shuffle(entries)
                # Candidate oversampling allows the color filter to reject photos.
                reading.extend((item,group) for item in entries[:min(len(entries),need*4)])
                quotas[group]=need
        reading.sort(key=lambda pair:pair[0].offset_data)
        done=defaultdict(int)
        for item, group in reading:
            source_split,class_id=group
            if done[group]>=quotas[group]:continue
            fileobj=tar.extractfile(item)
            if fileobj is None:continue
            try:
                with Image.open(io.BytesIO(fileobj.read())) as original:
                    original.load()
                    if not eligible_color_photo(original):continue
                    picture=ImageOps.exif_transpose(original).convert('RGB')
                    picture.thumbnail((160,160),Image.Resampling.LANCZOS)
                    if min(picture.size)<96:continue
                    buf=io.BytesIO();picture.save(buf,format='JPEG',quality=91)
                    data=buf.getvalue()
            except (OSError,ValueError):continue
            k=done[group]
            split = ('train' if source_split=='train' else ('val' if k<val_per_class else 'test'))
            outfile=dest/split/CLASSES[class_id]/(Path(item.name).stem+'.jpg')
            outfile.parent.mkdir(parents=True,exist_ok=True)
            outfile.write_bytes(data)
            selected.append({'split':split,'class_id':class_id,'class_name':CLASSES[class_id],
                             'relative_path':str(outfile.relative_to(dest)).replace('\\','/'),
                             'source_archive_path':item.name,
                             'sha256':hashlib.sha256(data).hexdigest(),
                             'dimensions':list(picture.size)})
            done[group]+=1
        for group,need in quotas.items():
            if done[group]!=need:
                raise RuntimeError(f'Insufficient qualifying color photographs in {group}: {done[group]}/{need}')
    hashes=[item['sha256'] for item in selected]
    if len(hashes)!=len(set(hashes)):
        raise AssertionError('File checksum collision: dataset has duplicate images.')
    counts={s:sum(x['split']==s for x in selected) for s in ('train','val','test')}
    manifest={'dataset_name':'Imagenette 160 balanced RGB sample','source_url':SOURCE_URL,
              'source_home':'https://github.com/fastai/imagenette',
              'source_origin':'ImageNet photographs (varied original copyrights)',
              'neural_pretrained_weights_used':False,
              'selection_seed':seed,'counts':counts,'images_total':len(selected),
              'split_policy':f'{counts["train"]} samples from official train split; {counts["val"]} val + {counts["test"]} test from official val split; separate source photographs',
              'filter':'minimum side 96px, RGB with minimum measured color saturation',
              'entries':selected}
    (dest/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Created:',dest,'Counts:',counts)
    return manifest


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',default='data/downloads/imagenette2-160.tgz')
    parser.add_argument('--output',default='data/imagenette_500')
    parser.add_argument('--count',type=int,default=500,choices=[250,500],help='500 default or 250 for smaller CPU runs')
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--url',default=SOURCE_URL)
    return parser.parse_args()

if __name__=='__main__':
    a=parse_args()
    archive=Path(a.archive)
    download_archive(archive,a.url)
    per_class=(40,5,5) if a.count==500 else (20,3,2)
    build_dataset(archive,Path(a.output),seed=a.seed,train_per_class=per_class[0],
                  val_per_class=per_class[1],test_per_class=per_class[2])
