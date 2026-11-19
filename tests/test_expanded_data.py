from pathlib import Path
from deepmood.data import list_images, split_images_stratified

def test_source_group_split():
    paths=[Path(f"data/{group}/im_{i}.jpg") for group,n in [("a",14),("b",7),("c",100)] for i in range(n)]
    tr, val = split_images_stratified(paths, seed=77)
    assert len(tr)==97 and len(val)==24
    assert not (set(tr) & set(val))
    assert len([p for p in val if p.parent.name=='a'])==3
    assert len([p for p in val if p.parent.name=='b'])==1
    assert len([p for p in val if p.parent.name=='c'])==20
    assert (tr,val)==split_images_stratified(paths,seed=77)
