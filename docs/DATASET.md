# Dataset and evaluation methodology

## Data source

The reproducible dataset builder (`prepare_imagenette.py`) downloads **Imagenette 160**, a public ten-class subset of ImageNet photographs distributed by fastai:

- Dataset page: https://github.com/fastai/imagenette
- Source archive: https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz

The builder selects 500 distinct **color** photographs, with ten balanced object categories. The 160-pixel source resolution is a limitation; the dataset is not a high-resolution art or cinematography collection. Individual photos may have distinct copyright holders. The public repository does not redistribute this dataset.

## Split policy

| Split | Photographs | Provenance |
| --- | ---: | --- |
| Training | 400 | 40 per class, original Imagenette train partition |
| Validation | 50 | 5 per class, original Imagenette validation partition |
| Held-out test | 50 | 5 per class, original Imagenette validation partition, distinct from validation images |

The builder uses selection seed 2026, filters insufficient color saturation and very small images, and records original archive filenames and SHA-256 hashes in a **local** `dataset_manifest.json`. Photo files do not cross splits. Random pairing and augmentation may produce more **training pairs**, but these do not count as additional independent source photographs.

## Reproducibility

Run `python run_full_pipeline.py --train`. The process saves the best validation-loss checkpoint, CSV training history, a JSON evaluation record, learning-curve figure, and before/after panels. These generated files are ignored by Git so your own training artifacts stay local.

## Metrics

- **Color-statistics distance:** discrepancy between the generated/reference RGB means and standard deviations. Lower is better according to this specific color proxy.
- **MAE to pseudo-target:** how closely the neural output resembles the deterministic color-transfer teacher.
- **Content MAE:** pixel change from the original photograph; lower changes can preserve source details but are not automatically better style transfer.
- **Baseline:** unchanged input image against the same pseudo-target.

All three proxies are **not human mood scores**. The 50-image held-out test is more informative than the old demo dataset but remains modest for generalization to arbitrary photography.
