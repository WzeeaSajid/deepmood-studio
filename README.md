# DeepMood Studio

**A reference-guided photographic mood transfer studio powered by a CNN trained from scratch.**

Choose a photograph, select a visual mood or upload a reference image, and generate a color-and-lighting transformation. DeepMood combines a responsive creative frontend, a FastAPI inference backend, and a PyTorch model trained without pretrained neural weights.

![DeepMood Studio workspace](docs/images/studio.png)

## At a glance

- **Model:** dual-input, residual convolutional neural network; **21,249 learnable parameters** (width 12)
- **Training:** 400 real RGB photographs, 50 validation, 50 held-out test images from a balanced 500-image Imagenette sample
- **Features:** six reference presets, custom photo upload, intensity/resolution controls, live before/after reveal, PNG export
- **Stack:** PyTorch, Python, FastAPI, vanilla JavaScript, HTML/CSS, Pillow, NumPy

![Interactive results screen](docs/images/results.png)

> The screenshots illustrate the redesigned studio. Visual examples are not presented as measurements of the 500-photo test run.

## Run the studio with an existing checkpoint

The project ZIP includes the trained checkpoint. For a source checkout without weights, copy your **own** `deepmood_color_500.pt` into `checkpoints/` in this repository. The trained weights are deliberately excluded from Git, so you keep full control of your generated model and datasets.

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:7860**. Alternatively, on Windows run `START_STUDIO_WINDOWS.bat`.

The frontend will report that the model is missing until `checkpoints/deepmood_color_500.pt` is present. There is no hidden or pretrained model download.

## Reproduce training from scratch

Install Python 3.11 or 3.12 and the dependencies above, then execute:

```powershell
python run_full_pipeline.py --train
```

Or double-click `RUN_TRAINING_WINDOWS.bat` on Windows. The full pipeline downloads Imagenette 160 (approximately 100 MB), creates disjoint splits, trains the CNN for 25 epochs, selects the best validation checkpoint, evaluates against 50 held-out photos, generates learning curves and sample transformations, and runs the tests.

- **400** training photographs (40 per class)
- **50** validation photographs (5 per class)
- **50** test photographs (5 per class)
- **96 × 96** training resolution; **25 epochs**; Adam optimizer
- **No pretrained model weights**; targets use deterministic reference RGB-statistics matching

For a smaller practice run use `python run_full_pipeline.py --train --count 250 --epochs 12`. Colab users can run [Train_in_Colab.ipynb](Train_in_Colab.ipynb) using their own source ZIP.

Running with `--train` writes new weights to the selected checkpoint path. To evaluate existing weights, omit `--train`. The pipeline plots learning curves when the matching history CSV is available. To use the studio directly, run `python app.py`.

## Measured results

A completed Windows run of the **500-image experiment** reported the following on the **50 held-out test photos**:

| Metric | Value |
| --- | ---: |
| Epochs completed | 25 |
| Best selected checkpoint | Epoch 24 |
| Color-statistics distance before transfer | 0.02733 |
| Color-statistics distance after transfer | 0.00452 |
| Reduction in reference-color distance | 83.4% |
| Mean absolute error to pseudo-target | 0.03053 |
| No-change baseline MAE | 0.14299 |

The numbers come from a completed training/evaluation log; this repository intentionally does **not** publish the user's `.pt` file, raw dataset, or machine-specific paths. See [Training Results](docs/TRAINING_RESULTS.md) for interpretation and limitations.

**Scientific scope:** “mood” here means the reference image's global **color palette and lighting characteristics**, not psychological emotion recognition. Training targets are generated with a deterministic RGB-statistics transform, so improved scores establish imitation of that objective—not validated human perception of mood or artistic quality.

## How it works

1. The **reference branch** encodes appearance and per-channel RGB statistics.
2. A **conditioning network** predicts learned affine color adjustments.
3. A **residual CNN** refines fine-scale visual appearance while discouraging structure changes.
4. Training uses reference-guided pseudo-targets and edge/structure-aware losses.
5. The studio uses the trained checkpoint to generate the output.

Read [Architecture & Training](docs/ARCHITECTURE.md) and [Dataset & Evaluation](docs/DATASET.md) for details.

## Verify the source

```powershell
python -m pytest -q
```

CI also runs a Chromium test for mobile navigation and PNG downloads. To include it locally, install `playwright` and run `python -m playwright install chromium` before pytest.

The automated tests cover model shapes, gradients, identity at initialization, dataset splitting and checksums, inference, and FastAPI validation. The API tests use a temporary synthetic **test fixture** model; they do not require the full 500-photo checkpoint.

## Project layout

```text
deepmood/                 CNN, training datasets, losses, inference
web/                      Custom responsive frontend and mood references
app.py                    FastAPI server
train.py                  CNN training and checkpoint saving
prepare_imagenette.py     Balanced dataset builder and split manifest
run_full_pipeline.py      Dataset → training → evaluation → images → tests
evaluate.py               Held-out evaluation metrics
generate_results.py       Before/reference/after image panels
plot_training.py          Training graphs
predict.py                Command-line inference
tests/                    Unit and API tests
docs/                     Architecture, dataset, and results
```

## Data, reproducibility, and security

Imagenette is a public **image collection**, not a source of pretrained weights. The photo archive and derived dataset stay on the user's machine. The `.gitignore` excludes downloaded photographs, model checkpoints, private configuration, generated outputs, and caches. **No secret tokens or API credentials are required.**

- [Imagenette (fastai)](https://github.com/fastai/imagenette)
- [PyTorch](https://pytorch.org/)
- [Color Transfer between Images — Reinhard et al. (2001)](https://doi.org/10.1109/38.946629)

The bundled UI photographs are for visual reference and interface presentation; they are **not** additional training images. Respect original photo and dataset licensing when redistributing assets or deploying publicly.
