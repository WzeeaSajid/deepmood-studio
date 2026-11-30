# Architecture and training

## Problem definition

DeepMood approximates a transfer of a reference photograph's palette and lighting to a content photograph. It preserves the content scene as much as the training objective permits. The term *mood* is operationalized as measurable color appearance, **not** subjective emotional state.

## Neural architecture

`deepmood/model.py` defines `MoodTransferNet`. With `width=12`, the CNN has **21,249 trainable parameters** and is initialized without pretrained weights.

```text
Content image ────────┬── RGB mean and standard deviation ────┐
                      │                                        │
Reference image ──────┼── RGB mean and standard deviation ────┤
                      └── convolutional reference encoder ────┤
                                                               ▼
                                               Conditioning MLP (64 units)
                                                 /                  \
                                          Affine RGB head       Spatial CNN
                                                 \                  /
                                                  Combined image output
```

The network uses two reference convolutions followed by pooling, then a conditioning MLP, a learned affine RGB transform, and residual convolutional refinement. The last projection layers start at zero, giving an identity initial output before training. Gradients update the weights using the Adam optimizer.

## Training supervision

The reference palette is approximated by matching the content image's channel-wise RGB means and standard deviations to those of a different reference image. This deterministic transfer is used as a **pseudo-target**. The CNN learns to approximate that target while limiting edge and structural changes.

The objective combines an L1 target loss, an edge-aware loss, a structure penalty, and a range penalty. Look at `deepmood/targets.py` for the exact implementation. Training uses disjoint source-photo splits and deterministic pairing for evaluation. No pretrained feature extractor, foundation model, or cloud inference API is used.

## Inference and frontend

The studio serves the static HTML/CSS/JavaScript interface through FastAPI. `POST /api/transfer` reads a target and either a user-provided reference or a curated preset, loads the local `.pt` checkpoint, applies the learned CNN and intensity blend, and returns original/reference/output PNGs encoded as data URLs. The browser offers an interactive reveal and downloadable output image.

The API runs at `127.0.0.1:7860` by default, accepts JPG/PNG/WebP, limits uploads to 15 MB and 25 megapixels, and never forwards uploaded images to a hosted model endpoint. Google Fonts in the frontend is an external **font resource**, not an image processing or upload service.
