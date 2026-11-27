"""DeepMood Studio — local portfolio frontend for the existing from-scratch CNN.

Run: python app.py
The original model, training scripts, and checkpoints are unchanged.
Runs entirely on localhost; no cloud image uploads or paid APIs.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import pickle
import threading
from pathlib import Path
from functools import lru_cache

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from deepmood.inference import apply_mood, load_model, tensor_from_pil
from deepmood.model import model_parameters
from deepmood.metrics import batch_metrics
from deepmood.targets import palette_target

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
IMAGES = WEB / "assets" / "images"
CHECKPOINTS = ROOT / "checkpoints"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_INPUT_PIXELS = 25_000_000
PRESETS = {
    "amber": "amber.jpg",
    "bloom": "bloom.jpg",
    "mist": "mist.jpg",
    "twilight": "twilight.jpg",
    "film": "film.jpg",
    "wild": "wild.jpg",
}

app = FastAPI(title="DeepMood Studio", version="2.0")
app.mount("/assets", StaticFiles(directory=str(WEB / "assets")), name="assets")
_lock = threading.Lock()


def checkpoint_path() -> Path:
    main = CHECKPOINTS / "deepmood_color_500.pt"
    return main


@lru_cache(maxsize=2)
def cached_model(path_str: str, last_modified_ns: int):
    return load_model(path_str, device="auto")


def current_model():
    path = checkpoint_path()
    if not path.is_file():
        raise FileNotFoundError("No checkpoint found. Put your trained .pt file in checkpoints/.")
    return cached_model(str(path), path.stat().st_mtime_ns)


def public_model_status() -> dict:
    path = checkpoint_path()
    if not path.is_file():
        return {"ready": False, "label": "No trained model", "checkpoint": None}
    try:
        model, _, meta = current_model()
    except (OSError, EOFError, RuntimeError, ValueError, TypeError, IndexError, KeyError, pickle.UnpicklingError):
        logging.exception("Could not load the model checkpoint")
        return {"ready": False, "label": "Checkpoint could not be loaded", "checkpoint": path.name}
    manifest_path = path.with_suffix(".manifest.json")
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    if not isinstance(manifest, dict):
        manifest = {}
    training_images = meta.get("train_images")
    return {
        "ready": True,
        "label": f"Trained on {training_images} photos" if training_images is not None else "Trained model",
        "checkpoint": path.name,
        "dataset_count": meta.get("dataset_count"),
        "training_images": training_images,
        "epochs_completed": manifest.get("epochs_completed"),
        "parameters": model_parameters(model),
        "is_full": meta.get("is_full"),
    }


@app.get("/", include_in_schema=False)
async def homepage():
    return FileResponse(WEB / "index.html")


@app.get("/api/status")
def status():
    return public_model_status()


async def read_photo(upload: UploadFile, label: str) -> Image.Image:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{label} is too large. Maximum file size: 15 MB.")
    if not data:
        raise HTTPException(422, f"Please choose a {label.lower()} image.")
    try:
        with Image.open(io.BytesIO(data)) as picture:
            if picture.width * picture.height > MAX_INPUT_PIXELS:
                raise HTTPException(413, f"{label} image is too large. Maximum: 25 megapixels.")
            picture.load()
            return picture.copy()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, f"{label} must be a valid JPG, PNG, or WebP photograph.") from exc


def picture_data_url(picture: Image.Image) -> str:
    with io.BytesIO() as handle:
        picture.save(handle, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(handle.getvalue()).decode("ascii")


def compute_transfer(content: Image.Image, reference: Image.Image, intensity: float, size: int) -> dict:
    # Limit simultaneous PyTorch work, especially on Windows CPU laptops.
    with _lock:
        model, device, meta = current_model()
        original, reference_used, output = apply_mood(
            model, content, reference, intensity=intensity, max_size=size, device=device
        )
        with torch.inference_mode():
            c, r, out = (
                tensor_from_pil(pic, torch.device("cpu"))
                for pic in (original, reference_used, output)
            )
            metrics = batch_metrics(c, r, out, palette_target(c, r))
    before, after = metrics["mood_distance_before"], metrics["mood_distance_after"]
    reduction = (before - after) / before * 100 if before > 1e-8 else None
    return {
        "original": picture_data_url(original),
        "reference": picture_data_url(reference_used),
        "result": picture_data_url(output),
        "width": output.width,
        "height": output.height,
        "checkpoint": checkpoint_path().name,
        "training_images": meta.get("train_images"),
        "checkpoint_epoch": meta.get("epoch", "unknown"),
        "device": str(device),
        "metrics": {
            "palette_distance_before": round(before, 6),
            "palette_distance_after": round(after, 6),
            "palette_distance_reduction_percent": round(reduction, 1) if reduction is not None else None,
            "content_pixel_mae": round(metrics["content_mae"], 5),
        },
    }


@app.post("/api/transfer")
async def transfer(
    content: UploadFile = File(...),
    reference: UploadFile | None = File(default=None),
    preset: str = Form(default="amber"),
    intensity: float = Form(default=0.85),
    size: int = Form(default=512),
):
    if not 0 <= intensity <= 1:
        raise HTTPException(422, "Transfer intensity must be between 0 and 1.")
    if size not in (256, 384, 512, 768, 1024):
        raise HTTPException(422, "Unsupported output dimension.")
    if not (await run_in_threadpool(public_model_status))["ready"]:
        raise HTTPException(503, "Trained model unavailable. Check the checkpoints folder.")
    content_image = await read_photo(content, "Original")
    if reference is not None and reference.filename:
        reference_image = await read_photo(reference, "Reference")
    else:
        if preset not in PRESETS:
            raise HTTPException(422, "Unknown mood preset.")
        with Image.open(IMAGES / PRESETS[preset]) as pic:
            reference_image = pic.copy()
    try:
        return await run_in_threadpool(
            compute_transfer, content_image, reference_image, intensity, size
        )
    except (ValueError, RuntimeError, OSError, KeyError, FileNotFoundError) as exc:
        logging.exception("Failed to generate a mood transfer")
        raise HTTPException(500, "Image processing failed. See the local server log for details.") from exc


if __name__ == "__main__":
    print("\nDeepMood Studio is starting at http://127.0.0.1:7860")
    print("Your 500-photo checkpoint will be selected automatically if present.\n")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
