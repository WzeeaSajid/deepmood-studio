"""Model checkpoint loading and inference on full-sized images."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from .model import MoodTransferNet


def choose_device(requested: str = 'auto') -> torch.device:
    if requested not in ('auto', 'cpu', 'cuda'):
        raise ValueError("Device must be auto/cpu/cuda")
    if requested == 'cuda' and not torch.cuda.is_available():
        raise ValueError("CUDA GPU unavailable; use --device cpu")
    return torch.device('cuda' if requested == 'cuda' or (requested == 'auto' and torch.cuda.is_available()) else 'cpu')


def load_model(checkpoint_path: str | Path, device: str = 'auto') -> tuple[MoodTransferNet, torch.device, dict]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"No trained model found at {path}. Run 'python train.py ...' first.")
    where = choose_device(device)
    # weights_only=True blocks arbitrary pickled objects; checkpoint contains tensors and primitives.
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('architecture') != 'MoodTransferNet-v1':
        raise ValueError("Not a supported DeepMood model checkpoint.")
    model = MoodTransferNet(width=int(payload['width']))
    model.load_state_dict(payload['state_dict'], strict=True)
    model.to(where).eval()
    return model, where, payload


def normalize_pil(im: Image.Image, max_size: int) -> Image.Image:
    if not 64 <= max_size <= 2048:
        raise ValueError("max_size must be between 64 and 2048")
    im = ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return im


def tensor_from_pil(im: Image.Image, where: torch.device) -> torch.Tensor:
    arr = np.asarray(im, dtype=np.float32).copy() / 255
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(where)


def pil_from_tensor(x: torch.Tensor) -> Image.Image:
    arr = (x.detach().clamp(0, 1)[0].permute(1,2,0).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr)


@torch.inference_mode()
def apply_mood(model: MoodTransferNet, content: Image.Image, reference: Image.Image, *,
               intensity: float = 0.85, max_size: int = 512, device: torch.device | str = 'cpu') -> tuple[Image.Image,Image.Image,Image.Image]:
    if not 0 <= intensity <= 1:
        raise ValueError('Intensity must be in [0,1]')
    a = normalize_pil(content, max_size)
    b = normalize_pil(reference, max_size)
    if intensity == 0:
        return a, b, a.copy()
    content_t = tensor_from_pil(a, torch.device(device))
    ref_t = tensor_from_pil(b, torch.device(device))
    predicted = model(content_t, ref_t).clamp(0, 1)
    output = content_t * (1-intensity) + predicted * intensity
    return a, b, pil_from_tensor(output)
