"""Standardized numeric metrics; not direct measurements of human emotion."""
from __future__ import annotations
import torch
from .model import stats


def mood_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    sa, sb = stats(a), stats(b)
    return float((sa - sb).square().mean())


def batch_metrics(content: torch.Tensor, reference: torch.Tensor, output: torch.Tensor, target: torch.Tensor) -> dict[str,float]:
    return {
        'mae_to_pseudo_target': float((output-target).abs().mean()),
        'mood_distance_before': mood_distance(content,reference),
        'mood_distance_after': mood_distance(output,reference),
        'content_mae': float((content-output).abs().mean()),
    }
