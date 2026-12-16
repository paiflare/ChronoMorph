"""Пост-обработка кадров."""

from __future__ import annotations

import numpy as np

from .config import PostprocessConfig


def apply(frames: list[np.ndarray], cfg: PostprocessConfig) -> list[np.ndarray]:
    """Пока просто возвращаем кадры как есть."""
    return frames
