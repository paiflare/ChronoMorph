"""Пост-обработка: апскейл, интерполяция кадров, цвет (день 6)."""

from __future__ import annotations

import numpy as np

from .config import PostprocessConfig


def apply(frames: list[np.ndarray], cfg: PostprocessConfig) -> list[np.ndarray]:
    """Применить включённые шаги пост-обработки."""
    # TODO(«ПОЛИРОВКА»)
    if cfg.upscale:
        raise NotImplementedError(
            "Зона «полировка»: апскейл — см. docs/tasks/day6.md."
        )
    if cfg.rife:
        raise NotImplementedError(
            "Зона «полировка»: интерполяция кадров — см. docs/tasks/day6.md."
        )
    if cfg.color:
        raise NotImplementedError(
            "Зона «полировка»: цветокоррекция — см. docs/tasks/day6.md."
        )
    return frames


def match_color(a, b):
    """Подтянуть средний цвет и СКО кадра b к кадру a."""
    # TODO(«ПОЛИРОВКА»)
    raise NotImplementedError(
        "Зона «полировка»: реализуйте match_color — см. docs/tasks/day6.md."
    )


def interpolate_linear(frames, factor: int = 2):
    """Линейная интерполяция кадров (CPU-фолбэк RIFE)."""
    # TODO(«ПОЛИРОВКА»)
    raise NotImplementedError(
        "Зона «полировка»: реализуйте interpolate_linear — см. docs/tasks/day6.md."
    )
