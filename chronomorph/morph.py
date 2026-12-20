"""Смешивание стилей во времени (день 4).

blend_frames(a, b, s) — линейная смесь двух кадров, s=0 -> a, s=1 -> b.
slerp(a, b, t) — сферическая интерполяция векторов.
"""

from __future__ import annotations

import numpy as np


def blend_frames(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    """Линейно смешать два uint8-кадра с коэффициентом s."""
    # TODO(«МОРФИНГ»)
    raise NotImplementedError(
        "Зона «морфинг»: реализуйте blend_frames — см. docs/tasks/day4.md."
    )


def slerp(a, b, t: float):
    """Сферическая интерполяция векторов."""
    # TODO(«МОРФИНГ»)
    raise NotImplementedError(
        "Зона «морфинг»: реализуйте slerp — см. docs/tasks/day4.md."
    )
