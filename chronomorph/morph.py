"""Смешивание стилей во времени (день 4).

blend_frames — смешивание кадров (равномерное или по маске).
slerp — сферическая интерполяция векторов.
blend_weights — смешивание весов LoRA-адаптеров.
make_transition_mask — маска пространственного перехода.
"""

from __future__ import annotations

import numpy as np


def blend_frames(
    a: np.ndarray,
    b: np.ndarray,
    s: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Смешать два uint8-кадра: равномерно по s или по маске mask."""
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


def blend_weights(
    a: dict[str, float],
    b: dict[str, float],
    s: float,
) -> dict[str, float]:
    """Смешать словари весов адаптеров: (1−s)·a + s·b."""
    # TODO(«МОРФИНГ»)
    raise NotImplementedError(
        "Зона «морфинг»: реализуйте blend_weights — см. docs/tasks/day4.md."
    )


def make_transition_mask(
    height: int,
    width: int,
    s: float,
    transition: str = "wipe",
    softness: float = 0.15,
) -> np.ndarray:
    """Построить маску перехода H×W в диапазоне 0..1."""
    # TODO(«МОРФИНГ»)
    raise NotImplementedError(
        "Зона «морфинг»: реализуйте make_transition_mask — см. docs/tasks/day4.md."
    )
