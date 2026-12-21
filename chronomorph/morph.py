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
    a = np.copy(a)
    b = np.copy(b)
    if a.shape != b.shape:
        raise ValueError("Несовпадающие размерности")
    if mask is None:
        if s <= 0.0:
            return a
        if s >= 1.0:
            return b
        t = s
    else:
        if mask.shape != a.shape[:2]:
            raise ValueError("Размерности по высоте и ширене у маски должны совпадать с весами")
        t = mask[..., None]
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    res = (1 - t) * a + t * b
    res = np.round(res)
    res = np.clip(res, 0, 255).astype(np.uint8)
    return res


def slerp(a, b, t: float):
    """Сферическая интерполяция векторов."""
    if t <= 0.0:
        return a
    if t >= 1.0:
        return b
    len_a = np.linalg.norm(a)
    len_b = np.linalg.norm(b)
    if np.isclose(len_a, 0.0) or np.isclose(len_b, 0.0):
        return (1 - t) * a + t * b
    if np.array_equal(a, b):
        return a

    cos = np.clip(np.dot(a, b) / (len_a * len_b), -1.0, 1.0)
    ugol = np.arccos(cos)
    if np.isclose(cos, 1.0):
        return (1 - t) * a + t * b
    if np.isclose(cos, -1.0):
        v = np.zeros_like(a)
        idx = np.argmin(np.abs(a))
        v[idx] = 1.0
        u = v - (v @ a) * a
        u = u / np.linalg.norm(u)
        return a * np.cos(np.pi * t) + u * np.sin(np.pi * t)
    slerp_value = (np.sin((1 - t) * ugol) / np.sin(ugol) * a +
                   np.sin(t * ugol) / np.sin(ugol) * b)
    return slerp_value


def blend_weights(
        a: dict[str, float],
        b: dict[str, float],
        s: float,
) -> dict[str, float]:
    """Смешать словари весов адаптеров: (1−s)·a + s·b."""
    s = np.clip(s, 0.0, 1.0)
    dict_result = {}
    for key in (a.keys() | b.keys()):
        lerp = (1 - s) * a.get(key, 0.0) + s * b.get(key, 0.0)
        if lerp > 0.0:
            dict_result[key] = lerp
    return dict_result


def make_transition_mask(
        height: int,
        width: int,
        s: float,
        transition: str = "wipe",
        softness: float = 0.15,
) -> np.ndarray:
    """Построить маску перехода H×W в диапазоне 0..1."""
    if transition not in ("wipe", "radial"):
        raise ValueError("Допустимые виды масок wipe, radial")
    s = np.clip(s, 0.0, 1.0)
    if s == 1.0:
        return np.ones((height, width),dtype=np.float32)
    if s == 0.0:
        return np.zeros((height, width),dtype=np.float32)
    if transition == "wipe":
        d = np.tile(np.linspace(0, 1, width), (height, 1))
    else:
        x = np.arange(width)
        y = np.arange(height)
        X, Y = np.meshgrid(x, y)
        xc = (width - 1) / 2
        yc = (height - 1) / 2
        d = np.sqrt((X - xc) ** 2 + (Y - yc) ** 2)
        if np.max(d) > 0:
            d = d / np.max(d)
    if softness <= 0.0:
        return (d < s).astype(np.float32)
    mask = np.clip((s - d) / softness + 0.5, 0, 1)
    mask = mask.astype(np.float32)
    return mask
    raise NotImplementedError(
        "Зона «морфинг»: реализуйте make_transition_mask — см. docs/tasks/day4.md."
    )
