"""Пост-обработка: апскейл, интерполяция кадров, цвет (день 6)."""

from __future__ import annotations

import numpy as np
from PIL import Image


from .config import PostprocessConfig


def apply(frames: list[np.ndarray], cfg: PostprocessConfig) -> list[np.ndarray]:
    """Применить включённые шаги пост-обработки."""
    # TODO(«ПОЛИРОВКА»)
    result = [frame.copy() for frame in frames]

    if cfg.upscale:
        result = cpu_upscale(result)

    if cfg.rife:
        result = interpolate_linear(result, 2)

    if (cfg.color) and (len(result) > 1):
        for i in range(1, len(result)):
            result[i] = match_color(result[0], result[i])

    return result


def cpu_upscale(frames: list[np.ndarray]) -> list[np.ndarray]:
    result = []

    for frame in frames:
        img = Image.fromarray(frame.astype(np.uint8))

        new_size = (img.width * 2, img.height * 2)
        resized_img = img.resize(new_size, resample=Image.Resampling.LANCZOS)

        result.append(np.array(resized_img, dtype=np.uint8))

    return result


def match_color(a: np.ndarray, b: np.ndarray):
    """Подтянуть средний цвет и СКО кадра b к кадру a."""

    if a.shape != b.shape:
        raise ValueError(f"Формы массивов должны совпадать, получены {a.shape} и {b.shape}")

    eps = 1e-6
    orig_dtype = b.dtype

    a_float = a.astype(np.float64)
    b_float = b.astype(np.float64)

    axes = (0, 1)

    mean_a = np.mean(a_float, axis=axes, keepdims=True)
    std_a = np.std(a_float, axis=axes, keepdims=True)
    
    mean_b = np.mean(b_float, axis=axes, keepdims=True)
    std_b = np.std(b_float, axis=axes, keepdims=True)

    scale = np.where(std_b > eps, std_a / np.where(std_b > eps, std_b, 1.0), 0.0)

    result = (b_float - mean_b) * scale + mean_a

    if np.issubdtype(orig_dtype, np.integer):
        result = np.round(result)
        result = np.clip(result, 0, 255)

    return result.astype(orig_dtype)
    # TODO(«ПОЛИРОВКА»)


def interpolate_linear(frames: list[np.ndarray], factor: int = 2):
    """Линейная интерполяция кадров (CPU-фолбэк RIFE)."""
    # TODO(«ПОЛИРОВКА»)
    
    if factor < 1:
        raise ValueError(f"Фактор меньше 1, factor: {factor}")
    
    if (factor == 1) or (len(frames) <= 1):
        return [frame.copy() for frame in frames]
    
    result = []

    for i in range(len(frames) - 1):
        orig_dtype = frames[i].dtype

        result.append(frames[i].copy())

        frame0_float = frames[i].astype(np.float64)
        frame1_float = frames[i + 1].astype(np.float64)

        for k in range(1, factor):
            alpha = k / factor

            interp = frame0_float * (1.0 - alpha) + frame1_float * alpha

            if np.issubdtype(orig_dtype, np.integer):
                interp = np.round(interp)
                interp = np.clip(interp, 0, 255)
            
            result.append(interp.astype(orig_dtype))

    result.append(frames[-1].copy())

    return result
