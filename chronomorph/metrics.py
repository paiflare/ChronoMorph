"""Метрики качества.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def flicker(frames: list[np.ndarray]) -> float:
    """Средняя разница соседних кадров в градациях серого, 0..1."""
    if len(frames) <= 1:
        return 0.0
    frames = np.stack(frames, axis=0).astype(np.float32)
    cofficients = np.array((0.299, 0.587, 0.114), dtype=np.float32)
    frames = np.sum(frames * cofficients, axis=-1)
    frames_flick = np.diff(frames, axis=0)
    flick_mae = np.abs(frames_flick).mean()
    flick = flick_mae / 255
    return float(flick)


def write_report(path: str | Path, payload: dict) -> Path:
    """Записать словарь в JSON, создав папки."""
    if type(path) is str:
        path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    dump = json.dumps(payload, ensure_ascii=False, indent=4)
    path.write_text(dump, encoding="utf-8")
    return path


def psnr(a, b) -> float:
    """Peak Signal-to-Noise Ratio между двумя массивами/кадрами.

    Считается в шкале 0..255: 10·log10(255² / MSE). Больше — ближе.
    Одинаковые массивы — бесконечность (или очень большое число).
    """
    # TODO(«ИЗМЕРЕНИЕ»)
    raise NotImplementedError(
        "Зона «измерение»: реализуйте psnr — см. docs/tasks/day7.md."
    )


def structure(original, result) -> dict:
    """Насколько результат сохранил содержание/структуру оригинала.

    Сравнивает кадры результата с соответствующими кадрами оригинала через
    psnr (при разном размере кадры приводятся к размеру оригинала) и
    возвращает среднее: {"psnr": float, "frames": int}.
    """
    # TODO(«ИЗМЕРЕНИЕ»)
    raise NotImplementedError(
        "Зона «измерение»: реализуйте structure — см. docs/tasks/day7.md."
    )
