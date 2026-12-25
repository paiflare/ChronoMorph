"""Метрики качества.
"""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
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
    if(a.shape != b.shape):
        raise ValueError("Разные размеры кадров")

    a=a.astype(np.float32)
    b=b.astype(np.float32)
    dif=np.square(a-b)
    dif=np.mean(dif)
    if(dif==0):
        return float("inf")
    dif=10*np.log10(255*255/dif)
    return float(dif)


def structure(original, result) -> dict:
    """Насколько результат сохранил содержание/структуру оригинала.

    Сравнивает кадры результата с соответствующими кадрами оригинала через
    psnr (при разном размере кадры приводятся к размеру оригинала) и
    возвращает среднее: {"psnr": float, "frames": int}.
    """
    if not original or not result:
        return {"psnr": float("inf"), "frames": 0}

    factor = max(1, round(len(result) / len(original)))
    n = min(len(original), len(result))
    total = 0.0

    for i in range(n):
        frame_orig = original[i]
        frame_res = result[min(i * factor, len(result) - 1)]

        if frame_orig.shape != frame_res.shape:
            frame_res = np.asarray(
                Image.fromarray(frame_res).resize(
                    (frame_orig.shape[1], frame_orig.shape[0])
                )
            )

        total += psnr(frame_orig, frame_res)

    return {"psnr": round(total / n, 3), "frames": n}
