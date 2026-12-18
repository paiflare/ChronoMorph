"""Метрики качества.

ЗОНА «РЕНДЕР и МЕТРИКА» (день 1): flicker и write_report.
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
