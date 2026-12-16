"""Метрики качества.

ЗОНА «РЕНДЕР и МЕТРИКА» (день 1): flicker и write_report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def flicker(frames: list[np.ndarray]) -> float:
    """Средняя разница соседних кадров в градациях серого, 0..1."""

    # TODO(«РЕНДЕР и МЕТРИКА»)
    raise NotImplementedError(
        "Зона «Рендер и метрика»: реализуйте metrics.flicker — "
        "см. docs/tasks/day1.md."
    )


def write_report(path: str | Path, payload: dict) -> Path:
    """Записать словарь в JSON, создав папки."""

    # TODO(«РЕНДЕР и МЕТРИКА»)
    raise NotImplementedError(
        "Зона «Рендер и метрика»: реализуйте metrics.write_report — "
        "см. docs/tasks/day1.md."
    )
