"""Общие типы проекта.

Все модули общаются друг с другом только через эти структуры.
Это и есть «слабый контракт»: день 2-8 добавляют поведение, но не меняют
форму данных.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Clip:
    """Набор кадров + метаданные исходного файла.

    frames: список массивов HxWx3, uint8, RGB.
    source_path: исходный mp4 — из него при сборке берётся звук.
    """

    frames: list[np.ndarray]
    fps: float
    source_path: Path | None = None

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def height(self) -> int:
        return int(self.frames[0].shape[0])

    @property
    def width(self) -> int:
        return int(self.frames[0].shape[1])


@dataclass
class StyleSpec:
    """Описание одного стиля.

    prompt/negative — текстовое условие.
    lora — путь или HF-id адаптера (если используется).
    """

    name: str
    prompt: str
    negative: str = ""
    lora: str | None = None


@dataclass
class TimelinePoint:
    """Точка на таймлайне: с этого времени действует стиль."""

    t: float
    style: str


@dataclass
class FramePlan:
    """Что делать с конкретным кадром.

    s — позиция внутри перехода (0.0 = стиль A, 1.0 = стиль B).
    loras — веса адаптеров на этот кадр.
    """

    index: int
    time: float
    s: float = 0.0
    prompt: str = ""
    negative: str = ""
    loras: dict[str, float] = field(default_factory=dict)
    # Второй промпт для перехода. Пусто = кадр в одном стиле.
    # Если задано и 0 < s < 1, кадр — переход prompt -> prompt_b со степенью s.
    prompt_b: str = ""
    negative_b: str = ""
