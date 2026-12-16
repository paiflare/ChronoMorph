"""Расписание стиля по времени.

ЗОНА «ВРЕМЯ и ИНТЕГРАЦИЯ» (день 1): build_plan для одного стиля.
"""

from __future__ import annotations

from .config import AppConfig
from .types import FramePlan


def ease_linear(x: float) -> float:
    return float(x)


def ease_smoothstep(x: float) -> float:
    """Плавный старт и финиш: 3x^2 - 2x^3."""
    x = min(1.0, max(0.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def build_plan(n_frames: int, cfg: AppConfig) -> list[FramePlan]:
    """Построить план на каждый кадр."""
    if len(cfg.timeline) > 1:
        raise NotImplementedError(
            "Переходы между стилями появятся в день 4. "
            "Сейчас в timeline должен быть один стиль."
        )

    # TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
    raise NotImplementedError(
        "Зона «Время и интеграция»: реализуйте build_plan — см. docs/tasks/day1.md."
    )
