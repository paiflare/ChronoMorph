"""Нарезка видео на окна.

ЗОНА «ВРЕМЯ и ИНТЕГРАЦИЯ» (день 1): plan_windows.
"""

from __future__ import annotations


def plan_windows(n_frames: int, window: int = 16, overlap: int = 4) -> list[tuple[int, int]]:
    """Разбить n кадров на перекрывающиеся окна [start, end)."""

    # TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
    raise NotImplementedError(
        "Зона «Время и интеграция»: реализуйте plan_windows — "
        "см. docs/tasks/day1.md."
    )
