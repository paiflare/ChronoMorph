"""CPU-бэкенд без нейросетей.

ЗОНА «РЕНДЕР и МЕТРИКА» (день 1). Реализуйте render и _stylize по
docs/tasks/day1.md: детерминированная стилизация, зависящая от промпта.
"""

from __future__ import annotations

import time

import numpy as np

from ..config import AppConfig
from ..types import Clip, FramePlan
from .base import Progress


class MockRenderer:
    name = "mock"

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def render(
        self,
        clip: Clip,
        plan: list[FramePlan],
        cfg: AppConfig,
        progress: Progress | None = None,
        control_maps: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        # TODO(«РЕНДЕР и МЕТРИКА»)
        raise NotImplementedError(
            "Зона «Рендер и метрика»: реализуйте MockRenderer.render — "
            "см. docs/tasks/day1.md."
        )

    @staticmethod
    def _stylize(frame: np.ndarray, prompt: str) -> np.ndarray:
        # TODO(«РЕНДЕР и МЕТРИКА»)
        raise NotImplementedError(
            "Зона «Рендер и метрика»: реализуйте MockRenderer._stylize — "
            "см. docs/tasks/day1.md."
        )
