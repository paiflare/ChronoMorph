"""Реальный бэкенд: SD 1.5 img2img.

ЗОНА «РЕНДЕР» (день 1): базовый img2img. torch/diffusers импортируются
лениво, чтобы CPU-тесты работали без них.
"""

from __future__ import annotations

import numpy as np

from ..config import AppConfig
from ..types import Clip, FramePlan
from .base import Progress


class SD15Renderer:
    name = "sd15"

    def __init__(self, cfg: AppConfig) -> None:
        # TODO(«РЕНДЕР»)
        raise NotImplementedError(
            "Зона «Рендер»: реализуйте SD15Renderer — см. docs/tasks/day1.md."
        )

    def render(
        self,
        clip: Clip,
        plan: list[FramePlan],
        cfg: AppConfig,
        progress: Progress | None = None,
        control_maps: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        # TODO(«РЕНДЕР»)
        raise NotImplementedError(
            "Зона «Рендер»: реализуйте SD15Renderer.render — "
            "см. docs/tasks/day1.md."
        )
