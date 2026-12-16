from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from ..config import AppConfig
from ..types import Clip, FramePlan

Progress = Callable[[int, int, float], None]


class Renderer(Protocol):
    """Контракт любого бэкенда.

    Пайплайн не знает, mock это, SD1.5 или AnimateDiff. Ему важно только, что
    на выходе список кадров той же длины и размера.

    control_maps — карты контроля, по одной на кадр, или None.
    """

    name: str

    def render(
        self,
        clip: Clip,
        plan: list[FramePlan],
        cfg: AppConfig,
        progress: Progress | None = None,
        control_maps: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        ...


def build_renderer(cfg: AppConfig) -> Renderer:
    if cfg.backend == "mock":
        from .mock import MockRenderer

        return MockRenderer(cfg)
    if cfg.backend == "sd15":
        from .sd15 import SD15Renderer

        return SD15Renderer(cfg)
    if cfg.backend == "animatediff":
        from .animatediff import AnimateDiffRenderer

        return AnimateDiffRenderer(cfg)
    raise ValueError(f"Неизвестный backend: {cfg.backend}")


__all__ = ["Renderer", "build_renderer", "Progress"]
