"""Оркестрация генерации: какой бэкенд, какие карты, какие окна.

Здесь нет математики — только порядок вызовов. Что именно включено, решает
конфиг: включённые слои.
"""

from __future__ import annotations

import time

import numpy as np

from .backends.base import build_renderer
from .config import AppConfig
from .types import Clip, FramePlan


def _progress(index: int, total: int, elapsed: float) -> None:
    if total <= 8 or (index + 1) % 5 == 0 or index + 1 == total:
        print(f"    frame {index + 1}/{total}  {elapsed:6.1f}s")


def generate(clip: Clip, plan: list[FramePlan], cfg: AppConfig) -> list[np.ndarray]:
    maps = None
    if cfg.controlnet.enabled:
        from . import control_maps

        print(f"    control maps: {cfg.controlnet.kind}")
        maps = control_maps.extract_control_maps(
            clip, cfg.controlnet.kind, cfg.resolution
        )

    if cfg.animatediff.enabled:
        from .backends.animatediff import AnimateDiffRenderer

        renderer = AnimateDiffRenderer(cfg)
    else:
        renderer = build_renderer(cfg)

    started = time.time()
    frames = renderer.render(clip, plan, cfg, progress=_progress, control_maps=maps)
    elapsed = time.time() - started
    print(f"    backend={renderer.name}: {len(frames)} frames in {elapsed:.1f}s")
    return frames
