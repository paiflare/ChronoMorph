"""Чтение и запись видео. Единственное место, где живёт ffmpeg.

ЗОНА «ВИДЕО» (день 1). Реализуйте load_video и save_video по
docs/tasks/day1.md. make_test_clip и _frame_filter уже готовы — их не трогаем.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import ffmpeg
from .types import Clip


def _frame_filter(size: int, fps: float) -> str:
    return (
        f"fps={fps:g},"
        f"scale={size}:{size}:force_original_aspect_ratio=decrease,"
        f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:color=black,"
        "setsar=1"
    )


def load_video(
    path: str | Path,
    fps: float = 8.0,
    resolution: int = 512,
    max_frames: int = 40,
    start: float = 0.0,
    duration: float | None = None,
) -> Clip:
    """Вырезать из видео ровно нужные кадры."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Видео не найдено: {path}")
    if max_frames < 1:
        raise ValueError("max_frames должен быть >= 1")

    # TODO(«ВИДЕО»)
    raise NotImplementedError(
        "Зона «Видео»: реализуйте load_video — см. docs/tasks/day1.md."
    )


def save_video(
    frames: list[np.ndarray],
    path: str | Path,
    fps: float = 8.0,
    audio_source: str | Path | None = None,
) -> Path:
    """Собрать кадры в mp4 и подставить звук."""
    if not frames:
        raise ValueError("Нечего сохранять: список кадров пуст")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # TODO(«ВИДЕО»)
    raise NotImplementedError(
        "Зона «Видео»: реализуйте save_video — см. docs/tasks/day1.md."
    )


def make_test_clip(
    path: str | Path,
    seconds: float = 3.0,
    fps: float = 8.0,
    size: int = 512,
    force: bool = False,
) -> Path:
    """Синтетический клип для тестов и demo-режима: движение + звук."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0 and not force:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(
        [
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={size}x{size}:rate={fps:g}:duration={seconds:g}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={seconds:g}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ]
    )
    return path
