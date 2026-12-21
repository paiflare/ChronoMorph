"""Чтение и запись видео. Единственное место, где живёт ffmpeg."""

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

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        out_patern = tmp_path / "frame_%04d.png"

        args = ["-ss", str(start)]
        if duration is not None:
            args.extend(["-t", str(duration)])
        args.extend(["-i", str(path), "-vf", _frame_filter(resolution, fps), "-frames:v", str(max_frames), str(out_patern)])

        ffmpeg.run(args)

        frame_files = sorted(tmp_path.glob("frame_*.png"))
        frames = []
        for f in frame_files:
            with Image.open(f) as img:
                frames.append(np.array(img.convert("RGB"), dtype = np.uint8))

    if not frames:
        raise RuntimeError("Не удалось извлечь ни одного кадра")
    
    return Clip(frames, fps, path)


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

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        for i, frame in enumerate(frames):
            Image.fromarray(frame).save(tmp_path / f"frame_{i:04d}.png")

        args = ["-framerate", str(fps), "-i", str(tmp_path / "frame_%04d.png")]

        if audio_source is not None:
            args.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"])

        args.extend(["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)])

        ffmpeg.run(args)
    
    return path


def save_scrinshots(
    frames: list[np.ndarray],
    path: str | Path,
) -> Path:
    """Взять 5 кадров для метрики"""
    if not frames:
        raise ValueError("Нечего сохранять: список кадров пуст")

    path = Path(path)
    path = path.with_name(f"{path.stem}{'_screenshots'}.jpg")
    path.parent.mkdir(parents=True, exist_ok=True)

    count = min(5, len(frames))
    indices = np.linspace(0, len(frames) - 1, count, dtype=int)
    selected_frames = [frames[i] for i in indices]

    result = np.hstack(selected_frames)
    Image.fromarray(result).save(path)
    
    return path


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
