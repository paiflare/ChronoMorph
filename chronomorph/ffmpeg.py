"""Тонкая обёртка над ffmpeg.

Системный ffmpeg может отсутствовать (например, на Windows или в чистом
контейнере). Тогда берём бинарник, который поставляет imageio-ffmpeg.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache


class FFmpegError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    explicit = os.environ.get("CHRONOMORPH_FFMPEG")
    if explicit:
        return explicit

    system = shutil.which("ffmpeg")
    if system:
        return system

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise FFmpegError(
            "ffmpeg не найден. Установите системный ffmpeg или пакет "
            "imageio-ffmpeg: pip install imageio-ffmpeg"
        ) from exc


def run(args: list[str]) -> None:
    """Запустить ffmpeg с аргументами. При ошибке — понятное сообщение."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-8:]
        raise FFmpegError(
            "ffmpeg завершился с ошибкой:\n"
            + "\n".join(tail)
            + "\n\nКоманда:\n"
            + " ".join(cmd)
        )


def version() -> str:
    cmd = [ffmpeg_exe(), "-version"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return "unknown"
    return (proc.stdout or "").splitlines()[0] if proc.stdout else "unknown"
