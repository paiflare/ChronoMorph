"""Диагностика окружения: что установлено, что видит GPU, где веса.
"""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

from . import ffmpeg
from .config import PROJECT_ROOT

CHECK = "ok"
WARN = "!!"
FAIL = "xx"


def _line(label: str, value: str, status: str = CHECK) -> None:
    print(f"[{status}] {label:<18} {value}")


def run_doctor(smoke: bool = False) -> int:
    """Напечатать отчёт об окружении."""
    ok = True

    _line("python", f"{platform.python_version()} ({sys.executable})")
    _line("platform", f"{platform.system()} {platform.machine()}")

    try:
        _line("ffmpeg", ffmpeg.version())
    except Exception as exc:  # noqa: BLE001
        _line("ffmpeg", str(exc), FAIL)
        ok = False

    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        _line(
            "torch",
            f"{torch.__version__} (cuda={cuda})",
            CHECK if cuda else WARN,
        )
        if cuda:
            _line("cuda", torch.cuda.get_device_name(0))
    except ImportError:
        _line("torch", "не установлен (CPU-режим: --backend mock)", WARN)

    for module in ("diffusers", "transformers", "accelerate"):
        try:
            imported = __import__(module)
            _line(module, getattr(imported, "__version__", "ok"))
        except ImportError:
            _line(module, "не установлен", WARN)

    cache = Path.home() / ".cache" / "huggingface" / "hub"
    if cache.exists():
        _line("weights", f"кэш найден: {cache}")
    else:
        _line("weights", "кэш пуст: python -m chronomorph fetch --set sd15", WARN)

    try:
        free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1e9
        _line("disk", f"{free_gb:.1f} GB свободно")
    except OSError as exc:  # noqa: BLE001
        _line("disk", str(exc), WARN)

    for name in ("base", "day1"):
        path = PROJECT_ROOT / "configs" / f"{name}.yaml"
        _line(f"config {name}", str(path), CHECK if path.exists() else FAIL)
        if not path.exists():
            ok = False

    if smoke:
        try:
            import torch  # noqa: F401
            from diffusers import StableDiffusionImg2ImgPipeline  # noqa: F401

            _line("smoke", "SD1.5 импортируется; запустите run --config configs/day1.yaml")
        except Exception as exc:  # noqa: BLE001
            _line("smoke", f"недоступно: {exc}", WARN)

    return 0 if ok else 1
