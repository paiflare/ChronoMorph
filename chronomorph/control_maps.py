"""Карты контроля для ControlNet (день 2).

Публичная функция extract_control_maps() выбирает путь по виду карты:

- softedge / canny — считаются на CPU через PIL (зона 1);
- depth / pose — тяжёлый путь через control_maps_aux.py (зона 2).

Каждая карта — обычное изображение-подсказка для ControlNet:
массив (H, W, 3), dtype uint8, построенный из ОРИГИНАЛЬНОГО кадра.
"""

from __future__ import annotations

import numpy as np

from PIL import Image, ImageFilter

from .types import Clip

ALLOWED_KINDS = {"depth", "softedge", "canny", "pose"}


def extract_control_maps(
    clip: Clip,
    kind: str = "depth",
    resolution: int | None = None,
) -> list[np.ndarray]:
    """Извлечь карты контроля из ОРИГИНАЛЬНЫХ кадров клипа."""

    # TODO(«КАРТЫ КОНТРОЛЯ: softedge и canny»)
    if kind not in ALLOWED_KINDS:
        raise ValueError(f"Такого kind не существует {kind}")

    if kind in {"softedge", "canny"}:
        processed_frames = []

        for frame in clip.frames:
            img = Image.fromarray(frame).convert("RGB")

            if resolution is not None:
                img = img.resize((resolution, resolution))
            
            img = img.convert("L")

            if kind == "softedge":
                img = (
                    img.filter(ImageFilter.GaussianBlur(radius=1))
                    .filter(ImageFilter.FIND_EDGES)
                    .filter(ImageFilter.GaussianBlur(radius=2))
                )
                img = np.array(img)
            else :
                border = 32
                img = img.filter(ImageFilter.FIND_EDGES)
                img = np.where(np.array(img) > border, 255, 0).astype(np.uint8)

            if img.ndim == 2:
                img = np.stack([img, img, img], axis = -1)

            processed_frames.append(img)
        return processed_frames
        

    from . import control_maps_aux
    return control_maps_aux.extract_aux_maps(clip, kind, resolution)
