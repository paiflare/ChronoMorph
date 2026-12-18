"""Карты контроля для ControlNet (день 2).

Публичная функция extract_control_maps() выбирает путь по виду карты:

- softedge / canny — считаются на CPU через PIL (зона 1);
- depth / pose — тяжёлый путь через control_maps_aux.py (зона 2).

Каждая карта — обычное изображение-подсказка для ControlNet:
массив (H, W, 3), dtype uint8, построенный из ОРИГИНАЛЬНОГО кадра.
"""

from __future__ import annotations

import numpy as np

from .types import Clip

ALLOWED_KINDS = {"depth", "softedge", "canny", "pose"}


def extract_control_maps(
    clip: Clip,
    kind: str = "depth",
    resolution: int | None = None,
) -> list[np.ndarray]:
    """Извлечь карты контроля из ОРИГИНАЛЬНЫХ кадров клипа.

    Что нужно сделать:
    1. Проверить kind по ALLOWED_KINDS; иначе поднять ValueError
       с понятным сообщением (в тексте ошибки должно быть слово kind).
    2. Для softedge / canny посчитать карты на CPU через PIL:
       - перевести кадр в RGB (Image.fromarray(...).convert("RGB"));
       - при необходимости resize до resolution×resolution;
       - перевести в grayscale, найти границы (ImageFilter.FIND_EDGES,
         для softedge — с GaussianBlur до/после) и вернуть uint8 H×W×3.
    3. Для depth / pose вызвать control_maps_aux.extract_aux_maps(...).
       Импорт control_maps_aux можно сделать лениво внутри функции.
    4. Вернуть список длиной clip.n_frames — по одной карте на кадр.
    """
    # TODO(«КАРТЫ КОНТРОЛЯ: softedge и canny»)
    raise NotImplementedError(
        "Зона «карты контроля»: реализуйте extract_control_maps — "
        "см. docs/tasks/day2.md."
    )
