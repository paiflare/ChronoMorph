"""Тяжёлые карты контроля: depth и pose (день 2).

Этот модуль нужен только для kind in {"depth", "pose"}. Пакет controlnet_aux
и модели детекторов не нужны для CPU-тестов, поэтому:
- НЕ импортируйте controlnet_aux на уровне модуля;
- импортируйте его внутри extract_aux_maps();
- если пакета нет — поднимите RuntimeError с подсказкой
  pip install controlnet-aux.
"""

from __future__ import annotations

import numpy as np

from .types import Clip


def extract_aux_maps(
    clip: Clip,
    kind: str,
    resolution: int | None = None,
) -> list[np.ndarray]:
    """Построить карты depth или pose через controlnet_aux (лениво).

    Подсказки:
    - from controlnet_aux import MidasDetector, OpenposeDetector;
    - для depth: MidasDetector.from_pretrained("lllyasviel/Annotators");
    - для pose: OpenposeDetector.from_pretrained("lllyasviel/Annotators");
    - каждый кадр переводится в RGB и при необходимости ресайзится
      до resolution×resolution;
    - detector(image) возвращает PIL-изображение, результат нужно
      привести к np.uint8 H×W×3;
    - вернуть список длиной clip.n_frames.
    """
    # TODO(«КАРТЫ КОНТРОЛЯ: depth и pose»)
    raise NotImplementedError(
        "Зона «карты контроля (depth/pose)»: реализуйте extract_aux_maps — "
        "см. docs/tasks/day2.md."
    )
