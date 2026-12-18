"""Тяжёлые карты контроля: depth и pose (день 2).

Этот модуль нужен только для kind in {"depth", "pose"}. Пакет controlnet_aux
и модели детекторов не нужны для CPU-тестов, поэтому:
- НЕ импортируйте controlnet_aux на уровне модуля;
- импортируйте его внутри extract_aux_maps();
- если пакета нет — поднимите RuntimeError с подсказкой
  pip install controlnet-aux.
"""


from __future__ import annotations

from PIL import Image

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
    try:
        from controlnet_aux import MidasDetector, OpenposeDetector
    except ImportError:
        raise RuntimeError("Установите: pip install controlnet-aux")

    if(kind=="depth"):
        detector=MidasDetector.from_pretrained("lllyasviel/Annotators")
    elif(kind=="pose"):
        detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
    else:
      raise ValueError("Неизвестный kind")
    res: list[np.ndarray]=[]
    for image in clip.frames:
        frame=Image.fromarray(image)
        if(resolution is not None):
            frame=frame.resize((resolution,resolution))
        
        result=detector(frame)
        result=result.resize(frame.size)
        arr=np.asarray(result.convert("RGB"),dtype=np.uint8)

        res.append(arr)
    return res
