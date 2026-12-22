"""AnimateDiff-бэкенд: временно согласованная генерация окнами (день 5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import AppConfig, PROJECT_ROOT
from ..types import Clip, FramePlan
from .base import Progress
from pathlib import Path
from chronomorph import lora

MOTION_ADAPTER_ID = "guoyww/animatediff-motion-adapter-v1-5-2"


@dataclass(frozen=True)
class StylePass:
    """Одно условие стиля, под которым рендерится всё окно."""

    prompt: str
    negative: str = ""


@dataclass(frozen=True)
class FrameRecipe:
    """Как собрать конкретный кадр окна из стилевых проходов.

    style_b is None — кадр берётся из прохода style_a как есть.
    Иначе кадр — смесь style_a и style_b с весом s (0 < s < 1).
    """

    style_a: StylePass
    style_b: StylePass | None = None
    s: float = 0.0


def plan_window_styles(
        window_plan: list[FramePlan],
) -> tuple[list[StylePass], list[FrameRecipe]]:
    """Определить стилевые проходы и рецепты кадров для одного окна.

    В окне может быть один стиль, один переход A -> B или несколько
    переходов A -> B -> C. Поэтому сначала собираем все уникальные условия
    стиля в порядке первого появления, затем для каждого кадра окна
    возвращаем рецепт: чисто style_a, чисто style_b (при s >= 1) или
    смесь style_a/style_b с весом s (при 0 < s < 1 и заданном prompt_b).

    Возвращает (styles, recipes), где len(recipes) == len(window_plan).
    Пустой план -> ([], []).
    """
    # TODO(«ДВИЖЕНИЕ: СТИЛИ ОКНА»)
    raise NotImplementedError(
        "Зона «движение»: реализуйте plan_window_styles — "
        "см. docs/tasks/day5.md."
    )


class AnimateDiffRenderer:
    name = "animatediff"

    def __init__(self, cfg: AppConfig) -> None:
        """Запомнить конфиг и подготовить пустые поля для ленивой загрузки."""
        self.cfg = cfg
        self._pipe = None
        self._torch = None
        self._device = "cpu"
        self._pipe_flag = False

    def _load(self) -> None:
        """Лениво загрузить MotionAdapter, пайплайн и LoRA-адаптеры.

        Нужны torch и diffusers; импорты — внутри метода.
        Поддержите video-to-video пайплайн с фолбэком на обычный AnimateDiff,
        загрузку LoRA из cfg.lora.adapters и low_vram-режим.
        """
        try:
            import torch
            import diffusers
            self._torch = torch
        except ImportError as e:
            raise RuntimeError("Ошибка импорта библиотек AnimateDiffRenderer._load") from e
        cuda = torch.cuda.is_available()
        self._device = "cuda" if cuda else "cpu"
        dtype = torch.float16 if cuda else torch.float32
        motion_adapter = diffusers.MotionAdapter.from_pretrained(
            MOTION_ADAPTER_ID, torch_dtype=dtype
        )
        pipeline = getattr(diffusers, "AnimateDiffVideoToVideoPipeline", None)
        self._pipe_flag = pipeline is not None
        if not self._pipe_flag:
            pipeline = diffusers.AnimateDiffPipeline
        pipe = pipeline.from_pretrained(self.cfg.render.model_id, motion_adapter=motion_adapter, torch_dtype=dtype)
        if self.cfg.lora.enabled:
            for key, value in self.cfg.lora.adapters.items():
                lora_path = Path(value)
                if not lora_path.is_file():
                    lora_path = PROJECT_ROOT / lora_path
                    if not lora_path.is_file():
                        raise FileNotFoundError(f"Не удалось найты веса Lora адаптера:{key} по пути:{lora_path}")
                pipe.load_lora_weights(lora_path, adapter_name=key)
        if self.cfg.render.low_vram:
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()
        pipe.to(self._device)
        self._pipe = pipe

    def _set_adapters(self, frame_plan: FramePlan, cfg: AppConfig) -> None:
        """Выставить LoRA-адаптеры под конкретный кадр/план."""
        weights = lora.frame_loras(frame_plan, cfg)
        if not weights:
            return
        keys = list(weights.keys())
        values = list(weights.values())
        self._pipe.set_adapters(keys, values)

    def _run_window(
            self,
            cfg: AppConfig,
            frames: list[np.ndarray],
            prompt: str,
            negative: str,
            seed: int,
    ) -> list[np.ndarray]:
        """Отрендерить одно окно кадров одним промптом.

        Вернуть список кадров той же длины, что и frames, в uint8 RGB.
        """
        # TODO(«ДВИЖЕНИЕ: ОКНО»)
        raise NotImplementedError(
            "Зона «движение»: реализуйте AnimateDiffRenderer._run_window — "
            "см. docs/tasks/day5.md."
        )

    def render(
            self,
            clip: Clip,
            plan: list[FramePlan],
            cfg: AppConfig,
            progress: Progress | None = None,
            control_maps: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """Отрендерить клип окнами и склеить их кроссфейдом."""
        # TODO(«ДВИЖЕНИЕ: РЕНДЕР»)
        raise NotImplementedError(
            "Зона «движение»: реализуйте AnimateDiffRenderer.render — "
            "см. docs/tasks/day5.md."
        )
