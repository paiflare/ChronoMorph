"""CPU-бэкенд без нейросетей. Детерминированная стилизация, зависящая от промпта.
"""

from __future__ import annotations

import time
import hashlib

import numpy as np

from ..config import AppConfig
from ..types import Clip, FramePlan
from .base import Progress
from ..morph import make_transition_mask, blend_frames


class MockRenderer:
    name = "mock"

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def render(
            self,
            clip: Clip,
            plan: list[FramePlan],
            cfg: AppConfig,
            progress: Progress | None = None,
            control_maps: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        # Проверка соответствия количества кадров и количество планов для изменения кадров
        if (len(plan) != clip.n_frames):
            raise ValueError("Количество кадров не совпадает с длиной плана")
        results: list[np.ndarray] = []
        start = time.perf_counter()
        # обработка каждого кадра
        for idx, (frame, frame_plan) in enumerate(zip(clip.frames, plan)):
            styled_a = self._stylize(frame, frame_plan.prompt)
            if (frame_plan.prompt_b is not None) and (0.0 < frame_plan.s < 1.0):
                styled_b = self._stylize(frame, frame_plan.prompt_b)
                transition = cfg.morph.transition
                if transition == "crossfade":
                    styled_frame = blend_frames(styled_a, styled_b, frame_plan.s)
                elif transition in ("wipe", "radial"):
                    mask = make_transition_mask(
                        frame.shape[0], frame.shape[1], frame_plan.s, transition
                    )
                    styled_frame = blend_frames(styled_a, styled_b, frame_plan.s, mask=mask)
                else:
                    styled_frame = styled_a
            else:
                styled_frame = styled_a
            results.append(styled_frame)
            # Вывод прогресса при передаче соответствующей функции
            if progress is not None:
                elapsed = time.perf_counter() - start
                progress(idx, clip.n_frames, elapsed)
        return results

    @staticmethod
    def _stylize(frame: np.ndarray, prompt: str) -> np.ndarray:
        POSTERS_STEP = 32
        USE_POSTERISE = True
        USE_COLOR_CORRECTION = True
        bytes_prompt = prompt.encode("utf-8")
        hash_promt = hashlib.sha256(bytes_prompt)
        bytes_hash = hash_promt.digest()
        bytes_RGB_list = bytes_hash[:3]
        bytes_RGB = np.frombuffer(bytes_RGB_list, np.uint8)
        bytes_RGB = bytes_RGB.astype(np.float32)
        rgb_factors = 0.8 + (bytes_RGB / 255) * 0.4
        image = frame.astype(np.float32)
        if USE_COLOR_CORRECTION:
            corrected_image = np.clip(image * rgb_factors, 0, 255)
        else:
            corrected_image = image
        if USE_POSTERISE:
            corrected_image = (corrected_image // POSTERS_STEP) * POSTERS_STEP
            corrected_image = np.clip(corrected_image, 0, 255)
        stylized_image = corrected_image.astype(np.uint8)
        return stylized_image


# TODO(«РЕНДЕР и МЕТРИКА»)
# Переход в mock: при prompt_b и 0 < s < 1 смешайте две стилизации этого кадра
# с учётом cfg.morph.transition (crossfade / wipe / radial).
# Для lora-режима mock остаётся пиксельным фолбэком.
# Прогресс и проверку длины плана не сломать. См. docs/tasks/day4.md.
