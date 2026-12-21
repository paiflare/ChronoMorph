"""Расписание стиля по времени.
"""

from __future__ import annotations

from .config import AppConfig
from .morph import slerp
from .types import FramePlan


def ease_linear(x: float) -> float:
    return float(x)


def ease_smoothstep(x: float) -> float:
    """Плавный старт и финиш: 3x^2 - 2x^3."""
    x = min(1.0, max(0.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def ease_in_cubic(x: float) -> float:
    """Медленный старт, быстрый финиш."""
    # TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
    raise NotImplementedError(
        "Зона «время»: реализуйте ease_in_cubic — см. docs/tasks/day4.md."
    )


def ease_out_cubic(x: float) -> float:
    """Быстрый старт, медленный финиш."""
    # TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
    raise NotImplementedError(
        "Зона «время»: реализуйте ease_out_cubic — см. docs/tasks/day4.md."
    )


def ease_in_out_cubic(x: float) -> float:
    """Плавный старт и финиш на кубической кривой."""
    # TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
    raise NotImplementedError(
        "Зона «время»: реализуйте ease_in_out_cubic — см. docs/tasks/day4.md."
    )


def ease_cosine(x: float) -> float:
    """Косинусное сглаживание."""
    # TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
    raise NotImplementedError(
        "Зона «время»: реализуйте ease_cosine — см. docs/tasks/day4.md."
    )


def build_plan(n_frames: int, cfg: AppConfig) -> list[FramePlan]:
    """Построить план на каждый кадр."""
    if len(cfg.timeline) > 1:
        raise NotImplementedError(
            "Переходы между стилями появятся в день 4. "
            "Сейчас в timeline должен быть один стиль."
        )
    frame_plans : list[FramePlan]=[]
    fps=cfg.fps
    style=cfg.styles[cfg.timeline[0].style]

    for i in range(n_frames):
        frame=FramePlan(
            index=i,
            time=i/fps,
            prompt=style.prompt,
            negative=style.negative
        )
        frame_plans.append(frame)
    
    return frame_plans


# TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
# Расширьте build_plan на несколько стилей: переходы по timeline, все easing,
# prompt_b/negative_b, края таймлайна. В режиме morph.mode == "lora" для
# перехода заполните frame_plan.loras через morph.blend_weights(...).
# См. docs/tasks/day4.md.

