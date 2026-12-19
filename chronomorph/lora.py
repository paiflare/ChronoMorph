"""Помощники для LoRA (день 3)."""

from __future__ import annotations

from .config import AppConfig
from .types import FramePlan


def frame_loras(frame_plan: FramePlan, cfg: AppConfig) -> dict[str, float]:
    """Вернуть веса LoRA-адаптеров для кадра.

    Шаги:
      1. Если cfg.lora.enabled == False — вернуть {}.
      2. Если в frame_plan.loras уже заданы веса — вернуть словарь
         {str(name): float(weight)} только для весов > 0.
      3. Иначе найти стиль из cfg.styles, у которого style.prompt совпадает
         с frame_plan.prompt и имя стиля есть в cfg.lora.adapters;
         вернуть {name: 1.0}.
      4. Если ничего не найдено — вернуть {}.
    """
    # TODO(«СТИЛЬ»)
    raise NotImplementedError(
        "Зона «стиль»: реализуйте frame_loras — см. docs/tasks/day3.md."
    )
