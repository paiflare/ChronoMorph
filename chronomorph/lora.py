"""Помощники для LoRA (день 3)."""

from __future__ import annotations

from .config import AppConfig
from .types import FramePlan


def frame_loras(frame_plan: FramePlan, cfg: AppConfig) -> dict[str, float]:
   """Вернуть веса LoRA-адаптеров для кадра."""

   # TODO(«СТИЛЬ»)
   if not cfg.lora.enabled:
      return {}
   
   if frame_plan.loras:
      result: dict[str, float] = {}
      for name, weight in frame_plan.loras.items():
         if weight > 0:
            result[name] = weight
      return result

   
   for name, style in cfg.styles.items():
      if (style.prompt == frame_plan.prompt) and (name in cfg.lora.adapters):
         return {name: 1.0}

   return {}
   
   raise NotImplementedError(
        "Зона «стиль»: реализуйте frame_loras — см. docs/tasks/day3.md."
   )
