"""Расписание стиля по времени.
"""

from __future__ import annotations

from .config import AppConfig
# from .morph import slerp
from .types import FramePlan
import math
from .morph import blend_weights

def ease_linear(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return float(x)


def ease_smoothstep(x: float) -> float:
    """Плавный старт и финиш: 3x^2 - 2x^3."""
    x = min(1.0, max(0.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def ease_in_cubic(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x**3


def ease_out_cubic(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1-(1-x)**3



def ease_in_out_cubic(x: float) -> float:
    x = min(1.0, max(0.0, x))
    if(x<0.5):
        return 4*(x**3)
    else:
        return (1-((2-2*x)**3)/2)

def ease_cosine(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return (1-math.cos(math.pi*x))/2



def build_plan(n_frames: int, cfg: AppConfig) -> list[FramePlan]:
    """Построить план на каждый кадр."""
    easings = {
    "linear": ease_linear,
    "smoothstep": ease_smoothstep,
    "ease_in": ease_in_cubic,
    "ease_out": ease_out_cubic,
    "ease_in_out": ease_in_out_cubic,
    "cosine": ease_cosine
    }
    easing=easings[cfg.morph.easing]
    frame_plans : list[FramePlan]=[]
    fps=cfg.fps
    j=0
    for i in range(n_frames):
        t=i/fps
        while(j+1<len(cfg.timeline) and cfg.timeline[j+1].t <= t):
            j+=1
        style=cfg.styles[cfg.timeline[j].style]
    
        frame=FramePlan(
            index=i,
            time=i/fps,
            prompt=style.prompt,
            negative=style.negative
        )
        if(t > cfg.timeline[0].t and j + 1 < len(cfg.timeline)):
            a=cfg.timeline[j]
            b=cfg.timeline[j+1]
            style_b=cfg.styles[cfg.timeline[j+1].style]

            u = (t-a.t)/(b.t-a.t)

            frame.prompt_b=style_b.prompt
            frame.negative_b=style_b.negative
            frame.s=easing(u)

            if(cfg.morph.mode=="lora" and frame.s>0.0 and frame.s<1):
                weight_a={}
                weight_b={}

                if (a.style in cfg.lora.adapters): 
                    weight_a[a.style]=1
                if(b.style in cfg.lora.adapters):
                    weight_b[b.style]=1
                frame.loras=blend_weights(weight_a,weight_b,frame.s)


        frame_plans.append(frame)
    
    return frame_plans


# TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
# Расширьте build_plan на несколько стилей: переходы по timeline, все easing,
# prompt_b/negative_b, края таймлайна. В режиме morph.mode == "lora" для
# перехода заполните frame_plan.loras через morph.blend_weights(...).
# См. docs/tasks/day4.md.

