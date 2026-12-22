"""Нарезка видео на окна.
"""

from __future__ import annotations

import numpy as np


def plan_windows(n_frames: int, window: int = 16, overlap: int = 4) -> list[tuple[int, int]]:
    """Разбить n кадров на перекрывающиеся окна [start, end)."""

    cur=0
    res : list[tuple[int,int]]=[]
    if(n_frames<=0 or window<=0 or overlap <0):
        raise ValueError(f"Количество кадров должно быть не нулевым")
    if(overlap>=window):
        raise ValueError("Перекрытие должно быть меньше размера окнад")
    
    while(cur+window <=n_frames):
        l=cur
        r=cur+window
        res.append((l,r))
        cur=r-overlap
    
    if(not res or cur+overlap!=n_frames):
        res.append((cur,n_frames))
    
    return res


def crossfade_weights(length: int) -> np.ndarray:
    """Веса правого окна в зоне перекрытия длины length.

    Возвращает float32-массив длины length со строго возрастающими весами
    в диапазоне (0, 1): первый кадр перекрытия почти целиком из левого окна,
    последний — почти целиком из правого.
    """
    # TODO(«ВРЕМЯ: КРОССФЕЙД»)
    raise NotImplementedError(
        "Зона «время»: реализуйте crossfade_weights — см. docs/tasks/day5.md."
    )


def blend_windows(
    windows: list[tuple[int, int]],
    frames: list,
    overlap: int,
) -> list:
    """Склеить окна с кроссфейдом в зоне перекрытия.

    windows — границы окон [start, end);
    frames — список списков кадров, по одному списку на окно;
    overlap — размер перекрытия соседних окон.
    Возвращает плоский список кадров длины последнего end.
    """
    # TODO(«ВРЕМЯ: ОКНА»)
    raise NotImplementedError(
        "Зона «время»: реализуйте blend_windows — см. docs/tasks/day5.md."
    )
