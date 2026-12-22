"""Нарезка видео на окна.
"""

from __future__ import annotations

import numpy as np
from .morph import blend_frames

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
    if(length<=0):
        raise ValueError("Length should be natural number")

    res=np.ndarray(length,dtype=np.float32)
    for i in range(length):
        res[i]=(i+1.0)/(length+1)
    
    return res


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
    if len(frames) != len(windows):
        raise ValueError("Frames and windows have diffirient sizes")
    for (start, end), group in zip(windows, frames):
        if end - start != len(group):
            raise ValueError("Размер окна не совпадает с соответствующим набором кадров")
    if not windows:
        return []

    res: list = list(frames[0])
    for i in range(1, len(windows)):
        prev_end = windows[i - 1][1]
        start, end = windows[i]
        overlap_len = max(0, min(prev_end, end) - start)
        weights = crossfade_weights(overlap_len) if overlap_len > 0 else []
        for j in range(overlap_len):
            res[start + j] = blend_frames(
                res[start + j], frames[i][j], float(weights[j])
            )
        for j in range(overlap_len, len(frames[i])):
            res.append(frames[i][j])

    return res
