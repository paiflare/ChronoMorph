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
    if(overlap>0):
        weights=crossfade_weights(overlap)
    if(len(frames)!=len(windows)):
        raise ValueError("Frames and windows have diffirient sizes")
    for i in range(len(frames)):
        if(2*overlap>len(frames[i])):
            raise ValueError("К сожалению алгоритм уверенно работает при 2 * overlap <= len(frames[i])")
    if not frames:
        return []
    
    res : list=[]
    for i in range(overlap):
        res.append(frames[0][i])
    
    for i in range(len(frames)):
        if(windows[i][1]-windows[i][0] != len(frames[i])):
            raise ValueError("Размер окна не совподает с соответствующим набором кадров")
        for j in range(overlap,len(frames[i])-overlap):
            res.append(frames[i][j])
        if (i!=len(frames)-1):
            for j in range(overlap):
                res.append(blend_frames(frames[i][j+(len(frames[i])-overlap)],frames[i+1][j],weights[j]))
        else:
            for j in range(len(frames[i])-overlap,len(frames[i])):
                res.append(frames[i][j])

    return res
