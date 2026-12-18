"""Нарезка видео на окна.

ЗОНА «ВРЕМЯ и ИНТЕГРАЦИЯ» (день 1): plan_windows.
"""

from __future__ import annotations


def plan_windows(n_frames: int, window: int = 16, overlap: int = 4) -> list[tuple[int, int]]:
    """Разбить n кадров на перекрывающиеся окна [start, end)."""

    # TODO(«ВРЕМЯ и ИНТЕГРАЦИЯ»)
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
