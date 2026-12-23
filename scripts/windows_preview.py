#!/usr/bin/env python3
"""Предпросмотр нарезки видео на окна AnimateDiff (день 5).

Запуск:
  python scripts/windows_preview.py --config configs/day5.yaml \
      --frames 40 --out outputs/day5/windows.csv
"""

from __future__ import annotations


import csv

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronomorph.config import load_config
from chronomorph.windows import plan_windows
from chronomorph.schedule import build_plan
from chronomorph.backends.animatediff import plan_window_styles

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Показать окна AnimateDiff и параметры перекрытия."
    )
    parser.add_argument("--config", default="configs/day5.yaml")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--out", default="outputs/day5/windows.csv")
    return parser


def window_rows(cfg, n_frames: int | None = None) -> list[dict]:
    """Собрать строки таблицы по окнам из cfg.animatediff.

    В каждой строке должны быть поля:
    index, start, end, length, overlap_prev, styles.

    styles — имена стилей из cfg.styles, которые встречаются в окне
    (включая стиль B перехода), через ", " в порядке появления.
    Постройте план кадров через schedule.build_plan(total, cfg), разрежьте
    его по окнам и используйте animatediff.plan_window_styles.
    """

    promt_to_style={}

    for name,style in cfg.styles.items():
        promt_to_style[style.prompt]=name
    if (n_frames is None):
        n_frames=cfg.max_frames

    res:list[dict]=[]
    window = cfg.animatediff.window
    overlap = cfg.animatediff.overlap

    plan=build_plan(n_frames,cfg)
    windows=plan_windows(n_frames,window,overlap)
    idx=0
    for l,r in windows:
        styles, _ = plan_window_styles(plan[l:r])
        for i in range(len(styles)):
            styles[i]=promt_to_style[styles[i].prompt]
        tmp:dict={}
        tmp['start']=l
        tmp['end']=r
        tmp["length"] = r - l
        tmp['index']=idx
        if(idx==0):
            tmp['overlap_prev']=0
        else:
            tmp['overlap_prev']=overlap
        tmp['styles']=", ".join(styles)
        res.append(tmp)
        idx+=1

    return res


def write_preview(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
        file,
        fieldnames=["index", "start", "end", "length", "overlap_prev", "styles"]
        )
        writer.writeheader()
        writer.writerows(rows)
    
    return path


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    rows = window_rows(cfg, args.frames)
    out = write_preview(rows, args.out)
    print(f"windows: {len(rows)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
