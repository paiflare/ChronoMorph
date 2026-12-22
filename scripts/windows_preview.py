#!/usr/bin/env python3
"""Предпросмотр нарезки видео на окна AnimateDiff (день 5).

Запуск:
  python scripts/windows_preview.py --config configs/day5.yaml \
      --frames 40 --out outputs/day5/windows.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronomorph.config import load_config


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
    # TODO(«ПРЕДПРОСМОТР ОКОН»)
    raise NotImplementedError(
        "Зона «предпросмотр окон»: реализуйте window_rows — "
        "см. docs/tasks/day5.md."
    )


def write_preview(rows: list[dict], path: str | Path) -> Path:
    """Записать таблицу окон в CSV, создав папки."""
    # TODO(«ПРЕДПРОСМОТР ОКОН»)
    raise NotImplementedError(
        "Зона «предпросмотр окон»: реализуйте write_preview — "
        "см. docs/tasks/day5.md."
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    rows = window_rows(cfg, args.frames)
    out = write_preview(rows, args.out)
    print(f"windows: {len(rows)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
