#!/usr/bin/env python3
"""Предпросмотр таймлайна и кривой s(t) (день 4).

Запуск:
  python scripts/morph_preview.py --config configs/day4.yaml \
      --frames 24 --out outputs/day4/timeline.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronomorph.config import load_config
from chronomorph.schedule import build_plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Показать таблицу кадров, s(t) и переходов по конфигу."
    )
    parser.add_argument("--config", default="configs/day4.yaml")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--out", default="outputs/day4/timeline.csv")
    return parser


def timeline_rows(cfg, n_frames: int) -> list[dict]:
    """Собрать строки предпросмотра для n_frames кадров.

    В каждой строке должны быть как минимум:
    frame, time, s, prompt, prompt_b, loras.
    """
    # TODO(«ПРЕДПРОСМОТР ТАЙМЛАЙНА»)
    raise NotImplementedError(
        "Зона «предпросмотр таймлайна»: реализуйте timeline_rows — "
        "см. docs/tasks/day4.md."
    )


def write_preview(rows: list[dict], path: str | Path) -> Path:
    """Записать таблицу предпросмотра в CSV (создать папки)."""
    # TODO(«ПРЕДПРОСМОТР ТАЙМЛАЙНА»)
    raise NotImplementedError(
        "Зона «предпросмотр таймлайна»: реализуйте write_preview — "
        "см. docs/tasks/day4.md."
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    rows = timeline_rows(cfg, args.frames)
    out = write_preview(rows, args.out)
    print(f"timeline: {len(rows)} frames -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
