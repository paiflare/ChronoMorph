#!/usr/bin/env python3
"""Абляции: что даёт каждый слой (день 7).

Запуск: python scripts/ablate.py --input data/clips/demo.mp4 --backend mock
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Прогнать конфиги дней 1-6 и собрать таблицу flicker + PSNR."
    )
    parser.add_argument("--input", default="data/clips/demo.mp4")
    parser.add_argument("--out", default="docs/reports/day7.md")
    parser.add_argument("--backend", choices=["mock", "sd15"], default="mock")
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> None:
    build_parser().parse_args(argv)
    # TODO(«ИЗМЕРЕНИЕ»)
    # Пройдитесь по day1..day6, для каждого дня запустите pipeline, посчитайте
    # flicker(результат) и structure(оригинал, результат)["psnr"], соберите
    # markdown-таблицу и запишите её в --out. См. docs/tasks/day7.md.
    raise NotImplementedError(
        "Зона «измерение»: реализуйте ablate.py — см. docs/tasks/day7.md."
    )


if __name__ == "__main__":
    main()
