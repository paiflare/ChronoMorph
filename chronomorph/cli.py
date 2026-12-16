"""CLI: один вход во все команды проекта.

ЗОНА «ПЛАТФОРМА» (день 1): реализуйте _cmd_run и _cmd_demo.
_parser и _cli_path уже готовы.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import ffmpeg
from .config import PROJECT_ROOT, ConfigError, load_config, with_overrides
from .pipeline import run as run_pipeline
from .weights import SETS

DEFAULT_CONFIG = "configs/day1.yaml"
DEFAULT_CLIP = "data/clips/demo.mp4"


def _cli_path(value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chronomorph",
        description="ChronoMorph: стилизация видео с морфингом стилей по таймлайну.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Обработать видео по конфигу.")
    run.add_argument("--config", default=DEFAULT_CONFIG)
    run.add_argument("--backend", choices=["mock", "sd15"])
    run.add_argument("--input", help="Переопределить входное видео.")
    run.add_argument("--output", help="Переопределить выходной mp4.")
    run.add_argument("--max-frames", type=int)
    run.add_argument("--resolution", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план и время, ничего не рендерить.",
    )

    demo = sub.add_parser(
        "demo",
        help="Быстрый сквозной прогон на синтетическом клипе без GPU (mock).",
    )
    demo.add_argument("--output", default="outputs/day1/demo.mp4")
    demo.add_argument("--frames", type=int, default=24)
    demo.add_argument("--resolution", type=int, default=512)
    demo.add_argument("--seconds", type=float, default=3.0)

    doctor = sub.add_parser("doctor", help="Проверить окружение, GPU и веса.")
    doctor.add_argument(
        "--smoke",
        action="store_true",
        help="Дополнительно отрендерить 1 кадр через SD1.5 (нужен GPU/веса).",
    )

    fetch = sub.add_parser("fetch", help="Скачать веса с Hugging Face.")
    fetch.add_argument(
        "--set",
        default="sd15",
        choices=sorted(SETS),
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "demo":
            return _cmd_demo(args)
        if args.command == "doctor":
            from .doctor import run_doctor

            return run_doctor(smoke=args.smoke)
        if args.command == "fetch":
            from .weights import fetch

            fetch(args.set)
            return 0
    except (ConfigError, FileNotFoundError, NotImplementedError, RuntimeError, ffmpeg.FFmpegError) as exc:
        print(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        print("interrupted")
        return 130
    return 1


def _cmd_run(args: argparse.Namespace) -> int:
    # TODO(«ПЛАТФОРМА»)
    raise NotImplementedError(
        "Зона «Платформа»: реализуйте _cmd_run (override-флаги + dry-run) — "
        "см. docs/tasks/day1.md."
    )


def _cmd_demo(args: argparse.Namespace) -> int:
    # TODO(«ПЛАТФОРМА»)
    raise NotImplementedError(
        "Зона «Платформа»: реализуйте _cmd_demo (mock-прогон) — "
        "см. docs/tasks/day1.md."
    )
