"""CLI: один вход во все команды проекта."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import ffmpeg
from .config import PROJECT_ROOT, ConfigError, config_to_dict, load_config, with_overrides
from .pipeline import run as run_pipeline
from .weights import SETS
from .config import validate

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
    run.add_argument("--morph-mode", choices=["pixel", "lora", "embedding"])
    run.add_argument(
        "--easing",
        choices=[
            "linear",
            "smoothstep",
            "ease_in",
            "ease_out",
            "ease_in_out",
            "cosine",
        ],
    )
    run.add_argument("--transition", choices=["crossfade", "wipe", "radial"])
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план и время, ничего не рендерить.",
    )
    run.add_argument(
        "--upscale",
        action="store_true",
        help="Увеличить разрешение видео в 2 раза."
    )
    run.add_argument(
        "--rife",
        action="store_true",
        help="Увеличить количество кадров в 2 раза"
    )
    run.add_argument(
        "--color",
        action="store_true",
        help="Включить цветовое согласование кадров."
    )
    run.add_argument(
        "--no-audio",
        action="store_true",
        help="Выключить звук"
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


def _print_run_summary(cfg) -> None:
    """Вывести финальные параметры, с которыми запускается пайплайн.

    Источник тот же, что и для metrics.json — `config_to_dict(cfg)`.
    """
    d = config_to_dict(cfg)
    r, cn, lo, ad, mo, pp, me = (
        d["render"],
        d["controlnet"],
        d["lora"],
        d["animatediff"],
        d["morph"],
        d["postprocess"],
        d["metrics"],
    )
    print(f"config: {d['source_config']}")
    print(f"backend: {d['backend']}")
    print(f"input: {d['input']}")
    print(f"output: {d['output']}")
    print(
        f"resolution: {d['resolution']}  fps: {d['fps']:g}  "
        f"max_frames: {d['max_frames']}  seed: {d['seed']}"
    )
    print(
        f"render: model_id={r['model_id']} steps={r['steps']} "
        f"guidance={r['guidance']} strength={r['strength']} "
        f"low_vram={r['low_vram']}"
    )
    print(
        f"controlnet: enabled={cn['enabled']} kind={cn['kind']} "
        f"weight={cn['weight']}"
    )
    print(
        f"lora: enabled={lo['enabled']} adapters={lo['adapters']} "
        f"weights={lo['weights']}"
    )
    print(
        f"animatediff: enabled={ad['enabled']} window={ad['window']} "
        f"overlap={ad['overlap']} steps={ad['steps']}"
    )
    print(
        f"morph: mode={mo['mode']} easing={mo['easing']} "
        f"transition={mo['transition']}"
    )
    print(
        f"postprocess: upscale={pp['upscale']} rife={pp['rife']} "
        f"color={pp['color']} audio={pp['audio']}"
    )
    print(
        f"metrics: flicker={me['flicker']} warped={me['warped']} "
        f"style={me['style']} structure={me['structure']}"
    )
    print("timeline:")
    for point in d["timeline"]:
        print(f"  {point['t']:g}s -> {point['style']}")


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if(args.upscale):
        cfg.postprocess.upscale=True
    if(args.rife):
        cfg.postprocess.rife=True
    if(args.color):
        cfg.postprocess.color=True
    if(args.no_audio):
        cfg.postprocess.audio=False
    
    cfg = with_overrides(
        cfg,
        backend=args.backend,
        input=_cli_path(args.input),
        output=_cli_path(args.output),
        max_frames=args.max_frames,
        resolution=args.resolution,
        seed=args.seed,
    )


    if(args.morph_mode is not None):
        cfg.morph.mode=args.morph_mode
    if(args.easing is not None):
        cfg.morph.easing=args.easing
    if(args.transition is not None):
        cfg.morph.transition=args.transition

    validate(cfg)
    _print_run_summary(cfg)

    if args.dry_run:
        from . import io_video, schedule

        clip = io_video.load_video(
            cfg.input,
            fps=cfg.fps,
            resolution=cfg.resolution,
            max_frames=cfg.max_frames,
        )
        plan = schedule.build_plan(clip.n_frames, cfg)
        print(
            f"frames: {clip.n_frames} "
            f"({clip.width}x{clip.height}, {clip.fps:g} fps)"
        )
        print("plan:")
        for frame in plan[:8]:
            extra = ""
            if frame.prompt_b:
                extra = f" -> {frame.prompt_b[:32]} s={frame.s:.2f}"
            print(f"  #{frame.index} t={frame.time:.3f}s {frame.prompt[:40]}{extra}")
        if len(plan) > 8:
            print(f"  ... ({len(plan)} frames)")
        return 0

    run_pipeline(cfg)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from . import io_video

    clip_path = Path(DEFAULT_CLIP)
    if not clip_path.is_absolute():
        clip_path = PROJECT_ROOT / clip_path
    io_video.make_test_clip(
        clip_path,
        seconds=args.seconds,
        fps=8.0,
        size=args.resolution,
    )

    cfg = load_config(PROJECT_ROOT / "configs" / "day1.yaml")
    output = _cli_path(args.output)
    if output is None:
        output = Path(args.output).resolve()
    cfg = with_overrides(
        cfg,
        backend="mock",
        input=clip_path,
        output=output,
        max_frames=args.frames,
        resolution=args.resolution,
    )
    run_pipeline(cfg)
    return 0
