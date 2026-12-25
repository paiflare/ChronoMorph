#!/usr/bin/env python3
"""Абляции: что даёт каждый слой (день 7).

Запуск: python scripts/ablate.py --input data/clips/demo.mp4 --backend mock
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from dataclasses import replace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chronomorph.config import load_config, with_overrides
from chronomorph import generate, io_video, metrics, postprocess, schedule


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Прогнать конфиги дней 1-6 и собрать таблицу flicker + PSNR."
    )
    parser.add_argument("--input", default="data/clips/demo.mp4")
    parser.add_argument("--out", default="docs/reports/day7.md")
    parser.add_argument("--backend", choices=["mock", "sd15"], default="mock")
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--fps", type=float, default=8.0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    day_labels = {
        1: "день 1 (img2img)",
        2: "+ ControlNet",
        3: "+ LoRA",
        4: "+ морфинг",
        5: "+ AnimateDiff",
        6: "+ пост",
    }

    rows: list[str] = [
        "| слой | flicker | structure (PSNR) | время |",
        "|---|---|---|---|",
    ]

    print(f"[init] loading {args.input}")
    clip = io_video.load_video(
        Path(args.input),
        fps=args.fps,
        resolution=args.resolution,
        max_frames=args.max_frames,
    )
    print(f"       {clip.n_frames} frames, {clip.width}x{clip.height}, {clip.fps:g} fps")


    for day, label in day_labels.items():
        config_path = Path(f"configs/day{day}.yaml")
        try:
            cfg = load_config(config_path)
            cfg = with_overrides(
                cfg,
                input=Path(args.input),
                output=Path(f"outputs/ablate_day{day}.mp4"),
                backend=args.backend,
                max_frames=args.max_frames,
                resolution=args.resolution,
                fps=args.fps,
                metrics=replace(cfg.metrics, flicker=True, structure=True),
                animatediff=(
                    replace(cfg.animatediff, enabled=False)
                    if args.backend == "mock" and cfg.animatediff.enabled
                    else cfg.animatediff
                ),
            )

            started = time.time()
            print(f"\n=== День {day}: {label} ===")

            print("[1/3] planning")
            plan = schedule.build_plan(clip.n_frames, cfg)

            print(f"[2/3] rendering (backend={cfg.backend})")
            frames = generate.generate(clip, plan, cfg)
            frames = postprocess.apply(frames, cfg.postprocess)

            print("[3/3] metrics")
            flicker_val = round(metrics.flicker(frames), 6)
            psnr_val = metrics.structure(clip.frames, frames)["psnr"]
            elapsed = round(time.time() - started, 2)

            print(f"done in {elapsed:.1f}s | flicker={flicker_val:.4f}, psnr={psnr_val:.2f}")
            rows.append(
                f"| {label} | {flicker_val} | {psnr_val} | {elapsed}s |"
            )

        except Exception as exc:
            print(f"[WARN] день {day} ({label}) упал: {exc}")
            rows.append(f"| {label} | — | — | — |")
    
    out_report = Path(args.out)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"\nОтчёт сохранён в {out_report}")
         


if __name__ == "__main__":
    main()
