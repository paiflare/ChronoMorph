"""Сквозной пайплайн: видео -> кадры -> план -> рендер -> пост -> видео."""

from __future__ import annotations

import time
from pathlib import Path

from . import generate, io_video, metrics, postprocess, schedule
from .config import AppConfig


def run(cfg: AppConfig) -> Path:
    started = time.time()

    print(f"[1/4] loading {cfg.input}")
    clip = io_video.load_video(
        cfg.input,
        fps=cfg.fps,
        resolution=cfg.resolution,
        max_frames=cfg.max_frames,
    )
    print(
        f"      {clip.n_frames} frames, {clip.width}x{clip.height}, "
        f"{clip.fps:g} fps"
    )

    print("[2/4] planning")
    plan = schedule.build_plan(clip.n_frames, cfg)

    print(f"[3/4] rendering (backend={cfg.backend})")
    frames = generate.generate(clip, plan, cfg)
    frames = postprocess.apply(frames, cfg.postprocess)
    out_fps = 2 * cfg.fps if cfg.postprocess.rife else cfg.fps

    print(f"[4/4] saving {cfg.output}")
    io_video.save_video(
        frames,
        cfg.output,
        fps=out_fps,
        audio_source=clip.source_path if cfg.postprocess.audio else None,
    )

    io_video.save_scrinshots(
        frames,
        cfg.output,
    )

    payload = {
        "input": str(cfg.input),
        "output": str(cfg.output),
        "backend": cfg.backend,
        "frames": len(frames),
        "resolution": [int(frames[0].shape[1]), int(frames[0].shape[0])],
        "fps": out_fps,
        "seed": cfg.seed,
        "layers": {
            "controlnet": {
                "enabled": cfg.controlnet.enabled,
                "kind": cfg.controlnet.kind,
                "weight": cfg.controlnet.weight,
            },
            "lora": {
                "enabled": cfg.lora.enabled,
                "adapters": cfg.lora.adapters,
            },
            "animatediff": {
                "enabled": cfg.animatediff.enabled,
                "window": cfg.animatediff.window,
                "overlap": cfg.animatediff.overlap,
                "steps": cfg.animatediff.steps,
            },
            "morph": {
                "mode": (
                    cfg.morph.mode
                    if any(frame.prompt_b for frame in plan)
                    else "off"
                ),
                "easing": cfg.morph.easing,
                "transition": cfg.morph.transition,
            },
            "postprocess": {
                "upscale": cfg.postprocess.upscale,
                "rife": cfg.postprocess.rife,
                "color": cfg.postprocess.color,
                "audio": cfg.postprocess.audio,
            },
        },
        "render": {
            "model_id": cfg.render.model_id,
            "steps": cfg.render.steps,
            "guidance": cfg.render.guidance,
            "strength": cfg.render.strength,
        },
        "elapsed_sec": round(time.time() - started, 2),
    }

    if cfg.metrics.flicker:
        payload["flicker"] = round(metrics.flicker(frames), 6)

    if cfg.metrics.warped:
        payload["warped_flicker"] = round(metrics.warped_flicker(frames), 6)

    if cfg.metrics.structure:
        payload["structure"] = metrics.structure(metrics.gray_stack(frames))

    report_path = cfg.output.with_suffix(".metrics.json")
    metrics.write_report(report_path, payload)

    total = time.time() - started
    print(f"done in {total:.1f}s -> {cfg.output}")

    if "flicker" in payload:
        print(f"flicker = {payload['flicker']:.4f} (меньше — лучше)")

    return cfg.output