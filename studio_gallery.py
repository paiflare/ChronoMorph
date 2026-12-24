"""Read-only views of completed Studio renders. Never start a generation here."""

from datetime import datetime
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

import yaml


def media_url(path):
    return "/gradio_api/file=" + quote(path.as_posix(), safe="/:")


def record(path, names):
    """Ignore incomplete writes, but keep old runs without a Studio preset."""
    try:
        if path.is_symlink() or not path.stat().st_size:
            return None
        metrics = json.loads(
            path.with_suffix(".metrics.json").read_text(encoding="utf-8")
        )
        width, height = map(int, metrics["out_resolution"])
        frames = int(metrics["frames"])
        fps = float(metrics["out_fps"])
        duration = frames / fps
        elapsed = float(metrics["elapsed_sec"])
        source = (
            Path(str(metrics.get("input", "")).replace(chr(92), "/")).name or "Видео"
        )
        try:
            stamp = datetime.strptime(path.stem, "%Y-%m-%d_%H-%M-%S_%f")
        except ValueError:
            stamp = datetime.fromtimestamp(path.stat().st_mtime)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError):
        return None

    settings = path.with_suffix(".studio.yaml")
    try:
        data = yaml.safe_load(settings.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError, yaml.YAMLError):
        data = {}
    backend = str(metrics.get("backend", ""))
    style = names.get(
        str(data.get("first")), "Стилизация" if backend == "sd15" else "Тест"
    )
    if data.get("morph") and data.get("text"):
        style += " · Морфинг"
    return dict(
        path=path,
        key=path.stem,
        source=source,
        date=stamp.strftime("%d.%m.%Y · %H:%M:%S"),
        style=style,
        backend=backend,
        model="SD 1.5" if backend == "sd15" else "Mock",
        resolution=f"{width} × {height}",
        frames=frames,
        fps=f"{fps:g}",
        duration=f"{duration:.2f}".rstrip("0").rstrip(".") + " с",
        elapsed=f"{elapsed:.1f} с",
        metrics=metrics,
        settings=data,
    )


def records(folder, names):
    for path in sorted(folder.glob("*.mp4"), reverse=True):
        row = record(path, names)
        if row:
            yield row


def library(rows, current):
    parts = []
    for row in rows:
        path = row["path"]
        image = path.with_name(path.stem + "_screenshots.jpg")
        thumb = (
            f'<img src="{media_url(image)}" loading="lazy" alt="">'
            if image.is_file()
            else '<span class="placeholder">▶</span>'
        )
        key = escape(row["key"], quote=True)
        selected = str(row["key"] == current).lower()
        parts.append(f"""
        <button type="button" class="work" data-key="{key}" aria-pressed="{selected}">
          <span class="cover">{thumb}<small>{row["duration"]}</small></span>
          <span class="work-text">
            <strong>{escape(row["source"])}</strong>
            <span>{escape(row["style"])}</span>
            <small>{row["date"]} · {row["model"]}</small>
          </span>
        </button>""")
    if not parts:
        return '<div class="blank">Нет готовых видео. Проверьте фильтр или запустите генерацию в студии.</div>'
    return (
        f'<div class="work-count">Результаты · {len(parts)}</div><div class="work-list">'
        + "".join(parts)
        + "</div>"
    )


def player(row):
    if not row:
        return '<div class="blank">Выберите готовое видео для просмотра.</div>'
    path = row["path"]
    url = media_url(path)
    metrics = row["metrics"]

    def enabled(name):
        value = metrics.get(name)
        if isinstance(value, dict):
            return bool(value.get("enabled"))
        return bool(value)

    tags = [row["model"]] + [
        title
        for name, title in (
            ("lora", "LoRA"),
            (
                "controlnet",
                "Карты ControlNet (без влияния на видео)"
                if enabled("animatediff")
                else "ControlNet",
            ),
            ("animatediff", "AnimateDiff"),
        )
        if enabled(name)
    ]
    stats = (
        ("Размер", row["resolution"]),
        ("FPS", row["fps"]),
        ("Кадры", row["frames"]),
        ("Рендер", row["elapsed"]),
    )
    figures = "".join(f"<div><small>{k}</small><b>{v}</b></div>" for k, v in stats)
    preset = ""
    if row["settings"]:
        preset = f'<a download href="{media_url(path.with_suffix(".studio.yaml"))}">YAML ↓</a>'
    return f"""
    <section class="work-view">
      <div class="work-heading"><div><strong>{escape(row["source"])}</strong>
      <small>{row["date"]}　·　{escape(row["style"])}</small></div>
      <a download href="{url}">Скачать MP4 ↓</a>{preset}</div>
      <video controls playsinline preload="metadata" src="{url}#t=0.01"></video>
      <div class="work-stats">{figures}</div>
      <div class="work-tags">{" · ".join(tags)}　·　{row["duration"]}</div>
    </section>"""
