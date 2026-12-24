"""Студия ChronoMorph. Запуск из корня проекта через python app.py."""

import json
import math
import numpy as np
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from chronomorph.config import ConfigError, load_config, validate
from chronomorph.types import StyleSpec, TimelinePoint
from html import escape
from studio_gallery import library, player, records
from studio_runtime import RenderCancelled, RenderSession

HERE = ROOT = Path(__file__).resolve().parent
OUT = HERE / "outputs/ui"
BASE = ROOT / "configs/day6.yaml"
NAMES = {
    "gta": "GTA",
    "arcane": "Arcane",
    "pixel": "Pixel Art",
    "darksouls": "Dark Souls III",
    "anime": "Anime",
    "arcane_manual": "Arcane Manual",
}
DEFAULT = ""

# Keep the adapter trigger first. Scene content belongs to the user.
STYLE_PROMPTS = {
    "gta": "gtav style, bold outlines, poster shading",
    "arcane": "arcane style, painterly 3D animation, dramatic lighting",
    "pixel": "pixel_art, 8-bit, crisp pixel clusters, limited palette",
    "darksouls": "DarkSouls, dark fantasy, atmospheric lighting",
    "anime": "anime style, clean linework, cel shading",
    "arcane_manual": "arcane style, hand-painted textures, sculpted shadows",
}


def model_choices():
    """Only show the project model and locally cached SD pipelines."""
    default = load_config(BASE).render.model_id
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    hub = Path(os.environ.get("HF_HUB_CACHE", hub))
    ids = {default}
    for path in hub.glob("models--*/snapshots/*/model_index.json"):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("_class_name") in {
                "StableDiffusionPipeline",
                "StableDiffusionImg2ImgPipeline",
            }:
                ids.add(
                    path.parents[2].name.removeprefix("models--").replace("--", "/")
                )
        except (ValueError, OSError, AttributeError):
            continue
    return [default, *sorted(ids - {default})]


def ready_options():
    """Do not offer work that ends in a placeholder after rendering."""
    from chronomorph import metrics, postprocess
    from chronomorph.config import PostprocessConfig

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    pair = [frame, frame]
    flags = {
        "warped": hasattr(metrics, "warped_flicker"),
        "structure": all(hasattr(metrics, k) for k in ("structure", "gray_stack")),
        "style_metric": False,
    }
    probes = {
        "upscale": lambda: postprocess.apply([frame], PostprocessConfig(upscale=True)),
        "rife": lambda: postprocess.apply(pair, PostprocessConfig(rife=True)),
        "color": lambda: postprocess.apply(pair, PostprocessConfig(color=True)),
    }
    for key, probe in probes.items():
        try:
            probe()
            flags[key] = True
        except NotImplementedError:
            flags[key] = False
    return flags


def compose_prompt(style, description, system=""):
    scene = " ".join((description or "").split()).strip(" ,")
    system = system or ""
    return ", ".join(filter(None, (system.strip() or base_prompt(style), scene)))


def prompt_preview(first, text, description, system="", morph=True, *extra):
    overrides = dict(zip(NAMES, extra))
    labels, _ = catalog()
    if not morph:
        text = ""
    try:
        points = parse_timeline(first, text, labels)
    except ConfigError as exc:
        return str(exc)
    return "\n".join(
        f"{labels[key]} · {compose_prompt(key, description, system if key == first else overrides.get(key, str()))}"
        for key in dict.fromkeys(point.style for point in points)
    )


def parse_timeline(first, text, labels=None):
    if labels is None:
        labels, _ = catalog()
    if first not in labels:
        raise ConfigError("Выберите начальный стиль.")
    points = [TimelinePoint(0, first)]
    for item in text.split(",") if text.strip() else []:
        try:
            t, style = item.strip().split(":", 1)
            t = float(t)
        except ValueError:
            raise ConfigError("Формат точек — 3: arcane, 6: pixel") from None
        if not math.isfinite(t) or t <= points[-1].t:
            raise ConfigError("После 0 с укажите точки по возрастанию времени.")
        style = style.strip().casefold()
        if style not in labels:
            raise ConfigError("Доступные стили — " + ", ".join(labels))
        points.append(TimelinePoint(t, style))
    return points


def build_config(
    video,
    first,
    text,
    backend,
    size,
    frames,
    steps,
    seed,
    mode,
    easing,
    transition,
    motion,
    window,
    overlap,
    motion_steps,
    upscale,
    rife,
    color,
    audio,
    use_lora=True,
    control=False,
    strength=0.7,
    description="",
    morph=True,
    system="",
    negative="",
    weight=1.0,
    adapter="auto",
    guidance=7.0,
    fps=8,
    low_vram=False,
    control_kind="softedge",
    control_weight=0.5,
    model_id="",
    flicker=True,
    warped=False,
    structure=False,
    style_metric=False,
    **style_fields,
):
    if not morph:
        text = ""
    if not video:
        raise ConfigError("Загрузите исходное видео.")
    c = load_config(BASE)
    if (
        guidance is None
        or weight is None
        or not 0.1 <= guidance <= 30
        or not 0 <= weight <= 2
    ):
        raise ConfigError("Guidance должен быть от 0,1 до 30, вес LoRA от 0 до 2.")
    if (
        None in (motion_steps, window, overlap)
        or not 1 <= motion_steps <= 150
        or not 2 <= window <= 32
        or not 0 <= overlap <= 31
    ):
        raise ConfigError("Проверьте размер окна, перекрытие и шаги AnimateDiff.")
    if any(
        v is None or not math.isfinite(float(v))
        for v in (
            fps,
            guidance,
            strength,
            control_weight,
            size,
            frames,
            seed,
            steps,
            weight,
            window,
            overlap,
            motion_steps,
        )
    ):
        raise ConfigError("Заполните все числовые настройки конечными значениями.")
    if not 1 <= frames <= 240 or not 0 <= seed <= 4294967295:
        raise ConfigError("Проверьте лимит кадров и Seed.")
    if not 1 <= fps <= 60:
        raise ConfigError("FPS должен быть в диапазоне от 1 до 60.")
    if not 64 <= size <= 1536 or size % 8:
        raise ConfigError(
            "Размер стороны должен быть от 64 до 1536 пикселей и кратен 8."
        )
    if model_id and model_id not in model_choices():
        raise ConfigError("Модель отсутствует в локальном кэше.")
    c.fps = float(fps)
    c.render.model_id = model_id or c.render.model_id
    c.render.guidance, c.render.low_vram = float(guidance), low_vram
    c.render.strength = float(strength)
    c.controlnet.kind, c.controlnet.weight = control_kind, float(control_weight)
    c.metrics.flicker, c.metrics.warped, c.metrics.structure, c.metrics.style = (
        flicker,
        warped,
        structure,
        style_metric,
    )
    options = dict(
        upscale=upscale,
        color=color,
        rife=rife,
        warped=warped,
        structure=structure,
        style_metric=style_metric,
    )
    if any(options.values()):
        ready = ready_options()
        missing = [k for k, v in options.items() if v and not ready[k]]
        if missing:
            raise ConfigError(
                "Эти функции ещё не реализованы в проекте: " + ", ".join(missing)
            )
    c.input = Path(video)
    c.output = OUT / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f") + ".mp4")
    files = adapters()
    labels, groups = catalog(files)
    c.timeline = parse_timeline(first, text, labels)
    for key in {point.style for point in c.timeline}:
        if key not in c.styles:
            c.styles[key] = StyleSpec(
                name=key, prompt="", negative="blurry, low quality, watermark"
            )
        c.styles[key].prompt = compose_prompt(
            key,
            description,
            system if key == first else style_fields.get("prompt_" + key, ""),
        )
        neg = (
            style_fields.get("negative_" + key, "").strip() if key != first else ""
        ) or (
            negative.strip()
            if key == first or not style_fields.get("independent_styles")
            else ""
        )
        if neg:
            c.styles[key].negative = neg
    c.backend, c.resolution, c.max_frames = backend, int(size), int(frames)
    c.render.steps, c.seed = int(steps), int(seed)
    c.morph.mode, c.morph.easing, c.morph.transition = mode, easing, transition
    motion = motion and backend == "sd15"
    if motion and overlap >= window:
        raise ConfigError("Overlap должен быть меньше Window.")
    if morph and len(c.timeline) > 1 and mode == "embedding":
        raise ConfigError("Embedding пока не реализован. Выберите pixel или lora.")
    c.animatediff.enabled = motion
    if motion:
        c.animatediff.window, c.animatediff.overlap = int(window), int(overlap)
    c.animatediff.steps = int(motion_steps)
    if backend == "mock":
        c.controlnet.enabled = c.lora.enabled = False
    else:
        c.controlnet.enabled = control
        c.lora.enabled = use_lora
        selected = {point.style for point in c.timeline}
        resolved = auto_weights(c.lora.adapters, groups)
        c.lora.adapters = {
            k: v for k, v in resolved.items() if use_lora and k in selected
        }
        if use_lora:
            for k in selected:
                custom = (
                    adapter if k == first else style_fields.get("file_" + k, "auto")
                )
                if custom != "auto":
                    if custom not in files:
                        raise ConfigError("Выбранный файл LoRA недоступен.")
                    c.lora.adapters[k] = custom
        if motion:
            c.lora.weights = {
                k: float(
                    weight if k == first else style_fields.get("weight_" + k, weight)
                )
                for k in c.lora.adapters
            }
        if use_lora:
            missing = sorted(
                k
                for k in selected
                if k not in c.lora.adapters or not (ROOT / c.lora.adapters[k]).is_file()
            )
            if missing:
                raise ConfigError(
                    "Нет весов LoRA для "
                    + ", ".join(missing)
                    + ". Выберите другой стиль или отключите LoRA."
                )
        elif mode == "lora" and len(selected) > 1:
            raise ConfigError("Включите LoRA для перехода lora.")
    c.postprocess.upscale, c.postprocess.rife = upscale, rife
    c.postprocess.color, c.postprocess.audio = color, audio
    effective_steps = c.animatediff.steps if motion else c.render.steps
    if backend == "sd15" and effective_steps * c.render.strength < 1:
        raise ConfigError("Увеличьте Strength или число шагов.")
    validate(c)
    return c


def adapters():
    """Find non-empty local SafeTensors files without loading their contents."""
    base = ROOT / "data/styles"
    files = []
    for parent, directories, names in os.walk(base):
        directories[:] = [d for d in directories if not d.startswith(".")]
        for name in names:
            if name.startswith(".") or not name.lower().endswith(".safetensors"):
                continue
            path = Path(parent) / name
            try:
                if (
                    path.is_file()
                    and path.stat().st_size
                    and path.resolve().is_relative_to(base.resolve())
                ):
                    files.append(path.relative_to(ROOT).as_posix())
            except OSError:
                continue
    return sorted(files, key=lambda v: (v.casefold(), v))


def style_code(folder):
    return re.sub(r"[^\w.-]+", "_", folder.casefold()).strip("_")


def style_previews(labels, groups):
    """Expose small thumbnails only, without serving the weights directory."""
    from base64 import b64encode
    from io import BytesIO
    from PIL import Image

    base = ROOT / "data/styles"
    previews = {}
    if not base.is_dir():
        return previews
    for folder in sorted(base.iterdir()):
        key = style_code(folder.name)
        if folder.name.startswith(".") or key not in labels or key in previews:
            continue
        if key in groups and folder.name != Path(groups[key][0]).parts[2]:
            continue
        path = folder / "preview.png"
        try:
            if folder.is_symlink() or path.is_symlink() or not path.is_file():
                continue
            with Image.open(path, formats=["PNG"]) as image:
                if image.width * image.height > 16777216:
                    continue
                image.thumbnail((320, 320), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                image.convert("RGB").save(buffer, "JPEG", quality=90)
                previews[key] = "data:image/jpeg;base64," + b64encode(
                    buffer.getvalue()
                ).decode("ascii")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            continue
    return previews


def catalog(files=None):
    """Style keys come from the first directory, never from a checkpoint filename."""
    labels = NAMES.copy()
    groups = {}
    for filename in adapters() if files is None else files:
        path = Path(filename)
        if path.parts[:2] != ("data", "styles") or len(path.parts) < 4:
            continue
        folder = path.parts[2]
        code = style_code(folder)
        if not code:
            continue
        labels.setdefault(code, folder)
        groups.setdefault(code, []).append(filename)
    return labels, groups


def auto_weights(configured, groups):
    """Exact directory first. Preserve a matching YAML choice within that directory."""
    chosen = dict(configured)
    for code, candidates in groups.items():

        def rank(filename):
            p = Path(filename)
            return (
                filename != configured.get(code),
                len(p.parts),
                p.name.lower() != "pytorch_lora_weights.safetensors",
                filename.casefold(),
                filename,
            )

        chosen[code] = min(candidates, key=rank)
    return chosen


def base_prompt(code):
    if code == "darksoulsextended":
        return STYLE_PROMPTS["darksouls"] + ", detailed textures"
    return STYLE_PROMPTS.get(code, code.replace("_", " ") + " style")


def change_point(first, text, seconds, key, remove=False):
    points = parse_timeline(first, text)[1:]
    values = {round(p.t, 3): p.style for p in points}
    if seconds is None:
        raise ConfigError("Укажите время точки.")
    t = round(float(seconds), 3)
    if not math.isfinite(t):
        raise ConfigError("Укажите числовое время точки.")
    if remove:
        if t not in values:
            raise ConfigError("Выберите время существующей точки.")
        del values[t]
    else:
        if t <= 0 or key not in catalog()[0]:
            raise ConfigError("Укажите стиль и время после 0 с.")
        values[t] = key
    return ", ".join(f"{time:g}: {values[time]}" for time in sorted(values))


def clip_limit(path, frames, target_fps=8):
    if not target_fps or not 1 <= target_fps <= 60:
        return int(frames)
    if path:
        import cv2

        video = cv2.VideoCapture(str(path))
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
            count = video.get(cv2.CAP_PROP_FRAME_COUNT)
            if fps > 0 and count > 0:
                return max(1, min(int(frames), round(count * target_fps / fps)))
        finally:
            video.release()
    return int(frames)


def plan_view(
    first,
    text,
    frames,
    morph,
    mode,
    backend,
    motion,
    use_lora,
    adapter,
    control,
    fps=8,
    *files,
    overrides=None,
    show_strip=True,
):
    labels, groups = catalog()
    try:
        pts = parse_timeline(first, text if morph else "", labels)
    except ConfigError as exc:
        return f"<p>{exc}</p>"
    count = int(frames)
    if not fps or not 1 <= fps <= 60:
        return "Выберите FPS от 1 до 60."
    duration = count / fps
    layers = []
    sd = backend == "sd15"
    if sd and use_lora:
        available = auto_weights(load_config(BASE).lora.adapters, groups)
        available.update(
            {k: v for k, v in zip(NAMES, files) if v != "auto" and k != first}
        )
        known_files = {path for group in groups.values() for path in group}
        for point in pts:
            choice = (overrides or {}).get("file_" + point.style, "auto")
            if choice != "auto" and choice in known_files:
                available[point.style] = choice
        if adapter != "auto" and adapter in known_files:
            available[first] = adapter
        missing = [
            escape(labels[k])
            for k in dict.fromkeys(p.style for p in pts)
            if k not in available or not (ROOT / available[k]).is_file()
        ]
        if missing:
            layers.append("Нет LoRA · " + ", ".join(missing))
        else:
            paths = [
                escape(available[k].removeprefix("data/styles/"))
                for k in dict.fromkeys(p.style for p in pts)
            ]
            layers.append("LoRA ✓ " + " → ".join(paths))
    if sd and control and not motion:
        layers.append("ControlNet")
    if motion and sd:
        layers.append(
            "AnimateDiff · карты ControlNet вычисляются, но не влияют на видео"
            if control
            else "AnimateDiff"
        )
    else:
        extra = sum(
            any(a.t < i / fps < b.t for a, b in zip(pts, pts[1:])) for i in range(count)
        )
        passes = count if sd and mode == "lora" and use_lora else count + extra
        layers.append(f"Проходы · {passes}")
    if pts[-1].t >= duration:
        layers.append("⚠ Точка за пределами фрагмента")
    bars = []
    for i, point in enumerate(pts):
        end = pts[i + 1].t if i + 1 < len(pts) else duration
        if point.t >= duration:
            break
        handle = (
            f'<button type="button" class="pin" data-index="{i - 1}" aria-label="Время {point.t:g} с">◆</button>'
            if i
            else ""
        )
        bars.append(
            f'<div style="width:{100 * (min(end, duration) - point.t) / duration}%">{handle}<span>{point.t:g} с · {escape(labels[point.style])}</span></div>'
        )
    strip = (
        f'<div class="track" data-duration="{duration}" data-fps="{fps}">'
        + "".join(bars)
        + "</div>"
        if morph and show_strip
        else ""
    )
    return (
        strip
        + f'<div class="plan" data-count="{count}" data-fps="{fps}">{duration:.3g} с　·　{fps:g} FPS　·　{count} кадр.　·　'
        + "　·　".join(layers)
        + "</div>"
    )


PRESETS = OUT / "presets"


def preset_names():
    return sorted(p.stem for p in PRESETS.glob("*.yaml"))


def result(path):
    m = json.loads(path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    w, h = m["out_resolution"]
    summary = (
        f"**Готово**　 ·　 {m['backend']}　 ·　 {w} × {h}　 ·　 "
        f"{m['out_fps']:g} FPS　 ·　 кадры: {m['frames']}　 ·　 {m['elapsed_sec']} с"
    )
    if m["backend"] == "sd15":
        active = [
            k for k in ("lora", "controlnet", "animatediff") if m.get(k, {}).get("enabled")
        ]
        if m.get("animatediff", {}).get("enabled") and "controlnet" in active:
            active[active.index("controlnet")] = (
                "карты ControlNet (без влияния на видео)"
            )
        summary += (
            " · "
            + " + ".join(["SD 1.5", *active])
            + " · Morph "
            + m.get("morph", {}).get("mode", "off")
            + f" · Guidance {m['render']['guidance']:g}"
        )
    return str(path), summary, m


def appearance(gr):
    css = (HERE / "studio.css").read_text(encoding="utf-8")
    theme = gr.themes.Base(
        primary_hue="violet", neutral_hue="zinc", font=["Segoe UI", "sans-serif"]
    )
    return dict(
        theme=theme, css=css, js=(HERE / "studio.js").read_text(encoding="utf-8")
    )


def accelerator():
    try:
        import torch

        if not torch.cuda.is_available():
            return None, "CUDA недоступна"
        import peft  # noqa: F401
        from diffusers import (
            StableDiffusionControlNetImg2ImgPipeline,  # noqa: F401
            StableDiffusionImg2ImgPipeline,  # noqa: F401
        )

        return torch.cuda.get_device_name(0), ""
    except Exception as exc:
        return None, str(exc)


def render_error(exc):
    message = str(exc)
    if (
        "out of memory" in message.lower()
        or "cuda_error_out_of_memory" in message.lower()
    ):
        return (
            "Не хватило видеопамяти. Уменьшите размер кадра, включите Low VRAM. "
            "Для AnimateDiff уменьшите Window и проверьте Overlap."
        )
    if (
        "не удалось извлечь" in message.lower()
        or "invalid data found" in message.lower()
    ):
        return "Не удалось прочитать кадр. Проверьте файл, FPS и номер кадра."
    return message


def editor_catalog():
    files = adapters()
    labels, groups = catalog(files)
    base = load_config(BASE)
    resolved = auto_weights(base.lora.adapters, groups)
    return json.dumps(
        dict(
            labels=labels,
            previews=style_previews(labels, groups),
            files=files,
            prompts={k: base_prompt(k) for k in labels},
            negatives={k: s.negative for k, s in base.styles.items()},
            resolved={k: v for k, v in resolved.items() if v in files},
        ),
        ensure_ascii=False,
    )


def editor_from_preset(data):
    """Old UI stored the first keyframe and the following ones separately."""
    if "sequence" in data:
        value = data["sequence"]
        return (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )
    first = data["first"]
    points = parse_timeline(first, data.get("text", "") if data.get("morph") else "")
    settings = {}
    for point in points:
        key = point.style
        settings[key] = dict(
            prompt=data.get("system" if key == first else "prompt_" + key, "") or "",
            negative=(data.get("negative_" + key, "") if key != first else "")
            or data.get("negative", "")
            or "",
            file=data.get("adapter" if key == first else "file_" + key, "auto"),
            weight=data.get(
                "weight" if key == first else "weight_" + key, data.get("weight", 1)
            ),
        )
    return json.dumps(
        dict(points=[[p.t, p.style] for p in points], styles=settings),
        ensure_ascii=False,
    )


def unpack_editor(raw, morph):
    """Validate the browser state and translate it to the pipeline form."""
    try:
        state = json.loads(raw)
        pts = state["points"]
        styles = state["styles"]
        if not isinstance(pts, list) or not pts or not isinstance(styles, dict):
            raise ValueError
        active = pts if morph else pts[:1]
        previous = -1
        for t, code in active:
            if (
                type(t) not in (int, float)
                or not math.isfinite(t)
                or t <= previous
                or t < 0
                or not isinstance(code, str)
                or not re.fullmatch(r"[\w.-]+", code)
            ):
                raise ValueError
            previous = t
        if active[0][0] != 0:
            raise ValueError
        first = active[0][1]
        args = {"first": first, "text": ", ".join(f"{t}: {k}" for t, k in active[1:])}
        active_keys = {k for _, k in active}
        for code in active_keys.union(styles):
            item = styles.get(code, {})
            if not isinstance(item, dict):
                raise ValueError
            for name, base, default in [
                ("prompt", "system", ""),
                ("negative", "negative", ""),
                ("file", "adapter", "auto"),
                ("weight", "weight", 1),
            ]:
                value = item.get(name, default)
                if name == "weight":
                    if type(value) not in (int, float) or not 0 <= value <= 2:
                        raise ValueError
                elif not isinstance(value, str):
                    raise ValueError
                if code in active_keys:
                    args[base if code == first else name + "_" + code] = value
        return args
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ConfigError(
            "Проверьте стили и время точек. Шкала начинается с 0 с, время должно возрастать."
        ) from exc


def editor_plan(raw, count, morph, mode, backend, motion, use_lora, control, fps):
    try:
        args = unpack_editor(raw, morph)
        # The browser draws the interactive track. Keep just the server-side cost estimate.
        html = plan_view(
            args["first"],
            args["text"],
            count,
            morph,
            mode,
            backend,
            motion,
            use_lora,
            args["adapter"],
            control,
            fps,
            overrides=args,
            show_strip=False,
        )
        return html
    except ConfigError as exc:
        return escape(str(exc))


def build_demo():
    import gradio as gr

    gpu, reason = accelerator()
    models = [("Mock · тест", "mock")]
    if gpu:
        models.append(("Stable Diffusion 1.5", "sd15"))
    device = gpu or "Только Mock"
    print(f"Python: {sys.executable} | Gradio {gr.__version__} | {device} {reason}")
    engine = RenderSession()
    fields = {}
    ready = ready_options()
    models_sd = model_choices()

    def normalize(values):
        return {
            key: (
                "" if value is None and isinstance(fields[key], gr.Textbox) else value
            )
            for key, value in zip(fields, values, strict=True)
        }

    def prepare(video, values, *, preview_only=False):
        data = normalize(values)
        if preview_only and data["motion"] and data["backend"] == "sd15":
            data.update(motion=False, steps=data["motion_steps"])
            gr.Info(
                "Проба выполняется в SD 1.5 без AnimateDiff. Для проверки движения запустите видео."
            )
        params = dict(data)
        params.update(unpack_editor(params.pop("sequence"), data["morph"]))
        cfg = build_config(video, independent_styles=True, **params)
        if (
            cfg.animatediff.enabled
            and gpu
            and not cfg.render.low_vram
            and cfg.animatediff.window >= 12
        ):
            gr.Warning(
                "Большое окно AnimateDiff требует много памяти. При нехватке включите Low VRAM и уменьшите Window."
            )
        if not cfg.input.is_file():
            raise ConfigError("Исходное видео недоступно. Загрузите его ещё раз.")
        if cfg.backend == "sd15" and not gpu:
            raise ConfigError(reason)
        return cfg, data

    def render(request: gr.Request, progress=gr.Progress(), *values):
        try:
            cfg, data = prepare(values[0], values[1:])
            OUT.mkdir(parents=True, exist_ok=True)
            progress(0, desc="Подготовка видео")
            path = engine.run(cfg, None, request.session_hash or "local", progress)
            seq = json.loads(data["sequence"])
            if cfg.lora.enabled:
                for code, filename in cfg.lora.adapters.items():
                    seq["styles"].setdefault(code, {})["file"] = filename
            data.update(
                sequence=seq,
                first=seq["points"][0][1],
                text=unpack_editor(data["sequence"], data["morph"])["text"],
            )
            path.with_suffix(".studio.yaml").write_text(
                yaml.safe_dump(data, allow_unicode=True), encoding="utf-8"
            )
            return result(path)
        except RenderCancelled:
            gr.Info("Обработка остановлена.")
            return gr.skip()
        except Exception as exc:
            raise gr.Error(render_error(exc)) from exc

    def sample(request: gr.Request, progress=gr.Progress(), *values):
        try:
            video, index, *settings = values
            cfg, _ = prepare(video, settings, preview_only=True)
            if not 0 <= int(index) < clip_limit(video, cfg.max_frames, cfg.fps):
                raise ConfigError("Выберите кадр внутри фрагмента.")
            progress(0, desc="Подготовка кадра")
            start = time.monotonic()
            a, b = engine.run(
                cfg, int(index), request.session_hash or "local", progress
            )
            return (
                gr.update(visible=True),
                a,
                b,
                f"Кадр {index} · {index / cfg.fps:g} с · {time.monotonic() - start:.1f} с · без постобработки",
            )
        except RenderCancelled:
            gr.Info("Обработка остановлена.")
            return gr.skip()
        except Exception as exc:
            raise gr.Error(render_error(exc)) from exc

    def stop(request: gr.Request):
        return engine.stop(request.session_hash or "local")

    def refresh(key, query, model, *, clicked=False):
        rows = list(records(OUT, catalog()[0]))
        visible = [
            r
            for r in rows
            if (model == "Все" or r["model"] == model)
            and query.strip().casefold()
            in " ".join((r["source"], r["style"], r["date"])).casefold()
        ]
        current = next((r for r in visible if r["key"] == key), None)
        if current and not clicked:
            # The browser owns playback. Do not remount its video on list updates.
            return library(visible, key), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        chosen = current or next(iter(visible), None)
        selected = chosen["key"] if chosen else ""
        return (
            library(visible, selected),
            selected,
            player(chosen),
            gr.update(visible=bool(chosen and chosen["settings"])),
            chosen["metrics"] if chosen else {},
        )

    def save(name, *values):
        name = name.strip()
        if not re.fullmatch(r"[\w -]{1,48}", name):
            raise gr.Error(
                "Введите название до 48 знаков. Подойдут буквы, цифры, пробелы, дефис и подчёркивание."
            )
        PRESETS.mkdir(exist_ok=True, parents=True)
        path = PRESETS / (name + ".yaml")
        if path.exists():
            raise gr.Error("Такой пресет уже есть. Укажите новое имя.")
        path.write_text(
            yaml.safe_dump(normalize(values), allow_unicode=True),
            encoding="utf-8",
        )
        return gr.update(choices=preset_names(), value=name), str(path)

    def restore(path):
        if not path.is_file() or path.stat().st_size > 131072:
            raise gr.Error("Настройки отсутствуют или файл слишком большой.")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("mode") == "embedding":
                data["mode"] = "pixel"
                gr.Warning(
                    "В прежнем пресете embedding работал как pixel. Выбран pixel."
                )
            if isinstance(data, dict):
                defaults = {k: v.value for k, v in added.items()}
                seq = editor_from_preset(data)
                data = {
                    **defaults,
                    **{k: v for k, v in data.items() if k in fields},
                    "sequence": seq,
                }
            if not isinstance(data, dict) or data.keys() != fields.keys():
                raise ValueError("Нужен YAML-пресет этой версии студии.")
            current_files = adapters()
            for key, component in fields.items():
                if data[key] is None and isinstance(component, gr.Textbox):
                    data[key] = ""
                value = data[key]
                if key in ready and value and not ready[key]:
                    data[key] = False
                    gr.Warning("Отключена недоступная функция: " + key)
                if isinstance(component, gr.Checkbox):
                    if type(value) is not bool:
                        raise ValueError(key)
                elif isinstance(component, (gr.Number, gr.Slider)):
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError(key)
                    if key in {
                        "frames",
                        "size",
                        "seed",
                        "steps",
                        "window",
                        "overlap",
                        "motion_steps",
                    } and value != int(value):
                        raise ValueError(key)
                    if (
                        component.minimum is not None
                        and value < component.minimum
                        or component.maximum is not None
                        and value > component.maximum
                    ):
                        raise ValueError(key)
                elif isinstance(component, (gr.Dropdown, gr.Radio)):
                    choices = [v for _, v in component.choices]
                    if value not in choices:
                        raise ValueError(key)
                elif not isinstance(value, str):
                    raise ValueError(key)
            if data["size"] % 8:
                raise ValueError("Разрешение должно быть кратно 8.")
            decoded = unpack_editor(data["sequence"], True)
            parse_timeline(decoded["first"], decoded["text"])
            for name, value in decoded.items():
                if (
                    (name == "adapter" or name.startswith("file_"))
                    and value != "auto"
                    and value not in current_files
                ):
                    raise ValueError(f"Файл LoRA не найден · {value}")
            return [data[k] for k in fields]
        except Exception as exc:
            raise gr.Error(f"Проверьте пресет · {exc}") from exc

    def load_preset(name):
        if name not in preset_names():
            raise gr.Error("Выберите пресет.")
        return restore(PRESETS / (name + ".yaml"))

    def reuse(key):
        if not any(r["key"] == key for r in records(OUT, catalog()[0])):
            raise gr.Error("Выберите результат.")
        values = restore(OUT / (key + ".studio.yaml"))
        gr.Info("Настройки перенесены в студию. Проверьте исходное видео.")
        return values

    def limit(video, frames, fps):
        count = clip_limit(video, frames, fps)
        return count, gr.update(
            maximum=max(1, count - 1), value=0, interactive=count > 1
        )

    def gpu_info():
        if not gpu:
            return reason
        import torch

        free, total = torch.cuda.mem_get_info()
        return f"{device} · VRAM {(total - free) / 2**30:.1f} / {total / 2**30:.1f} ГБ · CUDA {torch.version.cuda} · PyTorch {torch.__version__}"

    options = appearance(gr) if int(gr.__version__.split(".")[0]) < 6 else {}
    with gr.Blocks(title="ChronoMorph", fill_width=True, **options) as demo:
        gr.HTML(f"<header><b><i>∿</i> ChronoMorph</b><span>●　{device}</span></header>")
        with gr.Tabs(elem_id="pages"):
            with gr.Tab("Студия"), gr.Row():
                with gr.Column(scale=1, min_width=268, elem_id="settings"):
                    gr.Markdown("### Настройки")
                    backend = gr.Dropdown(
                        models,
                        value="mock",
                        label="Модель",
                        info="Mock — тест без нейросети. SD 1.5 — генерация.",
                        elem_id="backend",
                    )
                    with gr.Group(visible=False) as layers:
                        guidance = gr.Slider(
                            0.1,
                            30,
                            7,
                            step=0.1,
                            label="Guidance · CFG",
                            info="Выше — точнее следование промпту, но возможны артефакты.",
                            elem_id="guidance",
                        )
                        strength = gr.Slider(
                            0.01,
                            1,
                            0.7,
                            step=0.01,
                            label="Strength",
                            info="Насколько сильно менять исходный кадр.",
                            elem_id="strength",
                        )
                        with gr.Row():
                            use_lora = gr.Checkbox(
                                True,
                                label="LoRA",
                                info="Подключить веса стиля.",
                                min_width=100,
                            )
                            control = gr.Checkbox(
                                False,
                                label="ControlNet",
                                info="Удерживает форму.",
                                min_width=110,
                                elem_id="control",
                            )
                        with gr.Group(visible=False) as control_settings:
                            control_kind = gr.Dropdown(
                                [
                                    ("SoftEdge · мягкие контуры", "softedge"),
                                    ("Canny · резкие границы", "canny"),
                                    ("Depth · глубина", "depth"),
                                    ("Pose · поза человека", "pose"),
                                ],
                                value="softedge",
                                label="Карта ControlNet",
                                info="Depth и Pose требуют дополнительных моделей.",
                            )
                            control_weight = gr.Slider(
                                0,
                                2,
                                0.5,
                                step=0.05,
                                label="Вес ControlNet",
                                info="Выше — ближе к исходной структуре.",
                            )
                        with gr.Accordion("Веса и память", open=False):
                            model_id = gr.Dropdown(
                                models_sd,
                                value=models_sd[0],
                                label="Model ID",
                                info="Базовая модель проекта или SD из локального кэша.",
                            )
                            low_vram = gr.Checkbox(
                                False,
                                label="Low VRAM",
                                info="Экономия памяти GPU ценой скорости.",
                            )
                    with gr.Row():
                        size = gr.Number(
                            512,
                            minimum=64,
                            maximum=1536,
                            precision=0,
                            label="Размер · px",
                            info="Сторона, кратная 8.",
                            min_width=112,
                            elem_id="size",
                        )
                        seed = gr.Number(
                            42,
                            precision=0,
                            label="Seed",
                            info="Число для повтора.",
                            minimum=0,
                            maximum=4294967295,
                            min_width=110,
                            elem_id="seed",
                        )
                    with gr.Row():
                        frames = gr.Slider(
                            1,
                            240,
                            40,
                            step=1,
                            label="Лимит кадров",
                            min_width=140,
                            scale=3,
                            elem_id="frames",
                        )
                        fps = gr.Number(
                            8,
                            minimum=1,
                            maximum=60,
                            precision=3,
                            label="FPS",
                            info="Кадров в секунду.",
                            min_width=96,
                            scale=2,
                            elem_id="fps",
                        )
                    steps = gr.Slider(
                        1,
                        150,
                        20,
                        step=1,
                        label="Шаги SD",
                        info="Итерации на кадр. Больше шагов — дольше рендер.",
                        visible=False,
                    )
                    with gr.Accordion(
                        "AnimateDiff", open=False, visible=False
                    ) as motion_panel:
                        motion = gr.Checkbox(
                            label="Связать соседние кадры",
                            info="Рендер группами. Проба кадра работает без движения.",
                            elem_id="motion",
                        )
                        window = gr.Slider(
                            2,
                            32,
                            16,
                            step=1,
                            label="Window",
                            info="Сколько кадров обрабатывать вместе.",
                        )
                        overlap = gr.Slider(
                            0,
                            31,
                            4,
                            step=1,
                            label="Overlap",
                            info="Общие кадры соседних окон. Меньше Window.",
                        )
                        motion_steps = gr.Slider(
                            1,
                            150,
                            20,
                            step=1,
                            label="Шаги AnimateDiff",
                            info="Используются вместо шагов SD.",
                        )
                    with gr.Accordion("Постобработка и метрики", open=False):
                        audio = gr.Checkbox(True, label="Сохранить звук")
                        flicker = gr.Checkbox(
                            True,
                            label="Flicker",
                            info="Разница соседних кадров. Меньше — плавнее.",
                        )

                        def optional(key, label, help_text):
                            return gr.Checkbox(
                                False,
                                label=label,
                                interactive=ready[key],
                                info=help_text
                                if ready[key]
                                else help_text + " Пока недоступно.",
                            )

                        upscale = optional(
                            "upscale", "Апскейл ×2", "Удвоить размер кадра."
                        )
                        rife = optional(
                            "rife", "RIFE ×2", "Добавить промежуточные кадры."
                        )
                        color = optional(
                            "color",
                            "Цветосогласование",
                            "Привести цвета к первому кадру.",
                        )
                        warped = optional(
                            "warped", "Warped flicker", "Мерцание с учётом движения."
                        )
                        structure = optional(
                            "structure", "Structure", "Сохранение структуры."
                        )
                        style_metric = optional(
                            "style_metric", "Style", "Сходство с заданным стилем."
                        )
                    with gr.Accordion("Пресеты", open=False):
                        preset = gr.Dropdown(
                            preset_names(), value=None, label="Сохранённые"
                        )
                        load_btn = gr.Button("Применить")
                        title = gr.Textbox(label="Новое название")
                        save_btn = gr.Button("Сохранить настройки")
                        export = gr.File(label="Экспорт YAML", interactive=False)
                        upload = gr.File(
                            label="Импорт пресета студии", file_types=[".yaml", ".yml"]
                        )
                    frame = gr.Slider(
                        0,
                        39,
                        0,
                        step=1,
                        label="Кадр для пробы · от 0",
                        elem_id="trial-frame",
                    )
                    with gr.Column(elem_id="actions", min_width=0):
                        sample_btn = gr.Button("◉　Превью кадра", elem_id="trial")
                        run = gr.Button(
                            "✦　Сгенерировать видео",
                            variant="primary",
                            elem_id="render",
                        )
                        cancel = gr.Button("Остановить", size="sm", elem_id="stop")
                with gr.Column(scale=3, min_width=320):
                    with gr.Column(elem_id="compare"):
                        with gr.Row():
                            video = gr.Video(
                                label="Исходное видео",
                                sources=["upload"],
                                height=265,
                                elem_id="source",
                            )
                            output = gr.Video(
                                label="Результат",
                                interactive=False,
                                height=265,
                                elem_id="target",
                            )
                        with gr.Row(elem_id="transport"):
                            gr.Button("▶　Вместе", elem_id="sync", size="sm")
                            gr.Button("⛶　Презентация", elem_id="present", size="sm")
                        summary = gr.Markdown(
                            "Загрузите видео. В режиме Mock модель SD 1.5 не запускается."
                        )
                    with gr.Column(visible=False) as samples:
                        with gr.Row():
                            before = gr.Image(
                                label="Исходный кадр", interactive=False, height=245
                            )
                            after = gr.Image(
                                label="Превью стиля", interactive=False, height=245
                            )
                        sample_info = gr.Markdown()
                        hide_sample = gr.Button("Скрыть превью", size="sm")
                    morph = gr.Radio(
                        [("Один стиль", False), ("Морфинг", True)],
                        value=False,
                        show_label=False,
                        elem_id="workflow",
                    )
                    count = gr.Number(40, visible=False, precision=0)
                    sequence = gr.Textbox(
                        json.dumps(dict(points=[[0, "darksouls"]], styles={})),
                        interactive=True,
                        elem_id="seq-state",
                        show_label=False,
                        container=False,
                    )
                    metadata = gr.Textbox(
                        editor_catalog(),
                        interactive=False,
                        elem_id="seq-library",
                        show_label=False,
                        container=False,
                    )
                    gr.HTML('<div id="style-desk"></div>')
                    rescan = gr.Button(
                        "↻ Обновить стили из data/styles",
                        size="sm",
                        elem_id="scanStyles",
                    )
                    description = gr.Textbox(
                        elem_id="scene",
                        label="Описание сцены · общий Prompt для всех стилей",
                        placeholder="a bird flying over a mountain lake at sunset",
                        lines=1,
                        max_lines=3,
                    )
                    track = gr.HTML(
                        plan_view(
                            "darksouls",
                            "",
                            40,
                            False,
                            "pixel",
                            "mock",
                            False,
                            True,
                            "auto",
                            False,
                        ),
                        elem_id="sequence",
                    )
                    with gr.Accordion(
                        "Параметры перехода", open=False, visible=False
                    ) as timeline:
                        with gr.Row():
                            mode = gr.Dropdown(
                                ["pixel", "lora"],
                                value="pixel",
                                label="Morph",
                                info="Pixel смешивает кадры, LoRA — адаптеры.",
                                min_width=120,
                            )
                            easing = gr.Dropdown(
                                [
                                    "linear",
                                    "smoothstep",
                                    "cosine",
                                    "ease_in",
                                    "ease_out",
                                    "ease_in_out",
                                ],
                                value="smoothstep",
                                label="Easing",
                                info="Как меняется скорость перехода.",
                                min_width=120,
                            )
                            transition = gr.Dropdown(
                                ["crossfade", "wipe", "radial"],
                                value="crossfade",
                                label="Transition",
                                info="Растворение, шторка или круг.",
                                min_width=120,
                            )
                    with gr.Accordion("Метрики", open=False):
                        report = gr.JSON(show_label=False)
            with gr.Tab("Галерея") as gallery_tab:
                selection = gr.Textbox(
                    "", elem_id="work-key", show_label=False, container=False
                )
                with gr.Row(elem_id="library"):
                    with gr.Column(scale=4, min_width=350, elem_id="catalog"):
                        with gr.Row():
                            search = gr.Textbox(
                                placeholder="Поиск по видео, стилю или дате",
                                show_label=False,
                                container=False,
                                min_width=185,
                                scale=5,
                            )
                            reload_btn = gr.Button("Обновить", min_width=90, scale=2)
                        model_filter = gr.Radio(
                            ["Все", "SD 1.5", "Mock"],
                            value="Все",
                            show_label=False,
                            container=False,
                            elem_id="library-filter",
                        )
                        gallery = gr.HTML(elem_id="work-cards")
                    with gr.Column(scale=7, min_width=320, elem_id="viewer"):
                        saved = gr.HTML(player(None), elem_id="work-player")
                        reuse_btn = gr.Button(
                            "Перенести настройки в студию",
                            visible=False,
                            variant="primary",
                        )
                        with gr.Accordion("Метрики запуска", open=False):
                            details = gr.JSON(show_label=False)
            with gr.Tab("О проекте"):
                gr.Markdown(
                    "## ChronoMorph\nСириус · Алгоритмы и анализ данных\n\nВыберите стиль и опишите сцену по-английски. Для смены стилей включите морфинг и добавьте точки. Превью показывает один кадр без временной обработки. При полном рендере генератор случайных чисел меняет состояние от кадра к кадру, поэтому результат может отличаться."
                )
                gr.Markdown(f"Gradio {gr.__version__} · Python `{sys.executable}`")
                status = gr.Textbox(gpu_info(), interactive=False, label="Устройство")
                gr.Button("Обновить состояние GPU").click(
                    gpu_info, outputs=status, queue=False
                )

        fields.update(
            sequence=sequence,
            backend=backend,
            size=size,
            frames=frames,
            steps=steps,
            seed=seed,
            mode=mode,
            easing=easing,
            transition=transition,
            motion=motion,
            window=window,
            overlap=overlap,
            motion_steps=motion_steps,
            upscale=upscale,
            rife=rife,
            color=color,
            audio=audio,
            use_lora=use_lora,
            control=control,
            strength=strength,
            description=description,
            morph=morph,
        )
        added = dict(
            guidance=guidance,
            fps=fps,
            low_vram=low_vram,
            control_kind=control_kind,
            control_weight=control_weight,
            model_id=model_id,
            flicker=flicker,
            warped=warped,
            structure=structure,
            style_metric=style_metric,
        )
        fields.update(added)
        controls = list(fields.values())
        fast = dict(queue=False, show_progress="hidden")

        def show_layers(b, animated):
            sd = b == "sd15"
            return (
                gr.update(visible=sd),
                gr.update(visible=sd),
                gr.update(visible=sd and not animated),
            )

        gr.on(
            [backend.change, motion.change],
            show_layers,
            [backend, motion],
            [layers, motion_panel, steps],
            **fast,
        )
        control.change(
            lambda on: gr.update(visible=on), control, control_settings, **fast
        )
        demo.load(editor_catalog, outputs=metadata, **fast)
        rescan.click(editor_catalog, outputs=metadata, **fast)
        morph.change(lambda m: gr.update(visible=m), morph, timeline, **fast)
        hide_sample.click(lambda: gr.update(visible=False), outputs=samples, **fast)
        gr.on(
            [video.change, frames.change, fps.change],
            limit,
            [video, frames, fps],
            [count, frame],
            **fast,
        )
        args = [
            sequence,
            count,
            morph,
            mode,
            backend,
            motion,
            use_lora,
            control,
            fps,
        ]
        gr.on(
            [x.change for x in [*args, metadata]],
            editor_plan,
            args,
            track,
            trigger_mode="always_last",
            **fast,
        )
        save_btn.click(save, [title, *controls], [preset, export], **fast)
        load_btn.click(load_preset, preset, controls, **fast)
        upload.upload(lambda f: restore(Path(f)), upload, controls, **fast)
        reuse_btn.click(reuse, selection, controls, **fast)
        library_inputs = [selection, search, model_filter]
        library_outputs = [gallery, selection, saved, reuse_btn, details]
        selection.input(
            lambda *args: refresh(*args, clicked=True),
            library_inputs,
            library_outputs,
            trigger_mode="always_last",
            **fast,
        )
        gr.on(
            [gallery_tab.select, search.input, model_filter.input, reload_btn.click],
            refresh,
            library_inputs,
            library_outputs,
            trigger_mode="always_last",
            **fast,
        )
        run.click(
            render,
            [video, *controls],
            [output, summary, report],
            concurrency_id="gpu",
            concurrency_limit=1,
        ).success(refresh, library_inputs, library_outputs, **fast)
        sample_btn.click(
            sample,
            [video, frame, *controls],
            [samples, before, after, sample_info],
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        cancel.click(stop, outputs=summary, **fast)
    return demo.queue()


if __name__ == "__main__":
    cache = HERE / "outputs/.studio-cache"
    cache.mkdir(parents=True, exist_ok=True)
    for var in ("TMP", "TEMP", "TMPDIR", "GRADIO_TEMP_DIR"):
        os.environ[var] = str(cache / var)
        Path(os.environ[var]).mkdir(exist_ok=True)
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    import gradio as gr

    options = appearance(gr) if int(gr.__version__.split(".")[0]) >= 6 else {}
    demo = build_demo()
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("CHRONOMORPH_PORT", "7862")),
        prevent_thread_lock="--open" in sys.argv,
        allowed_paths=[str(OUT)],
        **options,
    )
    if "--open" in sys.argv:
        import shutil
        import subprocess
        import webbrowser

        if shutil.which("explorer.exe"):
            subprocess.run(["explorer.exe", demo.local_url], check=False)
        else:
            webbrowser.open(demo.local_url)
        demo.block_thread()
