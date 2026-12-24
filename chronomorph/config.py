"""Загрузка и валидация YAML-конфигов.

Конфиг — единственный источник правды о том, какие слои включены.
Каждый день меняется один-два флага, а не код оркестратора.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from .types import StyleSpec, TimelinePoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    """Ошибка в конфиге с человекочитаемым текстом."""


@dataclass
class RenderConfig:
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    steps: int = 20
    guidance: float = 7.0
    strength: float = 0.7
    low_vram: bool = False


@dataclass
class ControlNetConfig:
    enabled: bool = False
    kind: str = "depth"
    weight: float = 0.6


@dataclass
class LoraConfig:
    enabled: bool = False
    adapters: dict[str, str] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)

@dataclass
class AnimateDiffConfig:
    enabled: bool = False
    window: int = 16
    overlap: int = 4
    steps: int = 6


@dataclass
class MorphConfig:
    """Как склеивать стили во времени."""

    # pixel (два прохода + смешивание кадров) | lora (один проход, два адаптера)
    # | embedding (резерв под slerp эмбеддингов)
    mode: str = "pixel"
    # linear | smoothstep | ease_in | ease_out | ease_in_out | cosine
    easing: str = "smoothstep"
    # crossfade | wipe | radial
    transition: str = "crossfade"


@dataclass
class PostprocessConfig:
    upscale: bool = False
    rife: bool = False
    color: bool = False
    audio: bool = True


@dataclass
class MetricsConfig:
    flicker: bool = True
    warped: bool = False  # flicker с выравниванием по оптическому потоку
    style: bool = False  # сходство со стилем
    structure: bool = False  # сохранность структуры


@dataclass
class AppConfig:
    input: Path
    output: Path
    styles: dict[str, StyleSpec]
    timeline: list[TimelinePoint]
    backend: str = "sd15"
    resolution: int = 512
    fps: float = 8.0
    max_frames: int = 40
    seed: int = 42
    render: RenderConfig = field(default_factory=RenderConfig)
    controlnet: ControlNetConfig = field(default_factory=ControlNetConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    animatediff: AnimateDiffConfig = field(default_factory=AnimateDiffConfig)
    morph: MorphConfig = field(default_factory=MorphConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    source_config: Path | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], project_root: Path = PROJECT_ROOT) -> AppConfig:
        if not isinstance(raw, dict):
            raise ConfigError("Конфиг должен быть YAML-словарём.")

        known = {f.name for f in fields(cls)} | {"extends"}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigError(f"Неизвестные ключи в конфиге: {', '.join(unknown)}")

        for key in ("input", "output", "styles", "timeline"):
            if key not in raw:
                raise ConfigError(f"В конфиге отсутствует обязательный ключ: {key}")

        styles_raw = raw["styles"]
        if not isinstance(styles_raw, dict) or not styles_raw:
            raise ConfigError("styles должен быть непустым словарём: имя -> описание.")

        styles: dict[str, StyleSpec] = {}
        for name, value in styles_raw.items():
            if isinstance(value, str):
                styles[name] = StyleSpec(name=name, prompt=value)
            elif isinstance(value, dict):
                allowed = {"prompt", "negative", "lora"}
                extra = sorted(set(value) - allowed)
                if extra:
                    raise ConfigError(f"Стиль '{name}': неизвестные ключи {extra}")
                if "prompt" not in value:
                    raise ConfigError(f"Стиль '{name}': нужен prompt.")
                styles[name] = StyleSpec(
                    name=name,
                    prompt=str(value["prompt"]),
                    negative=str(value.get("negative", "")),
                    lora=value.get("lora"),
                )
            else:
                raise ConfigError(f"Стиль '{name}': ожидается строка или словарь.")

        timeline_raw = raw["timeline"]
        if not isinstance(timeline_raw, list) or not timeline_raw:
            raise ConfigError("timeline должен быть непустым списком точек.")
        timeline: list[TimelinePoint] = []
        for item in timeline_raw:
            if not isinstance(item, dict) or "t" not in item or "style" not in item:
                raise ConfigError("Каждая точка timeline: {t: <секунды>, style: <имя>}.")
            timeline.append(TimelinePoint(t=float(item["t"]), style=str(item["style"])))

        cfg = cls(
            input=_resolve_path(raw["input"], project_root),
            output=_resolve_path(raw["output"], project_root),
            styles=styles,
            timeline=timeline,
            backend=str(raw.get("backend", "sd15")),
            resolution=int(raw.get("resolution", 512)),
            fps=float(raw.get("fps", 8.0)),
            max_frames=int(raw.get("max_frames", 40)),
            seed=int(raw.get("seed", 42)),
            render=_subconfig(RenderConfig, raw.get("render"), "render"),
            controlnet=_subconfig(ControlNetConfig, raw.get("controlnet"), "controlnet"),
            lora=_subconfig(LoraConfig, raw.get("lora"), "lora"),
            animatediff=_subconfig(AnimateDiffConfig, raw.get("animatediff"), "animatediff"),
            morph=_subconfig(MorphConfig, raw.get("morph"), "morph"),
            postprocess=_subconfig(PostprocessConfig, raw.get("postprocess"), "postprocess"),
            metrics=_subconfig(MetricsConfig, raw.get("metrics"), "metrics"),
        )
        validate(cfg)
        return cfg


def _subconfig(cls: type, raw: Any, name: str):
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(f"{name} должен быть словарём.")
    allowed = {f.name for f in fields(cls)}
    extra = sorted(set(raw) - allowed)
    if extra:
        raise ConfigError(f"{name}: неизвестные ключи {extra}")
    return cls(**raw)


def _resolve_path(value: Any, project_root: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_raw(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Конфиг не найден: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Не удалось прочитать YAML {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Конфиг {path} должен быть словарём.")

    parent = data.pop("extends", None)
    if parent:
        parent_path = (path.parent / str(parent)).resolve()
        data = _deep_merge(_load_raw(parent_path), data)
    return data


def load_config(path: str | Path = "configs/day1.yaml") -> AppConfig:
    path = Path(path)
    cfg = AppConfig.from_dict(_load_raw(path))
    cfg.source_config = path
    return cfg


def with_overrides(cfg: AppConfig, **kwargs: Any) -> AppConfig:
    """Аккуратно заменить поля верхнего уровня (используется в CLI)."""
    allowed = {f.name for f in fields(AppConfig)}
    for key in kwargs:
        if key not in allowed:
            raise ConfigError(f"Нельзя переопределить поле: {key}")
    clean = {k: v for k, v in kwargs.items() if v is not None}
    updated = replace(cfg, **clean)
    validate(updated)
    return updated


def _jsonable(value):
    """Привести значение к JSON-типу: Path -> str, dataclass -> dict."""
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {f.name: _jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def config_to_dict(cfg: AppConfig) -> dict:
    """Полный JSON-снимок конфига запуска. Единый источник для metrics.json
    и вывода в консоль."""
    return _jsonable(asdict(cfg))


def validate(cfg: AppConfig) -> None:
    if cfg.backend not in {"mock", "sd15"}:
        raise ConfigError("backend должен быть 'mock' или 'sd15'.")
    if cfg.resolution < 64 or cfg.resolution % 8 != 0:
        raise ConfigError("resolution должен быть >= 64 и кратен 8.")
    if cfg.fps <= 0:
        raise ConfigError("fps должен быть больше 0.")
    if cfg.max_frames < 1:
        raise ConfigError("max_frames должен быть >= 1.")
    if cfg.render.steps < 1 or cfg.render.steps > 150:
        raise ConfigError("render.steps должен быть в диапазоне 1..150.")
    if not 0 < cfg.render.strength <= 1:
        raise ConfigError("render.strength должен быть в диапазоне (0, 1].")
    if cfg.render.guidance <= 0:
        raise ConfigError("render.guidance должен быть больше 0.")
    if cfg.output.suffix.lower() != ".mp4":
        raise ConfigError("output должен заканчиваться на .mp4.")
    if not cfg.timeline:
        raise ConfigError("timeline не может быть пустым.")

    previous = -1.0
    for point in cfg.timeline:
        if point.t < 0:
            raise ConfigError("Время в timeline не может быть отрицательным.")
        if point.t < previous:
            raise ConfigError("Точки timeline должны идти по возрастанию времени.")
        previous = point.t
        if point.style not in cfg.styles:
            raise ConfigError(
                f"Стиль '{point.style}' есть в timeline, но не описан в styles."
            )

    if cfg.controlnet.kind not in {"depth", "softedge", "canny", "pose"}:
        raise ConfigError("controlnet.kind: depth, softedge, canny или pose.")
    if not 0 <= cfg.controlnet.weight <= 2:
        raise ConfigError("controlnet.weight должен быть в диапазоне 0..2.")
    if cfg.animatediff.overlap >= cfg.animatediff.window:
        raise ConfigError("animatediff.overlap должен быть меньше window.")
    if cfg.morph.mode not in {"pixel", "lora", "embedding"}:
        raise ConfigError("morph.mode: pixel, lora или embedding.")
    if cfg.morph.easing not in {
        "linear",
        "smoothstep",
        "ease_in",
        "ease_out",
        "ease_in_out",
        "cosine",
    }:
        raise ConfigError(
            "morph.easing: linear, smoothstep, ease_in, ease_out, "
            "ease_in_out или cosine."
        )
    if cfg.morph.transition not in {"crossfade", "wipe", "radial"}:
        raise ConfigError("morph.transition: crossfade, wipe или radial.")
