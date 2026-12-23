"""Скачивание весов с Hugging Face.

Каждый набор — отдельный репозиторий. LoRA со Civitai качаются вручную
(см. docs/theory/03_lora.md), т.к. требуют токена и клика в браузере.
"""

from __future__ import annotations

SETS: dict[str, dict] = {
    "sd15": {
        "repo_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "allow_patterns": [
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "unet/*",
            "vae/*",
            "feature_extractor/*",
        ],
    },
    # ControlNet (день 2). Модели ~700 МБ - 1.4 ГБ каждая.
    "controlnet-depth": {"repo_id": "lllyasviel/control_v11f1p_sd15_depth"},
    "controlnet-softedge": {"repo_id": "lllyasviel/control_v11p_sd15_softedge"},
    "controlnet-canny": {"repo_id": "lllyasviel/control_v11p_sd15_canny"},
    "controlnet-pose": {"repo_id": "lllyasviel/control_v11p_sd15_openpose"},
    # AnimateDiff (день 5).
    "animatediff": {"repo_id": "guoyww/animatediff-motion-adapter-v1-5-2"},

    # Апскейл (день 6).
    "esrgan": {"repo_id": "stabilityai/stable-diffusion-x4-upscaler"},
    # Датасеты
    "arcane-dataset": {
        "repo_id": "nitrosocke/arcane-diffusion-dataset",
        "repo_type": "dataset",
        "local_dir": "data/styles/arcane_manual",
    },
}


def fetch(name: str = "sd15", local_dir: str | None = None) -> str:
    if name not in SETS:
        raise ValueError(f"Неизвестный набор: {name}. Доступно: {sorted(SETS)}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # noqa: BLE001
        raise RuntimeError(
            "Нужен пакет huggingface-hub: .venv/bin/pip install huggingface-hub"
        ) from exc

    spec = SETS[name]
    target_dir = local_dir or spec.get("local_dir")

    print(f"downloading {name}: {spec['repo_id']}")
    path = snapshot_download(
        repo_id=spec["repo_id"],
        repo_type=spec.get("repo_type", "model"),
        allow_patterns=spec.get("allow_patterns"),
        local_dir=target_dir,
    )
    print(f"ok: {path}")
    return path
