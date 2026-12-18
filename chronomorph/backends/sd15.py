"""Реальный бэкенд: SD 1.5 img2img.

torch/diffusers импортируются лениво, чтобы CPU-тесты работали без них.
"""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from ..config import AppConfig
from ..types import Clip, FramePlan
from .base import Progress

CONTROLNET_MODELS = {
            "depth": "lllyasviel/control_v11f1p_sd15_depth",
            "softedge": "lllyasviel/control_v11p_sd15_softedge",
            "canny": "lllyasviel/control_v11p_sd15_canny",
            "pose": "lllyasviel/control_v11p_sd15_openpose",
        }

class SD15Renderer:
    name = "sd15"

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._pipe = None
        self._torch = None
        self._device = "cpu"


    def _load(self) -> None:
        try:
            import torch
            from diffusers import StableDiffusionImg2ImgPipeline, ControlNetModel, \
                StableDiffusionControlNetImg2ImgPipeline
        except ImportError as exc:  # noqa: BLE001
            raise RuntimeError(
                "Для backend=sd15 нужны torch и diffusers. "
                "Установите: bash scripts/install_torch.sh && "
                "pip install -r requirements.txt"
            ) from exc

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        if self.cfg.controlnet.enabled:
            model_id = CONTROLNET_MODELS[self.cfg.controlnet.kind]
            controlnet = ControlNetModel.from_pretrained(model_id, torch_dtype=dtype)
            pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                self.cfg.render.model_id,
                controlnet=controlnet,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )
        else:
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.cfg.render.model_id,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )

        if self.cfg.render.low_vram:
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe.to(self._device)
        self._pipe = pipe
        self._torch = torch

    def render(
            self,
            clip: Clip,
            plan: list[FramePlan],
            cfg: AppConfig,
            progress: Progress | None = None,
            control_maps: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        if len(plan) != clip.n_frames:
            raise ValueError(
                f"План ({len(plan)} кадров) не совпадает с клипом "
                f"({clip.n_frames} кадров)."
            )
        if cfg.controlnet.enabled:
            if control_maps is None or len(control_maps) != clip.n_frames:
                raise ValueError("При использовании ControlNet необходимо передать control_maps")
        if self._pipe is None:
            self._load()
        torch = self._torch
        generator = torch.Generator(device=self._device).manual_seed(cfg.seed)
        started = time.time()
        frames: list[np.ndarray] = []
        for index, (frame, frame_plan) in enumerate(zip(clip.frames, plan)):
            image = Image.fromarray(frame).convert("RGB").resize(
                (cfg.resolution, cfg.resolution)
            )
            args = {"prompt":frame_plan.prompt,
                "negative_prompt":frame_plan.negative or None,
                "image":image,
                "strength":cfg.render.strength,
                "num_inference_steps":cfg.render.steps,
                "guidance_scale":cfg.render.guidance,
                "generator":generator}
            if cfg.controlnet.enabled:
                control_image = Image.fromarray(control_maps[index]).convert("RGB").resize(
                (cfg.resolution, cfg.resolution))
                args["control_image"] = control_image
                args["controlnet_conditioning_scale"] = cfg.controlnet.weight
            result = self._pipe(**args).images[0]
            frames.append(np.asarray(result.convert("RGB"), dtype=np.uint8))
            if progress is not None:
                progress(index, len(plan), time.time() - started)
        return frames

# TODO(«РЕНДЕР: ControlNet»)
# Когда cfg.controlnet.enabled:
# 1) в _load() импортируйте ControlNetModel и
#    StableDiffusionControlNetImg2ImgPipeline из diffusers;
# 2) загрузите ControlNetModel по cfg.controlnet.kind и соберите
#    StableDiffusionControlNetImg2ImgPipeline(..., controlnet=...);
# 3) в render() передайте control_image и
#    controlnet_conditioning_scale=cfg.controlnet.weight.
# Карты контроля уже приходят в render(..., control_maps=...).
# Подсказки и названия чекпойнтов — в docs/tasks/day2.md.
