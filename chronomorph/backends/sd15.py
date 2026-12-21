"""Реальный бэкенд: SD 1.5 img2img.

torch/diffusers импортируются лениво, чтобы CPU-тесты работали без них.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import lora
from ..config import AppConfig, PROJECT_ROOT
from ..types import Clip, FramePlan
from .base import Progress
from ..morph import make_transition_mask, blend_frames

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
        if self.cfg.lora.enabled:
            for name, raw_path in self.cfg.lora.adapters.items():
                path = Path(raw_path)
                if not path.is_absolute() and not path.exists():
                    candidate = PROJECT_ROOT / path
                    if candidate.exists():
                        path = candidate
                if not path.exists():
                    raise FileNotFoundError(f"Файл LoRA '{name}' не найден: {path}")
                pipe.load_lora_weights(str(path), adapter_name=name)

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

            is_transition = (
                frame_plan.prompt_b is not None and 0.0 < frame_plan.s < 1.0
            )

            use_lora_morph = (
                is_transition
                and cfg.morph.mode == "lora"
                and bool(frame_plan.loras)
            )

            if (not is_transition) or (use_lora_morph):
                weights = lora.frame_loras(frame_plan, cfg)
                if weights:
                    names = list(weights)
                    self._pipe.set_adapters(names, [weights[name] for name in names])

                result = self._pipe(**args).images[0]
                final_frame = np.asarray(result.convert("RGB"), dtype=np.uint8)
            else:
                weights = lora.frame_loras(frame_plan, cfg)
                if weights:
                    names = list(weights)
                    self._pipe.set_adapters(names, [weights[name] for name in names])
                
                args_a = {
                    **args,
                }
                res_a = self._pipe(**args_a).images[0]
                img_a = np.asarray(res_a.convert("RGB"), dtype=np.uint8)

                frame_plan_b = FramePlan(index=frame_plan.index, time=frame_plan.time, prompt=frame_plan.prompt_b)
                weights = lora.frame_loras(frame_plan_b, cfg)

                if weights:
                    names = list(weights)
                    self._pipe.set_adapters(names, [weights[name] for name in names])

                args_b = {
                    **args,
                    "prompt": frame_plan.prompt_b,
                    "negative_prompt": frame_plan.negative_b or None,
                }
                res_b = self._pipe(**args_b).images[0]
                img_b = np.asarray(res_b.convert("RGB"), dtype=np.uint8)

                transition = cfg.morph.transition
                if transition == "crossfade":
                    final_frame = blend_frames(img_a, img_b, frame_plan.s)
                else:
                    mask = make_transition_mask(
                        img_a.shape[0], img_a.shape[1], frame_plan.s, transition
                    )
                    final_frame = blend_frames(img_a, img_b, frame_plan.s, mask=mask)
            frames.append(final_frame)
            if progress is not None:
                progress(index, len(plan), time.time() - started)
        return frames



# TODO(«РЕНДЕР»)
# Морфинг в SD15Renderer:
# - mode == "pixel": два прохода (A и B со своими LoRA) и смешивание кадров
#   через blend_frames с учётом cfg.morph.transition;
# - mode == "lora": один проход с обоими адаптерами из frame_plan.loras;
# - ControlNet-карта, генератор/seed и progress не должны сломаться.
# См. docs/tasks/day4.md.
