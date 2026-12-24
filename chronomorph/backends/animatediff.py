"""AnimateDiff-бэкенд: временно согласованная генерация окнами (день 5)."""

from __future__ import annotations

from dataclasses import dataclass

import time
import numpy as np


from ..config import AppConfig, PROJECT_ROOT
from ..types import Clip, FramePlan
from .base import Progress
from pathlib import Path
from chronomorph import lora
from ..morph import blend_frames
from ..windows import blend_windows, plan_windows

MOTION_ADAPTER_ID = "guoyww/animatediff-motion-adapter-v1-5-2"


@dataclass(frozen=True)
class StylePass:
    """Одно условие стиля, под которым рендерится всё окно."""

    prompt: str
    negative: str = ""


@dataclass(frozen=True)
class FrameRecipe:
    """Как собрать конкретный кадр окна из стилевых проходов.

    style_b is None — кадр берётся из прохода style_a как есть.
    Иначе кадр — смесь style_a и style_b с весом s (0 < s < 1).
    """

    style_a: StylePass
    style_b: StylePass | None = None
    s: float = 0.0


def plan_window_styles(
        window_plan: list[FramePlan],
) -> tuple[list[StylePass], list[FrameRecipe]]:
    """Определить стилевые проходы и рецепты кадров для одного окна.

    В окне может быть один стиль, один переход A -> B или несколько
    переходов A -> B -> C. Поэтому сначала собираем все уникальные условия
    стиля в порядке первого появления, затем для каждого кадра окна
    возвращаем рецепт: чисто style_a, чисто style_b (при s >= 1) или
    смесь style_a/style_b с весом s (при 0 < s < 1 и заданном prompt_b).

    Возвращает (styles, recipes), где len(recipes) == len(window_plan).
    Пустой план -> ([], []).
    """

    style_passes: list[StylePass] = []
    frame_recipes: list[FrameRecipe] = []

    for frame in window_plan:
        style_a = StylePass(frame.prompt, frame.negative)
        if (style_a not in style_passes) and (frame.s < 1):
            style_passes.append(style_a)
        
        if frame.prompt_b:
            style_b = StylePass(frame.prompt_b, frame.negative_b)
            if 0 < frame.s < 1:
                if style_b not in style_passes:
                    style_passes.append(style_b)
                frame_recipes.append(FrameRecipe(style_a, style_b, frame.s))
            elif frame.s >= 1:
                if style_b not in style_passes:
                    style_passes.append(style_b)
                frame_recipes.append(FrameRecipe(style_b, None, frame.s))
            else:
                frame_recipes.append(FrameRecipe(style_a, None, frame.s))
        else:
            frame_recipes.append(FrameRecipe(style_a, None, frame.s))
    
    return style_passes, frame_recipes
    # TODO(«ДВИЖЕНИЕ: СТИЛИ ОКНА»)


class AnimateDiffRenderer:
    name = "animatediff"

    def __init__(self, cfg: AppConfig) -> None:
        """Запомнить конфиг и подготовить пустые поля для ленивой загрузки."""
        self.cfg = cfg
        self._pipe = None
        self._torch = None
        self._device = "cpu"
        self._pipe_flag = False
        self._use_controlnet = False

    def _load(self) -> None:
        """Лениво загрузить MotionAdapter, пайплайн и LoRA-адаптеры.

        Нужны torch и diffusers; импорты — внутри метода.
        Поддержите video-to-video пайплайн с фолбэком на обычный AnimateDiff,
        загрузку LoRA из cfg.lora.adapters и low_vram-режим.
        """
        try:
            import torch
            import diffusers
            self._torch = torch
        except ImportError as e:
            raise RuntimeError("Ошибка импорта библиотек AnimateDiffRenderer._load") from e
        cuda = torch.cuda.is_available()
        self._device = "cuda" if cuda else "cpu"
        dtype = torch.float16 if cuda else torch.float32
        motion_adapter = diffusers.MotionAdapter.from_pretrained(
            MOTION_ADAPTER_ID, torch_dtype=dtype
        )
        if self.cfg.controlnet.enabled:
            from .sd15 import CONTROLNET_MODELS

            controlnet = diffusers.ControlNetModel.from_pretrained(
                CONTROLNET_MODELS[self.cfg.controlnet.kind], torch_dtype=dtype
            )
            pipeline = getattr(
                diffusers, "AnimateDiffVideoToVideoControlNetPipeline", None
            )
            if pipeline is None:
                raise RuntimeError(
                    "Нужен diffusers с AnimateDiffVideoToVideoControlNetPipeline"
                )
            self._pipe_flag = True
            self._use_controlnet = True
            pipe = pipeline.from_pretrained(
                self.cfg.render.model_id,
                motion_adapter=motion_adapter,
                controlnet=controlnet,
                torch_dtype=dtype,
            )
        else:
            self._use_controlnet = False
            pipeline = getattr(diffusers, "AnimateDiffVideoToVideoPipeline", None)
            self._pipe_flag = pipeline is not None
            if not self._pipe_flag:
                pipeline = diffusers.AnimateDiffPipeline
            pipe = pipeline.from_pretrained(
                self.cfg.render.model_id,
                motion_adapter=motion_adapter,
                torch_dtype=dtype,
            )
        if self.cfg.lora.enabled:
            for key, value in self.cfg.lora.adapters.items():
                lora_path = Path(value)
                if not lora_path.is_file():
                    lora_path = PROJECT_ROOT / lora_path
                    if not lora_path.is_file():
                        raise FileNotFoundError(f"Не удалось найты веса Lora адаптера:{key} по пути:{lora_path}")
                pipe.load_lora_weights(lora_path, adapter_name=key)
        if self.cfg.render.low_vram:
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()
        pipe.to(self._device)
        self._pipe = pipe

    def _set_adapters(self, frame_plan: FramePlan, cfg: AppConfig) -> None:
        """Выставить LoRA-адаптеры под конкретный кадр/план."""
        weights = lora.frame_loras(frame_plan, cfg)
        if not weights:
            return
        keys = list(weights.keys())
        values = [
            weights[key] * cfg.lora.weights.get(key, 1.0)
            for key in keys
        ]
        self._pipe.set_adapters(keys, values)

    def _run_window(
            self,
            cfg: AppConfig,
            frames: list[np.ndarray],
            prompt: str,
            negative: str,
            seed: int,
            control_frames: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """Отрендерить одно окно кадров одним промптом.

        Вернуть список кадров той же длины, что и frames, в uint8 RGB.
        """
        target_len = len(frames)
        if target_len == 0:
            return []
        
        from PIL import Image

        if self._pipe is None:
            self._load()

        torch = self._torch
        if torch is None:
            import torch
        
        generator = torch.Generator(device=self._device).manual_seed(seed)
        size = cfg.resolution

        args: dict[str, object] = {
            "prompt": prompt,
            "negative_prompt": negative or None,
            "num_inference_steps": cfg.animatediff.steps,
            "guidance_scale": cfg.render.guidance,
            "generator": generator,
            "width": size,
            "height": size
        }

        if self._pipe_flag:
            video_pil = [
                Image.fromarray(f).convert("RGB").resize((size, size))
                for f in frames
            ]
            args["video"] = video_pil
            args["strength"] = cfg.render.strength
        else:
            args["num_frames"] = target_len

        if self._use_controlnet:
            if control_frames is None:
                raise ValueError("Для ControlNet нужны контрольные карты окна.")
            args["conditioning_frames"] = [
                Image.fromarray(f).convert("RGB").resize((size, size))
                for f in control_frames
            ]
            args["controlnet_conditioning_scale"] = cfg.controlnet.weight

        output = self._pipe(**args)

        raw_frames = output.frames[0] if hasattr(output, "frames") else output

        result: list[np.ndarray] = []
        for frame in raw_frames:
            if isinstance(frame, Image.Image):
                arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
            elif hasattr(frame, "detach"):
                t = frame.detach().cpu()
                if t.ndim == 3 and t.shape[0] in (1, 3, 4):
                    t = t.permute(1, 2, 0)
                arr = np.clip(t.numpy() * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.asarray(frame)
                if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8, copy=False)
            result.append(arr)

        if len(result) > target_len:
            result = result[:target_len]
        elif len(result) < target_len:
            fallback = (
                result[-1]
                if result
                else np.zeros((size, size, 3), dtype=np.uint8)
            )
            while len(result) < target_len:
                result.append(fallback.copy())
        
        return result

        # TODO(«ДВИЖЕНИЕ: ОКНО»)

    def render(
            self,
            clip: Clip,
            plan: list[FramePlan],
            cfg: AppConfig,
            progress: Progress | None = None,
            control_maps: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """Отрендерить клип окнами и склеить их кроссфейдом."""

        if len(plan) != clip.n_frames:
            raise ValueError(
                f"План ({len(plan)} кадров) не совпадает с клипом "
                f"({clip.n_frames} кадров)."
            )
        
        if (control_maps is not None) and (len(control_maps) != clip.n_frames):
            raise ValueError(
                f"Карты контроля ({len(control_maps)} кадров) не совпадают с клипом "
                f"({clip.n_frames} кадров)."
            )
            
        if clip.n_frames == 0:
            return []
        
        if self._pipe is None:
            self._load()
        if self._use_controlnet and control_maps is None:
            raise ValueError(
                "При использовании ControlNet необходимо передать control_maps"
            )

        windows = plan_windows(
            clip.n_frames, cfg.animatediff.window, cfg.animatediff.overlap
        )

        started = time.time()
        window_outputs: list[list[np.ndarray]] = []

        for win_idx, (start, end) in enumerate(windows):
            win_frames = clip.frames[start:end]
            win_plan = plan[start:end]
            styles, recipes = plan_window_styles(win_plan)

            control_slice = (
                control_maps[start:end] if self._use_controlnet else None
            )
            rendered_by_style: dict[StylePass, list[np.ndarray]] = {}
            for style_idx, style in enumerate(styles):
                synthetic_plan = FramePlan(
                    index=start,
                    time=win_plan[0].time,
                    prompt=style.prompt,
                    negative=style.negative,
                )
                self._set_adapters(synthetic_plan, cfg)
                pass_seed = cfg.seed + start + style_idx * 1000
                run_kwargs = {}
                if self._use_controlnet:
                    run_kwargs["control_frames"] = control_slice
                rendered_by_style[style] = self._run_window(
                    cfg, win_frames, style.prompt, style.negative, pass_seed,
                    **run_kwargs,
                )

            win_result: list[np.ndarray] = []
            for frame_idx, recipe in enumerate(recipes):
                img_a = rendered_by_style[recipe.style_a][frame_idx]
                if recipe.style_b is None:
                    win_result.append(img_a.copy())
                else:
                    img_b = rendered_by_style[recipe.style_b][frame_idx]
                    win_result.append(blend_frames(img_a, img_b, recipe.s))

            window_outputs.append(win_result)

            if progress is not None:
                progress(win_idx, len(windows), time.time() - started)

        return blend_windows(windows, window_outputs, cfg.animatediff.overlap)
        # TODO(«ДВИЖЕНИЕ: РЕНДЕР»)
        
