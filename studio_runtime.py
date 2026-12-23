"""Isolated UI rendering. The team's pipeline owns full video generation."""

import atexit
import contextlib
import gc
import multiprocessing as mp
import re
import sys
import threading
import time
import traceback
from pathlib import Path


class RenderCancelled(Exception):
    """User requested cancellation."""


class Status:
    def __init__(self, pipe, motion):
        self.pipe = pipe
        self.unit = "Окна" if motion else "Кадры"

    def write(self, text):
        sys.__stdout__.write(text)
        match = re.search(r"frame (\d+)/(\d+)\s+([\d.]+)s", text)
        if match:
            i, n, sec = match.groups()
            eta = float(sec) * (int(n) / int(i) - 1)
            self.pipe.send(
                (
                    "progress",
                    (int(i), int(n)),
                    f"{self.unit} {i}/{n} · осталось ≈ {eta:.0f} с на рендер",
                )
            )
        for token, label in [
            ("[1/4]", "Чтение видео"),
            ("[2/4]", "Планирование"),
            ("[3/4]", "Загрузка модели и рендер"),
            ("[4/4]", "Сохранение видео и метрик"),
        ]:
            if text.startswith(token):
                self.pipe.send(("progress", None, label))
        return len(text)

    def flush(self):
        sys.__stdout__.flush()


def model_key(c):
    return (
        c.backend,
        c.render.model_id,
        c.render.low_vram,
        c.controlnet.enabled,
        c.controlnet.kind,
        tuple(
            (name, path, (Path(__file__).resolve().parent / path).stat().st_mtime_ns)
            for name, path in sorted(c.lora.adapters.items())
            if c.lora.enabled
        ),
    )


def clear_memory():
    gc.collect()
    if "torch" in sys.modules:
        sys.modules["torch"].cuda.empty_cache()


def preview_frame(c, index, renderer):
    from chronomorph import io_video, schedule

    clip = io_video.load_video(
        c.input, fps=c.fps, resolution=c.resolution, start=index / c.fps, max_frames=1
    )
    frame = schedule.build_plan(index + 1, c)[index]
    maps = None
    if c.controlnet.enabled:
        from chronomorph.control_maps import extract_control_maps

        maps = extract_control_maps(clip, c.controlnet.kind, c.resolution)
    output = renderer.render(clip, [frame], c, control_maps=maps)
    return clip.frames[0], output[0]


def worker(pipe):
    from chronomorph import pipeline
    from chronomorph.backends.base import build_renderer

    renderer = key = None
    while pipe.poll(300):
        try:
            cfg, index = pipe.recv()
        except EOFError:
            return
        try:
            if index is None:
                renderer = key = None
                clear_memory()
                with contextlib.redirect_stdout(Status(pipe, cfg.animatediff.enabled)):
                    path = pipeline.run(cfg)
                pipe.send(("done", path))
                return
            new_key = model_key(cfg)
            warm = renderer is not None and key == new_key
            if not warm:
                renderer = None
                clear_memory()
                renderer = build_renderer(cfg)
                key = new_key
            pipe.send(
                (
                    "progress",
                    None,
                    "Модель в памяти · превью" if warm else "Подготовка превью",
                )
            )
            pair = preview_frame(cfg, index, renderer)
            pipe.send(("done", pair))
        except Exception as exc:
            traceback.print_exc()
            pipe.send(("error", str(exc)))
            return


class RenderSession:
    """One local GPU queue. A stop request only applies to its owner's task."""

    def __init__(self):
        self.proc = self.pipe = self.owner = None
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        atexit.register(self.close)

    def stop(self, owner):
        with self.lock:
            if self.owner is not None and self.owner == owner:
                self.cancel.set()
                return "Останавливаю обработку…"
        return "Нет активного рендера в этой вкладке."

    def close(self):
        if self.proc:
            if self.proc.is_alive():
                self.proc.terminate()
            self.proc.join(3)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join()
            self.pipe.close()
            self.proc = self.pipe = None

    def run(self, cfg, index, owner, progress):
        with self.lock:
            if self.owner is not None:
                raise RuntimeError("Рендер уже выполняется.")
            self.cancel.clear()
            self.owner = owner
        keep = False
        try:
            if not self.proc or not self.proc.is_alive():
                self.close()
                ctx = mp.get_context("spawn")
                self.pipe, child = ctx.Pipe()
                self.proc = ctx.Process(target=worker, args=(child,), daemon=True)
                self.proc.start()
                child.close()
            self.pipe.send((cfg, index))
            since = time.monotonic()
            value, label = None, "Подготовка"
            last = -1
            while not self.cancel.is_set():
                if self.pipe.poll(0.25):
                    msg = self.pipe.recv()
                    if msg[0] == "done":
                        keep = index is not None
                        return msg[1]
                    if msg[0] == "error":
                        raise RuntimeError(msg[1])
                    _, value, label = msg
                    last = -1
                elapsed = int(time.monotonic() - since)
                if last != elapsed:
                    progress(value, desc=f"{label} · прошло {elapsed} с")
                    last = elapsed
            raise RenderCancelled("Рендер остановлен.")
        except (EOFError, BrokenPipeError) as exc:
            raise RuntimeError(
                "Процесс рендера завершился. Проверьте свободную память и повторите запуск."
            ) from exc
        finally:
            if not keep:
                self.close()
            with self.lock:
                self.owner = None
