# ChronoMorph

Видеоредактор, который переводит короткое видео в художественный стиль.
Содержание (позы, лица, геометрия) берётся из исходника, меняется только манера:
стиль, переходы между стилями, временная согласованность и постобработка.

## Быстрый старт

Нужны Python 3.11+ и `ffmpeg` (или пакет `imageio-ffmpeg`, он ставится с зависимостями).

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/install_torch.sh      # torch/torchvision под CPU или CUDA

python -m chronomorph doctor       # проверить окружение, GPU, ffmpeg
python -m chronomorph demo         # быстрый mock-ролик без GPU
pytest -q                          # CPU-тесты; GPU-тест пропускается без CUDA
```

`torch` не входит в `requirements.txt` и ставится отдельно через
`scripts/install_torch.sh`. Для GPU-рендера нужны скачанные веса и CUDA.

## Схема пайплайна

```text
входное видео + YAML-конфиг
          │
          ▼
  io_video.load_video ──► Clip (кадры, fps)
          │
          ▼
  schedule.build_plan ──► FramePlan[] (стиль, переход, s(t), LoRA)
          │
          ▼
  generate.generate
    ├─ animatediff.enabled ──► AnimateDiffRenderer
    └─ иначе ───────────────► MockRenderer / SD15Renderer
          │
          ▼
  postprocess.apply: upscale → rife → color
          │
          ▼
  io_video.save_video (+ звук) + screenshots
          │
          ▼
  metrics.write_report ──► <output>.metrics.json
```

В `metrics.json` пишется полный снимок конфига запуска (`config_to_dict`) и
runtime-поля: `frames`, `out_resolution`, `out_fps`, `elapsed_sec`, метрики
`flicker`, `psnr`/`structure` при включении.

## Модули

### Ядро (`chronomorph/`)

| Модуль | Что делает |
|---|---|
| `types.py` | Общие структуры: `Clip`, `StyleSpec`, `TimelinePoint`, `FramePlan`. |
| `config.py` | Загрузка YAML с `extends`, вложенные конфиги `render/controlnet/lora/animatediff/morph/postprocess/metrics`, валидация, `config_to_dict`. |
| `cli.py`, `__main__.py` | CLI-команды `run`, `demo`, `doctor`, `fetch`; вывод итоговых параметров запуска. |
| `pipeline.py` | Сквозной проход: видео → план → рендер → постобработка → сохранение → отчёт. |
| `schedule.py` | Таймлайн, easing-кривые, `build_plan`: `s(t)`, `prompt_b/negative_b`, веса LoRA. |
| `generate.py` | Выбор бэкенда и извлечение ControlNet-карт перед рендером. |
| `backends/base.py` | Протокол `Renderer` и `build_renderer(cfg)`. |
| `backends/mock.py` | Детерминированная CPU-стилизация (без нейросети): переходы `pixel`/`wipe`/`radial`, LoRA-режим как пиксельный fallback. |
| `backends/sd15.py` | SD 1.5 img2img через `diffusers`: LoRA (`set_adapters`), ControlNet, переходы `pixel`/`lora`, ленивые импорты. |
| `backends/animatediff.py` | AnimateDiff video-to-video окнами: `MotionAdapter`, временная согласованность, ControlNet (`AnimateDiffVideoToVideoControlNetPipeline`), LoRA-веса, рендер уникальных стилей окна и кроссфейд. |
| `windows.py` | `plan_windows`, `crossfade_weights`, `blend_windows`. |
| `morph.py` | `blend_frames` (скаляр/маска), `slerp`, `blend_weights`, `make_transition_mask` (`wipe`/`radial`). |
| `lora.py` | `frame_loras`: какие адаптеры и с какими весами применить к кадру. |
| `control_maps.py`, `control_maps_aux.py` | Построение карт ControlNet: `depth`, `softedge`, `canny`, `pose`. |
| `postprocess.py` | `upscale` (CPU Lanczos ×2; опционально Real-ESRGAN), `rife`/`interpolate_linear`, цветосогласование `match_color`. |
| `metrics.py` | `flicker`, `psnr`, `structure`, запись JSON-отчёта. |
| `io_video.py` | Чтение/запись видео через ffmpeg, звук, скриншоты, синтетический тестовый клип. |
| `doctor.py` | Проверка Python, ffmpeg, torch/CUDA, diffusers, весов, конфигов. |
| `weights.py` | Наборы весов и `fetch` с Hugging Face. |

### UI и скрипты

| Файл | Что делает |
|---|---|
| `app.py` | Gradio-студия: загрузка видео, редактор таймлайна, стили/превью, параметры SD/AnimateDiff/ControlNet/postprocess, пресеты, галерея результатов. |
| `studio_runtime.py` | Фоновый процесс рендера и превью, прогресс, отмена задачи. |
| `studio_gallery.py`, `studio.css`, `studio.js` | Галерея готовых роликов, плеер и оформление интерфейса. |
| `scripts/train_lora.py`, `train_lora_data.py`, `train_lora_loop.py`, `train_lora_logger.py` | Подготовка датасета, обучение и сохранение LoRA SD 1.5, лосс-лог и график. |
| `scripts/ablate.py` | Абляции: последовательный прогон конфигов и сводная таблица метрик. |
| `scripts/windows_preview.py` | Предпросмотр нарезки на окна AnimateDiff и экспорт CSV. |
| `scripts/install_torch.sh` | Установка `torch`/`torchvision` под CPU или CUDA. |

### Конфиги и данные

- `configs/base.yaml` — базовая модель, стили и параметры рендера.
- `configs/dayN.yaml` — конфиги, которые наследуются через `extends` и
  постепенно включают слои (ControlNet, LoRA, морфинг, AnimateDiff, постобработку).
- `data/` — клипы, датасеты стилей (`images/` + `captions/`) и референсы;
  содержимое не коммитится, см. `data/README.md`.
- `docs/` — задания (`docs/tasks/`), отчёты (`docs/reports/`), шпаргалки.
- `outputs/` — видео, скриншоты, `*.metrics.json`, результаты UI и пресеты.

## Запуск

### CLI

```bash
# диагностика окружения
python -m chronomorph doctor
python -m chronomorph doctor --smoke    # 1 кадр через SD1.5 (нужен GPU)

# быстрый demo без GPU
python -m chronomorph demo

# dry-run: показать итоговый конфиг и первые кадры плана
python -m chronomorph run --config configs/day5.yaml \
  --input data/clips/demo.mp4 --output outputs/day5/demo.mp4 --dry-run

# полный прогон на mock без GPU
python -m chronomorph run --config configs/day6.yaml --backend mock \
  --input data/clips/demo.mp4 --output outputs/day6/demo.mp4

# реальный SD 1.5 (нужны GPU и веса)
python -m chronomorph run --config configs/day6.yaml --backend sd15 \
  --input data/clips/demo.mp4 --output outputs/day6/demo.mp4
```

Основные флаги `run`:

- `--backend mock|sd15`, `--input`, `--output`, `--max-frames`, `--resolution`,
  `--seed`;
- `--morph-mode pixel|lora|embedding`, `--easing`, `--transition`;
- `--upscale`, `--rife`, `--color`, `--no-audio`;
- `--dry-run`.

Веса:

```bash
python -m chronomorph fetch --set sd15
python -m chronomorph fetch --set animatediff
```

### Gradio-студия

```bash
python app.py
```

Открывается локально на `127.0.0.1:7862` (порт меняется через
`CHRONOMORPH_PORT`). Для доступа снаружи используйте SSH-туннель или
Cloudflare Tunnel; на машине с Gradio должен быть установлен `requirements.txt`.

### Обучение LoRA

```bash
python scripts/train_lora.py \
  --data-dir data/styles/<стиль> \
  --output-dir outputs/lora/<стиль> \
  --rank 16 --steps 600 --lr 1e-4 --batch-size 4
```

Датасет: `images/*.png` и `captions/*.txt` с одинаковыми именами. Триггер-фраза
должна совпадать в капшенах и в `configs/base.yaml`.

### Абляции

```bash
python scripts/ablate.py --input data/clips/demo.mp4 --backend mock \
  --max-frames 16 --resolution 256 --out docs/reports/day7.md
```

### Предпросмотр окон AnimateDiff

```bash
python scripts/windows_preview.py --config configs/day5.yaml --frames 40 \
  --out outputs/day5/windows.csv
```

## Тесты

```bash
pytest -q
```

CPU-тесты не требуют torch/diffusers; GPU-smoke вынесен в
`tests/test_smoke_gpu.py` и пропускается без CUDA.

## Принципы

1. **Один вход** — `python -m chronomorph ...` для CLI, `python app.py` для UI.
2. **Конфиг — источник правды** — слои включаются флагами YAML.
3. **Слабый контракт** — модули общаются через `types.py`.
4. **Mock для отладки** — логику, UI и метрики можно проверять на CPU.
5. **Ленивые импорты** — тяжёлые ML-библиотеки не нужны для тестов и CLI-справки.

## Если что-то не работает

- `No module named chronomorph` — запускай из корня репозитория:
  `python -m chronomorph ...` (именно с `-m`).
- `ffmpeg не найден` — установи системный `ffmpeg` или `imageio-ffmpeg`.
- `Для backend=sd15 нужны torch и diffusers` — `bash scripts/install_torch.sh`
  и `pip install -r requirements.txt`.
- `CUDA out of memory` (особенно AnimateDiff + ControlNet) — включи
  `render.low_vram: true`, уменьши `animatediff.window` (например, до 4–8) и
  `resolution`, проверь свободную GPU через `CUDA_VISIBLE_DEVICES`.
- `No module named ...` после установки зависимостей — проверь, что
  активирован нужный `.venv` и запуск идёт из корня проекта.

## Лицензия

Код — MIT (см. `LICENSE`).
