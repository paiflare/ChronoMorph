# Задание дня 6

> **Цель:** довести ролик до «продукта»: апскейл, интерполяция кадров,
> цветосогласование, Gradio UI и честный отчёт о запуске. После дня 5 видео
> уже не мерцает, но оно маленькое, медленное и запускается только из
> терминала.

## Что уже готово

День 5 решён: AnimateDiff рендерит окнами, стили смешиваются, `pytest -q`
зелёный. В `configs/day6.yaml` уже включены `postprocess.upscale/rife/color`,
а `io_video.save_video` умеет подклеивать исходный звук.

## Файлы

| Файл | Что внутри |
|---|---|
| `chronomorph/postprocess.py` | апскейл, RIFE/линейная интерполяция, цвет |
| `app.py` | Gradio UI: форма → конфиг → `pipeline.run` |
| `chronomorph/pipeline.py` | порядок шагов, итоговый fps, полный `metrics.json` |
| `chronomorph/cli.py` | флаги постобработки для `run` |
| `configs/day6.yaml` | `postprocess.*: true` |
| `tests/test_postprocess.py` | тесты постобработки (часть красная) |
| `tests/test_day6_pipeline.py` | тесты интеграции и `metrics.json` (красные) |
| `docs/reports/day6.md` | отчёт наблюдателя |

`types.py`, `config.py`, `generate.py` — **только читать**.

## Зона 1 — «Постобработка» (`chronomorph/postprocess.py`)

### 1.1 `match_color(a, b)`

Подтянуть средний цвет и контраст кадра `b` к кадру `a`:

- считать по каждому каналу отдельно (или по одному каналу для 2D-кадра):
  ```
  x' = (x − mean_b) * std_a / std_b + mean_a
  ```
- если `std_b` почти ноль (однотонный кадр) — не делить на ноль, вернуть
  кадр со средним `a`;
- формы `a` и `b` должны совпадать, иначе `ValueError`;
- вернуть тот же dtype, что у `b`; для целых — округлить и обрезать в
  `0..255`, исходные массивы не менять.

### 1.2 `interpolate_linear(frames, factor=2)`

CPU-фолбэк вместо RIFE:

- `factor < 1` — `ValueError`;
- для каждого промежутка между соседними кадрами вставить `factor − 1`
  промежуточных кадров со степенями `k / factor`;
- первый и последний кадры сохранить;
- вернуть копии, не портить вход; при одном кадре вернуть копию;
- пример: 3 кадра при `factor=2` → 5 кадров.

### 1.3 `apply(frames, cfg)` и апскейл

Порядок шагов строго такой:

```
исходные кадры → upscale → rife → color → результат
```

- `upscale=True`: увеличить каждый кадр в 2 раза. Обязательный CPU-фолбэк —
  Lanczos через Pillow (`512² → 1024²`), dtype `uint8`. На GPU можно
  дополнительно поддержать Real-ESRGAN/`stable-diffusion-x4-upscaler` через
  ленивый импорт; без установленных библиотек CPU-путь должен работать.
- `rife=True`: `interpolate_linear(..., factor=2)` (на GPU можно подключить
  RIFE, но тесты идут через линейный фолбэк).
- `color=True`: эталон — первый кадр результата; остальные кадры привести к
  нему через `match_color`. При пустом списке или одном кадре не падать.
- Пустой список кадров вернуть как есть.
- Тяжёлые ML-библиотеки импортировать **только внутри** соответствующего
  шага — CPU-тесты не должны требовать torch/diffusers/realesrgan.

Проверка: `pytest -q tests/test_postprocess.py`.

## Зона 2 — «Gradio UI» (`app.py`)

Сделать интерфейс, через который пользователь собирает конфиг и запускает
пайплайн, не трогая YAML руками.

Минимум:

- загрузка видео;
- выбор основного стиля и редактирование таймлайна (например, строкой
  `0: anime, 2: arcane, 4: pixel` или таблицей — как удобнее);
- настройки `morph` (`mode`, `easing`, `transition`), `animatediff`
  (`enabled`, `window`, `overlap`, `steps`) и `postprocess`
  (`upscale`, `rife`, `color`, `audio`);
- `backend` (`mock`/`sd15`), `max_frames`, `resolution`, `steps`, `seed`;
- кнопка запуска, показ итогового видео и содержимого `.metrics.json`
  (или его ключевых полей);
- понятные ошибки валидации конфига (`ConfigError`) и ошибки запуска.

Важно:

- `import gradio` — **ленивый**, внутри `build_demo()`/`main()`, чтобы
  `pytest` и импорт `app` работали без установленного gradio;
- UI не содержит математики рендера: он только собирает `AppConfig`,
  валидирует его и вызывает `pipeline.run`;
- `parse_timeline` и сборку конфига вынесите в отдельные функции — их можно
  проверить без запуска UI;
- долгий рендер не должен намертво вешать интерфейс: запускайте его в
  отдельном потоке/процессе или хотя бы показывайте статус;
- пути в конфиге — `pathlib.Path`, выход — в `outputs/ui/`.

Запуск на машине с gradio: `python app.py`.

## Зона 3 — «Интеграция, CLI, звук и полный `metrics.json`»

### 3.1 Исправить fps после RIFE в `pipeline.py`

Сейчас `pipeline.py` сохраняет видео с `fps=cfg.fps`, даже если `rife=True`
удвоил число кадров. Исправить:

- определить `out_fps = cfg.fps * 2 if cfg.postprocess.rife else cfg.fps`;
- использовать `out_fps` и в `io_video.save_video`, и в поле `fps` отчёта;
- проверить длительность/аудио: при `postprocess.audio=True` звук берётся из
  исходника, при `False` — не подклеивается;
- при `upscale=True` размер кадров в отчёте должен соответствовать
  фактическому (например, 512→1024).

### 3.2 Полная конфигурация запуска в `metrics.json`

Сейчас в `*.metrics.json` пишутся только сводные поля и булевы флаги
(`"lora": true`, `"morph": "pixel"`), но не видно, **с какими именно
параметрами** шёл запуск: какие LoRA-адаптеры, какие промпты/таймлайн, какой
render/animatediff/postprocess, какие пороги метрик.

Исправить: добавить в JSON поле `"config"` — полный снимок `AppConfig`
**после всех CLI-переопределений** (именно та конфигурация, с которой реально
запускался пайплайн). Обязательные ключи:

```json
"config": {
  "input": "...",
  "output": "...",
  "backend": "mock",
  "resolution": 64,
  "fps": 8.0,
  "max_frames": 4,
  "seed": 42,
  "render": {"model_id": "...", "steps": 20, "guidance": 7.0,
             "strength": 0.7, "low_vram": false},
  "controlnet": {"enabled": false, "kind": "softedge", "weight": 0.5},
  "lora": {"enabled": true,
           "adapters": {"gta": "data/styles/gta/...",
                        "arcane": "data/styles/arcane/..."}},
  "animatediff": {"enabled": false, "window": 16, "overlap": 4, "steps": 20},
  "morph": {"mode": "pixel", "easing": "smoothstep",
            "transition": "crossfade"},
  "postprocess": {"upscale": true, "rife": true, "color": true,
                  "audio": true},
  "metrics": {"flicker": true, "warped": false, "style": false,
              "structure": false},
  "styles": {"arcane": {"name": "arcane", "prompt": "...",
                        "negative": "...", "lora": null}},
  "timeline": [{"t": 0.0, "style": "gta"}],
  "source_config": ".../configs/day6.yaml"
}
```

- `Path`-поля сериализуйте строками (`str(path)`), `dataclass`-поля — словарями;
- старые верхние поля (`input`, `output`, `backend`, `frames`,
  `resolution`, `fps`, `seed`, `layers`, `render`, `elapsed_sec`, метрики)
  **оставить** для совместимости;
- JSON должен оставаться валидным: только базовые типы (dict/list/str/int/
  float/bool/null), никаких `Path` и `dataclass`.

### 3.3 CLI-флаги постобработки (`chronomorph/cli.py`)

Добавить к команде `run`:

- `--upscale` — включить апскейл;
- `--rife` — включить интерполяцию;
- `--color` — включить цветосогласование;
- `--no-audio` — выключить звук.

Флаги применяются к `cfg.postprocess` до `validate(cfg)`. Если флаг не
передан — остаётся значение из YAML. В `--dry-run` выводите строку вида:

```
postprocess: upscale=True rife=True color=True audio=False
```

### 3.4 Проверки

- `tests/test_day6_pipeline.py` проверяет:
  - наличие полного `config` в отчёте;
  - что при `rife=True` в отчёте `frames=7` (для 4 кадров) и `fps=16`;
  - что CLI-флаги видны в `--dry-run`.
- Дополнительно прогоните mock end-to-end и проверьте `ffprobe`:
  разрешение после апскейла, fps после RIFE, наличие/отсутствие аудио.

## Мини-роль «наблюдатель за прогоном и отчётом»

1. Собрать `configs/day6.yaml` на mock/GPU, проверить `outputs/day6/demo.metrics.json`.
2. Убедиться, что в `".config"` попали все параметры запуска (LoRA-адаптеры,
   таймлайн, стили, postprocess, seed, source_config).
3. Замерить до/после: разрешение, fps, время, размер файла; проверить звук.
4. Запустить `python app.py` (если есть gradio) и описать UI.
5. Заполнить `docs/reports/day6.md`, включая фрагмент `config` и команды.

## Где искать

- `chronomorph/config.py` — `PostprocessConfig`, `AppConfig`, `validate`;
- `chronomorph/io_video.py` — `save_video`, звук и `-shortest`;
- `chronomorph/postprocess.py` — текущие заглушки;
- `chronomorph/pipeline.py` — `run` и формирование `metrics.json`;
- `tests/test_postprocess.py`, `tests/test_day6_pipeline.py`.

## Критерии приёмки

- [ ] `pytest -q` зелёный (старые + новые тесты дня 6).
- [ ] `postprocess.apply` умеет upscale ×2, rife ×2 и color, не ломает пустой список.
- [ ] `match_color` и `interpolate_linear` проходят тесты и не портят входы.
- [ ] `python app.py` поднимает UI без тяжёлых импортов на уровне модуля.
- [ ] При `rife=True` видео сохраняется с удвоенным fps.
- [ ] В `metrics.json` есть полный `config` запуска, включая `lora.adapters`.
- [ ] CLI-флаги `--upscale/--rife/--color/--no-audio` работают.
- [ ] Заполнен `docs/reports/day6.md` с замерами и примером `config`.

## Git

```bash
git switch student
git pull --rebase origin student
pytest -q tests/test_postprocess.py tests/test_day6_pipeline.py
git add chronomorph/postprocess.py chronomorph/pipeline.py chronomorph/cli.py
git add app.py configs/day6.yaml
git commit -m "день6: постобработка, UI, звук и полный config в metrics.json"
git pull --rebase && git push origin student
```
