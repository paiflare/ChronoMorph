# Задание дня 5

> **Цель:** убрать покадровое мерцание. Генерируем видео временно
> согласованными окнами через AnimateDiff, сами управляем окнами/перекрытием,
> переходами стилей внутри окон и склеиваем результат кроссфейдом.

## Что уже готово

День 4 решён: есть `morph.blend_frames`, LoRA-адаптеры, ControlNet и
покадровый рендер. `plan_windows` из дня 1 уже умеет резать клип на
перекрывающиеся окна. `pytest -q` сейчас зелёный.

## Файлы

| Файл | Что внутри |
|---|---|
| `chronomorph/windows.py` | `crossfade_weights`, `blend_windows` |
| `chronomorph/backends/animatediff.py` | `AnimateDiffRenderer`: загрузка, окно, рендер |
| `scripts/windows_preview.py` | предпросмотр окон и CSV |
| `chronomorph/weights.py` | набор весов `animatediff` |
| `configs/day5.yaml` | `animatediff.enabled: true`, окно 16 / overlap 4 |
| `tests/test_blend_windows.py` | тесты окон и кроссфейда (красные) |
| `tests/test_windows_preview.py` | тест предпросмотра окон (красный) |
| `tests/test_animatediff_styles.py` | тесты планирования стилей окна (красные) |
| `docs/reports/day5.md` | отчёт наблюдателя |

`types.py`, `config.py`, `pipeline.py`, `generate.py` — **только читать**.

## Зона 1 — «Окна, кроссфейд и предпросмотр» (`windows.py`, `scripts/windows_preview.py`)

### 1.1 `crossfade_weights(length)`

Вернуть `numpy`-массив `float32` длины `length` — веса правого окна в зоне
перекрытия:

- веса строго в `(0, 1)`;
- монотонно возрастают;
- при `length <= 0` — понятная ошибка `ValueError`;
- без крайних `0` и `1`, чтобы на первом общем кадре доминировало левое окно,
  на последнем — правое.

### 1.2 `blend_windows(windows, frames, overlap)`

Склеить результаты рендера окон в один плоский список кадров:

- `windows` — список `(start, end)` из `plan_windows`;
- `frames` — список списков кадров, по одному на окно;
- проверить: число наборов кадров равно числу окон, длина каждого набора
  равна `end - start`; иначе `ValueError`;
- в зоне перекрытия соседних окон смешать кадры с весами из
  `crossfade_weights`;
- вне перекрытия брать кадр из соответствующего окна как есть;
- пустой `windows` → `[]`;
- результат — список длины последнего `end`, исходные кадры не портить.

Смешивание можно делать через `morph.blend_frames` или напрямую, но без
переполнения `uint8`.

### 1.3 `scripts/windows_preview.py`

Реализовать функции:

- `window_rows(cfg, n_frames=None)` — по `cfg.animatediff.window/overlap`,
  `cfg.max_frames` (если `n_frames` не задан) и `plan_windows(...)` вернуть
  список словарей с полями `index`, `start`, `end`, `length`, `overlap_prev`,
  `styles`;
  - `overlap_prev` — сколько кадров это окно делит с предыдущим (у первого 0);
  - `styles` — имена стилей из `cfg.styles`, которые встречаются в окне
    (включая стиль B перехода), через `", "` в порядке появления. Для этого
    постройте план кадров (`schedule.build_plan(total, cfg)`), разрежьте его
    по окнам и вызовите `animatediff.plan_window_styles` из зоны 3;
- `write_preview(rows, path)` — записать CSV с колонками
  `index,start,end,length,overlap_prev,styles`, создав папки.

Скрипт должен работать без GPU:
```bash
python scripts/windows_preview.py --config configs/day5.yaml --frames 40 \
  --out outputs/day5/windows.csv
```

Проверка: `pytest -q tests/test_blend_windows.py tests/test_windows_preview.py`
(тест предпросмотра станет зелёным после `plan_window_styles` из зоны 3).

## Зона 2 — «Motion-модуль и загрузка» (`chronomorph/backends/animatediff.py`: `__init__`, `_load`, `_set_adapters`)

### 2.1 `AnimateDiffRenderer.__init__(cfg)`

Сохранить конфиг и заготовки для ленивой загрузки:
`cfg`, `_pipe = None`, `_torch = None`, `_device = "cpu"` и, если нужно,
флаг типа пайплайна.

### 2.2 `AnimateDiffRenderer._load()`

Лениво импортировать `torch` и `diffusers` **внутри метода**. Загрузить:

- `MotionAdapter` с весами `MOTION_ADAPTER_ID`;
- пайплайн `AnimateDiffVideoToVideoPipeline`, если он есть в установленной
  версии `diffusers`, иначе — фолбэк на обычный `AnimateDiffPipeline`;
- при `cfg.lora.enabled` — все адаптеры из `cfg.lora.adapters` через
  `load_lora_weights(..., adapter_name=name)`; путь искать и относительно
  текущей папки, и относительно `PROJECT_ROOT`; если файла нет — понятный
  `FileNotFoundError`;
- при `cfg.render.low_vram` включить экономию памяти пайплайна;
- выбрать `cuda` при наличии, иначе `cpu`; перенести пайплайн на устройство.

Подсказки: имена классов и методов есть в `sd15.py`; импорт
тяжёлых библиотек наверху модуля недопустим — CPU-тесты должны работать без
GPU и без скачанных весов.

### 2.3 `AnimateDiffRenderer._set_adapters(frame_plan, cfg)`

Определить веса LoRA для конкретного `FramePlan` (через `lora.frame_loras`)
и применить их к пайплайну. Если весов нет — ничего не ломать.

## Зона 3 — «Окна, морфинг и переходы» (`animatediff.py`: `plan_window_styles`, `_run_window`, `render`)

### 3.0 `plan_window_styles(window_plan)`

Один вызов AnimateDiff принимает **один промпт и один набор LoRA на всё
окно**. Но внутри окна из 16 кадров может быть не только один переход A→B,
а несколько: например, при таймлайне `gta → arcane → pixel` среднее окно
захватывает сразу оба перехода. Поэтому нельзя брать «первый стиль окна» и
«последний стиль окна»: для кадров между ними нужен `arcane`, а не смесь
`gta` и `pixel`.

В файле уже объявлены `StylePass(prompt, negative)` и
`FrameRecipe(style_a, style_b, s)`. Реализуйте:

```python
plan_window_styles(window_plan: list[FramePlan])
    -> tuple[list[StylePass], list[FrameRecipe]]
```

- пройти по всем кадрам окна и собрать **уникальные** `StylePass` в порядке
  первого появления:
  - основной стиль кадра — `StylePass(frame.prompt, frame.negative)`;
  - если `0 < frame.s < 1` и `frame.prompt_b` непустой — добавить ещё
    `StylePass(frame.prompt_b, frame.negative_b)`;
- для каждого кадра вернуть `FrameRecipe`:
  - если `0 < frame.s < 1` и `frame.prompt_b` непустой —
    `style_a`, `style_b` и `s` (кадр смешивается из двух проходов);
  - если `frame.s >= 1` и `frame.prompt_b` непустой — чистый `style_b`
    (`style_b=None`, `style_a=StylePass(prompt_b, negative_b)`);
  - иначе — чистый `style_a` (`style_b=None`);
- не включать в список стилей второй стиль, если переход ещё не начался
  (`s == 0`) или `prompt_b` пустой;
- пустой план → `([], [])`.

Проверка: `pytest -q tests/test_animatediff_styles.py`.

### 3.1 `_run_window(cfg, frames, prompt, negative, seed)`

Отрендерить одно окно кадров одним промптом:

- создать `torch.Generator` на устройстве с переданным `seed`;
- если используется video-to-video пайплайн — передать входные кадры как
  `video` (RGB, размер `cfg.resolution`), `strength`, `steps` из
  `cfg.animatediff.steps`, `guidance_scale` из `cfg.render.guidance`;
- для обычного пайплайна — `num_frames = len(frames)` и те же параметры;
- вернуть список `np.ndarray` (`uint8`, RGB) **ровно длины входного окна**:
  привести PIL/тензоры к `uint8`, дополнить/обрезать при необходимости;
- не падать, если пайплайн вернул меньше кадров, чем просили.

### 3.2 `AnimateDiffRenderer.render(...)`

Оркестрация всего клипа:

- проверить, что `len(plan) == clip.n_frames`; при `cfg.controlnet.enabled`
  проверить наличие `control_maps` нужной длины;
- лениво вызвать `_load()`, если пайплайн ещё не загружен;
- разрезать клип через `plan_windows(clip.n_frames, cfg.animatediff.window,
  cfg.animatediff.overlap)`;
- для каждого окна:
  - взять соответствующий срез кадров и плана;
  - получить `styles, recipes = plan_window_styles(window_plan)`;
  - **для каждого уникального стиля из `styles`** выставить его LoRA
    (через `_set_adapters` с синтетическим `FramePlan`, у которого только
    `prompt`/`negative` этого стиля, чтобы не подсунуть смешанные LoRA),
    отрендерить всё окно `_run_window` с этим промптом/негативом и своим
    seed-ом, зависящим от начала окна и номера стилевого прохода;
  - собрать кадры окна по `recipes`: для чистого кадра взять результат его
    стилевого прохода, для перехода смешать два результата покадрово через
    `morph.blend_frames(..., recipe.s)`;
  - если в окне один стиль — получится один проход, как раньше;
- обновлять `progress` по мере готовности окон;
- склеить окна через `blend_windows(..., cfg.animatediff.overlap)`.

### Почему пиксельное смешивание, а не LoRA-веса

В дне 4 у покадрового SD15 были режимы `pixel | lora | embedding`. Для
AnimateDiff окно рендерится **одним проходом с одним промптом и одним
набором адаптеров на все T кадров**. Внутри окна `s(t)` меняется покадрово,
но `set_adapters(..., weights=[1-s, s])` задаёт веса на весь вызов, а не на
отдельный кадр. Поэтому:

- смешивать LoRA-веса покадрово внутри окна нельзя;
- если стили отличаются промптами, смешение только адаптеров вообще не
  смешает текст;
- поэтому для перехода в окне рендерятся отдельные проходы для каждого
  уникального стиля, а кадры перехода смешиваются **по пикселям** через
  `morph.blend_frames` с весом `s`;
- цена — несколько проходов окна и возможный ghosting в середине перехода;
  уменьшить его помогают предсказуемые seed-ы и плавный `s(t)`.

LoRA-смешивание остаётся для покадрового SD15. Для AnimateDiff его можно
было бы сделать только узким отдельным режимом: одинаковый промпт, стили
отличаются лишь LoRA, коэффициент фиксирован на всё окно.

Ловушки:

- не смешивать кадры вне перехода и не подменять стиль B первым/последним
  стилем окна — используйте `plan_window_styles`;
- не забыть выставить LoRA для каждого стилевого прохода;
- `control_maps` в этом этапе не используются для AnimateDiff-пайплайна, но
  интерфейс `render` должен принимать параметр и не ломаться;
- тяжёлые импорты и загрузка модели — только при реальном рендере.

Проверка на CPU:

```bash
pytest -q
python -m chronomorph run --config configs/day5.yaml --dry-run
```

На GPU — один реальный ролик или окно.

## Мини-роль «наблюдатель за прогоном и отчётом»

1. Запустить `scripts/windows_preview.py` для `configs/day5.yaml` и проверить
   окна/перекрытия/стили в `outputs/day5/windows.csv` (в среднем окне должны
   быть видны все три стиля `gta`, `arcane`, `pixel`).
2. Прогнать mock или dry-run, убедиться, что `generate.py` выбирает
   `AnimateDiffRenderer` при `animatediff.enabled: true`.
3. Если есть GPU — сравнить flicker дня 4 и дня 5, попробовать разные
   `window/overlap` и `steps`; зафиксировать, где видны швы между окнами.
4. Заполнить `docs/reports/day5.md`: команды, таблица настроек, сравнение
   flicker, что видно глазами, что сломалось.
5. Если GPU/весов нет — честно отметит это в отчёте.

## Где искать

- `chronomorph/lora.py` — как получить веса адаптеров;
- `chronomorph/morph.py` — `blend_frames` для смешивания кадров перехода;
- `chronomorph/generate.py` — как выбирается `AnimateDiffRenderer`;
- `chronomorph/config.py` — `AnimateDiffConfig`;
- `tests/test_windows.py` — как устроен `plan_windows`.

## Критерии приёмки

- [ ] `pytest -q` зелёный (старые + новые тесты дня 5).
- [ ] `crossfade_weights` и `blend_windows` корректны и валидируют входы.
- [ ] `windows_preview.py` пишет CSV без GPU и показывает стили каждого окна.
- [ ] `plan_window_styles` корректно обрабатывает одно окно с несколькими
      переходами и стилями.
- [ ] `AnimateDiffRenderer._load` загружает MotionAdapter и поддерживает
      LoRA, video-to-video/fallback и low_vram.
- [ ] `render` режет клип на окна, рендерит все уникальные стили окна,
      смешивает переходы по пикселям и склеивает окна.
- [ ] `python -m chronomorph run --config configs/day5.yaml --dry-run` работает.
- [ ] На GPU flicker ниже, чем на дне 1 (если GPU доступен).
- [ ] Заполнен `docs/reports/day5.md`.

## Git

```bash
git switch student
git pull --rebase origin student
pytest -q tests/test_blend_windows.py tests/test_windows_preview.py
git add chronomorph/windows.py chronomorph/backends/animatediff.py
git add scripts/windows_preview.py chronomorph/weights.py configs/day5.yaml
git commit -m "день5: окна, кроссфейд и AnimateDiff"
git pull --rebase origin student
git push origin student
```
