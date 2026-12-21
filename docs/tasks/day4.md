# Задание дня 4

> **Цель:** плавно менять стиль во времени. Между ключевыми точками таймлайна
> (`gta → arcane → pixel`) считаем `s(t) ∈ [0, 1]`, смешиваем стили несколькими
> способами (пиксели, LoRA-веса, маски) и сравниваем результат.

## Что уже готово

День 3 решён: LoRA загружается в `SD15Renderer` и применяется к кадрам через
`set_adapters`, mock и метрики работают. `pytest -q` сейчас зелёный.

## Файлы

| Файл | Что внутри |
|---|---|
| `chronomorph/morph.py` | `blend_frames`, `slerp`, `blend_weights`, `make_transition_mask` |
| `chronomorph/schedule.py` | easing-функции, `build_plan` с переходами и LoRA-режимом |
| `chronomorph/cli.py` | флаги `--morph-mode`, `--easing`, `--transition` |
| `chronomorph/backends/mock.py` | переход в mock-рендерере |
| `chronomorph/backends/sd15.py` | режимы `pixel` / `lora`, маски, два прохода |
| `scripts/morph_preview.py` | таблица таймлайна и `s(t)` для отладки |
| `configs/day4.yaml` | таймлайн gta→arcane→pixel, режимы morph |
| `tests/test_morph.py`, `tests/test_schedule.py` | тесты (часть красная) |
| `docs/reports/day4.md` | отчёт наблюдателя |

`types.py`, `config.py`, `pipeline.py`, `generate.py` — **только читать**.
`FramePlan` уже содержит нужные поля: `s`, `prompt`, `negative`, `prompt_b`,
`negative_b`, `loras`.

## Зона 1 — «Математика морфинга» (`chronomorph/morph.py`)

### 1.1 `slerp(a, b, t)`

Сферическая интерполяция векторов:

- вернуть вектор той же формы; `t <= 0` → `a`, `t >= 1` → `b`;
- на единичных векторах сохранять длину;
- без `NaN` на нулевых, почти коллинеарных и противоположных векторах;
- не портить входы.

Вывод формулы — в `docs/theory/04_morph.md`.

### 1.2 `blend_frames(a, b, s, mask=None)`

Смешивание двух `uint8`-кадров одинаковой формы:

- без маски — равномерная смесь по `s`; границы `s <= 0` / `s >= 1`
  возвращают копии (не те же объекты);
- с маской `mask` (2D `H×W`, значения `0..1`) — попиксельная смесь, где
  `0` — кадр A, `1` — кадр B; `s` при этом не используется как скаляр;
- разные формы кадров или маски — `ValueError`;
- результат `uint8`, без переполнения, округление и обрезка `0..255`;
- исходные массивы не менять.

### 1.3 `blend_weights(a, b, s)`

Смешивание словарей весов LoRA-адаптеров:

- ключи могут пересекаться;
- итоговый вес = `(1 − s)·a[key] + s·b[key]` (отсутствующий ключ = 0);
- `s` зажать в `[0, 1]`;
- в результат не включать нулевые/отрицательные веса;
- вернуть новый словарь `dict[str, float]`.

Проверка: `pytest -q tests/test_morph.py -k "blend or slerp"`.

### 1.4 `make_transition_mask(height, width, s, transition="wipe", softness=0.15)`

Маска перехода `H×W`, `float32`, значения `0..1`:

- `transition="wipe"` — фронт идёт слева направо: при `s=0` вся маска `0`,
  при `s=1` вся `1`; `softness` задаёт ширину размытия фронта;
- `transition="radial"` — фронт расходится от центра к краям (расстояние
  нормировано так, что центр = 0, углы = 1);
- неизвестный `transition` — `ValueError`;
- `s` вне `[0,1]` — зажать;
- не допускать деления на ноль при `softness=0`.

Проверка: `pytest -q tests/test_morph.py -k "mask"`.

## Зона 2 — «Таймлайн, easing и CLI» (`chronomorph/schedule.py`, `chronomorph/cli.py`)

### 2.1 Функции easing в `schedule.py`

Кроме готовых `ease_linear` и `ease_smoothstep`, реализовать:

- `ease_in_cubic(x)`;
- `ease_out_cubic(x)`;
- `ease_in_out_cubic(x)`;
- `ease_cosine(x)`.

Все функции: зажимают `x` в `[0,1]`, на концах дают `0` и `1`, монотонны.

### 2.2 `build_plan(n_frames, cfg)`

Расширить план на несколько точек таймлайна:

- время кадра `i / cfg.fps`;
- один стиль — как в дне 1;
- до первой точки и после последней: `s=0`, `prompt_b` пустой;
- между точками A и B: `u` — доля времени, `s = easing(u)` по
  `cfg.morph.easing`; заполнить `prompt`/`negative` (A) и `prompt_b`/`negative_b`
  (B);
- на точке таймлайна кадр относится к начинающемуся отрезку;
- убрать старую заглушку «переходы появятся в день 4»;
- **режим `morph.mode == "lora"`**: на переходном кадре (`0 < s < 1`) заполнить
  `FramePlan.loras` результатом `morph.blend_weights(...)` для адаптеров
  стилей A и B (учитывать только стили, которые есть в `cfg.lora.adapters`).
  Вне перехода и в других режимах `loras` остаётся пустым;
- не сломать `test_single_style_plan`.

### 2.3 CLI-флаги (`chronomorph/cli.py`)

Флаги уже добавлены в парсер `run`: `--morph-mode`, `--easing`, `--transition`.
Нужно применить их к `cfg.morph` в `_cmd_run` до `--dry-run`/рендера и
провалидировать конфиг. Если флаг не передан — оставить значение из конфига.
В `--dry-run` выведите строку `morph: mode=... easing=... transition=...`,
чтобы флаги было видно в выводе.

Проверка: `pytest -q tests/test_schedule.py`.

## Зона 3 — «Рендер и маски» (`chronomorph/backends/mock.py`, `chronomorph/backends/sd15.py`)

### 3.1 `MockRenderer.render`

Добавить переход:

- если `frame_plan.prompt_b` задан и `0 < frame_plan.s < 1`:
  - получить две стилизации кадра (`_stylize` для `prompt` и `prompt_b`);
  - при `cfg.morph.transition == "crossfade"` смешать через `blend_frames` по
    скаляру `s`;
  - при `"wipe"` / `"radial"` собрать маску через `make_transition_mask` по
    размеру кадра и смешать через `blend_frames(..., mask=mask)`;
- в режиме `morph.mode == "lora"` mock всё равно использует пиксельный
  fallback (у mock нет LoRA-слоёв);
- сохранить проверку длины плана, детерминированность и `progress`.

### 3.2 `SD15Renderer.render`

Поддержать три ситуации:

1. **Обычный кадр** (без перехода) — один проход, как в дне 3.
2. **Переход в режиме `pixel`** (и fallback для `embedding`):
   - два прохода: стиль A и стиль B;
   - для B использовать `prompt_b` / `negative_b` и **LoRA-адаптер стиля B**,
     а не A;
   - ControlNet-карта для обоих проходов одна и та же;
   - смешать кадры через `blend_frames` с учётом `cfg.morph.transition`
     (`crossfade`, `wipe`, `radial`).
3. **Переход в режиме `lora`**:
   - если `frame_plan.loras` заполнен — **один** проход с обоими адаптерами
     (их веса уже посчитаны в `build_plan`);
   - если `loras` пуст (например, LoRA выключена) — безопасно откатиться на
     пиксельный переход.

Не сломать: общий генератор/seed, `progress`, работу без ControlNet/LoRA,
ленивые импорты (CPU-тесты без GPU должны проходить).

## Общий предпросмотр: `scripts/morph_preview.py`

Реализовать:

- `timeline_rows(cfg, n_frames)` — построить план через `build_plan` и вернуть
  список словарей с полями `frame`, `time`, `s`, `prompt`, `prompt_b`, `loras`
  (`loras` можно строкой `"name:weight;..."` или словарём — зафиксируйте в
  тесте/коде);
- `write_preview(rows, path)` — сохранить таблицу в CSV, создав папки;
- `main()` уже собран: запуск
  ```bash
  python scripts/morph_preview.py --config configs/day4.yaml --frames 24 \
    --out outputs/day4/timeline.csv
  ```
  должен работать без GPU.

## Мини-роль «наблюдатель за прогоном и отчётом»

1. Прогнать mock для разных комбинаций:
   - `--morph-mode pixel --easing linear --transition crossfade`;
   - `--morph-mode pixel --easing smoothstep --transition wipe`;
   - `--morph-mode lora --easing cosine --transition radial` (mock покажет
     пиксельный fallback, но план должен заполнить `loras`).
2. Запустить `scripts/morph_preview.py` и приложить/описать таблицу `s(t)`.
3. Если есть GPU — сравнить реальный `pixel` и `lora` переходы, записать
   наблюдения (где LoRA-середина мутная/конфликтует, где маска выглядит лучше).
4. Заполнить `docs/reports/day4.md`: команды, замеры, что видно глазами, что
   сломалось.

## Где искать

- `chronomorph/types.py` — `FramePlan`;
- `chronomorph/config.py` — `MorphConfig`, допустимые значения;
- `chronomorph/lora.py` — выбор весов адаптеров по промпту;
- `dataclasses.replace` — второй `FramePlan` без ручного копирования полей;
- `numpy` — маски и смешивание.

## Критерии приёмки

- [ ] `pytest -q` зелёный (все старые тесты + новые тесты дня 4).
- [ ] `morph.blend_frames` умеет скаляр и маску, проверяет формы.
- [ ] `morph.slerp` сохраняет длину и безопасен на вырожденных случаях.
- [ ] `morph.blend_weights` корректно объединяет словари весов.
- [ ] `morph.make_transition_mask` даёт корректные `wipe` и `radial` маски.
- [ ] Все easing-функции работают, `build_plan` поддерживает 1/2/3+ стилей и
      режим `lora`.
- [ ] CLI-флаги меняют `morph`-настройки.
- [ ] Mock и `SD15Renderer` поддерживают `pixel`/`lora` и маски.
- [ ] `scripts/morph_preview.py` пишет CSV.
- [ ] `python -m chronomorph run --config configs/day4.yaml --backend mock`
      работает.
- [ ] Заполнен `docs/reports/day4.md`.

## Git

```bash
git switch student
git pull --rebase origin student
pytest -q tests/test_morph.py tests/test_schedule.py
git add chronomorph/morph.py chronomorph/schedule.py
git add chronomorph/backends/mock.py chronomorph/backends/sd15.py
git add scripts/morph_preview.py
git commit -m "день4: s(t), easing, lora-веса, маски и предпросмотр"
git pull --rebase origin student
git push origin student
```
