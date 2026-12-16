# ChronoMorph

Видеоредактор, который переводит короткое видео (5–10 секунд) в художественный
стиль. Содержание (позы, лица, геометрия) берётся из исходника, меняется
только манера.

Каждый день в репозитории появляются новые тесты и блоки с `TODO`,
которые команда должна реализовать. Каждый день заканчивается работающим
артефактом.

## Стек

Python 3.11, numpy, Pillow, PyYAML, ffmpeg. Для реального рендера —
Stable Diffusion 1.5 (img2img) и `diffusers` (см. `requirements.txt`).

## Быстрый старт

Нужны **Python 3.11** и ffmpeg (или `imageio-ffmpeg`, ставится с зависимостями).

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/install_torch.sh      # torch под вашу машину (CUDA/CPU)

python -m chronomorph doctor
python -m chronomorph demo         # без GPU: mock, ~1 секунда
pytest -q
```

Сейчас `pytest` **красный** — это нормально: в коде стоят задания дня 1.
К концу дня он должен стать зелёным.

## Ветки: как устроена работа

| Ветка | Что это | Кому |
|---|---|---|
| `master` | живой проект: раздатка дня + накопленный код. **Только чтение**, прямой push закрыт | все видят, ментор мержит PR |
| `student` | рабочая ветка, где вы пишете | ученики |

Цикл дня:

```bash
# утром — получить свежие тесты/конфиги и код прошлых дней:
git switch student
git pull origin master

# днём — работаете и коммитите в student:
git add <ваши файлы> && git commit -m "..."
git pull --rebase && git push origin student

# вечером ментор мержит student → master через Pull Request.
```

`master` защищён: прямой push запрещён, изменения — только через PR с апрувом
ментора. Подробности — `docs/tasks/day1.md` и `docs/cheatsheets/git.md`.

## Команды

| Команда | Что делает | GPU |
|---|---|---|
| `python -m chronomorph demo` | синтетический клип через mock | нет |
| `python -m chronomorph run --config ...` | пайплайн по конфигу | для `sd15` |
| `python -m chronomorph run ... --dry-run` | показать план без рендера | нет |
| `python -m chronomorph doctor` | версии, CUDA, веса, ffmpeg | нет |
| `python -m chronomorph doctor --smoke` | 1 кадр через SD1.5 | да |
| `python -m chronomorph fetch --set <set>` | скачать веса | нет |
| `pytest -q` | тесты логики (CPU) | нет |

Флаги `run`: `--backend mock|sd15`, `--max-frames`, `--resolution`, `--seed`,
`--input`, `--output`, `--dry-run`.

## Структура

```
chronomorph/
  types.py          общие структуры: Clip, FramePlan, StyleSpec, TimelinePoint
  config.py         YAML + валидация
  pipeline.py       сквозной проход (оркестратор, без математики)
  generate.py       выбор бэкенда, карты контроля, окна
  io_video.py       ffmpeg: видео <-> кадры, звук                    [день 1]
  schedule.py       план на каждый кадр                             [день 1]
  windows.py        окна нарезки видео                              [день 1]
  metrics.py        flicker и отчёт                                 [день 1]
  backends/
    base.py         протокол Renderer + build_renderer
    mock.py         CPU-заглушка (детерминированная)                 [день 1]
    sd15.py         SD1.5 img2img                                    [день 1]
  doctor.py         диагностика окружения
  weights.py        скачивание весов
  cli.py            подкоманды                                       [день 1]
scripts/
  install_torch.sh  установка torch
configs/            base.yaml + dayN.yaml
data/               клипы, датасеты стилей, референсы (не в git)
docs/               tasks/ (задания), reports/ (отчёты), cheatsheets/
tests/              CPU-тесты + GPU smoke
```

## Принципы

1. **Один вход.** Всё через `python -m chronomorph ...`.
2. **Конфиг — источник правды.** Слой включается флагом, а не правкой
   оркестратора.
3. **Слабый контракт.** Модули общаются через `types.py`. Внутри можно менять
   всё, если тесты проходят.
4. **Mock-бэкенд.** Пока GPU занят — UI, метрики и склейку делаем на CPU.
5. **Артефакт каждый день.** Прогон пишет видео + `*.metrics.json`.

## Данные и веса

- Веса не в git: `python -m chronomorph fetch --set <set>`.
- Видео и датасеты не коммитятся: см. `.gitignore` и `data/README.md`.
- `outputs/` — локальные результаты, тоже не коммитятся.

## Если что-то сломалось

- `ffmpeg не найден` → `pip install imageio-ffmpeg` или системный ffmpeg.
- `Для backend=sd15 нужны torch и diffusers` → `bash scripts/install_torch.sh`.
- `CUDA out of memory` → `render.low_vram: true`, уменьшить `resolution`/`max_frames`.
- Медленно на CPU → `--backend mock` или `demo`.

## Лицензия

Код — MIT (см. `LICENSE`).
