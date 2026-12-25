# research-scripts Specification

## Purpose

Описывает каждый скрипт исследования: входы, выходы, пример запуска и критерии
приёмки, чтобы результаты можно было воспроизвести без чтения исходников.

## Requirements

### Requirement: `scripts/download.py`
Скрипт MUST читать `configs/download-plan.json`, принимать имена наборов и
`--list`/`--dry-run`, скачивать файлы в `models/<set>/`, проверять размер и
SHA256 и помечать проверенное файлом `<name>.sha256.ok`. Большие файлы MUST
скачиваться по HTTP Range частям с повтором, маленькие — через resumable curl.
Перед загрузкой скрипт MUST проверять, что на целевом диске свободно не менее
размера файла плюс 15 GiB резерва. Сборка больших файлов MUST идти на месте
(append в `.building`) с удалением каждой части сразу после добавления, чтобы
пиковый расход не превышал примерно размер одного файла; прерванная сборка
MUST продолжать с наибольшего целого префикса из чанков.

- Вход: `SET [SET ...] [--dry-run] [--list] [--connections N] [--chunk-mib N]`.
- Выход: файлы GGUF, `.sha256.ok`; код возврата 0 только после проверки.
- Пример: `python3 scripts/download.py A1_unsloth_UD-IQ2_XS tools_MTP_DFlash2`.
- Приёмка: повторный запуск пропускает проверенные файлы; неверный размер или
  SHA256 MUST завершать процесс ошибкой; незавершённые части не считаются
  готовым файлом.

#### Scenario: Повторный запуск
- **WHEN** все файлы набора уже проверены
- **THEN** скрипт печатает `already verified, skipping` и ничего не скачивает

#### Scenario: Повреждённый файл
- **WHEN** размер совпал, но SHA256 не совпал с манифестом
- **THEN** скрипт завершается с ошибкой `sha256 mismatch` и не создаёт маркер

#### Scenario: Недостаточно места
- **WHEN** свободного места меньше размера файла плюс 15 GiB
- **THEN** скрипт завершается с `refusing ...` и не начинает загрузку

#### Scenario: Прерванная сборка
- **WHEN** `.building` уже содержит несколько целых чанков
- **THEN** скрипт продолжает с первого недособранного чанка, а не копирует их заново

### Requirement: `scripts/bench.py`
Скрипт MUST запускать `llama-server` на loopback для каждой длины контекста,
отправлять холодный запрос и повтор с `cache_prompt`, замерять TTFT, prefill и
decode tok/s, пиковые RSS/VRAM/swap и чтение с диска, сохранять сырой JSON.

- Вход: `--variant`, `--lengths`, `--repeats`, `--n-cpu-moe`, `--ctk`, `--ctv`,
  `--no-repack`, `--extra`, `--tag`.
- Выход: `results/<tag>/bench.json`, `logs/<tag>/server-*.log`.
- Пример: `python3 scripts/bench.py --variant A1 --lengths 4096 --repeats 3 --tag A1-4k`.
- Приёмка: для каждой длины есть холодный и кэшированный результат, при ошибке
  сервера сохраняется `error`; повторность и медиана попадают в JSON.

#### Scenario: Успешный замер
- **WHEN** сервер запущен и ответил
- **THEN** в `bench.json` есть `reps[].cold` и `reps[].cache`, пики и команда запуска

### Requirement: `scripts/quality.py`
Скрипт MUST прогонять замороженный набор `prompts/` через `llama-server` на
loopback, писать `quality/raw.jsonl` и метаданные, поддерживать выбор подмножества
и режим thinking.

- Вход: `--variant`, `--target`, `--only`, `--think`, `--tag`, параметры сервера.
- Выход: `results/<tag>/quality/raw.jsonl`, `meta.json`, `server-peak.json`.
- Пример: `python3 scripts/quality.py --variant A1 --target 8192 --only needle --tag quality-A1-8k`.
- Приёмка: каждая строка содержит `task_id`, `kind`, `prompt`, `content`,
  параметры; ошибки сохраняются в `error`, а не теряются.

#### Scenario: Частичный прогон
- **WHEN** указано `--only prompt,orchestration`
- **THEN** в `raw.jsonl` есть только эти виды задач и их ID

### Requirement: `scripts/score_quality.py`
Скрипт MUST применять заранее объявленные проверки к `raw.jsonl`: JSON/схема
оркестрации, наличие факта в needle, флаги отказов, и MUST экспортировать
человекочитаемые ответы в `answers/<task>.md` без подмены ручной рубрики.

- Вход: список тегов `results/<tag>/quality/raw.jsonl`.
- Выход: `automated.json`, `automated.md`, `answers/<task>.md`, сводка.
- Пример: `python3 scripts/score_quality.py quality-A1-8k quality-B-8k`.
- Приёмка: баллы оркестрации воспроизводимы; `needle_hit` чувствителен к
  регистру только в смысле вхождения; сырые ответы доступны для перепроверки.

#### Scenario: Пропуск JSON
- **WHEN** ответ содержит Markdown-обёртку или пояснение
- **THEN** это видно по `json_direct`/`json_embedded` и не скрывается

### Requirement: `scripts/screen.py`
Скрипт MUST запускать быстрый отсев по списку конфигураций из JSON, сохранять по
строке результат (успех/ошибка, TTFT, tok/s, память) и продолжать после падения
отдельной конфигурации.

- Вход: `--variant`, `--configs`, `--lengths`, `--predict`, `--tag`.
- Выход: `results/<tag>/screen.json`.
- Пример: `python3 scripts/screen.py --variant A1 --configs configs/screen-A1.json --tag A1-screen`.
- Приёмка: каждая конфигурация имеет самостоятельный результат или ошибку.

#### Scenario: Конфигурация упала
- **WHEN** один вариант не загрузился из-за нехватки VRAM
- **THEN** в `screen.json` есть его `error`, а следующие конфигурации продолжают выполняться

### Requirement: `scripts/context_capacity.py`
Скрипт MUST проверять загрузку контекста заданной длины (по умолчанию 128K) и
ответ на короткий запрос, записывая успех/ошибку, время загрузки и пики.

- Вход: `--variant`, `--ctx`, `--n-cpu-moe`, `--ctk/--ctv`, `--extra`, `--tag`.
- Выход: `results/<tag>/capacity.json`.
- Пример: `python3 scripts/context_capacity.py --variant A1 --ctx 131072 --tag A1-128k-capacity`.
- Приёмка: при OOM/ошибке файл содержит причину; при успехе — ответ и пики.

#### Scenario: Нехватка памяти
- **WHEN** сервер завершился с ошибкой выделения KV или весов
- **THEN** `capacity.json` содержит `ok: false` и текст ошибки

### Requirement: `scripts/summarize.py`
Скрипт MUST собирать строки из `results/*/bench.json` в `results/index.json` и
`results/summary.md`, пропуская неуспешные запуски и не выдавая один прогон за
медиану финальных измерений.

- Вход: каталог `results/`.
- Выход: `results/index.json`, `results/summary.md`, stdout-таблица.
- Пример: `python3 scripts/summarize.py`.
- Приёмка: числа таблицы совпадают с `bench.json`; строки с `error` не ломают
  форматирование.

#### Scenario: Неуспешный запуск
- **WHEN** в `bench.json` нет холодного TTFT
- **THEN** строка пропускается, а не печатается как `None`

### Requirement: `scripts/make_charts.py`
Скрипт MUST строить SVG-график скорости из `results/index.json` по заданным
тегам и предупреждать о незавершённых строках, не падая на них.

- Вход: `results/index.json`, необязательный список тегов.
- Выход: `results/charts/speed.svg`.
- Пример: `python3 scripts/make_charts.py`.
- Приёмка: график содержит точку для каждого завершённого тега; отсутствующий тег
  даёт предупреждение и ненулевой код.

#### Scenario: Незавершённый тег
- **WHEN** в `index.json` нет строки для одного из запрошенных тегов
- **THEN** скрипт предупреждает, строит график по остальным и возвращает ошибку

### Requirement: `scripts/verify_repo.py` и `scripts/sanitize.py`
`verify_repo.py` MUST проверять валидность JSON/JSONL, синтаксис Python,
наличие обязательных файлов, отсутствие весов в git и отсутствие домашних путей,
имени пользователя, IP и токенов. `sanitize.py` MUST заменять домашний путь и имя
учётной записи в текстовых файлах, не трогая модели, движки и upstream.

- Вход: репозиторий; для sanitize — `--check` и `--apply` (необязательно).
- Выход: код 0/1 и список ошибок.
- Приёмка: после `sanitize.py` и записи README/REPORT `verify_repo.py --strict`
  проходит; веса и `.git` не сканируются как текст.

#### Scenario: Утечка домашнего пути
- **WHEN** в JSON результата остался абсолютный домашний путь
- **THEN** `verify_repo.py` печатает ошибку и возвращает ненулевой код

### Requirement: общие библиотеки и промпты
`scripts/lib_runner.py` MUST управлять запуском/остановкой сервера, токенизацией,
стримингом и замерами ресурсов; `scripts/lib_quality.py` MUST собирать
needle-промпты с заданной позицией; `prompts/` MUST содержать замороженные
задачи, рубрики и README с воспроизводимой командой.

- Пример проверки: `python3 -m py_compile scripts/*.py`.
- Приёмка: все модули компилируются, сервер слушает только `127.0.0.1`,
  `--version` и `--help` движка сохраняются в `results/engines/`.

#### Scenario: Запуск только локально
- **WHEN** скрипт поднимает llama-server
- **THEN** аргументы содержат `--host 127.0.0.1`, а не `0.0.0.0`
