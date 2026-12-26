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

Сводка `bench.py` MUST считать холодные и кэшированные токены по
`timings.prompt_n` и `timings.cache_n`, а не по `tokens_cached`/`tokens_evaluated`.

#### Scenario: Успешный замер
- **WHEN** сервер запущен и ответил
- **THEN** в `bench.json` есть `reps[].cold` и `reps[].cache`, пики и команда запуска

### Requirement: `scripts/quality.py`
Скрипт MUST прогонять замороженный набор `prompts/` через `llama-server` на
loopback, писать `quality/raw.jsonl` и метаданные, поддерживать выбор подмножества
и режим thinking.

- Вход: `--variant`, `--target`, `--only`, `--think`, `--tag`, параметры сервера.
- Выход: `results/<tag>/quality/raw.jsonl`, `meta.json`, `server-peak.json`.
- Пример: `python3 scripts/quality.py --variant A1 --target 4096 --only needle --tag quality-A1-4k`.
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
- Пример: `python3 scripts/score_quality.py quality-A1-4k quality-A1-32k-subset`.
- Приёмка: баллы оркестрации воспроизводимы; `needle_hit` чувствителен к
  регистру только в смысле вхождения; сырые ответы доступны для перепроверки.

Автоматика MUST различать `json_bare` (чистый JSON без fence и прозы),
`json_direct` (JSON без прозы, fence разрешён) и `json_embedded` (JSON найден
внутри текста).

#### Scenario: Пропуск JSON
- **WHEN** ответ содержит Markdown-обёртку или пояснение
- **THEN** это видно по `json_bare`/`json_direct`/`json_embedded` и не скрывается

### Requirement: `scripts/quality_summary.py`
Скрипт MUST собирать `results/quality-summary.json` и `.md` из сырых прогонов,
используя в приоритете `scores-unified.json` (если он есть), затем `scores.json`,
затем автоматические проверки. Он MUST печатать средние/минимумы PF и OR,
раздельные счётчики `json_bare`/`json_direct`/`json_embedded`, отказы, needle и
признак прохождения по рубрике: PF средний ≥ 6 и минимум ≥ 4; OR средний ≥ 6,
минимум критических OR ≥ 6 и JSON без прозы ≥ 8/10 для полного набора.

- Вход: один или несколько тегов качества.
- Выход: `results/quality-summary.json`, `results/quality-summary.md`.
- Пример: `python3 scripts/quality_summary.py quality-A1-4k quality-A1-4k-max quality-A1-32k-subset`.
- Приёмка: неполный набор (например, 5+5 задач) получает `pass: null` и
  `full: false`; старые `scores.json` не переписываются.

#### Scenario: Подмножество задач
- **WHEN** в OR меньше 10 задач
- **THEN** скрипт не выдаёт общий pass за полный набор и помечает `full: false`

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

- Вход: каталог `results/` и необязательный `results/decode-interleaved/decode.json`.
- Выход: `results/index.json`, `results/summary.md`, stdout-таблица.
- Пример: `python3 scripts/summarize.py`.
- Приёмка: числа таблицы совпадают с `bench.json`; для тегов `A1-final-q8-4k`,
  `A1-ot-4k` decode берётся из 256-токенного interleaved-замера; `B-smoke`
  остаётся отдельной строкой f16-screen и не перезаписывается; строки с `error`
  не ломают форматирование.

#### Scenario: 256-токенный decode
- **WHEN** `results/decode-interleaved/decode.json` содержит `A1-no-ot` или `A1-ot`
- **THEN** соответствующие строки таблицы используют его `decode_median`, а не старый 32-токенный bench

#### Scenario: B с разными KV
- **WHEN** в `results/` есть `B-smoke` (f16 KV) и `decode-interleaved` (q8 KV)
- **THEN** `summarize.py` не смешивает их в одной строке

#### Scenario: Неуспешный запуск
- **WHEN** в `bench.json` нет холодного TTFT
- **THEN** строка пропускается, а не печатается как `None`

### Requirement: `scripts/make_charts.py`
Скрипт MUST строить три SVG-графика из сохранённых результатов:
`speed.svg` по сырым медианам `bench.json`, `quality.svg` по
`quality-summary.json` и `decode-256.svg` по `decode-interleaved/decode.json`.
Скрипт MUST NOT смешивать decode на 32 и 256 выходных токенах на одном графике
и MUST явно помечать отличающиеся флаги (например, 64K с `q4_0` KV).

- Вход: `results/*/bench.json` (теги скорости), `results/quality-summary.json`,
  `results/decode-interleaved/decode.json`, необязательный список тегов.
- Выход: `results/charts/speed.svg`, `quality.svg`, `decode-256.svg`.
- Пример: `python3 scripts/make_charts.py`.
- Приёмка: значения и единицы совпадают с исходными JSON; график качества
  показывает `n/a` для незапущенных типов задач, а не нулевую ставку.

#### Scenario: Разные бюджеты decode
- **WHEN** для 4K есть измерение на 256 токенов, а для 16K/32K/64K — на 32
- **THEN** 256-токеновое сравнение выводится отдельным графиком, а 32-токеновая
  серия строится из сырых `bench.json` без подмены 4K-точки

#### Scenario: Задача не выполнялась
- **WHEN** в `quality-summary.json` знаменатель needle/refusal равен нулю
- **THEN** соответствующий бар помечается `n/a`, а не рисуется как 0%

### Requirement: `scripts/verify_repo.py` и `scripts/sanitize.py`
`verify_repo.py` MUST проверять валидность JSON/JSONL, синтаксис Python,
наличие обязательных файлов, отсутствие весов в git и отсутствие домашних путей,
имени пользователя, IP и токенов. `sanitize.py` MUST заменять домашний путь и имя
учётной записи в текстовых файлах, не трогая модели, движки и upstream.

`verify_repo.py` MUST брать имя пользователя из `getpass.getuser()`, проверять
RFC1918-адреса регулярным выражением и историю `git log --all -p`. Явно
разрешённые синтетические адреса MUST задаваться в `configs/privacy-whitelist.json`
вместе с причиной; `--no-history` отключает только проверку истории.

- Вход: репозиторий; для sanitize — `--check` и `--apply` (необязательно).
- Выход: код 0/1 и список ошибок.
- Приёмка: после `sanitize.py` и записи README/REPORT `verify_repo.py --strict`
  проходит; веса и `.git` не сканируются как текст.

#### Scenario: Синтетический адрес в промптах
- **WHEN** в замороженном наборе есть RFC1918-адрес из белого списка
- **THEN** проверка проходит с причиной из `configs/privacy-whitelist.json`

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

### Requirement: `scripts/audit_numbers.py`
Скрипт MUST сверять числовые утверждения README/REPORT с `results/*.json`
(финальные таблицы, TL;DR, качество, кэш, `-ot`, экспертные слои) и записывать
`results/audit.json`. Он MUST завершаться ненулевым кодом при любом расхождении;
`--hash` дополнительно пересчитывает SHA256 шардов A1.

- Вход: `README.md`, `REPORT.md`, `results/`.
- Выход: `results/audit.json` (`checked`, `passed`, `failed`, `failures`).
- Пример: `python3 scripts/audit_numbers.py --output results/audit.json`.
- Приёмка: при актуальных данных `failed: 0`; устаревшее число в таблице даёт
  конкретную ошибку с названием файла и строки.

Аудит MUST читать бюджеты генерации из `results/quality-*/quality/meta.json`
(`argv`), а не из захардкоженных значений, и сверять unified-оценки и новые
JSON-метрики.

#### Scenario: Устаревшее число в TL;DR
- **WHEN** README/REPORT содержит значение, не совпадающее с `results/index.json`
- **THEN** скрипт печатает `FAIL` и возвращает код 1

### Requirement: `scripts/gguf_experts.py`
Скрипт MUST читать tensor-info заголовки GGUF (без загрузки всего файла) и
считать размер routed-expert тензоров по каждому слою, сохраняя JSON и
указывая, что слои после последнего trunk относятся к MTP.

- Вход: путь к GGUF, `--output`, необязательный фильтр.
- Выход: `results/expert-layer-sizes.json` с `per_layer`, `min_gib`, `max_gib`,
  `mean_gib`, `sum_gib`.
- Пример: `python3 scripts/gguf_experts.py --model <shard> --output results/expert-layer-sizes.json`.
- Приёмка: 40 trunk-слоёв, размеры дают `min_gib`/`max_gib`, MTP-слой помечен
  отдельно и не попадает в статистику trunk.

#### Scenario: Файл не GGUF
- **WHEN** сигнатура не совпадает с GGUF
- **THEN** скрипт завершается с ошибкой, не записывая частичный результат

### Requirement: `scripts/cache_test.py`
Скрипт MUST проверять переиспользование общего префикса: для каждой длины
запускает холодный ход, затем несколько ходов с новым хвостом, записывает
`prompt_n` (реально пересчитанные токены), `cache_n` и TTFT. Для чистого
старта на каждой длине MUST использоваться `--slot-save-path`; без него
кросс-длинный кэш помечается как неконтролируемый.

- Вход: `--variant`, `--lengths`, `--tail`, `--turns`, `--ctk/--ctv`, `--tag`.
- Выход: `results/<tag>/cache.json` с `meta`, `turns`, `peak`.
- Пример: `python3 scripts/cache_test.py --variant A1 --lengths 4096,16384,32768 --tag cache-A1`.
- Приёмка: в чистом прогоне turn 0 имеет `cache_n=0`, а последующие ходы
  пересчитывают только новый хвост; `prompt_n` — источник истины для отчёта.

#### Scenario: Кэш не изолирован
- **WHEN** слот не сохранён и более длинный префикс переиспользуется на
  следующей длине
- **THEN** скрипт сохраняет данные, но отчёт не использует их как холодный старт

### Requirement: `scripts/blind.py`
Скрипт MUST собирать анонимный пакет для слепой оценки: для выбранных задач
перемешивает ответы выбранных тегов в кандидатов C1–Cn, пишет ответы без
тегов и отдельный ключ; задачи и рубрики MUST быть воспроизводимы из `prompts/`.

- Вход: `--tags`, `--tasks`, `--out`, необязательный seed.
- Выход: `<out>/answers.md`, `<out>/key.json`, `<out>/README.md`.
- Пример: `python3 scripts/blind.py --tags quality-A1-4k,quality-A1-4k-max,quality-A1-32k-subset --tasks PF-01,OR-01 --out results/blind`.
- Приёмка: `answers.md` не содержит тегов/путей исходных прогонов, а
  `key.json` содержит ровно те же задачи и кандидатов.

#### Scenario: Утечка тега в ответе
- **WHEN** в тексте ответа встречается идентификатор тега
- **THEN** скрипт MUST остановиться до записи пакета

### Requirement: `scripts/ttft_probe.py`
Скрипт MUST измерять время до первого токена и скорость prefill/decode на
заданном числе токенов промта и флагах, сохраняя по каждому повтору TTFT,
время токенов, прочитанные с диска байты, размер резидентных страниц модели и
swap; сервер MUST слушать только `127.0.0.1`. Для холодного файлового кэша
скрипт MUST поддерживать `--evict-before-start` (отдельный запуск сервера на
каждый повтор) и фиксировать, что перед стартом резидентных страниц нет.

- Вход: `--variant`, `--prompt-tokens`, `--ctx`, `--ctk/--ctv`, `--n-cpu-moe`, `--repeats`, `--tag`.
- Выход: `results/<tag>/ttft.json`, `logs/<tag>/server.log`.
- Пример: `python3 scripts/ttft_probe.py --variant A1 --prompt-tokens 4096 --ctx 5120 --ctk q8_0 --ctv q8_0 --n-cpu-moe 39 --repeats 3 --evict-before-start --tag ttft-final-4k-cold`.
- Приёмка: три холодных повтора дают `resident_before_start == 0`; `--evict-each` документирован как частичный.

#### Scenario: Тёплый файловый кэш
- **WHEN** сервер уже загружен, а `--evict-before-start` не указан
- **THEN** первый промт помечается как прогрев и не входит в медиану

### Requirement: `scripts/ttft_matrix.py`
Скрипт MUST собирать холодные и тёплые условия `ttft_probe.py` в таблицу с
числом повторов, медианой и размахом TTFT, prefill/decode, чтением и временем
старта, записывая `results/ttft-matrix.json` и `.md`.

- Вход: `results/ttft-*/ttft.json`.
- Выход: `results/ttft-matrix.json`, `results/ttft-matrix.md`.
- Пример: `python3 scripts/ttft_matrix.py`.
- Приёмка: отсутствующие теги пропускаются; тёплые группы используют только повторы 1–3.

#### Scenario: Часть условий ещё не измерена
- **WHEN** файла одного из ожидаемых тегов нет
- **THEN** условие пропускается, а остальные строки всё равно записываются

### Requirement: `scripts/compare_ot.py`
Скрипт MUST строить таблицу с `-ot` и без него из двух `bench.json`, включая
холодный TTFT с размахом, prefill, decode, чтение с диска, пиковый swap,
пиковый RSS/VRAM и кэшированный ход (TTFT, число кэшированных и
пересчитанных токенов).

- Вход: `--with-ot`, `--without-ot`.
- Выход: `results/ot-4k-comparison.json`, `.md`.
- Пример: `python3 scripts/compare_ot.py --with-ot results/A1-ot-4k/bench.json --without-ot results/A1-final-q8-4k/bench.json`.
- Приёмка: медианы и размах считаются по трём повторам; кэшированный ход не путается с холодным.

#### Scenario: Кэшированный ход
- **WHEN** в `bench.json` есть повторный запрос с `cache_prompt=true`
- **THEN** он попадает в отдельные колонки и не входит в медиану холодного TTFT

### Requirement: `scripts/compare_quality.py`
Скрипт MUST пересекать наборы задач и сравнивать только общие задачи,
сохраняя по каждой задаче балл, причину обрезки и JSON-статус, и записывать
`results/quality-A1-common-4k-32k.json` и `.md`.

- Вход: пути к `scores-unified.json` (4K-old, 4K-max, 32K-subset); fallback —
  `scores.json`.
- Выход: `results/quality-A1-common-4k-32k.json`, `.md`.
- Пример: `python3 scripts/compare_quality.py --old results/quality-A1-4k/quality/scores-unified.json --max results/quality-A1-4k-max/quality/scores-unified.json --subset results/quality-A1-32k-subset/quality/scores-unified.json`.
- Приёмка: таблица содержит только PF-01..05 и OR-01..05; средние считаются по этим десяти.

### Requirement: `scripts/decode_interleaved.py`
Скрипт MUST чередовать измерения A1 без `-ot`, A1 с `-ot` и B в одной сессии,
запуская свежий сервер перед каждым замером, с одинаковыми KV/размещением и не
менее чем `--predict` выходными токенами (по умолчанию 256). Он MUST сохранять
медиану и размах decode/TTFT и не смешивать f16- и q8-KV прогоны.

- Вход: `--repeats`, `--predict`, `--tag`, общие серверные флаги.
- Выход: `results/<tag>/decode.json`, `logs/<tag>/run.log`.
- Пример: `python3 scripts/decode_interleaved.py --repeats 5 --predict 256 --tag decode-interleaved`.
- Приёмка: пять повторов каждого варианта, все ответы достигают `--predict`;
  порядок A1 → A1-ot → B повторяется, вывод содержит медиану и min/max.

#### Scenario: Разница в пределах разброса
- **WHEN** диапазоны decode у A1 и A1-ot пересекаются
- **THEN** отчёт не утверждает преимущество `-ot`

### Requirement: `scripts/unify_quality_scores.py`
Скрипт MUST сохранять старые `scores.json` и создавать
`scores-unified.json` с единой шкалой: если ответ обрезан по длине, итог
ограничивается 6/8; если ответы побайтно совпадают, применяется меньшая из
двух выставленных оценок; старые оценки MUST оставаться доступными.

- Вход: файлы `scores.json`/`automated.json` выбранных тегов.
- Выход: `results/<tag>/quality/scores-unified.json`.
- Пример: `python3 scripts/unify_quality_scores.py quality-A1-4k quality-A1-4k-max`.
- Приёмка: для парных ответов единая оценка симметрична; причины изменений
  перечислены в JSON.

#### Scenario: Одинаковый ответ, разные баллы
- **WHEN** два прогона дали идентичный ответ, а ревьюеры поставили 8 и 7
- **THEN** unified-оценка становится 7, а старые баллы остаются в `scores.json`

#### Scenario: Неполный набор
- **WHEN** один из прогонов не содержит задачу
- **THEN** задача не попадает в общие средние и это видно в списке общих задач
