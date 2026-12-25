# Spec Delta

## ADDED Requirements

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

- Вход: пути к `scores.json` (4K-old, 4K-max, 32K-subset).
- Выход: `results/quality-A1-common-4k-32k.json`, `.md`.
- Пример: `python3 scripts/compare_quality.py --old results/quality-A1-4k/quality/scores.json --max results/quality-A1-4k-max/quality/scores.json --subset results/quality-A1-32k-subset/quality/scores.json`.
- Приёмка: таблица содержит только PF-01..05 и OR-01..05; средние считаются по этим десяти.

#### Scenario: Неполный набор
- **WHEN** один из прогонов не содержит задачу
- **THEN** задача не попадает в общие средние и это видно в списке общих задач
