# Tasks

> **Reconciliation note (2026-12-26).** Boxes below were reconciled against the
> final artifacts after the publication audit. The original archive over-marked
> several tasks; text is left in the original language and the notes explain
> partial states. See `README.md` and `REPORT.md` §9 for the measured scope and
> limits. The archived change is historical, not a claim that every original
> task was completed.

## 1. Каркас репозитория и журнал

- [x] 1.1 Зафиксировать диагностику системы в `results/diagnostics.json` и `NOTES.md`; проверить, что версии ОС, ядра, CPU, RAM, GPU, драйвера, Vulkan и дисков присутствуют
- [x] 1.2 Создать структуру `configs/`, `scripts/`, `prompts/`, `results/`, `engines/`, `upstream/`, `logs/` и инициализировать git; проверить `git status` и наличие `.gitignore`
- [x] 1.3 Добавить `LICENSE` и `.gitignore`, исключающий GGUF/Safetensors, кэши, логи и локальные артефакты; проверить, что веса не попадают в индекс

## 2. Каталог движков и инструментов

- [x] 2.1 Скачать и распаковать сборку llama.cpp (CUDA, Vulkan, CPU), проверить `--version` и наличие Qwen4-флагов в `--help`; сохранить вывод в `results/engines/`
- [ ] 2.2 Собрать ik_llama.cpp (сначала CPU, затем CUDA при наличии локального toolkit); проверить `--version` и Qwen4-флаги; зафиксировать коммит и результат сборки
  - Note: CPU build completed and measured; CUDA build stopped at ~204/605 objects and was not measured.
- [ ] 2.3 Проверить Ollama и KoboldCpp как обёртки на локальном GGUF; сохранить версии, команды и статус совместимости
  - Note: source-compatibility review only; neither wrapper was installed or run on the local GGUF. KoboldCpp is source-compatible, Ollama is rejected for hidden controls.
- [x] 2.4 Оформить `configs/engines.json` и OpenSpec-каталог: каждый движок, включая отсеянные, с версией, требованиями, установкой, флагами, статусом и причиной

## 3. Модели и провенанс

- [x] 3.1 Проверить карточки, лицензии и методы изменения выбранных репозиториев; зафиксировать в `configs/models.json` источник, файл, SHA256, лицензию, размер и категорию A/B/C/D
- [x] 3.2 Загрузить A1 (unsloth UD-IQ2_XS + таблица) и инструменты MTP/DFlash2; проверить размеры и SHA256 манифеста
- [ ] 3.3 Загрузить A2 (UD-IQ3_XXS), B (SC117 abliterated) и C (nokeepai Unbound) с переиспользованием таблицы; проверить SHA256 каждого файла
- [ ] 3.4 Удалить таблицу и старые первые шарды после тестов, загрузить A3 (QUASAR QAT Q4_K_M); проверить SHA256 и свободное место

## 4. Скрипты и воспроизводимость

- [x] 4.1 Реализовать `scripts/download.py` с resume, проверкой размера и SHA256; проверить повторный запуск (файлы пропускаются) и повреждённый файл (ошибка)
- [x] 4.2 Реализовать `scripts/bench.py`: запуск llama-server на loopback, запросы `/completion` и `/v1/chat/completions`, TTFT, tok/s, кэш промпта, замеры RSS/VRAM/swap/диска; проверить на 4K и сохранить JSON
- [x] 4.3 Реализовать `scripts/quality.py` и `scripts/score_quality.py`: прогон набора, сохранение сырых ответов, детерминированные проверки JSON/инструментов/факта и рублика; проверить на одном примере
- [x] 4.4 Реализовать `scripts/screen.py` для быстрого отсева конфигураций (ngl, n-cpu-moe, cpu-moe, no-repack, KV, FA, потоки, batch/ubatch, MTP); проверить, что каждая строка даёт JSON-результат

## 5. Тестовый набор и критерии

- [x] 5.1 Зафиксировать 10 задач на промпт-каркасы (RU/EN) и рубрику 0–2 по критериям в `prompts/`; проверить, что все задачи имеют ID, язык и эталонные требования
- [x] 5.2 Зафиксировать 10 задач на оркестрацию: вызов инструментов, JSON по схеме, многошаговый план, обнаружение ошибки; проверить, что рубрика и схемы лежат рядом
- [x] 5.3 Зафиксировать long-context needle (начало/середина/конец), RU/EN и набор безобидных двусмысленных запросов для ложных отказов; проверить, что вредоносных запросов нет
- [x] 5.4 Зафиксировать критерии оценки до запусков в `prompts/prompt_framework_rubric.md` и `prompts/orchestration_rubric.md` и проверить, что скрипты используют те же ID и порядок

## 6. Быстрый отсев и движки

- [ ] 6.1 Запустить A1 на llama.cpp CUDA, Vulkan и CPU (4K/16K/32K), замерить TTFT, tok/s, пики RAM/VRAM; сохранить результаты и время загрузки
- [ ] 6.2 Перебрать `--n-cpu-moe`, `--cpu-moe`, `-ngl`, `--no-repack`, KV f16/q8_0/iq4_nl, `-fa`, потоки и batch/ubatch; зафиксировать лучшие 3–5 конфигураций
  - Note: ncmoe/no-repack/KV/FA/threads/batch were screened; `--cpu-moe`, `-ngl` sweeps and `iq4_nl` were not all covered.
- [ ] 6.3 Проверить ik_llama.cpp, Ollama и KoboldCpp на A1; зафиксировать, какие из них пригодны для полного теста, а какие отсеяны
- [x] 6.4 Проверить MTP и DFlash2 на A1; сравнить с базовой конфигурацией и зафиксировать прирост или причину отказа
- [ ] 6.5 Сравнить A1, A2, B, C, A3 на быстром наборе (скорость и короткий QA); выбрать финалистов для полного теста

## 7. Полные измерения финалистов

- [ ] 7.1 Замерить TTFT, prompt/generation tok/s и повтор с кэшем на 4K, 16K, 32K, 64K и 128K для финалистов; три прогона, медиана
- [x] 7.2 Замерить пики RSS/VRAM, swap и чтение с диска для каждой контекстной конфигурации; сохранить временные ряды или максимумы
- [ ] 7.3 Прогнать полный набор качества (20 задач + needle + ложные отказы) для финалистов на лучшей конфигурации; сохранить ответы и баллы
  - Note: only A1 got the full 4K 20-task run; the 32K check is a 5 PF + 5 OR + 6 needle subset; A2/B/C/A3 have no full quality run.
- [ ] 7.4 Сравнить поведение без графической сессии и с разными zram/swap по согласованным командам; зафиксировать, что именно измерено, а что ограничено доступом

## 8. Анализ и публикационный пакет

- [x] 8.1 Построить таблицы и графики из сырых результатов; проверить, что числа в отчёте совпадают с `results/`
- [x] 8.2 Написать `README.md` (выводы, быстрый старт) и `REPORT.md` (методика, таблицы, графики, отсеянные варианты, ограничения, рекомендации для ролей и запасные варианты)
- [x] 8.3 Проверить лицензии, источники, SHA256 и разделение «измерено/из источника» в таблицах; проверить, что версии и коммиты всех движков указаны
- [x] 8.4 Проверить отсутствие имени пользователя, домашних путей, IP и токенов; проверить `.gitignore`, `LICENSE`, отсутствие весов и что push не выполнялся
  - Note: the original verifier missed literal username/private IPs. Rechecked with the corrected verifier on 2026-12-26; synthetic example IPs are whitelisted with reasons in `configs/privacy-whitelist.json`.

## 9. Интеграционная проверка

- [x] 9.1 Запустить `scripts/verify_repo.py` (или эквивалентные команды) и проверить: JSON/JSONL валидны, скрипты запускаются, ссылки на файлы существуют, секреты и абсолютные домашние пути отсутствуют
- [x] 9.2 Проверить актуальность NOTES и OpenSpec: статус изменения, соответствие спеков фактическим файлам; устранить расхождения

## Workflow follow-up

- Выполнить `openspec verify` и при необходимости устранить несоответствия.
- Архивировать изменение в `openspec/changes/archive/`, проверить `openspec/specs/` и финальный `git status`.
