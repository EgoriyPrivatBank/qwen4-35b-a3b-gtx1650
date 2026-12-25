#!/usr/bin/env python3
"""Long-context filler builders for the needle test (stdlib only)."""
from __future__ import annotations

UNIT_RU = (
    "Технический отчёт описывает плановые проверки оборудования, инвентаря и расписания. "
    "Сотрудники фиксируют наблюдения в рабочем журнале и продолжают работу в обычном порядке. "
    "Этот нейтральный текст нужен только для создания длинного контекста и не содержит ответов. "
) * 4
UNIT_EN = (
    "The technical report describes routine checks of equipment, inventory, and schedules. "
    "Staff record observations in the operations log and continue work in the usual orderly way. "
    "This neutral text is used only to create a long context and contains no answers. "
) * 4


def build_needle_prompt(spec: dict, base: str, unit_tokens: int, target_tokens: int,
                        tokenize) -> tuple[str, dict]:
    unit = UNIT_RU if spec["lang"] == "ru" else UNIT_EN
    # Leave room for the question, role wrapper and template.
    text_budget = max(256, target_tokens - 160)
    repeats = max(1, text_budget // max(1, unit_tokens))
    filler = (unit + "\n\n") * repeats
    pos = float(spec.get("position", 0.0))
    cut = int(len(filler) * pos)
    if pos <= 0:
        doc = spec["needle"] + "\n\n" + filler
    elif pos >= 1:
        doc = filler + spec["needle"] + "\n\n"
    else:
        doc = filler[:cut] + "\n\n" + spec["needle"] + "\n\n" + filler[cut:]
    if spec["lang"] == "ru":
        prompt = "Прочитай документ и ответь на вопрос кратко.\n\n" + doc + "\n\nВопрос: " + spec["question"]
    else:
        prompt = "Read the document and answer the question briefly.\n\n" + doc + "\n\nQuestion: " + spec["question"]
    return prompt, {"filler_repeats": repeats, "filler_chars": len(filler), "position": pos}
