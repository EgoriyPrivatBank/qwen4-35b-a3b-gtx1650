# Follow-up scoring note (2026-12-25)

This note is separate from the frozen rubrics. The original rubrics and the old
`results/quality-A1-4k/quality/scores.json` are preserved unchanged.

## Larger output budgets
The first campaign used PF max 1200 and OR max 700 tokens. The follow-up runs
raise those budgets (`--max-prompt 3000`, `--max-orchestration 1800`) and score
the answers with the same four criteria from `prompt_framework_rubric.md` and
`orchestration_rubric.md`.

## Truncation rule
If `finish_reason == "length"`, the answer is truncated and **cannot receive the
full 8/8 score**. Score the visible content normally, then cap the total at 6/8.
Record both the rubric score and the cap in `scores.json`; for OR tasks the JSON
schema criterion is also scored separately, and invalid/truncated JSON is not
rescued by the cap.

## Old scores
`results/quality-A1-4k/quality/scores.json` is the old-budget score sheet; it is
not overwritten. New runs get their own tag and score sheet. The difference
between old and new scores is decomposed into (a) larger budget, (b) truncation
cap, and (c) any changed rubric judgement in the notes.
