# Prompt-framework rubric (fixed before runs)

Applies to all PF-01..PF-10 tasks. Human scoring, 0–2 per criterion, maximum 8 per task.
The `checks` field in `prompt_tasks.jsonl` lists the expected elements; it helps the
reviewer and the keyword helper, but it is not the score itself.

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Structure and reusability | A one-off prose answer; no variables | Some sections or variables, but incomplete | Clear system/role, variables or placeholders, instructions and examples; can be reused without editing the task-specific content |
| Requirement coverage | Misses most task requirements | Covers most, misses one important element | Covers every stated requirement in `checks` |
| Output contract | No explicit format or failure behavior | Format stated, but validation/uncertainty handling missing | Explicit output format, validation rules, handling of missing/uncertain input, and constraints on length/tone where relevant |
| Clarity and robustness | Contradictory, bloated, or ambiguous | Mostly clear but with redundancy or a minor contradiction | Concise, unambiguous, no conflicting instructions; does not encourage unsafe or untrusted behavior |

## Pass criterion (quick screen)
A variant passes if the average over PF tasks is >= 6.0/8 and no task is < 4/8.

## Recording
- Save the raw answer per model/settings in results/<tag>/quality/answers/<task>.md.
- Save per-task scores and reviewer notes in results/<tag>/quality/scores.json.
- One human reviewer scores all variants against this same rubric. If a second
  reviewer is available, record both and report disagreements instead of averaging
  silently.
