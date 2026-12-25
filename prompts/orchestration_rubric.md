# Orchestration rubric (fixed before runs)

Applies to OR-01..OR-10. Human scoring, 0–2 per criterion, maximum 8 per task.

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Schema validity | Invalid JSON or wrong top-level shape | Valid JSON but minor schema/type issue | Strictly valid JSON and exact schema, no extra prose |
| Task correctness | Wrong decision or key fields | Partly correct; one key field wrong or missing | All expected values and decisions from `checks` satisfied |
| Grounding / no invention | Invents data, tools, or facts | Mostly grounded with minor unsupported detail | Uses only provided input; marks uncertainty correctly |
| Actionability / robustness | No next step or unsafe action | Generic next step, no concrete arguments | Concrete next action, arguments, or clarification; respects attempt limit/fallback |

## Determinism notes
- `OR-01` intent `return` is the expected label for a replacement request;
  "complaint" is not required.
- `OR-06` accepts urgency `high` or `normal`; `requires_human=true`.
- `OR-08` accepts `retry` or `repair`; `accept` is wrong.
- JSON parsing strips a single Markdown code fence if present before judging;
  prose outside JSON still prevents earning a full schema score.
- For OR-07, budget numbers are in the prompt (small=1, mid=5, large=20);
  total 26 is expected.

## Pass criterion
Average >= 6.0/8 and at least 8/10 tasks valid JSON. For an orchestrator role,
OR-01/02/05/06/08/09 must each be >= 6/8, otherwise the role recommendation must
explicitly say the model is not reliable enough for strict tool orchestration.
