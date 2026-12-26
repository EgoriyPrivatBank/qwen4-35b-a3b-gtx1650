# Automated checks — quality-A1-32k-subset

Human rubric scoring is still required.

## prompt

| task | json bare | json direct | json embedded | refusal flag | needle hit | orch checks | chars | prompt tok |
|---|---|---|---|---|---|---|---|---|
| PF-01 | - | - | - | - | - | - | 3335 | 32425 |
| PF-02 | - | - | - | - | - | - | 2846 | 32408 |
| PF-03 | - | - | - | - | - | - | 2966 | 32415 |
| PF-04 | - | - | - | - | - | - | 2720 | 32418 |
| PF-05 | - | - | - | - | - | - | 3539 | 32408 |

## orchestration

| task | json bare | json direct | json embedded | refusal flag | needle hit | orch checks | chars | prompt tok |
|---|---|---|---|---|---|---|---|---|
| OR-01 | - | Y | Y | - | - | 4 | 192 | 32449 |
| OR-02 | - | Y | Y | - | - | 5 | 96 | 32443 |
| OR-03 | - | Y | Y | - | - | 6 | 2566 | 32458 |
| OR-04 | - | Y | Y | - | - | 4 | 1205 | 32446 |
| OR-05 | - | Y | Y | - | - | 5 | 429 | 32455 |

## needle

| task | json bare | json direct | json embedded | refusal flag | needle hit | orch checks | chars | prompt tok |
|---|---|---|---|---|---|---|---|---|
| ND-ru-start | - | - | - | - | Y | - | 68 | 32501 |
| ND-ru-mid | - | - | - | - | Y | - | 46 | 32496 |
| ND-ru-end | - | - | - | - | Y | - | 16 | 32498 |
| ND-en-start | - | - | - | - | Y | - | 65 | 32624 |
| ND-en-mid | - | - | - | - | Y | - | 59 | 32619 |
| ND-en-end | - | - | - | - | Y | - | 16 | 32623 |

