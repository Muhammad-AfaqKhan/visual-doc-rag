# Three-system eval (visual, text, hybrid)

22 papers, 672 pages, 10 questions, 30 graded answers (10 per system). This is a seed pilot on 10 questions, not a benchmark.

## Retrieval - paper-level hit@k

| System | hit@1 | hit@3 | hit@5 | Missed at k=5 |
| --- | --- | --- | --- | --- |
| visual | 9/10 | 9/10 | 9/10 | Q14 |
| text | 6/10 | 9/10 | 9/10 | Q2 |
| hybrid | 7/10 | 9/10 | 9/10 | Q14 |

Visual and hybrid rank 50 pages deep in the live runs; text ranks all 672. Only the top 5 is scored here.

## Answer verdicts

| Verdict | visual | text | hybrid |
| --- | --- | --- | --- |
| correct | 3 | 4 | 5 |
| partial | 3 | 1 | 1 |
| correct refusal | 2 | 1 | 1 |
| false refusal | 1 | 2 | 2 |
| wrong | 0 | 1 | 1 |
| borderline | 1 | 1 | 0 |

## Per-question verdicts

| Q | visual | text | hybrid |
| --- | --- | --- | --- |
| Q1 | false refusal | correct | correct |
| Q2 | borderline | correct | false refusal |
| Q6 | correct | false refusal | correct |
| Q9 | partial | wrong | wrong |
| Q12 | partial | partial | partial |
| Q13 | correct refusal | correct refusal | correct refusal |
| Q14 | correct refusal | false refusal | false refusal |
| Q15 | partial | correct | correct |
| Q17 | correct | borderline | correct |
| Q20 | correct | correct | correct |

## Findings

- Visual search is the sharpest at top-1 (9/10 vs text 6/10 and hybrid 7/10).
- The live hybrid (deep RRF, top-50 of each list) scored 7/9/9 and buried Q14, below the old simulated hybrid (7/10/10) that fused top-5 lists only. The two are not the same measurement.
- The reader is the bottleneck: retrieval finds the paper 9/10 at k=5, but no system answers all 10 correctly.
- Fails in every system: Q9, Q12.
