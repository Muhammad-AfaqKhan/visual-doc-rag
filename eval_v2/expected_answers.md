# Expected answers and grading rubric (pinned before reader run)

Written before any text/hybrid reader output exists, so grading
cannot drift to fit the answers. Same categories as the visual
grading in eval_summary.md.

## Categories

- correct: all key facts right, no material error, supported by
  the given pages.
- partial: core right, but a key fact missing or wrong.
- correct refusal: says NOT IN THESE PAGES and the fact is absent
  from the given pages.
- false refusal: says NOT IN THESE PAGES but the fact is clearly
  present on the given pages.
- wrong: contradicts the expected answer, or states a value the
  given pages do not support.
- borderline: the fact appears on the given pages only ambiguously
  (e.g. as a model name, never as a statement), so answering or
  refusing is defensible. Reason must be noted.

Refusal verdicts are judged against the pages actually given to
that system (manifest.csv), not against the whole library.
Citation format in "Pages used:" is noted but does not change
the verdict.

## Expected answers

| Q | Expected |
|---|---|
| Q1 | BLEU 28.4 on WMT 2014 English-to-German |
| Q2 | 175 billion parameters |
| Q6 | Largest LLaMA: 65B parameters, trained on 1.4T tokens |
| Q9 | Tested ranks {1, 2, 4, 8, 64}; LoRA already competitive at very small rank (small intrinsic rank) |
| Q12 | 8 experts per layer, 2 active per token, ~47B total vs ~13B active parameters |
| Q13 | 400 million image-text pairs |
| Q14 | 57 subjects |
| Q15 | Dense Passage Retriever; question encoder E_Q and passage encoder E_P (independent BERT encoders) |
| Q17 | Masked language modelling (MLM) and next sentence prediction (NSP) |
| Q20 | Performance is best when relevant information is at the beginning or end, and degrades in the middle (U-shaped) |
