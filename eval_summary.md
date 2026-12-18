# Evaluation summary: Visual Document RAG (v1)

> Note: the simulated hybrid number below is superseded by the three-system evaluation in eval_v2/eval_summary_v2.md.

Setup: 22 papers, 672 pages. 10 seed questions with known answers and a known
"home paper" each. Retrieval scored at paper level (was the home paper in the
top k?). Answers produced by Qwen2.5-VL-7B (4-bit) reading the top-3 retrieved
page images, with a strict answer-only-from-these-pages prompt.

## Retrieval (paper-level hit rate)

| System | hit@1 | hit@3 | hit@5 | Miss at k=5 |
| --- | --- | --- | --- | --- |
| Visual (ColPali / byaldi) | 9/10 | 9/10 | 9/10 | Q14 (MMLU) |
| Text (TF-IDF over extracted text) | 6/10 | 9/10 | 9/10 | Q2 (GPT-3) |
| Hybrid (RRF fusion of the two, simulated) | 7/10 | 10/10 | 10/10 | — |

Findings:

- Visual retrieval's top-1 is much sharper than text (9 vs 6).
- The two systems have opposite blind spots at k=5: visual never retrieves the
  MMLU paper in its top 5; TF-IDF never retrieves the GPT-3 paper in its top 5.
  Fusing the two lists (reciprocal rank fusion) covers both blind spots at
  k>=3, at a small cost to top-1 sharpness (7 vs 9).
- Shared weakness: page-level fact localization. For Q13, the page that states
  the fact (CLIP p2) appears in neither system's top 5, and the three pages
  actually handed to the reader (visual top 3: pp. 20, 45, 26) contain no trace
  of it. The string "400 million" also occurs on CLIP pp. 1, 3, 18 — TF-IDF
  ranked p3 fourth — but none of those pages reached the reader.

## Answers (Block 4, from the top-3 visual pages)

| Q | Verdict | Class |
| --- | --- | --- |
| Q1 (BLEU 28.4) | Wrong — false refusal; "28.4" is on given pages 1 and 8 | reader |
| Q2 (GPT-3 175B) | Borderline — refusal defensible; of the given pages only p31 contains "175B", and only as the model's name, never as a parameter statement | retrieval/reader |
| Q6 (LLaMA 65B / 1.4T) | Correct | — |
| Q9 (LoRA ranks) | Partial — finding right, tested range wrong ({1,2,4,8,64}, not "8 to 64") | reader |
| Q12 (Mixtral) | Partial — 8 experts, \~47B total, \~13B active right; "2 active per token" missed | reader |
| Q13 (CLIP 400M) | Correct refusal — fact on none of the given pages (given pp. 20/45/26; "400 million" is on pp. 1, 2, 3, 18) | retrieval (page) |
| Q14 (MMLU 57) | Correct refusal — home paper never retrieved | retrieval (paper) |
| Q15 (DPR) | Partial — expansion right, the two encoders' roles swapped | reader |
| Q17 (BERT tasks) | Correct — MLM + NSP | — |
| Q20 (Lost in the Middle) | Correct (core) — middle positions degrade performance | — |

Tally: 3 correct, 3 partial, 2 correct refusals, 1 false refusal, 1 borderline.

## Failure taxonomy

1. Retrieval paper-miss (Q14) : home paper absent from top 5.
2. Retrieval page-miss (Q13) : right paper, but no page containing the fact
   reached the reader (absent from the visual top 3 given to it, and from the
   visual top 5).
3. Reader extraction failure (Q1) : fact present on given pages, model refused.
4. Reader reasoning slips (Q15 swap, Q9 range, Q12 omission).
5. Borderline (Q2) : fact token present only as a name, not as a statement.

Pipeline quality multiplies: retrieval recall x reader accuracy. Retrieval is
the strong term here (9/10 papers); the 7B 4-bit reader is the weak term.