# Visual Document RAG

I wanted to know if searching a PDF by what the page *looks like* works better than searching its extracted text, especially for papers full of tables and charts. So I put 22 machine learning papers (672 pages) through both and compared them on 10 questions.

The short version: at finding the right paper, visual search got it at rank 1 on 9 of 10 questions and text search on 6 of 10. But they miss different questions, and the model that reads the pages and answers makes its own mistakes. It's a small test, not a benchmark. Details below.

## Why I built this

My degree didn't cover much hands-on RAG or evaluation, and I needed real projects to learn from. I picked this topic to re-create and test the system as claimed by ColPali. ColPali's claim is that you don't need to extract text from a PDF at all, just embed the page image and search that. So I built the visual system, built the boring TF-IDF baseline next to it, and let 10 questions with known answers decide.

## How it works

Three steps.

1. **Index.** ColPali (the ColQwen2 model, loaded through byaldi) turns every page image into embeddings. It keeps a small vector for each patch of the page, so a table stays a table instead of getting flattened into text.
2. **Search.** A question is embedded the same way and scored against every page with MaxSim: each question token finds its best-matching patch on the page, and those best scores get added up. That's why the scores run past 1, and why they only mean something within a single question.
3. **Answer.** Qwen2.5-VL-7B (4-bit) reads the top 3 page images and answers only from them. If the answer isn't on those pages it's supposed to say `NOT IN THESE PAGES`.

For comparison I built a plain TF-IDF baseline over the extracted text and ran the same 10 questions through it. The baseline only ranks pages. It has no reader, so it never writes answers.

The heavy parts ran on a free Colab T4, because a 7B model doesn't fit on my laptop as it has no GPU.

## Results

10 questions, each with a known answer and a known home paper. Retrieval is scored at paper level: was the right paper in the top k?

| System | hit@1 | hit@3 | hit@5 | Miss at k=5 |
| --- | --- | --- | --- | --- |
| Visual (ColPali / byaldi) | 9/10 | 9/10 | 9/10 | Q14 (MMLU) |
| Text (TF-IDF) | 6/10 | 9/10 | 9/10 | Q2 (GPT-3) |
| Hybrid (RRF fusion, simulated) | 7/10 | 10/10 | 10/10 | none |

Visual search is much sharper at the top, but each system has a blind spot the other doesn't. Fusing the two rankings with reciprocal rank fusion covers both, at the cost of some top-1 sharpness. The hybrid is simulated: I fused the saved rankings, I didn't build a live hybrid system.

Answers from the visual system's top-3 pages: 3 correct, 3 partial, 2 correct refusals, 1 false refusal, 1 borderline.

## Where it fails

- **Q14 (MMLU, 57 subjects).** Visual search never found the MMLU paper in its top 5. It returned pages from other papers that report MMLU scores in tables. The reader correctly said it couldn't answer.
- **Q13 (CLIP, 400 million).** Right paper, wrong pages. The fact is on CLIP page 2, but the reader was handed pages 20, 45 and 26. It refused, as intended due to the strict prompt.
- **Q1 (Attention, BLEU 28.4).** The pages were right. 28.4 is on pages 1 and 8, and the reader refused anyway. That one is purely the reader's fault.
- **Q15, Q9, Q12.** Reader slips with the right pages in hand. It swapped the roles of the two DPR encoders, then it gave the LoRA rank range as "8 to 64" instead of {1, 2, 4, 8, 64}, and missed that Mixtral uses 2 experts per token.
- **Q2 (GPT-3, 175B).** Borderline. Of the pages the reader got, only page 31 has "175B", which was in the model's name, never as a parameter count. I think the refusal is defensible.

Retrieval was the strong part (right paper 9 times out of 10) and the 7B 4-bit reader was the weak part. One more thing worth knowing: ColPali scores only rank pages within one question. A high score means the page looks related to the question, not that the answer is on it.

## Running the demo

```
python download_docs.py
pip install -r requirements.txt
streamlit run app.py
```

`download_docs.py` fetches the 22 papers into `docs/`. The demo also needs the saved `search_results.csv`, `baseline_results.csv` and `answers.json` that are already in the repo.

The demo has two tabs:

- **Evaluated questions** replays the saved retrieval and answers for the 10 test questions, with the top-3 page images. It doesn't run ColPali live, since that needs a GPU.
- **Ask your own** runs the TF-IDF baseline live over all 672 pages for any question you type.

![Evaluated questions tab](demo_evaluated.png)

![Ask your own tab](demo_ask.png)

## Limits

- Only 10 questions. This is a seed evaluation, not a benchmark.
- The text baseline is retrieval only. It has no reader, so I haven't compared full text-versus-visual answers end to end.
- The hybrid number comes from fusing saved rankings, not a live system.
- The reader ran in 4-bit on a free Colab T4. A bigger reader would change the answer tally, but not the retrieval numbers.
- The search index (`full_library_index.zip`, about 103 MB) isn't in the repo because it's over GitHub's 100 MB file limit. To rebuild it, rerun the block 2 notebook on a Colab T4. It takes about an hour.
- byaldi sits on top of colpali-engine, which its makers deprecated in 2026 in favour of Sentence Transformers for new projects. It still runs for this, but I'd start with Sentence Transformers today.

## What broke along the way

Setup took more fixing than the modelling did. An SSL certificate error when downloading the papers, then the Poppler refusing to install until I updated the package list. A torchao version clash that stopped the model from loading until I removed it. Windows Smart App Control blocking PyMuPDF and scikit-learn until I switched it off.

## Files

- `block1_first_search.ipynb`, `block2_index_full_library.ipynb`, `block3_search_full_library.ipynb`, `block4_answers_with_citations.ipynb`: the Colab notebooks, in order.
- `block5_ocr_baseline.py`, `block6_eval.py`: the text baseline and the evaluation.
- `search_results.csv` / `.json`, `baseline_results.csv` / `.json`, `answers.csv` / `.json`, `doc_id_map.json`, `eval_summary.md`: the numbers behind the tables above.
- `app.py`, `.streamlit/config.toml`, `requirements.txt`, `demo_evaluated.png`, `demo_ask.png`: the demo.
- `download_docs.py`: downloads the 22 papers.
