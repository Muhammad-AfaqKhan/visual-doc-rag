# Visual Document RAG

I wanted to know if searching a PDF by what the page *looks like* works better than searching its extracted text, especially for papers full of tables and charts. So I put 22 machine learning papers (672 pages) through visual search, plain text search, and a hybrid of the two, then compared them on 10 questions.

Visual search was sharpest at finding the right paper, getting it at rank 1 on 9 of 10 questions, but the answers told a different story. With the same reader model answering from each system's top 3 pages, the hybrid got 5 answers fully correct, text got 4, and visual got 3. Retrieval was doing its job better than the reader was. It's a small test, not a benchmark.

## Why I built this

ColPali is already published and benchmarked. I wanted to build it myself, and learn how to evaluate a system properly instead of trusting a headline result.

ColPali says you don't need to extract text from a PDF at all. You embed the page image and search that. So I built the visual system, built the boring TF-IDF baseline next to it, and let 10 questions with known answers decide.

## How it works

1. **Index.** ColPali (the ColQwen2 model, loaded through byaldi) turns every page image into embeddings. It keeps a small vector for each patch of the page, so the layout of a table is still there when the page is searched.
2. **Search.** A question is embedded the same way and scored against every page with MaxSim: each question token finds its best-matching patch on the page, and those best scores get added up. That's why the scores run past 1, and why they only mean something within a single question.
3. **Answer.** Qwen2.5-VL-7B (4-bit) reads the top 3 page images and answers only from them. If the answer isn't on those pages it's supposed to say `NOT IN THESE PAGES`.

For comparison I built a plain TF-IDF baseline over the extracted text and ran the same 10 questions through it. I also built a hybrid that fuses the visual and text rankings with reciprocal rank fusion (RRF), using each system's top 50 pages. I picked top-50 and c = 60 before running the hybrid and didn't change them afterwards. For the final evaluation, all three systems fed their top 3 pages to the same Qwen reader. That made the answers comparable end to end.

The heavy parts ran on a free Colab T4, because a 7B model doesn't fit on my laptop as it has no GPU.

## Results

10 questions, each with a known answer and a known home paper. Their IDs come from the original 20-question bank I wrote for the project. I picked these 10 before running the evaluation and kept their original numbers, which is why the IDs skip. Retrieval is scored at paper level: was the right paper in the top k?

| System | hit@1 | hit@3 | hit@5 | Miss at k=5 |
| --- | --- | --- | --- | --- |
| Visual (ColPali / byaldi) | 9/10 | 9/10 | 9/10 | Q14 (MMLU) |
| Text (TF-IDF) | 6/10 | 9/10 | 9/10 | Q2 (GPT-3) |
| Hybrid (RRF, top-50 + top-50) | 7/10 | 9/10 | 9/10 | Q14 (MMLU) |

Visual search is sharper at rank 1, although it still has a blind spot and so does text search. The hybrid didn't cover both. An earlier simulation that fused only the saved top-5 lists scored 7/10, 10/10 and 10/10, but when I fused deeper rankings (top 50 from each system), Q14 fell out. The MMLU page was rank 1 for TF-IDF but absent from the visual top 50, so its fusion score stayed low, while pages ranked moderately by both systems scored higher and filled the hybrid top 5. That's how deep fusion buried a page one system had ranked first.

Then the same reader answered from each system's top 3 pages. The expected answers and grading rules were pinned before the new text and hybrid answers ran, and all 30 answers were graded against the pages each system was actually given. A correct refusal means the fact wasn't on those pages and the reader said so. A false refusal means the fact was there and it refused anyway. Borderline is for facts that were present only in a weak form, like a figure label or a model name.

| System | Correct | Partial | Correct refusal | False refusal | Wrong | Borderline |
| --- | --- | --- | --- | --- | --- | --- |
| Visual | 3 | 3 | 2 | 1 | 0 | 1 |
| Text | 4 | 1 | 1 | 2 | 1 | 1 |
| Hybrid | 5 | 1 | 1 | 2 | 1 | 0 |

Only Q20 was fully correct in all three systems. No system got Q9 or Q12 fully right: Q9 was partial for visual and wrong for text and hybrid, and Q12 was partial in all three. The visual system's retrieval advantage didn't turn into better answers on these papers. TF-IDF is cheap to run. With the same reader, text got 4 fully correct answers versus visual search's 3. The hybrid had the highest count, 5 versus text's 4, even though its retrieval buried Q14. Both gaps are one question, too small to call either a win.

## Where it fails

- **Q14 (MMLU, 57 subjects).** Visual search never found the MMLU paper in its top 5. It returned pages from other papers that report MMLU scores in tables, and the reader correctly refused. TF-IDF found the MMLU pages, but its reader refused anyway. The hybrid buried the MMLU page during fusion, yet one of its top pages, from the Mixtral paper, had a table saying "mcq in 57 subjects", and the reader still refused. So the same question went wrong three different ways.
- **Q13 (CLIP, 400 million).** Right paper, wrong pages in every system. The fact is on CLIP page 2, but none of the systems handed that page to the reader. All three refused, as intended due to the strict prompt.
- **Q1 (Attention, BLEU 28.4).** The visual pages were right. 28.4 is on pages 1 and 8, and the reader refused anyway. Text and hybrid answered it correctly. The reader had the answer in front of it and still refused.
- **Q15 (DPR encoders).** The visual reader swapped the roles of the two encoders with the right pages in hand. Text and hybrid got it right.
- **Q9 and Q12.** Reader slips in every system. Nobody gave the LoRA rank set {1, 2, 4, 8, 64} cleanly, and nobody said Mixtral uses 2 active experts per token.
- **Q2 (GPT-3, 175B).** Text answered correctly from a page that states 175B plainly. The hybrid had that support too but refused. For visual, only page 31 had "175B", inside the model's name, never as a parameter count, so that one was graded borderline.
- **Q17 (BERT pretraining tasks).** Text retrieval handed the reader a page where the tasks appear only as figure labels, "Mask LM" and "NSP". The reader expanded the full names from its own knowledge. That was graded borderline instead of correct.

The 7B 4-bit reader was the weak part. It refused questions it could answer, answered from knowledge the pages did not support, and missed details sitting in front of it.

## What I realized after finishing

Text search had an easy job here because I chose landmark papers whose answers I knew and could grade reliably, and those papers are born-digital with a clean text layer. TF-IDF gets near-perfect text for free from them, so this wasn't the hardest test for visual search. The baseline used that existing text layer, so an OCR pipeline on scanned pages remains untested here.

## Future work

- Run the other 10 questions from the original bank through all three systems.
- Test scanned documents, reports with messy tables and charts, and pages where text extraction breaks down.
- Add an OCR pipeline as a fourth baseline for that harder corpus.
- Score retrieval at page level as well as paper level.

## Running the demo

```
python download_docs.py
pip install -r requirements.txt
streamlit run app.py
```

`download_docs.py` fetches the 22 papers into `docs/`. The demo also needs the saved `search_results.csv`, `baseline_results.csv` and `answers.json` that are already in the repo.

The demo has two tabs:

- **Evaluated questions** replays the saved visual retrieval and answers for the 10 test questions, with the top-3 page images. It doesn't run ColPali live, since that needs a GPU.
- **Ask your own** runs the TF-IDF baseline live over all 672 pages for any question you type.

The demo doesn't include the three-system comparison. That's in `eval_v2/`.

![Evaluated questions tab](demo_evaluated.png)

![Ask your own tab](demo_ask.png)

## Limits

- Only 10 questions and 30 graded answers. Treat this as a seed evaluation, not a benchmark.
- The answers weren't graded blind to which system produced them.
- Retrieval is scored at paper level. I didn't score it at page level. Finding the right paper does not guarantee the reader got the page with the fact.
- The papers are born-digital with clean extracted text. That favours TF-IDF. This baseline uses the PDF text layer, not OCR, so it does not test an OCR pipeline on scanned pages. Scanned or visually messy documents would be a harder test of visual search.
- The reader ran in 4-bit on a free Colab T4. A bigger reader would change the answer tally, but not the retrieval numbers.
- The search index (`full_library_index.zip`, about 103 MB) isn't in the repo because it's over GitHub's 100 MB file limit. To rebuild it, rerun the block 2 notebook on a Colab T4. It takes about an hour.
- byaldi sits on top of colpali-engine, which its makers deprecated in 2026 in favour of Sentence Transformers for new projects. It still runs for this, but I'd start with Sentence Transformers today.

## What broke along the way

Setup took more fixing than the modelling did. An SSL certificate error when downloading the papers, then Poppler refusing to install until I updated the package list. A torchao version clash that stopped the model from loading until I removed it. Windows Smart App Control blocking PyMuPDF and scikit-learn until I switched it off.

## Files

- `block1_first_search.ipynb`, `block2_index_full_library.ipynb`, `block3_search_full_library.ipynb`, `block4_answers_with_citations.ipynb`: the Colab notebooks, in order.
- `block5_text_baseline.py`, `block6_eval.py`: the text baseline and the original evaluation.
- `search_results.csv` / `.json`, `baseline_results.csv` / `.json`, `answers.csv` / `.json`, `doc_id_map.json`, `eval_summary.md`: the original results and summary. Its old hybrid number is superseded by `eval_v2/eval_summary_v2.md`.
- `eval_v2/`: the three-system evaluation: full TF-IDF rankings, visual top-50 rankings, hybrid RRF, reader scripts and answers for text and hybrid, the pinned grading rubric (`expected_answers.md`), grades for all 30 answers, and `eval_summary_v2.md`.
- `app.py`, `.streamlit/config.toml`, `requirements.txt`, `demo_evaluated.png`, `demo_ask.png`: the demo.
- `download_docs.py`: downloads the 22 papers.