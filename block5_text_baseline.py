# Block 5 - text baseline (runs locally in D:\visual-doc-rag)
# Same 10 questions as Block 3, but retrieval = TF-IDF over extracted page text.
# Output: baseline_results.csv / .json with the same columns as search_results.csv.
# Born-digital papers, so the text is the PDF text layer PyMuPDF extracts per page.
#
# Run once first:  uv pip install pymupdf scikit-learn
# Run:              python block5_text_baseline.py

import csv
import json
from pathlib import Path

import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

QUESTIONS = [
    ("Q1", "What BLEU score did the Transformer achieve on WMT 2014 English-to-German?"),
    ("Q2", "How many parameters does GPT-3 have?"),
    ("Q6", "How many parameters does LLaMA's largest model have, and on how many tokens was it trained?"),
    ("Q9", "What range of LoRA ranks did the LoRA paper test, and what did it find?"),
    ("Q12", "Mixtral 8x7B: how many experts per layer, how many active per token, and how many total vs active parameters?"),
    ("Q13", "How many image-text pairs was CLIP trained on?"),
    ("Q14", "How many subjects does the MMLU benchmark cover?"),
    ("Q15", "What does DPR stand for, and what are its two encoders?"),
    ("Q17", "What are BERT's two pretraining tasks?"),
    ("Q20", 'What did "Lost in the Middle" find about document position?'),
]

# home paper per question (from the eval bank) for the instant hit-rate read
EXPECTED = {
    "Q1": "1706-03762_attention-is-all-you-need.pdf",
    "Q2": "2005-14165_gpt3.pdf",
    "Q6": "2302-13971_llama.pdf",
    "Q9": "2106-09685_lora.pdf",
    "Q12": "2401-04088_mixtral.pdf",
    "Q13": "2103-00020_clip.pdf",
    "Q14": "2009-03300_mmlu.pdf",
    "Q15": "2004-04906_dpr.pdf",
    "Q17": "1810-04805_bert.pdf",
    "Q20": "2307-03172_lost-in-the-middle.pdf",
}

DOCS_DIR = Path("docs")
K = 5


def make_vectorizer():
    # shared with eval_v2/text_rankings_full.py so both rank the same way
    return TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b",  # keep short tokens/numbers (175B, 28, Q9...)
        sublinear_tf=True,
        stop_words="english",
    )


def main():
    pdfs = sorted(DOCS_DIR.glob("*.pdf"))
    print(f"{len(pdfs)} PDFs")

    page_refs = []   # (doc_id, file, page)
    page_texts = []
    for doc_id, pdf in enumerate(pdfs):
        doc = fitz.open(pdf)
        for i, page in enumerate(doc):
            page_refs.append((doc_id, pdf.name, i + 1))
            page_texts.append(page.get_text())
    print(f"{len(page_texts)} pages")

    vectorizer = make_vectorizer()
    matrix = vectorizer.fit_transform(page_texts)
    print(f"TF-IDF matrix: {matrix.shape[0]} pages x {matrix.shape[1]} terms")

    rows = []
    for qid, question in QUESTIONS:
        q_vec = vectorizer.transform([question])
        scores = cosine_similarity(q_vec, matrix)[0]
        top = scores.argsort()[::-1][:K]
        print(f"\n{qid}: {question}")
        for rank, pi in enumerate(top, start=1):
            doc_id, file, page = page_refs[pi]
            score = round(float(scores[pi]), 4)
            print(f"  #{rank}  {file}  page {page}  score {score}")
            rows.append({
                "q_id": qid, "question": question, "rank": rank,
                "doc_id": doc_id, "file": file, "page": page, "score": score,
            })

    with open("baseline_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["q_id", "question", "rank", "doc_id", "file", "page", "score"])
        writer.writeheader()
        writer.writerows(rows)
    with open("baseline_results.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("\nsaved baseline_results.csv and baseline_results.json")

    from collections import defaultdict
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["q_id"]].append(r)
    for k in (1, 3, 5):
        hits = sum(1 for qid, exp in EXPECTED.items()
                   if exp in [r["file"] for r in by_q[qid][:k]])
        print(f"baseline paper-level hit@{k}: {hits}/10")


if __name__ == "__main__":
    main()
