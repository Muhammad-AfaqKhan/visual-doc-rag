# Step 1 of the three-system eval - TF-IDF full rankings (local CPU)
# Same 10 questions and the same vectorizer as block5_text_baseline.py,
# but saves the ranking of ALL 672 pages per question, not just the top 5.
# Output: eval_v2/text_rankings_full.csv (10 questions x 672 pages = 6720 rows)
#
# Acceptance: the top 5 per question must match baseline_results.csv exactly
# (q_id, rank, doc_id, file, page, score rounded to 4 dp). Any mismatch stops.
#
# Run from the repo root:  python eval_v2/text_rankings_full.py

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
from sklearn.metrics.pairwise import cosine_similarity

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from block5_text_baseline import QUESTIONS, make_vectorizer  # noqa: E402

DOCS_DIR = REPO / "docs"
OUT_CSV = REPO / "eval_v2" / "text_rankings_full.csv"
BASELINE_CSV = REPO / "baseline_results.csv"

EXPECTED_PDFS = 22
EXPECTED_PAGES = 672
K = 5


def load_pages():
    pdfs = sorted(DOCS_DIR.glob("*.pdf"))
    assert len(pdfs) == EXPECTED_PDFS, f"expected {EXPECTED_PDFS} PDFs, found {len(pdfs)}"
    page_refs = []   # (doc_id, file, page)
    page_texts = []
    for doc_id, pdf in enumerate(pdfs):
        doc = fitz.open(pdf)
        for i, page in enumerate(doc):
            page_refs.append((doc_id, pdf.name, i + 1))
            page_texts.append(page.get_text())
    assert len(page_texts) == EXPECTED_PAGES, (
        f"expected {EXPECTED_PAGES} pages, found {len(page_texts)}")
    return page_refs, page_texts


def rank_question(question, vectorizer, matrix, page_refs):
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    order = sorted(range(len(scores)),
                   key=lambda i: (-scores[i], page_refs[i][1], page_refs[i][2]))
    return [(page_refs[i], float(scores[i])) for i in order]


def check_against_baseline(rows):
    # compare top-5 rows field by field with baseline_results.csv
    ours = {(r["q_id"], r["rank"]): r for r in rows if r["rank"] <= K}
    with open(BASELINE_CSV, newline="") as f:
        theirs = {(r["q_id"], int(r["rank"])): r for r in csv.DictReader(f)}

    mismatches = []
    for key in sorted(set(ours) | set(theirs)):
        a, b = ours.get(key), theirs.get(key)
        if a is None or b is None:
            mismatches.append(f"{key}: missing in "
                              f"{'text_rankings_full' if a is None else 'baseline'}")
            continue
        for field in ("q_id", "rank", "doc_id", "file", "page"):
            if str(a[field]) != str(b[field]):
                mismatches.append(f"{key}: {field} ours={a[field]!r} baseline={b[field]!r}")
        ra, rb = round(a["score"], 4), round(float(b["score"]), 4)
        if ra != rb:
            mismatches.append(f"{key}: score ours={ra} baseline={rb} "
                              f"(full {a['score']!r} vs {b['score']})")
    return len(ours), mismatches


def main():
    page_refs, page_texts = load_pages()
    print(f"{EXPECTED_PDFS} PDFs, {len(page_texts)} pages")

    vectorizer = make_vectorizer()
    matrix = vectorizer.fit_transform(page_texts)
    print(f"TF-IDF matrix: {matrix.shape[0]} pages x {matrix.shape[1]} terms")

    rows = []
    for qid, question in QUESTIONS:
        for rank, ((doc_id, file, page), score) in enumerate(
                rank_question(question, vectorizer, matrix, page_refs), start=1):
            rows.append({
                "q_id": qid, "question": question, "rank": rank,
                "doc_id": doc_id, "file": file, "page": page,
                "score": score,  # full precision; the csv writer writes the full float
            })

    expected_rows = len(QUESTIONS) * EXPECTED_PAGES
    assert len(rows) == expected_rows, (
        f"expected {expected_rows} rows, got {len(rows)}")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["q_id", "question", "rank", "doc_id", "file", "page", "score"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {OUT_CSV.relative_to(REPO)} ({len(rows)} rows)")

    n_checked, mismatches = check_against_baseline(rows)
    if mismatches:
        print(f"\nACCEPTANCE FAILED - {len(mismatches)} mismatch(es) "
              f"against baseline_results.csv:")
        for m in mismatches:
            print(f"  {m}")
        sys.exit(1)
    print(f"\nACCEPTANCE PASSED - top {K} for all {n_checked // K} questions "
          f"match baseline_results.csv exactly "
          f"({n_checked} rows: q_id, rank, doc_id, file, page, score@4dp)")


if __name__ == "__main__":
    main()
