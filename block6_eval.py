# Block 6 - eval table (runs locally in D:\visual-doc-rag)
# Needs in this folder: search_results.csv (visual), baseline_results.csv (text),
# answers.json (Block 4). Prints the comparison tables + hybrid simulation +
# draft answer verdicts. No installs beyond Block 5's (pypdf used in Part B).

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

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

# answer-fact needles for the page-presence finder (Part B)
NEEDLES = {
    "Q1": r"28\.4",
    "Q2": r"175B|175 billion",
    "Q6": r"65B",
    "Q13": r"400 million",
    "Q14": r"57 subjects",
    "Q15": r"Dense Passage Retriever",
}


def load_rows(path):
    rows = list(csv.DictReader(open(path)))
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["q_id"]].append(r)
    for q in by_q:
        by_q[q].sort(key=lambda r: int(r["rank"]))
    return by_q


def hit_table(name, by_q):
    print(f"\n{name} - paper-level hits")
    for k in (1, 3, 5):
        hits = [q for q, exp in EXPECTED.items()
                if any(r["file"] == exp for r in by_q.get(q, [])[:k])]
        print(f"  hit@{k}: {len(hits)}/10   missed: "
              f"{[q for q in EXPECTED if q not in hits]}")


def rrf_hybrid(visual, text, c=60):
    """Fuse both systems' ranked (file, page) lists with reciprocal rank fusion."""
    fused = {}
    for by_q in (visual, text):
        for qid, rows in by_q.items():
            for r in rows:
                key = (qid, r["file"], str(r["page"]))
                fused[key] = fused.get(key, 0.0) + 1.0 / (c + int(r["rank"]))
    by_q = defaultdict(list)
    for (qid, file, page), score in fused.items():
        by_q[qid].append({"file": file, "page": page, "score": score})
    for q in by_q:
        by_q[q].sort(key=lambda r: -r["score"])
    return by_q


def main():
    visual = load_rows("search_results.csv")
    text = load_rows("baseline_results.csv")

    print("=== PART A: retrieval comparison (10 seed questions) ===")
    hit_table("VISUAL (byaldi/ColPali)", visual)
    hit_table("TEXT (TF-IDF baseline)", text)
    hit_table("HYBRID (RRF fusion of the two lists, simulated)", rrf_hybrid(visual, text))

    print("\n=== PART B: where does each fact actually live? ===")
    try:
        import fitz
        for qid, pattern in NEEDLES.items():
            pdf = Path("docs") / EXPECTED[qid]
            doc = fitz.open(pdf)
            pages = [i + 1 for i, page in enumerate(doc)
                     if re.search(pattern, page.get_text())]
            print(f"  {qid}: /{pattern}/ found on pages {pages} of {pdf.name}")
    except ImportError:
        print("  PyMuPDF not installed - skip (run Block 5's install first)")

    print("\n=== PART C: Block 4 answers (draft verdicts, confirm in Block 6) ===")
    verdicts = {
        "Q1": "WRONG - false refusal (fact was on given pages) [reader]",
        "Q2": "BORDERLINE - '175B' on p31 only as model name, not as fact [retrieval/reader]",
        "Q6": "CORRECT - 65B, 1.4T tokens",
        "Q9": "PARTIAL - finding right, rank range wrong [reader]",
        "Q12": "PARTIAL - missed '2 experts active per token' [reader]",
        "Q13": "CORRECT REFUSAL - fact (p2) never retrieved [retrieval page-miss]",
        "Q14": "CORRECT REFUSAL - wrong papers retrieved [retrieval paper-miss]",
        "Q15": "PARTIAL - name right, encoder roles swapped [reader]",
        "Q17": "CORRECT - MLM + NSP",
        "Q20": "CORRECT (core) - middle position hurts",
    }
    answers = {a["q_id"]: a for a in json.load(open("answers.json"))}
    for qid in sorted(verdicts, key=lambda q: int(q[1:])):
        refused = "NOT IN THESE PAGES" in answers[qid]["answer"]
        print(f"  {qid}: {verdicts[qid]}   (refused: {refused})")


if __name__ == "__main__":
    main()
