# Step 3 of the three-system eval - live hybrid RRF
# Fuses the two saved rankings with reciprocal rank fusion:
#   eval_v2/visual_rankings_k50.csv (visual top-50, ColPali)
#   eval_v2/text_rankings_full.csv  (text full ranking, TF-IDF; sliced to top-50)
# Equal depth, c = 60: rrf = sum of 1/(60 + rank) over the lists a page is in.
# Tie-break: best individual rank, then file, then page.
# Output: eval_v2/hybrid_results.csv, top 5 per question (50 rows).
#
# Paths are resolved from this script's folder, so any working directory works.
# Run:  python eval_v2/hybrid_rrf.py

import csv
import sys
from collections import defaultdict
from pathlib import Path

DIR = Path(__file__).resolve().parent
VISUAL_CSV = DIR / "visual_rankings_k50.csv"
TEXT_CSV = DIR / "text_rankings_full.csv"
OUT_CSV = DIR / "hybrid_results.csv"

C = 60
DEPTH = 50
TOP_ROWS = 5
VISUAL_RANKS = 50
TEXT_RANKS = 672

# home paper per question, same mapping as block6_eval.py / block5_text_baseline.py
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


def load(path, expected_ranks):
    # -> q order, question text per q, rows by q sorted by rank
    order, questions, by_q = [], {}, defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            qid = r["q_id"]
            if qid not in questions:
                order.append(qid)
                questions[qid] = r["question"]
            elif questions[qid] != r["question"]:
                sys.exit(f"error: {path.name}: {qid} has two different question texts")
            r["rank"] = int(r["rank"])
            r["page"] = int(r["page"])
            by_q[qid].append(r)
    for q in by_q:
        by_q[q].sort(key=lambda r: r["rank"])
        ranks = [r["rank"] for r in by_q[q]]
        assert ranks == list(range(1, expected_ranks + 1)), (
            f"{path.name}: {q}: ranks are not 1-{expected_ranks} "
            f"(got {len(ranks)} rows, min {min(ranks)}, max {max(ranks)})")
        keys = [(r["file"], r["page"]) for r in by_q[q]]
        assert len(set(keys)) == len(keys), (
            f"{path.name}: {q}: duplicate (file, page)")
    return order, questions, by_q


def check_agreement(v_order, v_q, text_order, t_q, visual, text):
    if v_order != text_order:
        sys.exit(f"error: question order differs: visual {v_order} vs text {text_order}")
    for q in v_order:
        if v_q[q] != t_q[q]:
            sys.exit(f"error: {q}: question text differs:\n"
                     f"  visual: {v_q[q]!r}\n  text:   {t_q[q]!r}")

    # every visual top-50 page must exist in the text ranking
    text_keys = {q: {(r["file"], r["page"]) for r in text[q]} for q in v_order}
    missing = [(q, r["file"], r["page"]) for q in v_order for r in visual[q]
               if (r["file"], r["page"]) not in text_keys[q]]
    if missing:
        sys.exit(f"error: {len(missing)} visual page(s) missing from the text "
                 f"ranking, e.g. {missing[:3]}")

    # doc_id for a given file must agree between the two systems
    seen = {}
    for q in v_order:
        for r in list(visual[q]) + list(text[q]):
            prev = seen.setdefault(r["file"], r["doc_id"])
            if prev != r["doc_id"]:
                sys.exit(f"error: {r['file']}: doc_id {r['doc_id']} in one system, "
                         f"{prev} in the other")


def fuse(q, v_rows, t_rows):
    v_top = {i: (r["file"], r["page"], r["doc_id"])
             for i, r in enumerate(v_rows[:DEPTH], start=1)}
    t_top = {i: (r["file"], r["page"], r["doc_id"])
             for i, r in enumerate(t_rows[:DEPTH], start=1)}

    pages = {}  # (file, page) -> dict of ranks and rrf
    for rank, (file, page, doc_id) in v_top.items():
        pages.setdefault((file, page), {"doc_id": doc_id, "visual": None,
                                       "text": None, "rrf": 0.0})
        pages[(file, page)]["visual"] = rank
        pages[(file, page)]["rrf"] += 1.0 / (C + rank)
    for rank, (file, page, doc_id) in t_top.items():
        pages.setdefault((file, page), {"doc_id": doc_id, "visual": None,
                                       "text": None, "rrf": 0.0})
        pages[(file, page)]["text"] = rank
        pages[(file, page)]["rrf"] += 1.0 / (C + rank)

    def best_rank(p):
        ranks = [r for r in (p["visual"], p["text"]) if r is not None]
        return min(ranks)

    ordered = sorted(pages.items(),
                     key=lambda kv: (-kv[1]["rrf"], best_rank(kv[1]),
                                     kv[0][0], kv[0][1]))
    return [(file, page, p) for (file, page), p in ordered]


def main():
    v_order, v_q, visual = load(VISUAL_CSV, VISUAL_RANKS)
    text_order, t_q, text = load(TEXT_CSV, TEXT_RANKS)
    check_agreement(v_order, v_q, text_order, t_q, visual, text)
    print(f"{len(v_order)} questions, both rankings checked")

    rows, hits = [], {}
    for qid in v_order:
        fused = fuse(qid, visual[qid], text[qid])
        hits[qid] = fused
        for rank, (file, page, p) in enumerate(fused[:TOP_ROWS], start=1):
            rows.append({
                "q_id": qid, "question": v_q[qid], "rank": rank,
                "doc_id": p["doc_id"], "file": file, "page": page,
                "rrf_score": p["rrf"],  # full precision
                "visual_rank": p["visual"] if p["visual"] is not None else "",
                "text_rank": p["text"] if p["text"] is not None else "",
            })

    assert len(rows) == len(v_order) * TOP_ROWS, f"expected 50 rows, got {len(rows)}"
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "q_id", "question", "rank", "doc_id", "file", "page",
            "rrf_score", "visual_rank", "text_rank"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {OUT_CSV} ({len(rows)} rows)")

    print("\nHYBRID (live RRF, c=60, depth=50) - paper-level hits")
    for k in (1, 3, 5):
        got = [q for q, exp in EXPECTED.items()
               if any(file == exp for file, _, _ in hits[q][:k])]
        missing = [q for q in EXPECTED if q not in got]
        print(f"  hit@{k}: {len(got)}/10   missed: {missing}")
    print("  (old simulated hybrid, visual top-5 + text top-5: 7/10/10)")


if __name__ == "__main__":
    main()
