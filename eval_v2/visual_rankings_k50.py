# Step 2 of the three-system eval - visual rankings at k=50
# Runs in Colab on a T4 GPU, not locally:
#   1. choose a T4 runtime (Runtime > Change runtime type > T4 GPU)
#   2. !pip install -q byaldi
#   3. !pip uninstall -y torchao
#   4. upload full_library_index.zip and search_results.csv next to this script
#   5. python visual_rankings_k50.py
#
# Loads the saved Block 2 index exactly as Block 3 did, searches the same 10
# questions at k=50, and saves the top 50 pages per question with full-precision
# scores to visual_rankings_k50.csv (next to this script).
#
# Acceptance: the top 5 per question must match search_results.csv exactly on
# q_id, rank, doc_id, file, page and score rounded to 2 dp. Any mismatch,
# including a tie-order difference, is printed and exits non-zero.

import csv
import sys
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_CSV = SCRIPT_DIR / "visual_rankings_k50.csv"
INDEX_DIR = Path(".byaldi/full_library")  # where from_index("full_library") looks
K = 50
EXPECTED_DOCS = 22
TOP_ROWS = 5


def find_input(name):
    # current directory first, then next to the script, then its parent folder
    for folder in (Path.cwd(), SCRIPT_DIR, SCRIPT_DIR.parent):
        path = folder / name
        if path.exists():
            return path
    sys.exit(f"error: {name} not found in {Path.cwd()}, {SCRIPT_DIR} "
             f"or {SCRIPT_DIR.parent} - upload it and run again")


def print_version(package):
    # run record only - never fail the run because a lookup failed
    try:
        from importlib.metadata import version
        print(f"{package} {version(package)}")
    except Exception:
        print(f"{package} version unknown")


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


def load_reference(path):
    # the saved Block 3 output: q_id/question pairs (in file order) + top-5 rows
    pairs, top = [], {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            pair = (r["q_id"], r["question"])
            if pair not in pairs:
                pairs.append(pair)
            rank = int(r["rank"])
            if rank <= TOP_ROWS:
                top[(r["q_id"], rank)] = r
    return pairs, top


def check_against_reference(rows, top):
    mismatches = []
    ours = {(r["q_id"], r["rank"]): r for r in rows if r["rank"] <= TOP_ROWS}
    for key in sorted(set(ours) | set(top)):
        a, b = ours.get(key), top.get(key)
        if a is None or b is None:
            mismatches.append(f"{key}: missing in "
                              f"{'visual_rankings_k50' if a is None else 'search_results'}")
            continue
        for field in ("q_id", "rank", "doc_id", "file", "page"):
            if str(a[field]) != str(b[field]):
                mismatches.append(
                    f"{key}: {field} ours={a[field]!r} search_results={b[field]!r}")
        ra, rb = round(a["score"], 2), round(float(b["score"]), 2)
        if ra != rb:
            mismatches.append(f"{key}: score ours={ra} search_results={rb} "
                              f"(full {a['score']!r} vs {b['score']})")
    return len(ours), mismatches


def main():
    print_version("byaldi")
    print_version("torch")

    zip_path = find_input("full_library_index.zip")
    ref_path = find_input("search_results.csv")

    if not INDEX_DIR.exists():
        print(f"unpacking {zip_path}")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(".")
    if not INDEX_DIR.exists():
        sys.exit(f"error: {INDEX_DIR} still missing after unpacking {zip_path} "
                 f"- the zip should contain .byaldi/full_library/")
    print("index folder exists:", INDEX_DIR.exists())

    from byaldi import RAGMultiModalModel

    rag = RAGMultiModalModel.from_index("full_library")
    print("index loaded")

    mapping = rag.get_doc_ids_to_file_names()
    assert len(mapping) == EXPECTED_DOCS, (
        f"expected {EXPECTED_DOCS} docs in the index, got {len(mapping)}")
    print(f"{len(mapping)} docs")

    pairs, reference_top = load_reference(ref_path)
    if pairs != QUESTIONS:
        print("\nQUESTIONS do not match search_results.csv:")
        print(f"  script:         {QUESTIONS}")
        print(f"  search_results: {pairs}")
        sys.exit(1)
    print(f"{len(QUESTIONS)} questions match search_results.csv")

    rows = []
    for qid, q in QUESTIONS:
        print(f"\n{qid}: {q}")
        results = rag.search(q, k=K)
        assert len(results) == K, (
            f"{qid}: expected {K} hits, got {len(results)}")
        seen = set()
        for rank, r in enumerate(results, start=1):
            d = r.dict()
            meta = d["metadata"] or {}
            file = meta.get("file") or Path(mapping[d["doc_id"]]).name
            page = d["page_num"]
            assert (file, page) not in seen, (
                f"{qid}: duplicate page {file} p.{page} at rank {rank}")
            seen.add((file, page))
            rows.append({
                "q_id": qid, "question": q, "rank": rank,
                "doc_id": d["doc_id"], "file": file, "page": page,
                "score": float(d["score"]),  # full precision, numeric
            })

    expected_rows = len(QUESTIONS) * K
    assert len(rows) == expected_rows, (
        f"expected {expected_rows} rows, got {len(rows)}")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["q_id", "question", "rank", "doc_id", "file", "page", "score"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {OUT_CSV} ({len(rows)} rows)")

    n_checked, mismatches = check_against_reference(rows, reference_top)
    if mismatches:
        print(f"\nACCEPTANCE FAILED - {len(mismatches)} mismatch(es) "
              f"against search_results.csv:")
        for m in mismatches:
            print(f"  {m}")
        sys.exit(1)
    print(f"\nACCEPTANCE PASSED - top {TOP_ROWS} for all "
          f"{n_checked // TOP_ROWS} questions match search_results.csv "
          f"({n_checked} rows: q_id, rank, doc_id, file, page, score@2dp)")


if __name__ == "__main__":
    main()
