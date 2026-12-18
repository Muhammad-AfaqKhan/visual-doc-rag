# Step 4 of the three-system eval - render reader pages (runs locally)
# Takes the top-3 pages per question for two systems:
#   text:   eval_v2/text_rankings_full.csv ranks 1-3
#   hybrid: eval_v2/hybrid_results.csv      ranks 1-3
# (60 slots; the visual answers already exist and are not re-run)
# and renders each unique (file, page) once from docs/<file> at dpi=130,
# with the same render call as Block 4. PDF text is never printed.
#
# Outputs: eval_v2/pages/*.png, eval_v2/manifest.csv, eval_v2/pages.zip
# Run:     python eval_v2/render_pages.py

import csv
import sys
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

DIR = Path(__file__).resolve().parent
REPO = DIR.parent
DOCS_DIR = REPO / "docs"
PAGES_DIR = DIR / "pages"
MANIFEST = DIR / "manifest.csv"
ZIP_PATH = DIR / "pages.zip"

INPUTS = [("text", DIR / "text_rankings_full.csv"),
          ("hybrid", DIR / "hybrid_results.csv")]
TOP_PAGES = 3
DPI = 130
N_QUESTIONS = 10
MANIFEST_FIELDS = ["system", "q_id", "question", "rank", "file", "page",
                   "image_filename"]


def load_top3(system, path):
    # -> question order, question text per q, top-3 rows by q
    order, questions, by_q = [], {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            qid = r["q_id"]
            if qid not in questions:
                order.append(qid)
                questions[qid] = r["question"]
                by_q[qid] = []
            elif questions[qid] != r["question"]:
                sys.exit(f"error: {path.name}: {qid} has two different question texts")
            if int(r["rank"]) <= TOP_PAGES:
                by_q[qid].append(r)
    for q in by_q:
        by_q[q].sort(key=lambda r: int(r["rank"]))
        ranks = [int(r["rank"]) for r in by_q[q]]
        assert ranks == list(range(1, TOP_PAGES + 1)), (
            f"{path.name}: {q}: expected ranks 1-{TOP_PAGES}, got {ranks}")
    assert len(order) == N_QUESTIONS, (
        f"{path.name}: expected {N_QUESTIONS} questions, got {len(order)}")
    return order, questions, by_q


def check_same_questions(text_order, text_q, hybrid_order, hybrid_q):
    if text_order != hybrid_order:
        sys.exit(f"error: question order differs:\n"
                 f"  text:   {text_order}\n  hybrid: {hybrid_order}")
    for q in text_order:
        if text_q[q] != hybrid_q[q]:
            sys.exit(f"error: {q}: question text differs:\n"
                     f"  text:   {text_q[q]!r}\n  hybrid: {hybrid_q[q]!r}")


def clear_stale_pngs():
    # script-owned output only: pages/ holds nothing but these PNGs
    if not PAGES_DIR.exists():
        return 0
    stale = sorted(PAGES_DIR.glob("*.png"))
    for p in stale:
        p.unlink()
    return len(stale)


def render_page(doc, page_num, dpi=DPI):
    # same call as Block 4's render_page; page numbers are 1-based
    pix = doc[page_num - 1].get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def main():
    text_order, text_q, text = load_top3(*INPUTS[0])
    hybrid_order, hybrid_q, hybrid = load_top3(*INPUTS[1])
    check_same_questions(text_order, text_q, hybrid_order, hybrid_q)
    print(f"{len(text_order)} questions, both systems match")

    removed = clear_stale_pngs()
    print(f"cleared {removed} stale PNG(s) from {PAGES_DIR}")
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    # open every PDF once: page count check first, then render on demand
    docs = {}
    manifest = []
    for system, order, questions, by_q in (
            ("text", text_order, text_q, text),
            ("hybrid", hybrid_order, hybrid_q, hybrid)):
        for q in order:
            for r in by_q[q]:
                pdf = DOCS_DIR / r["file"]
                page = int(r["page"])
                if pdf.name not in docs:
                    doc = fitz.open(pdf)
                    docs[pdf.name] = doc
                doc = docs[pdf.name]
                assert 1 <= page <= doc.page_count, (
                    f"{system} {q}: page {page} outside {pdf.name} "
                    f"(1-{doc.page_count})")
                name = f"{pdf.stem}_p{page:03d}.png"
                image_path = PAGES_DIR / name
                if not image_path.exists():
                    render_page(doc, page).save(image_path)
                manifest.append({
                    "system": system, "q_id": q, "question": questions[q],
                    "rank": r["rank"], "file": r["file"], "page": page,
                    "image_filename": name,
                })
    for doc in docs.values():
        doc.close()

    assert len(manifest) == N_QUESTIONS * TOP_PAGES * 2, (
        f"expected 60 manifest rows, got {len(manifest)}")

    # every image exists and is a readable PNG; no orphans in pages/
    for row in manifest:
        p = PAGES_DIR / row["image_filename"]
        assert p.exists(), f"missing image {p.name}"
        with open(p, "rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n", f"{p.name} is not a PNG"
        with Image.open(p) as im:
            im.verify()
    orphans = {p.name for p in PAGES_DIR.glob("*.png")} - \
        {r["image_filename"] for r in manifest}
    assert not orphans, f"orphan images: {sorted(orphans)}"

    with open(MANIFEST, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest)

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(MANIFEST, "manifest.csv")
        for name in sorted({r["image_filename"] for r in manifest}):
            z.write(PAGES_DIR / name, f"pages/{name}")

    unique = len({r["image_filename"] for r in manifest})
    print(f"{len(manifest)} manifest rows, {unique} unique images "
          f"({len(docs)} PDFs)")
    print(f"saved {MANIFEST.relative_to(REPO)}, "
          f"{PAGES_DIR.relative_to(REPO)}/ and {ZIP_PATH.relative_to(REPO)}")


if __name__ == "__main__":
    main()
