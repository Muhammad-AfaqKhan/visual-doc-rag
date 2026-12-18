# Step 5 of the three-system eval - run the reader for text + hybrid in Colab
#
# Colab setup (T4 GPU runtime):
#   1. Runtime > Change runtime type > T4 GPU
#   2. !pip install -q -U transformers accelerate bitsandbytes qwen-vl-utils pymupdf
#   3. Upload pages.zip, reader.py, prompt.txt, run_reader.py
#   4. !python run_reader.py
#
# The JSONL lives on the local Colab disk, so outputs must be downloaded
# before the session ends (a reconnect keeps the disk, a new runtime drops it).
#
# Runs text then hybrid sequentially in one session (20 answers), images in
# rank order. Each answer is appended to the JSONL immediately, so a
# re-run skips answered (system, q_id) pairs.
# When all 20 are answered it writes answers_baseline.json and answers_hybrid.json
# (same schema as answers.json) next to the raw JSONL, for download.

import csv
import json
import os
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RUNS_JSONL = SCRIPT_DIR / "reader_runs.jsonl"

SYSTEMS = ("text", "hybrid")
TOP_PAGES = 3
N_QUESTIONS = 10
N_PAIRS = N_QUESTIONS * len(SYSTEMS)
PACKAGES = ("transformers", "torch", "bitsandbytes", "accelerate",
            "qwen-vl-utils", "pillow")


def find_input(name):
    # current directory first, then next to the script
    for folder in (Path.cwd(), SCRIPT_DIR):
        path = folder / name
        if path.exists():
            return path
    sys.exit(f"error: {name} not found in {Path.cwd()} or {SCRIPT_DIR} "
             f"- upload it and run again")


def package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except Exception:
            out[name] = "unknown"
    return out


def load_manifest():
    # unzip pages.zip here, then validate everything before any model load
    zip_path = find_input("pages.zip")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(SCRIPT_DIR)
    manifest_path = SCRIPT_DIR / "manifest.csv"
    if not manifest_path.exists():
        sys.exit(f"error: manifest.csv missing from {zip_path}")

    rows = list(csv.DictReader(open(manifest_path, newline="")))
    assert len(rows) == N_QUESTIONS * TOP_PAGES * len(SYSTEMS), (
        f"expected 60 manifest rows, got {len(rows)}")

    slots = {}  # system -> q_id (in manifest order) -> [(row, image_path)]
    for r in rows:
        r["rank"], r["page"] = int(r["rank"]), int(r["page"])
        image = SCRIPT_DIR / "pages" / r["image_filename"]
        assert image.exists(), f"missing image {image}"
        slots.setdefault(r["system"], {}).setdefault(r["q_id"], []).append(
            (r, image))

    assert set(slots) == set(SYSTEMS), f"systems in manifest: {sorted(slots)}"
    q_order = list(slots[SYSTEMS[0]])
    assert len(q_order) == N_QUESTIONS, (
        f"expected {N_QUESTIONS} questions, got {len(q_order)}")
    for system in SYSTEMS:
        assert list(slots[system]) == q_order, (
            f"{system}: question set or order differs")
        for qid, items in slots[system].items():
            items.sort(key=lambda t: t[0]["rank"])
            assert [r["rank"] for r, _ in items] == list(range(1, TOP_PAGES + 1)), (
                f"{system} {qid}: ranks are not 1-{TOP_PAGES}")
            texts = {r["question"] for r, _ in items}
            assert len(texts) == 1, f"{system} {qid}: question text differs: {texts}"
    return slots, q_order


def load_done():
    # (system, q_id) pairs already persisted; a half-written last line is ignored
    done = {}
    if not RUNS_JSONL.exists():
        return done
    for line_no, line in enumerate(RUNS_JSONL.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            print(f"ignoring unreadable line {line_no} in {RUNS_JSONL.name}")
            continue
        key = (row["system"], row["q_id"])
        assert key not in done, f"duplicate {key} in {RUNS_JSONL.name}"
        done[key] = row
    return done


def append_row(row):
    # immediate, flushed write; fsync is best-effort (not supported everywhere)
    with open(RUNS_JSONL, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError as e:
            print(f"  (fsync skipped: {e})")


def postprocess(done, q_order):
    for system, out_name in (("text", "answers_baseline.json"),
                             ("hybrid", "answers_hybrid.json")):
        answers = [{"q_id": qid, "question": done[(system, qid)]["question"],
                    "answer": done[(system, qid)]["answer"],
                    "pages_given": done[(system, qid)]["pages_given"]}
                   for qid in q_order]
        with open(SCRIPT_DIR / out_name, "w") as f:
            json.dump(answers, f, indent=1)
        print(f"saved {SCRIPT_DIR / out_name}")
    print(f"raw log: {RUNS_JSONL}")


def main():
    slots, q_order = load_manifest()
    done = load_done()
    expected = {(system, qid) for system in SYSTEMS for qid in q_order}
    unexpected = sorted(set(done) - expected)
    assert not unexpected, (
        f"{RUNS_JSONL.name} has unexpected (system, q_id) pairs: {unexpected}")
    print(f"{len(done)}/{N_PAIRS} answers already saved")

    if len(done) < N_PAIRS:
        import reader  # model code only needed when there is work to do

        model, processor = reader.load_model()
        versions = package_versions()
        for system in SYSTEMS:
            for qid in q_order:
                if (system, qid) in done:
                    continue
                items = slots[system][qid]
                question = items[0][0]["question"]
                pages = [(r["file"], r["page"], image) for r, image in items]
                print(f"\n{system} {qid}: {question}")
                answer = reader.answer_question(model, processor, question, pages)
                print(answer)
                row = {
                    "system": system, "q_id": qid, "question": question,
                    "answer": answer,
                    "pages_given": "; ".join(f"{f} p.{p}" for f, p, _ in pages),
                    "prompt_sha256": reader.prompt_sha256(),
                    "model": reader.MODEL_ID,
                    "packages": versions,
                }
                append_row(row)
                done[(system, qid)] = row

    if len(done) == N_PAIRS:
        postprocess(done, q_order)
    else:
        print(f"{len(done)}/{N_PAIRS} done - re-run to continue")


if __name__ == "__main__":
    main()
