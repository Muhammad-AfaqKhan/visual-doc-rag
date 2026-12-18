# Step 7 of the three-system eval - unified scoring
# Reads the committed results and grades, checks the paper-level hit rates
# and answer tallies against the expected numbers, and writes
# eval_v2/eval_summary_v2.md. Paths are relative to this script's folder.
#
# Run:  python eval_v2/eval_all.py

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

DIR = Path(__file__).resolve().parent
REPO = DIR.parent

INPUTS = {
    "visual": REPO / "search_results.csv",
    "text": DIR / "text_rankings_full.csv",
    "hybrid": DIR / "hybrid_results.csv",
}
GRADES_CSV = DIR / "grades_v2.csv"
OUT_MD = DIR / "eval_summary_v2.md"

TOP_K = 5
N_QUESTIONS = 10
SYSTEMS = ("visual", "text", "hybrid")
VERDICTS = ("correct", "partial", "correct refusal", "false refusal",
            "wrong", "borderline")

# home paper per question, same mapping as block6_eval.py / hybrid_rrf.py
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

# what the data must show; a mismatch stops the run, nothing is tuned
EXPECTED_HITS = {"visual": {1: 9, 3: 9, 5: 9},
                 "text": {1: 6, 3: 9, 5: 9},
                 "hybrid": {1: 7, 3: 9, 5: 9}}
EXPECTED_CORRECT = {"visual": 3, "text": 4, "hybrid": 5}


def load_retrieval(system, path):
    # -> q_id -> rows (rank 1..5), after asserting ranks are exactly 1-5
    by_q = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["rank"]) <= TOP_K:
                by_q[r["q_id"]].append(r)
    assert len(by_q) == N_QUESTIONS, (
        f"{path.name}: expected {N_QUESTIONS} questions, got {len(by_q)}")
    for q in by_q:
        by_q[q].sort(key=lambda r: int(r["rank"]))
        ranks = [int(r["rank"]) for r in by_q[q]]
        assert ranks == list(range(1, TOP_K + 1)), (
            f"{path.name}: {q}: ranks after slicing are {ranks}, "
            f"expected 1-{TOP_K}")
    assert set(by_q) == set(EXPECTED), (
        f"{path.name}: question ids differ from the expected set")
    return by_q


def load_grades():
    # -> system -> [(q_id, verdict, reason)]
    by_system = defaultdict(list)
    with open(GRADES_CSV, newline="") as f:
        for r in csv.DictReader(f):
            assert r["verdict"] in VERDICTS, (
                f"{r['system']} {r['q_id']}: unknown verdict {r['verdict']!r}")
            by_system[r["system"]].append((r["q_id"], r["verdict"], r["reason"]))
    assert set(by_system) == set(SYSTEMS), (
        f"grades systems: {sorted(by_system)}")
    for system in SYSTEMS:
        assert len(by_system[system]) == N_QUESTIONS, (
            f"{system}: expected {N_QUESTIONS} grades, got {len(by_system[system])}")
    return by_system


def main():
    retrieval = {s: load_retrieval(s, p) for s, p in INPUTS.items()}
    grades = load_grades()

    q_order = [r["q_id"] for r in csv.DictReader(open(INPUTS["visual"]))]
    q_order = list(dict.fromkeys(q_order))
    assert all(set(retrieval[s]) == set(q_order) for s in SYSTEMS), (
        "the three systems do not cover the same questions")
    assert all({g[0] for g in grades[s]} == set(q_order) for s in SYSTEMS), (
        "the grades do not cover the same questions")

    hits = {s: {k: [q for q in q_order
                    if EXPECTED[q] in [r["file"] for r in retrieval[s][q][:k]]]
                for k in (1, 3, 5)}
            for s in SYSTEMS}
    for s in SYSTEMS:
        for k, n in EXPECTED_HITS[s].items():
            assert len(hits[s][k]) == n, (
                f"{s} hit@{k}: expected {n}/10, got {len(hits[s][k])}/10 "
                f"(missed: {[q for q in q_order if q not in hits[s][k]]})")

    tally = {s: Counter(g[1] for g in grades[s]) for s in SYSTEMS}
    for s in SYSTEMS:
        assert tally[s]["correct"] == EXPECTED_CORRECT[s], (
            f"{s}: expected {EXPECTED_CORRECT[s]} correct answers, "
            f"got {tally[s]['correct']} ({dict(tally[s])})")

    verdict_of = {s: {q: v for q, v, _ in grades[s]} for s in SYSTEMS}
    reason_of = {s: {q: r for q, _, r in grades[s]} for s in SYSTEMS}
    all_correct = [q for q in q_order
                   if all(verdict_of[s][q] == "correct" for s in SYSTEMS)]
    all_wrong = [q for q in q_order if all(
        verdict_of[s][q] in ("wrong", "partial", "false refusal") for s in SYSTEMS)]

    lines = []
    lines.append("# Three-system eval (visual, text, hybrid)")
    lines.append("")
    lines.append("22 papers, 672 pages, 10 questions, 30 graded answers "
                 "(10 per system). This is a seed pilot on 10 questions, "
                 "not a benchmark.")
    lines.append("")

    lines.append("## Retrieval - paper-level hit@k")
    lines.append("")
    lines.append("| System | hit@1 | hit@3 | hit@5 | Missed at k=5 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for s in SYSTEMS:
        missed = [q for q in q_order if q not in hits[s][5]]
        lines.append(f"| {s} | {len(hits[s][1])}/10 | {len(hits[s][3])}/10 | "
                     f"{len(hits[s][5])}/10 | {', '.join(missed) or 'none'} |")
    lines.append("")
    lines.append("Visual and hybrid rank 50 pages deep in the live runs; text "
                 "ranks all 672. Only the top 5 is scored here.")
    lines.append("")

    lines.append("## Answer verdicts")
    lines.append("")
    lines.append("| Verdict | " + " | ".join(SYSTEMS) + " |")
    lines.append("| --- |" + " --- |" * len(SYSTEMS))
    for v in VERDICTS:
        lines.append(f"| {v} | " + " | ".join(str(tally[s][v]) for s in SYSTEMS) + " |")
    lines.append("")

    lines.append("## Per-question verdicts")
    lines.append("")
    lines.append("| Q | " + " | ".join(SYSTEMS) + " |")
    lines.append("| --- |" + " --- |" * len(SYSTEMS))
    for q in q_order:
        lines.append(f"| {q} | " + " | ".join(verdict_of[s][q] for s in SYSTEMS) + " |")
    lines.append("")

    lines.append("## Findings")
    lines.append("")
    lines.append(f"- Visual search is the sharpest at top-1 "
                 f"({len(hits['visual'][1])}/10 vs text {len(hits['text'][1])}/10 "
                 f"and hybrid {len(hits['hybrid'][1])}/10).")
    lines.append("- The live hybrid (deep RRF, top-50 of each list) scored "
                 "7/9/9 and buried Q14, below the old simulated hybrid "
                 "(7/10/10) that fused top-5 lists only. The two are not "
                 "the same measurement.")
    lines.append("- The reader is the bottleneck: retrieval finds the paper "
                 "9/10 at k=5, but no system answers all 10 correctly.")
    shared_bad = [q for q in q_order if all(
        verdict_of[s][q] in ("wrong", "partial") for s in SYSTEMS)]
    lines.append(f"- Fails in every system: {', '.join(shared_bad) or 'none'}.")
    lines.append("")

    OUT_MD.write_text("\n".join(lines))
    print(f"all acceptance checks passed")
    print(f"saved {OUT_MD.relative_to(REPO)}")
    print(f"  fully correct in all systems: {all_correct}")
    print(f"  never clean in any system:    {all_wrong}")


if __name__ == "__main__":
    main()
