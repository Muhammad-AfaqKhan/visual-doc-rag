# Visual Document RAG - demo
# Tab 1 replays the evaluated visual pipeline (ColPali search on a Colab T4,
# Qwen2.5-VL answers) from the saved result files - the numbers and answers are
# the real Block 3/4 outputs, page images are rendered live from the PDFs.
# Tab 2 runs the TF-IDF text baseline live for any question you type.
#
# Colours come from .streamlit/config.toml.
# Without that file Streamlit follows the OS dark theme and paints the tabs
# and input boxes near-black on this light page.

import csv
import json
from collections import defaultdict
from pathlib import Path

import pymupdf as fitz
import streamlit as st

st.set_page_config(page_title="Visual Document RAG", layout="wide")

# "reading room" styling: warm paper ground, ink text, a serif for headings
# and quoted answers, a humanist sans for controls, one viridian accent, and
# hairline rules instead of card shadows.
st.markdown(
    """
    <style>
      :root {
        --paper: #F6F3EC; --surface: #FCFAF4; --ink: #1B1A17;
        --muted: #6B675E; --rule: #DCD6C8; --accent: #14664F;
        --cover: #16211D; --cover-ink: #EDEAE0; --cover-muted: #A9B3A6;
        --serif: "Palatino Linotype", Palatino, "Iowan Old Style", Georgia, serif;
        --sans: "Segoe UI", "Source Sans 3", system-ui, -apple-system, sans-serif;
      }

      .stApp { background-color: var(--paper); color: var(--ink);
               font-family: var(--sans); }
      .block-container { max-width: 1180px; padding-top: 2.2rem; }
      h1, h2, h3, [data-testid="stSubheader"],
      [data-testid="stMarkdownContainer"] h2,
      [data-testid="stMarkdownContainer"] h3 {
        font-family: var(--serif); color: var(--ink);
        letter-spacing: -0.01em; }
      [data-testid="stMarkdownContainer"] h2 {
        font-size: 1.18rem; font-weight: 600;
        padding-bottom: 0.35rem; border-bottom: 1px solid var(--rule); }

      /* the title page: a dark cover with a serif title and a lead line */
      .header-box { background: var(--cover); color: var(--cover-ink);
                    border-radius: 2px; padding: 34px 38px 28px 38px;
                    margin-bottom: 22px; }
      .header-box h1 { margin: 0 0 12px 0; color: var(--cover-ink);
                       font-family: var(--serif); font-weight: 500;
                       font-size: 2.3rem; letter-spacing: -0.015em; }
      .header-box .lead { font-size: 1.02rem; line-height: 1.55;
                          max-width: 62ch; margin: 0 0 12px 0;
                          color: var(--cover-ink); }
      .header-box .detail { font-size: 0.88rem; line-height: 1.55;
                            color: var(--cover-muted); max-width: 72ch;
                            margin: 0; }

      /* a quoted answer: paper surface, serif, a hairline rule on the left */
      .answer-box { background: var(--surface); border: 1px solid var(--rule);
                    border-left: 2px solid var(--accent);
                    padding: 14px 18px; border-radius: 2px;
                    font-family: var(--serif); font-size: 0.98rem;
                    line-height: 1.6; white-space: pre-wrap; }
      .small-note { color: var(--muted); font-size: 0.83rem;
                    line-height: 1.5; }

      /* notes read as marginalia above a rule, not as cards */
      .note-box { color: var(--muted); font-size: 0.88rem; line-height: 1.6;
                  border-top: 1px solid var(--rule); padding: 12px 2px 0 2px;
                  margin-top: 40px; }
      .note-box .note-heading { color: var(--ink); font-family: var(--serif);
                                font-weight: 600; margin-bottom: 6px; }

      /* ranked-page index: rank and score in tabular columns */
      .page-index { margin: 4px 0 10px 0; border-top: 1px solid var(--rule); }
      .page-index .row { display: flex; align-items: baseline; gap: 12px;
                         padding: 7px 2px; border-bottom: 1px solid var(--rule);
                         font-size: 0.9rem; }
      .page-index .rank { width: 1.8em; color: var(--muted);
                          font-variant-numeric: tabular-nums; }
      .page-index .file { flex: 1; min-width: 0; overflow: hidden;
                          text-overflow: ellipsis; white-space: nowrap; }
      .page-index .page { color: var(--muted);
                          font-variant-numeric: tabular-nums; }
      .page-index .score { width: 5.5em; text-align: right;
                           color: var(--accent);
                           font-variant-numeric: tabular-nums; }

      /* page thumbnails as plates: thin edge, quiet caption */
      [data-testid="stImage"] img { border: 1px solid var(--rule);
                                   border-radius: 2px;
                                   background: var(--surface); }
      [data-testid="stImageCaption"],
      [data-testid="stImage"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.8rem; color: var(--muted); }

      /* dropdown + text input: warm surface, hairline border, ink text.
         Streamlit has changed this markup more than once, so cover the
         current widgets (root elements, role=group) and the older baseweb
         names. */
      [data-testid="stSelectboxRootElement"],
      [data-testid="stTextInputRootElement"],
      [data-testid="stSelectbox"] [role="group"],
      div[data-baseweb="select"] > div,
      [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
      div[data-baseweb="input"],
      [data-testid="stTextInput"] div[data-baseweb="input"] {
        background-color: var(--surface) !important;
        border: 1px solid var(--rule) !important;
        border-radius: 2px !important; color: var(--ink) !important; }
      [data-testid="stSelectboxRootElement"]:focus-within,
      [data-testid="stTextInputRootElement"]:focus-within {
        border-color: var(--accent) !important; }
      [data-testid="stSelectbox"] svg { fill: var(--muted); }
      div[data-baseweb="popover"] li { font-family: var(--sans); }
      [data-testid="stTextInput"] input,
      div[data-baseweb="input"] input {
        background-color: var(--surface) !important; color: var(--ink) !important;
        caret-color: var(--accent); }
      [data-testid="stTextInput"] input::placeholder,
      div[data-baseweb="input"] input::placeholder {
        color: #9A958A !important; opacity: 1; }
      [data-testid="stWidgetLabel"] p { color: var(--ink);
                                       font-size: 0.9rem; }

      /* tabs: serif labels, hairline, ink for active.
         The label text sits in a <p> inside the button, so colour that too. */
      .stTabs [role="tab"], .stTabs [role="tab"] p,
      .stTabs button[data-baseweb="tab"],
      .stTabs button[data-baseweb="tab"] p {
        font-family: var(--serif); font-size: 1rem;
        color: var(--muted) !important; }
      .stTabs [role="tab"]:hover, .stTabs [role="tab"]:hover p {
        color: var(--ink) !important; }
      .stTabs [role="tab"][aria-selected="true"],
      .stTabs [role="tab"][aria-selected="true"] p {
        color: var(--ink) !important; }
      .stTabs [data-baseweb="tab-highlight"] {
        background-color: var(--accent) !important; }
      .stTabs [data-baseweb="tab-border"] {
        background-color: var(--rule) !important; }

      /* suggestion buttons: quiet chips with a hairline edge */
      [data-testid="stButton"] button {
        background-color: var(--surface); color: var(--ink);
        border: 1px solid var(--rule); border-radius: 2px;
        font-family: var(--sans); font-size: 0.86rem;
        transition: border-color 120ms ease, color 120ms ease; }
      [data-testid="stButton"] button:hover {
        border-color: var(--accent); color: var(--accent); }

      /* no "Press Enter to apply" hint - the Search button says it */
      [data-testid="InputInstructions"] { display: none; }
      .stFormSubmitButton button,
      [data-testid="stFormSubmitButton"] button {
        background-color: var(--accent); color: #FFFFFF; border: none;
        border-radius: 2px; font-family: var(--sans); }
      .stFormSubmitButton button:hover,
      [data-testid="stFormSubmitButton"] button:hover {
        background-color: #0E4C3A; color: #FFFFFF; }

      /* loading spinner: visible accent on the paper background */
      [data-testid="stSpinner"], .stSpinner { color: var(--ink); }
      [data-testid="stSpinner"] > div, .stSpinner > div {
        border-top-color: var(--accent) !important; }

      /* keyboard focus stays visible on every control */
      button:focus-visible, input:focus-visible,
      [role="tab"]:focus-visible {
        outline: 2px solid var(--accent); outline-offset: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE = Path(__file__).parent


def page_index_html(rows):
    # rows: (rank, file, page, score) - a ranked list as a ruled index table.
    from html import escape
    lines = "".join(
        f'<div class="row"><span class="rank">{rank}</span>'
        f'<span class="file">{escape(str(file))}</span>'
        f'<span class="page">p.{escape(str(page))}</span>'
        f'<span class="score">{escape(str(score))}</span></div>'
        for rank, file, page, score in rows)
    return f'<div class="page-index">{lines}</div>'


def load_rows(name):
    by_q = defaultdict(list)
    with open(BASE / name) as f:
        for r in csv.DictReader(f):
            by_q[r["q_id"]].append(r)
    for q in by_q:
        by_q[q].sort(key=lambda r: int(r["rank"]))
    return by_q


@st.cache_data
def page_image(file, page, dpi=100):
    doc = fitz.open(BASE / "docs" / file)
    pix = doc[page - 1].get_pixmap(dpi=dpi)
    return pix.tobytes("png")


@st.cache_resource
def fitted_tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    refs, texts = [], []
    for pdf in sorted((BASE / "docs").glob("*.pdf")):
        doc = fitz.open(pdf)
        for i, page in enumerate(doc):
            refs.append((pdf.name, i + 1))
            texts.append(page.get_text())
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b",
                           sublinear_tf=True, stop_words="english")
    return refs, vec, vec.fit_transform(texts)


visual = load_rows("search_results.csv")
baseline = load_rows("baseline_results.csv")
answers = {a["q_id"]: a for a in json.load(open(BASE / "answers.json"))}
questions = [(qid, rows[0]["question"]) for qid, rows in sorted(visual.items())]

st.markdown(
    """
    <div class="header-box">
      <h1>Visual Document RAG</h1>
      <p class="lead">Search a library of machine learning papers by what
      the page looks like, not by the text extracted from it.</p>
      <p class="detail">ColPali embeddings via byaldi over 22 papers
      (672 pages); a vision model answers from the top pages and cites
      them. Evaluated against a TF-IDF text baseline on 10 questions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_eval, tab_live = st.tabs(["Evaluated questions", "Ask your own (live TF-IDF)"])

with tab_eval:
    qid = st.selectbox("Pick one of the 10 evaluated questions:",
                       [q for q, _ in questions],
                       format_func=lambda q: dict(questions)[q])
    question = dict(questions)[qid]
    st.markdown(f"**{question}**")

    col_vis, col_text = st.columns([3, 2], gap="large")

    with col_vis:
        st.subheader("Visual system (ColPali + Qwen2.5-VL)")
        ans = answers[qid]
        st.markdown(f'<div class="answer-box">{ans["answer"]}</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<p class="small-note">Pages given to the model: '
                    f'{ans["pages_given"]}</p>', unsafe_allow_html=True)
        for r in visual[qid][:3]:
            st.image(page_image(r["file"], int(r["page"])),
                     caption=f'#{r["rank"]} — {r["file"]} p.{r["page"]} '
                             f'(score {r["score"]})',
                     width="stretch")

    with col_text:
        st.subheader("Text baseline (TF-IDF) — top 5 pages")
        st.markdown(
            page_index_html(
                [(r["rank"], r["file"], r["page"], r["score"])
                 for r in baseline[qid]]),
            unsafe_allow_html=True)
        st.markdown(
            '<div class="note-box">'
            '<div class="note-heading">What the numbers say</div>'
            'Paper-level retrieval on these 10 questions: '
            'visual hit@1 9/10 vs text 6/10; at k=5 both reach 9/10 with opposite '
            'misses (visual misses MMLU, text misses GPT-3).'
            '<br><br>See <b>eval_summary.md</b>'
            '</div>',
            unsafe_allow_html=True)

with tab_live:
    st.subheader("Ask your own question")
    st.markdown(
        '<div class="note-box" style="margin-top: 0; margin-bottom: 16px;">'
        'Runs TF-IDF live over all 672 pages on this machine '
        'and shows the top matching pages. The first search builds the text '
        'index and takes a few seconds; later searches are instant. The visual '
        'model needs a GPU, so free-text visual search is not part of this '
        'local demo.</div>',
        unsafe_allow_html=True)

    # suggested questions: one click fills the box and runs the search,
    # so a visitor does not need to know what is inside the 22 papers
    suggestions = [
        "How does chain-of-thought prompting improve reasoning?",
        "What is RLHF used for in InstructGPT?",
        "How does CLIP learn from image and text pairs?",
    ]
    st.markdown('<p class="small-note">Try one of these, or type your own:</p>',
                unsafe_allow_html=True)
    for col, suggestion in zip(st.columns(len(suggestions)), suggestions):
        if col.button(suggestion, width="stretch"):
            st.session_state["free_q"] = suggestion
            st.session_state["run_live"] = True

    with st.form("ask_form"):
        free_q = st.text_input(
            "Your question:",
            key="free_q",
            placeholder="Type your question — e.g. How does LoRA reduce the "
                        "number of trainable parameters?")
        submitted = st.form_submit_button("Search")

    run = (submitted and free_q.strip()) or st.session_state.pop("run_live", False)
    if run and free_q.strip():
        from difflib import get_close_matches
        from re import findall

        from sklearn.metrics.pairwise import cosine_similarity

        with st.spinner("Searching 672 pages…"):
            refs, vec, mat = fitted_tfidf()
            scores = cosine_similarity(vec.transform([free_q]), mat)[0]
            top = scores.argsort()[::-1][:5]
            # TF-IDF matches exact words only: a misspelled word matches
            # nothing and is silently dropped, the rest still search.
            # Name those words and suggest the closest word in the library.
            vocab = {w for w in vec.vocabulary_ if " " not in w}
            stop = vec.get_stop_words()
            words = [w for w in findall(r"\b\w+\b", free_q.lower())
                     if w not in stop]
            unmatched = list(dict.fromkeys(
                w for w in words if w not in vocab))
            notes = []
            for w in unmatched:
                close = get_close_matches(w, vocab, n=1, cutoff=0.8)
                notes.append(f"'{w}'" + (f" (did you mean '{close[0]}'?)"
                                          if close else ""))
            st.session_state["live"] = {
                "top": [(refs[i][0], refs[i][1], round(float(scores[i]), 4))
                        for i in top],
                "notes": notes,
            }

    live = st.session_state.get("live")
    if live:
        if live["notes"]:
            st.markdown(
                '<p class="small-note">No match in the library for '
                + ", ".join(live["notes"])
                + " — ignored. TF-IDF matches exact words, so spelling "
                  "matters; punctuation like ? does not.</p>",
                unsafe_allow_html=True)
        st.markdown(
            page_index_html([(rank, file, page, score)
                             for rank, (file, page, score)
                             in enumerate(live["top"], start=1)]),
            unsafe_allow_html=True)
        for rank, (file, page, score) in enumerate(live["top"][:3], start=1):
            st.image(page_image(file, page),
                     caption=f"#{rank} — {file} p.{page}",
                     width="stretch")
