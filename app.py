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

# plain, quiet styling - off-white background, slate text, one muted blue accent.
st.markdown(
    """
    <style>
      .stApp { background-color: #fafaf8; color: #2b2f33; }
      h1, h2, h3 { color: #2b2f33; }
      .answer-box { background: #ffffff; border: 1px solid #ddd8cf;
                    border-left: 4px solid #1e50a2; padding: 12px 16px;
                    border-radius: 4px; white-space: pre-wrap; }
      .small-note { color: #6b7280; font-size: 0.85rem; }

      /* smooth rounded boxes for the header and the fixed notes */
      .header-box { background: #ffffff; border: 1px solid #d7dee8;
                    border-radius: 14px; padding: 22px 26px 8px 26px;
                    margin-bottom: 18px; }
      .header-box h1 { margin: 0 0 10px 0; }
      .note-box { background: #ffffff; border: 1px solid #d7dee8;
                  border-radius: 14px; padding: 14px 18px;
                  margin-top: 52px; color: #4b5563; font-size: 0.9rem; }
      .note-box .note-heading { color: #1e50a2; font-weight: 700;
                                margin-bottom: 6px; }

      /* dropdown + text input: white box, grey-blue border, dark text.
         Broad selectors: Streamlit renamed its internal markup, so cover
         both the old baseweb names and the current test ids. */
      div[data-baseweb="select"] > div,
      [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: #ffffff !important; border-color: #b9cbe4 !important;
        color: #2b2f33 !important; }
      div[data-baseweb="input"],
      [data-testid="stTextInput"] div[data-baseweb="input"] {
        background-color: #ffffff !important; border-color: #b9cbe4 !important; }
      div[data-baseweb="input"] input,
      [data-testid="stTextInput"] input {
        background-color: #ffffff !important; color: #2b2f33 !important;
        caret-color: #1e50a2; }
      div[data-baseweb="input"] input::placeholder,
      [data-testid="stTextInput"] input::placeholder {
        color: #8a94a0 !important; opacity: 1; }

      /* tabs: both labels always visible - grey inactive, blue active.
         The label text sits in a <p> inside the button, so colour that too. */
      .stTabs [role="tab"], .stTabs [role="tab"] p,
      .stTabs button[data-baseweb="tab"],
      .stTabs button[data-baseweb="tab"] p {
        color: #6b7280 !important; }
      .stTabs [role="tab"]:hover, .stTabs [role="tab"]:hover p {
        color: #2b2f33 !important; }
      .stTabs [role="tab"][aria-selected="true"],
      .stTabs [role="tab"][aria-selected="true"] p {
        color: #1e50a2 !important; }
      .stTabs [data-baseweb="tab-highlight"] {
        background-color: #1e50a2 !important; }
      .stTabs [data-baseweb="tab-border"] {
        background-color: #ddd8cf !important; }

      /* suggestion buttons: quiet white chips with a grey-blue edge */
      [data-testid="stButton"] button {
        background-color: #ffffff; color: #2b2f33;
        border: 1px solid #b9cbe4; }
      [data-testid="stButton"] button:hover {
        border-color: #1e50a2; color: #1e50a2; }

      /* no "Press Enter to apply" hint - the Search button says it */
      [data-testid="InputInstructions"] { display: none; }
      .stFormSubmitButton button,
      [data-testid="stFormSubmitButton"] button {
        background-color: #1e50a2; color: #ffffff; border: none; }
      .stFormSubmitButton button:hover,
      [data-testid="stFormSubmitButton"] button:hover {
        background-color: #173d7a; color: #ffffff; }

      /* loading spinner: visible blue on the light background */
      [data-testid="stSpinner"], .stSpinner { color: #2b2f33; }
      [data-testid="stSpinner"] > div, .stSpinner > div {
        border-top-color: #1e50a2 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE = Path(__file__).parent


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
      <p>Search 22 ML papers (672 pages) <b>by page image</b> instead of
      extracted text — ColPali embeddings via byaldi — then a vision model
      answers from the top pages, citing them. Evaluated against a TF-IDF
      text baseline on 10 questions.</p>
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

    col_vis, col_text = st.columns(2)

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
        for r in baseline[qid]:
            st.write(f'#{r["rank"]} — {r["file"]} p.{r["page"]} (score {r["score"]})')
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
        for rank, (file, page, score) in enumerate(live["top"], start=1):
            st.write(f"#{rank} — {file} p.{page} (score {score})")
        for rank, (file, page, score) in enumerate(live["top"][:3], start=1):
            st.image(page_image(file, page),
                     caption=f"#{rank} — {file} p.{page}",
                     width="stretch")
