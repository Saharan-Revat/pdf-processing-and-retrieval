import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import base64
import html
import sys
from pathlib import Path

import streamlit as st


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).parent

VECTOR_DIR = ROOT / "scripts" / "vector_rag"
BM25_DIR = ROOT / "scripts" / "bm25"
GRAPH_DIR = ROOT / "scripts" / "graph_rag"

# Optional: drop the official ASU logo here (PNG) to replace the
# text wordmark in the top bar.
LOGO_PATH = ROOT / "assets" / "asu_logo.png"

sys.path.insert(0, str(VECTOR_DIR))
sys.path.insert(0, str(BM25_DIR))
sys.path.insert(0, str(GRAPH_DIR))


# =========================================================
# VECTOR
# =========================================================

from vector_retrieval import (
    load_vector_system,
    retrieve_vector,
)

from vector_rag import (
    load_generator,
    generate_answer,
)


# =========================================================
# BM25
# =========================================================

from bm25_retrieval import (
    CHUNKS_DIR,
    EVALUATION_DIR,
    load_chunks,
    load_evaluation,
    build_bm25_indexes,
    retrieve_bm25,
    get_question_document,
)


# =========================================================
# GRAPH
# =========================================================

from graph_retrieval import (
    load_graph_system,
    load_chunk_lookup,
    retrieve_graph,
)


# =========================================================
# PAGE
# =========================================================

st.set_page_config(
    page_title="Graph-Enhanced Document Retrieval | ASU",
    page_icon="🔱",
    layout="wide",
)


# =========================================================
# ARTWORK (hero network graphic, inlined as a data URI)
# =========================================================

NETWORK_SVG = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 380 266'>
<defs>
<radialGradient id='glow' cx='58%' cy='46%' r='55%'>
<stop offset='0' stop-color='#FFC627' stop-opacity='0.20'/>
<stop offset='1' stop-color='#FFC627' stop-opacity='0'/>
</radialGradient>
</defs>
<rect width='380' height='266' fill='url(#glow)'/>
<g stroke='#FFC627' stroke-opacity='0.30' stroke-width='1' fill='none'>
<path d='M43 85 L140 55 L218 38 L305 62 L217 110 L258 166 L349 172'/>
<path d='M43 85 L116 145 L217 110 L140 55 L217 110'/>
<path d='M116 145 L258 166 M218 38 L217 110 M305 62 L349 100 L349 172'/>
<path d='M43 85 L82 102 L116 145 M10 150 L43 85 M140 55 L100 10 M258 166 L300 230'/>
</g>
<g fill='#FFC627'>
<circle cx='43' cy='85' r='4' fill-opacity='0.55'/>
<circle cx='140' cy='55' r='5' fill-opacity='0.65'/>
<circle cx='218' cy='38' r='4' fill-opacity='0.6'/>
<circle cx='305' cy='62' r='3.5' fill-opacity='0.5'/>
<circle cx='116' cy='145' r='5' fill-opacity='0.65'/>
<circle cx='258' cy='166' r='5' fill-opacity='0.65'/>
<circle cx='349' cy='100' r='3' fill-opacity='0.4'/>
<circle cx='10' cy='150' r='3' fill-opacity='0.4'/>
<circle cx='100' cy='10' r='3' fill-opacity='0.4'/>
<circle cx='300' cy='230' r='3' fill-opacity='0.4'/>
</g>
<g stroke='#FFC627' stroke-width='2' fill='#FFC627' fill-opacity='0.10' stroke-opacity='0.85' stroke-linejoin='round'>
<path d='M200 84 H226 L236 94 V132 Q236 136 232 136 H204 Q200 136 200 132 Z'/>
<path d='M226 84 V94 H236' fill='none'/>
</g>
<g stroke='#FFC627' stroke-width='2' stroke-opacity='0.85' stroke-linecap='round'>
<path d='M208 106 H228 M208 114 H228 M208 122 H220'/>
</g>
<g stroke='#FFC627' stroke-width='1.4' fill='#FFC627' fill-opacity='0.10' stroke-opacity='0.6' stroke-linejoin='round'>
<path d='M75 93 H85 L89 97 V111 H75 Z'/>
<path d='M338 160 H356 L362 166 V190 H338 Z'/>
</g>
</svg>"""

NETWORK_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(NETWORK_SVG.encode("utf-8")).decode("ascii")
)


# =========================================================
# STYLES
#
# Maroon  #8C1D40   brand + actions
# Gold    #FFC627   accents
# Ink     #1F1F24   text
# Page    #F6F6F7   background
# =========================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700;8..60,900&family=Source+Sans+3:wght@400;500;600;700&display=swap');

:root {
    --maroon: #8C1D40;
    --maroon-dark: #6F1733;
    --gold: #FFC627;
    --ink: #1F1F24;
    --muted: #6B6B74;
    --page: #F6F6F7;
    --card: #FFFFFF;
    --line: #E4E4E8;
    --serif: 'Source Serif 4', Georgia, 'Times New Roman', serif;
    --sans: 'Source Sans 3', -apple-system, 'Segoe UI', Arial, sans-serif;
}

/* ---------- Base ---------- */

html, body, .stApp, [class*="css"] {
    font-family: var(--sans);
    color: var(--ink);
}

.stApp {
    background: var(--page);
    overflow-x: hidden;
}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
}

.block-container {
    max-width: 1240px;
    padding: 0 16px 3rem 16px !important;
}

h1, h2, h3, h4 {
    font-family: var(--serif);
    color: var(--ink);
    letter-spacing: -0.005em;
}

h3 {
    font-size: 1.5rem;
    font-weight: 600;
    margin-top: 1.5rem;
}

/* ---------- Top bar ---------- */

.topbar {
    width: 100vw;
    margin-left: calc(50% - 50vw);
    margin-right: calc(50% - 50vw);
    background: #FFFFFF;
    border-top: 4px solid var(--gold);
    border-bottom: 1px solid var(--line);
    margin-bottom: 28px;
}

.topbar-inner {
    max-width: 1240px;
    margin: 0 auto;
    padding: 0 20px;
    min-height: 76px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.brand {
    display: flex;
    align-items: center;
    gap: 18px;
}

.asu-lockup {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--maroon);
}

.asu-mark {
    font-family: var(--serif);
    font-weight: 900;
    font-size: 30px;
    letter-spacing: -1.5px;
    line-height: 1;
    font-style: italic;
}

.asu-name {
    font-family: var(--sans);
    font-weight: 700;
    font-size: 14px;
    line-height: 1.02;
    letter-spacing: -0.01em;
}

.logo-img {
    height: 48px;
    width: auto;
    max-width: 300px;
    display: block;
    object-fit: contain;
}

.brand-div {
    width: 1px;
    height: 42px;
    background: #D6D6DA;
    flex-shrink: 0;
}

.brand-center {
    font-family: var(--sans);
    font-weight: 700;
    font-size: 17px;
    line-height: 1.15;
    color: var(--ink);
    white-space: nowrap;
}

.topbar-right {
    display: flex;
    align-items: center;
    gap: 16px;
}

.topbar-meta {
    font-size: 13px;
    color: var(--muted);
}

.live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #EEF9F2;
    border: 1px solid #BFE3CF;
    color: #1E7A4C;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 4px 11px;
    border-radius: 999px;
}

.live i {
    width: 6px;
    height: 6px;
    background: #2FA66A;
    border-radius: 50%;
    display: inline-block;
}

/* ---------- Hero ---------- */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #922246 0%, #801B3C 55%, #751736 100%);
    border-radius: 14px;
    padding: 30px 30px 28px 30px;
    box-shadow: 0 10px 28px rgba(110, 22, 52, 0.22);
    margin-bottom: 22px;
}

.hero-art {
    position: absolute;
    top: 0;
    right: 0;
    bottom: 0;
    width: 380px;
    background-image: var(--art);
    background-repeat: no-repeat;
    background-position: right center;
    background-size: auto 100%;
    pointer-events: none;
}

.hero-body {
    position: relative;
    z-index: 1;
}

.hero-badge {
    display: inline-block;
    background: rgba(255, 198, 39, 0.16);
    border: 1px solid rgba(255, 198, 39, 0.45);
    color: var(--gold);
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    padding: 3px 12px;
    border-radius: 999px;
    margin-bottom: 14px;
}

.hero-title {
    font-family: var(--serif);
    font-weight: 600;
    font-size: clamp(1.7rem, 3.2vw, 2.3rem);
    line-height: 1.15;
    letter-spacing: -0.01em;
    color: #FFFFFF;
    margin: 0 0 12px 0;
}

.hero-sub {
    color: rgba(255, 255, 255, 0.92);
    font-size: 16px;
    margin: 0 0 14px 0;
}

.hero-feature {
    display: inline-block;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 198, 39, 0.35);
    color: rgba(255, 255, 255, 0.95);
    font-size: 13.5px;
    padding: 6px 12px;
    border-radius: 8px;
}

.hero-feature b {
    color: var(--gold);
    font-weight: 400;
    margin-right: 6px;
}

.hero-rule {
    height: 1px;
    background: rgba(255, 255, 255, 0.20);
    margin: 22px 0 16px 0;
}

.hero-foot {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
    flex-wrap: wrap;
}

.authors-label {
    color: rgba(255, 255, 255, 0.70);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    margin-bottom: 3px;
}

.authors-names {
    color: #FFFFFF;
    font-size: 13.5px;
}

.built-with {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: rgba(255, 255, 255, 0.88);
    font-size: 11.5px;
    padding: 7px 14px;
    border-radius: 8px;
}

/* ---------- Cards ---------- */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card);
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    padding: 8px 10px 10px 10px;
    box-shadow: 0 2px 10px rgba(31, 31, 36, 0.04);
}

[data-testid="stColumn"] [data-testid="stVerticalBlockBorderWrapper"] {
    height: 100%;
}

.card-title {
    font-family: var(--serif);
    font-size: 20px;
    font-weight: 600;
    color: var(--ink);
    margin: 4px 0 4px 0;
}

.card-sub {
    font-size: 14px;
    color: var(--muted);
    margin: 0 0 14px 0;
}

/* ---------- Form controls ---------- */

[data-testid="stWidgetLabel"] p {
    font-size: 13px;
    font-weight: 600;
    color: #2A2A30;
}

div[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border: 1px solid #D4D4D9;
    border-radius: 8px;
    min-height: 44px;
    padding-left: 34px;
    background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%236B6B74' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z'/><path d='M14 3v5h5M9 13h6M9 17h6'/></svg>");
    background-repeat: no-repeat;
    background-position: 12px center;
}

div[data-baseweb="select"] * {
    color: var(--ink) !important;
    font-size: 14px;
}

/* Method pills */
div[role="radiogroup"] {
    gap: 8px;
    flex-wrap: wrap;
}

div[role="radiogroup"] label {
    display: flex;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid #D4D4D9;
    border-radius: 999px;
    padding: 6px 15px;
    margin: 0;
    cursor: pointer;
    transition: border-color 0.15s ease;
}

div[role="radiogroup"] label > div:first-child {
    display: none;
}

div[role="radiogroup"] label::before {
    content: "";
    width: 14px;
    height: 14px;
    border: 1.5px solid #B4B4BA;
    border-radius: 50%;
    margin-right: 8px;
    box-sizing: border-box;
    flex: none;
}

div[role="radiogroup"] label p {
    color: var(--ink) !important;
    font-size: 13px;
    font-weight: 600;
    margin: 0;
}

div[role="radiogroup"] label:hover {
    border-color: var(--maroon);
}

div[role="radiogroup"] label:has(input:checked) {
    background: var(--maroon);
    border-color: var(--maroon);
}

div[role="radiogroup"] label:has(input:checked)::before {
    content: "\\2713";
    border: none;
    width: auto;
    height: auto;
    border-radius: 0;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
    margin-right: 7px;
}

div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
}

/* Text area */
.stTextArea textarea {
    background: #FFFFFF;
    border: 1px solid #D4D4D9;
    border-radius: 8px;
    font-family: var(--sans);
    font-size: 14px;
    color: var(--ink) !important;
}

.stTextArea textarea::placeholder {
    color: #8E8E96 !important;
    opacity: 1;
}

.stTextArea textarea:focus {
    border-color: var(--maroon);
    box-shadow: 0 0 0 3px rgba(140, 29, 64, 0.12);
}

/* Slider */
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
    color: var(--ink);
    font-weight: 600;
    font-size: 14px;
}

[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: var(--muted);
}

/* Run button */
.stButton > button {
    background: var(--maroon);
    border: none;
    border-radius: 8px;
    min-height: 46px;
    font-family: var(--sans);
    font-weight: 700;
    font-size: 15px;
    transition: background 0.15s ease;
}

.stButton > button,
.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button p::before {
    content: "";
    display: inline-block;
    width: 17px;
    height: 17px;
    margin-right: 8px;
    vertical-align: -3px;
    background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.2' stroke-linecap='round'><circle cx='11' cy='11' r='7'/><path d='M20 20l-3.5-3.5'/></svg>") no-repeat center / contain;
}

.stButton > button:hover {
    background: var(--maroon-dark);
    border: none;
}

.stButton > button:focus-visible {
    outline: 3px solid var(--gold);
    outline-offset: 2px;
}

/* ---------- Example questions ---------- */

.example-meta {
    display: flex;
    gap: 8px;
    align-items: center;
    margin: -2px 0 12px 0;
}

.example-badge,
.hop-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 3px 9px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
}

.example-badge {
    background: #F4E9ED;
    color: var(--maroon);
}

.hop-badge {
    background: #FFF4CC;
    color: #6B5000;
}

/* ---------- Evaluation table ---------- */

.eval-frame {
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow: hidden;
    overflow-x: auto;
}

table.eval {
    width: 100%;
    min-width: 520px;
    border-collapse: collapse;
    table-layout: fixed;
}

table.eval th {
    background: #F4F4F6;
    text-align: left;
    font-size: 12.5px;
    font-weight: 600;
    color: #3A3A42;
    padding: 11px 14px;
    border-bottom: 1px solid var(--line);
}

table.eval td {
    padding: 11px 14px 12px 14px;
    border-bottom: 1px solid var(--line);
    vertical-align: middle;
}

table.eval tr:last-child td {
    border-bottom: none;
}

table.eval td.method {
    font-size: 14px;
    font-weight: 500;
}

.cell-value {
    font-size: 13.5px;
    color: #2A2A30;
    margin-bottom: 5px;
}

.bar {
    height: 5px;
    background: #E6E6EA;
    border-radius: 999px;
    overflow: hidden;
}

.bar > span {
    display: block;
    height: 100%;
    background: var(--maroon);
    border-radius: 999px;
}

td.best {
    background: #F1F1F3;
}

td.best .cell-value {
    color: var(--maroon);
    font-weight: 700;
}

.legend {
    color: var(--muted);
    font-size: 12.5px;
    margin: 10px 0 14px 0;
}

.note {
    background: #F3F3F5;
    border-left: 3px solid var(--maroon);
    border-radius: 6px;
    color: #2A2A30;
    font-size: 14px;
    line-height: 1.5;
    padding: 12px 16px;
    margin: 0 0 4px 0;
}

/* ---------- Answers and evidence ---------- */

.answer-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-left: 4px solid var(--maroon);
    border-radius: 10px;
    padding: 18px 22px;
    box-shadow: 0 2px 10px rgba(31, 31, 36, 0.05);
    margin: 6px 0 18px 0;
}

.answer-label {
    color: var(--maroon);
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 6px;
}

.answer-text {
    font-family: var(--serif);
    font-size: 19px;
    line-height: 1.5;
}

.chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 8px;
}

.chips-label {
    font-size: 13px;
    font-weight: 600;
    margin-right: 4px;
}

.chip {
    background: #F4E9ED;
    color: var(--maroon);
    border-radius: 999px;
    padding: 2px 11px;
    font-size: 13px;
    font-weight: 600;
}

.chip.plain {
    background: #EDEDF0;
    color: var(--ink);
}

div[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 10px;
    margin-bottom: 10px;
    overflow: hidden;
}

div[data-testid="stExpander"] summary {
    font-weight: 600;
}

div[data-testid="stExpander"] summary:hover {
    color: var(--maroon);
}

[data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.results-head {
    font-family: var(--serif);
    font-size: 22px;
    font-weight: 600;
    margin: 30px 0 4px 0;
}

/* ---------- Footer ---------- */

.page-foot {
    text-align: center;
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 36px;
    padding-top: 18px;
    border-top: 1px solid var(--line);
}

@media (max-width: 900px) {
    .hero-art { display: none; }
    .topbar-meta { display: none; }
}

@media (max-width: 640px) {
    .hero { padding: 22px 18px; }
    .brand-center { font-size: 12.5px; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# =========================================================
# LOAD SYSTEMS
# =========================================================

@st.cache_resource
def load_systems():

    # Vector
    vector_index, metadata, embedding_model = (
        load_vector_system()
    )

    # Shared generator
    tokenizer, generation_model = (
        load_generator()
    )

    # BM25 + evaluation questions
    chunks = load_chunks(CHUNKS_DIR)

    evaluation_questions = load_evaluation(
        EVALUATION_DIR
    )

    bm25_indexes = build_bm25_indexes(
        chunks
    )

    # Graph
    graph_system = load_graph_system()

    graph_lookup = load_chunk_lookup()

    return (
        vector_index,
        metadata,
        embedding_model,
        tokenizer,
        generation_model,
        bm25_indexes,
        graph_system,
        graph_lookup,
        evaluation_questions,
    )


with st.spinner("Loading retrieval systems..."):

    (
        vector_index,
        metadata,
        embedding_model,
        tokenizer,
        generation_model,
        bm25_indexes,
        graph_system,
        graph_lookup,
        evaluation_questions,
    ) = load_systems()


# =========================================================
# HELPERS
# =========================================================

def make_question(
    question_text,
    document_id,
):

    return {
        "question": question_text,
        "gold_passages": [
            {
                "chunk_id":
                    f"{document_id}::0"
            }
        ],
    }


def examples_for_document(
    evaluation_questions,
    document_id,
):
    """Return benchmark questions belonging to the selected contract."""

    examples = []

    for question in evaluation_questions:

        try:
            question_document = get_question_document(question)
        except Exception:
            continue

        if question_document == document_id:
            examples.append(question)

    return sorted(
        examples,
        key=lambda question: (
            question.get("hop_count", 99),
            question.get("question_id", ""),
        ),
    )


def answer_card(label, answer):

    st.markdown(
        '<div class="answer-card">'
        f'<div class="answer-label">{html.escape(label)}</div>'
        f'<div class="answer-text">{html.escape(str(answer))}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def note(text):

    st.markdown(
        f'<div class="note">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def graph_info_chips(info):

    entities = info.get("matched_entities") or []

    chips = "".join(
        f'<span class="chip">{html.escape(str(e))}</span>'
        for e in entities
    ) or '<span class="chip plain">None</span>'

    source = html.escape(
        str(info.get("seed_source", "unknown"))
    )

    st.markdown(
        '<div class="chips">'
        '<span class="chips-label">Matched entities</span>'
        f'{chips}'
        '</div>'
        '<div class="chips">'
        '<span class="chips-label">Seed source</span>'
        f'<span class="chip plain">{source}</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def display_results(
    results,
    score_name="Score",
    show_paths=False,
):

    for result in results:

        title = (
            f"Rank {result['rank']}: "
            f"{score_name} "
            f"{result['score']:.4f}"
        )

        with st.expander(title):

            st.write(
                "**Pages:**",
                result.get(
                    "pages",
                    result.get(
                        "page_numbers",
                        []
                    )
                ),
            )

            st.write(
                "**Chunk ID:**"
            )

            st.code(
                result["chunk_id"]
            )

            if (
                show_paths
                and result.get(
                    "evidence_path"
                )
            ):

                st.write(
                    "**Graph Evidence Path:**"
                )

                st.code(
                    result[
                        "evidence_path"
                    ]
                )

            st.write(
                "**Evidence:**"
            )

            st.write(
                result["text"]
            )


# =========================================================
# TOP BAR
# =========================================================

if LOGO_PATH.exists():

    logo_b64 = base64.b64encode(
        LOGO_PATH.read_bytes()
    ).decode("ascii")

    logo_html = (
        f'<img class="logo-img" alt="Arizona State University" '
        f'src="data:image/png;base64,{logo_b64}">'
    )

else:

    logo_html = (
        '<div class="asu-lockup">'
        '<span class="asu-mark">ASU</span>'
        '<span class="asu-name">Arizona State<br>University</span>'
        '</div>'
    )

st.markdown(
    '<div class="topbar"><div class="topbar-inner">'
    '<div class="brand">'
    + logo_html
    + '<span class="brand-div"></span>'
    '<span class="brand-center">Document Intelligence<br>'
    'Research Project</span>'
    '</div>'
    '<div class="topbar-right">'
    '<span class="topbar-meta">CSE 573 &nbsp;&bull;&nbsp; Group 29</span>'
    '<span class="live"><i></i>LIVE DEMO</span>'
    '</div>'
    '</div></div>',
    unsafe_allow_html=True,
)


# =========================================================
# HERO
# =========================================================

AUTHORS = [
    "Revat Saharan",
    "Anirudh Gudi",
    "Dhathri Reddy Madhusudhana Reddy",
    "Ziyad Jafarulla Parkar",
]

st.markdown(
    f'<div class="hero" style="--art: url({NETWORK_URI});">'
    '<div class="hero-art"></div>'
    '<div class="hero-body">'
    '<div class="hero-badge">RESEARCH &amp; WORKFLOW AUTOMATION</div>'
    '<div class="hero-title">PDF/OCR Processing for Workflow '
    'Digitalization</div>'
    '<div class="hero-sub">From heterogeneous documents to structured '
    'knowledge and graph-enhanced retrieval.</div>'
    '<div class="hero-feature"><b>&#9889;</b>Evaluating lexical, '
    'semantic, and knowledge-graph retrieval on multi-hop legal '
    'contract questions.</div>'
    '<div class="hero-rule"></div>'
    '<div class="hero-foot">'
    '<div><div class="authors-label">AUTHORS:</div>'
    '<div class="authors-names">'
    + ", ".join(html.escape(a) for a in AUTHORS)
    + '</div></div>'
    '<div class="built-with">Built with BM25 &nbsp;&bull;&nbsp; '
    'MiniLM + FAISS &nbsp;&bull;&nbsp; Knowledge Graph '
    '&nbsp;&bull;&nbsp; Hybrid Graph+BM25 &nbsp;&bull;&nbsp; '
    'FLAN-T5</div>'
    '</div>'
    '</div></div>',
    unsafe_allow_html=True,
)


# =========================================================
# EVALUATION DATA
# =========================================================

metrics = [
    {
        "name": "BM25",
        "precision": "0.222",
        "recall": "0.617",
        "mrr": "0.788",
        "evidence": "20%",
    },
    {
        "name": "Vector",
        "precision": "0.191",
        "recall": "0.519",
        "mrr": "0.621",
        "evidence": "14%",
    },
    {
        "name": "Graph",
        "precision": "0.199",
        "recall": "0.547",
        "mrr": "0.534",
        "evidence": "17%",
    },
    {
        "name": "Graph + BM25",
        "precision": "0.231",
        "recall": "0.638",
        "mrr": "0.711",
        "evidence": "26%",
    },
]

EVAL_COLUMNS = [
    ("precision", "Precision@10"),
    ("recall", "Recall@10"),
    ("mrr", "MRR"),
    ("evidence", "Full evidence@10"),
]


def to_fraction(value):

    if value.endswith("%"):
        return float(value.strip("%")) / 100

    return float(value)


def evaluation_table(rows):

    best = {
        key: max(to_fraction(r[key]) for r in rows)
        for key, _ in EVAL_COLUMNS
    }

    head = "".join(
        f"<th>{label}</th>" for _, label in EVAL_COLUMNS
    )

    body = ""

    for row in rows:

        cells = ""

        for key, _ in EVAL_COLUMNS:

            fraction = to_fraction(row[key])
            css = "best" if fraction == best[key] else ""

            cells += (
                f'<td class="{css}">'
                f'<div class="cell-value">{row[key]}</div>'
                f'<div class="bar"><span style="width:'
                f'{fraction * 100:.1f}%"></span></div></td>'
            )

        body += (
            f'<tr><td class="method">{html.escape(row["name"])}</td>'
            f'{cells}</tr>'
        )

    return (
        '<div class="eval-frame">'
        '<table class="eval"><thead><tr><th>Method</th>'
        f'{head}</tr></thead><tbody>{body}</tbody></table>'
        '</div>'
    )


# =========================================================
# TWO-CARD LAYOUT
# =========================================================

documents = sorted(
    {
        chunk["document_id"]
        for chunk in metadata
    }
)

left, right = st.columns(2, gap="medium")

with left:

    with st.container(border=True):

        st.markdown(
            '<div class="card-title">Ask a contract question</div>'
            '<div class="card-sub">Pick a contract and a retrieval '
            'method, then ask in plain language.</div>',
            unsafe_allow_html=True,
        )

        selected_document = st.selectbox(
            "Contract",
            documents,
        )

        method = st.radio(
            "Retrieval Method",
            [
                "BM25",
                "Vector RAG",
                "Graph RAG",
                "Graph + BM25 RAG",
            ],
            horizontal=True,
        )

        contract_examples = examples_for_document(
            evaluation_questions,
            selected_document,
        )

        example_options = ["— Type my own question —"]
        example_lookup = {}

        for benchmark_question in contract_examples:

            hop = benchmark_question.get("hop_count", "?")
            label = (
                f"[{hop}-hop] "
                f"{benchmark_question['question']}"
            )

            example_options.append(label)
            example_lookup[label] = benchmark_question

        selected_example = st.selectbox(
            "Try an example question",
            example_options,
            help=(
                "Examples come directly from the NLLP-CUAD-MultiHop "
                "evaluation set for the selected contract."
            ),
            key=f"example_question_{selected_document}",
        )

        if selected_example != "— Type my own question —":
            selected_benchmark = example_lookup[selected_example]
            default_question = selected_benchmark["question"]
        else:
            selected_benchmark = None
            default_question = ""

        question_text = st.text_area(
            "Your question",
            value=default_question,
            placeholder=(
                "Choose an example above, or type your own "
                "question about this contract."
            ),
            height=90,
            key=f"question_input_{selected_document}_{selected_example}",
        )

        if selected_benchmark is not None:

            hop = selected_benchmark.get("hop_count", "?")

            st.markdown(
                f'<div class="example-meta">'
                '<span class="example-badge">EVALUATION SET</span>'
                f'<span class="hop-badge">{hop}-HOP QUESTION</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        top_k = st.slider(
            "Evidence chunks to retrieve",
            min_value=1,
            max_value=10,
            value=5,
        )

        run_clicked = st.button(
            "Run query",
            type="primary",
            use_container_width=True,
        )

with right:

    with st.container(border=True):

        st.markdown(
            '<div class="card-title">Retrieval evaluation</div>'
            '<div class="card-sub">100 balanced NLLP-CUAD multi-hop '
            'questions: 25 each for 2-, 3-, 4-, and 5-hop '
            'reasoning.</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            evaluation_table(metrics),
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="legend">Highlighted values are the best in '
            'each column. Bars show each metric on a 0 to 1 scale.'
            '</div>',
            unsafe_allow_html=True,
        )

        note(
            "Graph + BM25 achieved the highest "
            "overall Recall@10 (0.638) and full "
            "evidence recovery (26%), while BM25 "
            "achieved the highest MRR (0.788)."
        )


# =========================================================
# RUN
# =========================================================

if run_clicked:

    if not question_text.strip():

        st.warning(
            "Enter a question to run a query."
        )

    else:

        question = make_question(
            question_text,
            selected_document,
        )

        st.markdown(
            '<div class="results-head">Results</div>',
            unsafe_allow_html=True,
        )

        # =================================================
        # BM25
        # =================================================

        if method == "BM25":

            with st.spinner(
                "Running BM25 retrieval..."
            ):

                results = retrieve_bm25(
                    question,
                    bm25_indexes,
                    top_k=top_k,
                )

            note(
                "BM25 ranks contract chunks "
                "using lexical term matching."
            )

            display_results(
                results,
                score_name="BM25 score",
            )

        # =================================================
        # VECTOR
        # =================================================

        elif method == "Vector RAG":

            with st.spinner(
                "Running semantic retrieval..."
            ):

                results = retrieve_vector(
                    question,
                    vector_index,
                    metadata,
                    embedding_model,
                    top_k=top_k,
                    restrict_to_document=True,
                )

            with st.spinner(
                "Generating answer..."
            ):

                answer = generate_answer(
                    question_text,
                    results,
                    tokenizer,
                    generation_model,
                )

            answer_card(
                "Vector RAG answer",
                answer,
            )

            st.subheader(
                "Retrieved evidence"
            )

            display_results(
                results,
                score_name="Similarity",
            )

        # =================================================
        # GRAPH
        # =================================================

        elif method == "Graph RAG":

            with st.spinner(
                "Traversing knowledge graph..."
            ):

                results, info = retrieve_graph(
                    question,
                    graph_system,
                    graph_lookup,
                    top_k=top_k,
                    mode="graph",
                    bm25_indexes=bm25_indexes,
                    with_paths=True,
                )

            with st.spinner(
                "Generating answer..."
            ):

                answer = generate_answer(
                    question_text,
                    results,
                    tokenizer,
                    generation_model,
                )

            answer_card(
                "Graph RAG answer",
                answer,
            )

            graph_info_chips(info)

            st.subheader(
                "Graph evidence"
            )

            display_results(
                results,
                score_name="Graph score",
                show_paths=True,
            )

        # =================================================
        # GRAPH + BM25
        # =================================================

        else:

            with st.spinner(
                "Running hybrid graph retrieval..."
            ):

                results, info = retrieve_graph(
                    question,
                    graph_system,
                    graph_lookup,
                    top_k=top_k,
                    mode="hybrid",
                    bm25_indexes=bm25_indexes,
                    with_paths=True,
                )

            with st.spinner(
                "Generating answer..."
            ):

                answer = generate_answer(
                    question_text,
                    results,
                    tokenizer,
                    generation_model,
                )

            answer_card(
                "Graph + BM25 RAG answer",
                answer,
            )

            graph_info_chips(info)

            st.subheader(
                "Graph evidence"
            )

            display_results(
                results,
                score_name="Graph score",
                show_paths=True,
            )


        if selected_benchmark is not None:

            with st.expander("Show benchmark reference answer"):

                st.caption(
                    "Reference answer from the NLLP-CUAD-MultiHop "
                    "evaluation set. It is not provided to the retriever "
                    "or generator."
                )

                st.write(
                    selected_benchmark.get(
                        "gold_answer",
                        "No reference answer available.",
                    )
                )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    '<div class="page-foot">Arizona State University, Tempe, '
    'Arizona &nbsp;&bull;&nbsp; PDF/OCR Processing for Workflow '
    'Digitalization</div>',
    unsafe_allow_html=True,
)
