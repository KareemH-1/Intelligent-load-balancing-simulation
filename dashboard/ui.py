"""Stylesheet and page furniture."""

import html

import streamlit as st

BACKGROUND = "#0E1626"
INK = "#F4F7FC"
BODY = "#D5DEEC"
MUTED = "#8B9BB8"
HAIRLINE = "#24314F"
ACCENT = "#4CC9F0"
OURS = "#B69CFF"
GOOD = "#4ADE9C"
BAD = "#F87171"

STYLESHEET = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root { color-scheme: dark; }

.stApp { background: #0E1626; color: #D5DEEC; }
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp li { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { display: none; }
[data-testid="stToolbar"] { display: none; }
.stApp .block-container, .stMainBlockContainer.block-container { max-width: 1520px; padding: 2.2rem 2rem 5rem; }

.stApp h1 { font-size: 2.35rem; line-height: 1.18; color: #F4F7FC; font-weight: 600;
    letter-spacing: -0.015em; margin: 0 0 .5rem; }
.stApp h2 { font-size: 1.15rem; color: #F4F7FC; font-weight: 600; margin: 0; }
.stApp p, .stApp li { color: #D5DEEC; }

/* ---- top bar ---- */
.st-key-navbar { border-bottom: 1px solid #24314F; padding: 0 0 .35rem; margin-bottom: 2.4rem; }
.brand { color: #F4F7FC; font-size: 1rem; font-weight: 600; letter-spacing: .01em;
    padding-top: .55rem; white-space: nowrap; }
.brand span { color: #8B9BB8; font-weight: 400; }
.st-key-navbar [data-testid="stRadio"] > div { width: 100%; }
.st-key-navbar [role="radiogroup"] { justify-content: flex-end; gap: 1.6rem; }
.st-key-navbar [role="radiogroup"] label { padding: .55rem 0; margin: 0; cursor: pointer; }
.st-key-navbar [role="radiogroup"] label > div:first-child { display: none; }
.st-key-navbar [role="radiogroup"] label p { color: #8B9BB8; font-size: .95rem; }
.st-key-navbar [role="radiogroup"] label:hover p { color: #D5DEEC; }
.st-key-navbar [role="radiogroup"] label:has(input:checked) p { color: #4CC9F0; font-weight: 600; }
.st-key-navbar [role="radiogroup"] label:has(input:checked) { box-shadow: inset 0 -2px 0 #4CC9F0; }

/* ---- type ---- */
.lede { color: #D5DEEC; font-size: 1.12rem; line-height: 1.55; max-width: 62ch; margin: .2rem 0 0; }
.note { color: #8B9BB8; font-size: .88rem; line-height: 1.5; }
.section { color: #8B9BB8; font-size: .74rem; font-weight: 600; letter-spacing: .14em;
    text-transform: uppercase; margin: 2.6rem 0 .7rem; padding-bottom: .45rem;
    border-bottom: 1px solid #24314F; }
.section.first { margin-top: 1.6rem; }

/* ---- headline numbers, no boxes ---- */
.kpis { display: flex; flex-wrap: wrap; gap: 3.2rem; margin: 1.4rem 0 .4rem; }
.kpi .value { color: #F4F7FC; font-size: 2.9rem; font-weight: 600; line-height: 1;
    letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.kpi .value small { font-size: 1.15rem; color: #8B9BB8; font-weight: 400; margin-left: .15rem; }
.kpi .label { color: #8B9BB8; font-size: .84rem; margin-top: .5rem; max-width: 22ch; line-height: 1.35; }
.kpi.ours .value { color: #B69CFF; }

/* ---- tables ---- */
table.grid { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;
    font-size: .92rem; margin: .2rem 0 .3rem; }
table.grid th { color: #8B9BB8; font-weight: 500; font-size: .78rem; text-transform: uppercase;
    letter-spacing: .07em; text-align: right; padding: .5rem .7rem; border-bottom: 1px solid #24314F; }
table.grid th:first-child, table.grid td:first-child { text-align: left; }
table.grid td { padding: .5rem .7rem; border-bottom: 1px solid #1B2740; text-align: right;
    color: #D5DEEC; font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: .88rem; }
table.grid td:first-child { font-family: 'IBM Plex Sans', system-ui, sans-serif; font-size: .92rem; }
table.grid th.prose, table.grid td.prose { text-align: left; font-family: 'IBM Plex Sans', system-ui, sans-serif;
    font-size: .88rem; color: #A9B6CE; }
table.grid td.prose { color: #8B9BB8; }
table.grid tr.ours td { color: #E4DAFF; }
table.grid tr.ours td:first-child { color: #B69CFF; font-weight: 600; }
table.grid td.best { color: #4CC9F0; font-weight: 600; }
table.grid td.dim { color: #7E8CA8; }
table.grid tr.total td { border-top: 1px solid #24314F; border-bottom: 0; color: #8B9BB8; }
.grid-caption { color: #8B9BB8; font-size: .82rem; margin: .55rem 0 0; line-height: 1.45; }

/* ---- statement block ---- */
.claim { border-left: 2px solid #4CC9F0; padding: .1rem 0 .1rem 1.1rem; margin: 1.6rem 0;
    color: #F4F7FC; font-size: 1.02rem; line-height: 1.5; max-width: 74ch; }
.claim strong { color: #4CC9F0; font-weight: 600; }
.claim.warn { border-left-color: #FFB454; }
.claim.warn strong { color: #FFB454; }

ul.plain { margin: .5rem 0 0; padding-left: 1.1rem; }
ul.plain li { margin: .45rem 0; line-height: 1.5; max-width: 78ch; }
ul.plain li b { color: #F4F7FC; font-weight: 600; }

/* ---- controls ---- */
.stButton button, .stFormSubmitButton button {
    border-radius: 4px; font-weight: 600; min-height: 2.5rem; padding: 0 1.1rem;
    background: transparent; color: #D5DEEC; border: 1px solid #2F3F63; }
.stButton button:hover { background: #16213A; color: #F4F7FC; border-color: #4CC9F0; }
.stButton button p { font-size: .9rem; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #16213A; border: 1px solid #24314F; border-radius: 4px; color: #F4F7FC; }
.stRadio [role="radiogroup"] { gap: .4rem; }
hr { border-color: #24314F; margin: 2.2rem 0; }
[data-testid="stAlert"] { border-radius: 4px; }
</style>
"""


def install():
    st.markdown(STYLESHEET, unsafe_allow_html=True)


def section(title, first=False):
    css = "section first" if first else "section"
    st.markdown(f'<div class="{css}">{html.escape(title)}</div>', unsafe_allow_html=True)


def lede(text):
    st.markdown(f'<p class="lede">{text}</p>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<p class="note">{text}</p>', unsafe_allow_html=True)


def claim(text, warn=False):
    css = "claim warn" if warn else "claim"
    st.markdown(f'<div class="{css}">{text}</div>', unsafe_allow_html=True)


def kpis(items):
    """items: list of (value, unit, label, is_ours)."""
    cells = []
    for value, unit, label, ours in items:
        unit_html = f"<small>{html.escape(unit)}</small>" if unit else ""
        css = "kpi ours" if ours else "kpi"
        cells.append(
            f'<div class="{css}"><div class="value">{value}{unit_html}</div>'
            f'<div class="label">{label}</div></div>'
        )
    st.markdown(f'<div class="kpis">{"".join(cells)}</div>', unsafe_allow_html=True)


def table(headers, rows, caption=None, left=None):
    """rows: list of dicts {cells: [...], css: "ours"/"", best_col: int}.

    left: column indexes rendered as prose rather than numbers.
    """
    left = set(left or [])
    head = "".join(
        f'<th class="{"prose" if i in left else ""}">{html.escape(str(h))}</th>'
        for i, h in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row["cells"]):
            classes = []
            if index == row.get("best_col"):
                classes.append("best")
            if index in left:
                classes.append("prose")
            css = " ".join(classes)
            cells.append(f'<td class="{css}">{cell}</td>')
        body.append(
            f'<tr class="{row.get("css", "")}">{"".join(cells)}</tr>'
        )
    st.markdown(
        f'<table class="grid"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>',
        unsafe_allow_html=True
    )
    if caption:
        st.markdown(f'<p class="grid-caption">{caption}</p>', unsafe_allow_html=True)
