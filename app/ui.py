"""Visual system for the UrduSpeech Intelligence app.

Palette drawn from Multani blue pottery: cobalt, turquoise, porcelain white,
with turmeric as the single warm accent. Urdu text is set in Noto Nastaliq Urdu.
"""
from __future__ import annotations

import html

import streamlit as st

COBALT = "#2A4B9B"
TURQUOISE = "#1A8F8F"
INK = "#16213E"
PORCELAIN = "#F5F8FB"
TURMERIC = "#D9962B"
MUTED = "#5B6478"

EMOTION_COLORS = {
    "neutral": "#8A94A6",
    "happy": TURMERIC,
    "angry": "#C2473A",
    "sad": COBALT,
    "fear": "#7A5BA6",
}
SPEAKER_COLORS = [COBALT, TURQUOISE, TURMERIC, "#C2473A", "#7A5BA6", "#4F7A3A"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Instrument Sans', system-ui, sans-serif;
}}
h1, h2, h3 {{ font-family: 'Instrument Sans', sans-serif; letter-spacing: -0.01em; color: {INK}; }}
h1 {{ font-weight: 700; font-size: 2.1rem; line-height: 1.15; }}
h2 {{ font-weight: 600; font-size: 1.45rem; margin-top: 1.2rem; }}
h3 {{ font-weight: 600; font-size: 1.1rem; }}
.block-container {{ padding-top: 2rem; max-width: 1180px; }}

.brand {{ display:flex; align-items:baseline; gap: .9rem; flex-wrap: wrap; margin-bottom: .2rem; }}
.brand .name {{ font-size: 2.1rem; font-weight: 700; color: {INK}; letter-spacing: -0.02em; }}
.brand .urdu {{ font-family: 'Noto Nastaliq Urdu', serif; font-size: 1.55rem; color: {COBALT};
               direction: rtl; line-height: 2.4; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; max-width: 70ch; margin-bottom: 1.2rem; }}

.urdu-text {{ font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right;
             font-size: 1.28rem; line-height: 2.35; color: {INK}; unicode-bidi: plaintext; }}
.seg {{ display:grid; grid-template-columns: 7.5rem 1fr; gap: .9rem; padding: .55rem 0;
        border-bottom: 1px solid #E3E8EF; align-items: start; }}
.seg .meta {{ color: {MUTED}; font-size: .82rem; padding-top: .55rem; font-variant-numeric: tabular-nums; }}
.seg .spk {{ display:inline-block; font-weight:600; font-size:.78rem; padding: .05rem .45rem;
             border-radius: 4px; color: white; margin-top: .25rem; }}

.strip {{ display:flex; flex-wrap: wrap; gap: 0; border: 1px solid #DCE3EC; border-radius: 10px;
          background: white; margin: .6rem 0 1.1rem 0; overflow: hidden; }}
.strip > div {{ flex: 1 1 150px; padding: .8rem 1.1rem; border-right: 1px solid #E8EDF3; }}
.strip > div:last-child {{ border-right: none; }}
.strip .k {{ color: {MUTED}; font-size: .8rem; }}
.strip .v {{ color: {INK}; font-size: 1.25rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.strip .s {{ color: {MUTED}; font-size: .78rem; }}

.notice {{ border-left: 3px solid {TURMERIC}; background: #FDF7EC; padding: .7rem 1rem;
           border-radius: 0 6px 6px 0; color: #4A3B1C; font-size: .9rem; margin: .4rem 0 1rem 0; }}
.empty {{ border: 1px dashed #C8D2DF; border-radius: 10px; padding: 1.6rem; color: {MUTED};
          text-align: center; background: white; }}
.kw {{ display:inline-block; margin: .2rem .3rem .2rem 0; padding: .1rem .55rem; border-radius: 999px;
       background: #E8EEF8; color: {COBALT}; font-size: .95rem; }}
.kw .urdu-inline {{ font-family: 'Noto Nastaliq Urdu', serif; line-height: 2.1; }}
.steps {{ color: {MUTED}; font-size: .88rem; margin: 0; padding-left: 1.2rem; }}
:focus-visible {{ outline: 2px solid {TURQUOISE} !important; outline-offset: 2px; }}
@media (max-width: 640px) {{
  .seg {{ grid-template-columns: 1fr; gap: .1rem; }}
  .brand .name {{ font-size: 1.6rem; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def brand_header(lede: str) -> None:
    st.markdown(
        f"""<div class="brand"><span class="name">UrduSpeech Intelligence</span>
        <span class="urdu">اردو گفتار کا تجزیہ</span></div>
        <div class="lede">{html.escape(lede)}</div>""",
        unsafe_allow_html=True,
    )


def notice(text: str) -> None:
    st.markdown(f'<div class="notice">{text}</div>', unsafe_allow_html=True)


def empty_state(text: str) -> None:
    st.markdown(f'<div class="empty">{html.escape(text)}</div>', unsafe_allow_html=True)


def strip(items: list[tuple[str, str, str]]) -> None:
    """A single summary row: (label, value, sub-caption)."""
    cells = "".join(
        f'<div><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div>'
        f'<div class="s">{html.escape(s)}</div></div>' for k, v, s in items)
    st.markdown(f'<div class="strip">{cells}</div>', unsafe_allow_html=True)


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):d}:{s:04.1f}"


def has_arabic(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in text)


def segment_html(seg: dict, speaker_colors: dict[str, str] | None = None) -> str:
    spk = seg.get("speaker")
    badge = ""
    if spk and spk != "—":
        color = (speaker_colors or {}).get(spk, COBALT)
        badge = f'<br><span class="spk" style="background:{color}">{html.escape(spk)}</span>'
    cls = "urdu-text" if has_arabic(seg["text"]) else ""
    return (f'<div class="seg"><div class="meta">{fmt_time(seg["start"])} – {fmt_time(seg["end"])}{badge}</div>'
            f'<div class="{cls}">{html.escape(seg["text"])}</div></div>')


PLOTLY_LAYOUT = dict(
    font=dict(family="Instrument Sans, system-ui, sans-serif", color=INK, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=30, b=10),
)
