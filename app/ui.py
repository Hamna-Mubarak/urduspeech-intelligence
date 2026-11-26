"""Visual system for the UrduSpeech Intelligence app.

Palette drawn from Multani blue pottery: cobalt, turquoise, porcelain white,
with turmeric as the single warm accent.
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
LINE = "#DCE3EC"

EMOTION_COLORS = {
    "neutral": "#8A94A6",
    "happy": TURMERIC,
    "angry": "#C2473A",
    "sad": COBALT,
    "fear": "#7A5BA6",
}
EMOTION_EMOJI = {"neutral": "😐", "happy": "😊", "angry": "😠", "sad": "😢", "fear": "😨"}
EMOTION_PHRASE = {"neutral": "Sounds calm and neutral", "happy": "Sounds happy", "angry": "Sounds angry",
                  "sad": "Sounds sad", "fear": "Sounds fearful"}
SPEAKER_COLORS = [COBALT, TURQUOISE, TURMERIC, "#C2473A", "#7A5BA6", "#4F7A3A"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Instrument Sans', system-ui, sans-serif;
}}
h1, h2, h3 {{ font-family: 'Instrument Sans', sans-serif; letter-spacing: -0.01em; color: {INK}; }}
h2 {{ font-weight: 600; font-size: 1.4rem; }}
h3 {{ font-weight: 600; font-size: 1.1rem; }}
.block-container {{ padding-top: 4.2rem; max-width: 1040px; }}

.hero h1 {{ font-size: 2.3rem; font-weight: 700; line-height: 1.1; margin: 0 0 .4rem 0; padding: 0;
            letter-spacing: -0.025em; }}
.hero p {{ color: {MUTED}; font-size: 1.08rem; max-width: 60ch; margin: 0 0 1.4rem 0; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; max-width: 68ch; margin-bottom: 1.2rem; }}

/* emotion result: the one bold element on the page */
.emo {{ display:grid; grid-template-columns: auto 1fr; gap: 1.1rem; align-items: center;
        background: white; border: 1px solid {LINE}; border-left: 6px solid var(--c);
        border-radius: 12px; padding: 1.1rem 1.3rem; height: 100%; }}
.emo .face {{ font-size: 3.2rem; line-height: 1; }}
.emo .k {{ color: {MUTED}; font-size: .85rem; }}
.emo .v {{ color: {INK}; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.01em; }}
.emo .conf {{ color: {MUTED}; font-size: .88rem; margin-top: .1rem; }}
.bars {{ margin-top: .7rem; display:grid; grid-template-columns: 4.6rem 1fr 2.6rem; gap: .25rem .6rem;
         font-size: .8rem; color: {MUTED}; align-items: center; }}
.bars .track {{ background: #EEF2F7; border-radius: 99px; height: 7px; overflow: hidden; }}
.bars .fill {{ height: 100%; border-radius: 99px; }}
.bars .pct {{ text-align: right; font-variant-numeric: tabular-nums; }}

.facts {{ display:grid; grid-template-columns: 1fr 1fr; gap: .7rem; height: 100%; }}
.fact {{ background: white; border: 1px solid {LINE}; border-radius: 12px; padding: .8rem 1rem; }}
.fact .k {{ color: {MUTED}; font-size: .8rem; }}
.fact .v {{ color: {INK}; font-size: 1.35rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.fact .s {{ color: {MUTED}; font-size: .76rem; }}

.seg {{ display:grid; grid-template-columns: 6.8rem 1fr; gap: 1rem; padding: .7rem 0;
        border-bottom: 1px solid #E8EDF3; align-items: baseline; }}
.seg:last-child {{ border-bottom: none; }}
.seg .meta {{ color: {MUTED}; font-size: .8rem; font-variant-numeric: tabular-nums; }}
.seg .spk {{ display:inline-block; font-weight:600; font-size:.74rem; padding: .05rem .5rem;
             border-radius: 99px; color: white; margin-bottom: .2rem; }}
.seg .txt {{ color: {INK}; font-size: 1.04rem; line-height: 1.6; }}
.seg .txt.ur {{ font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right;
               font-size: 1.3rem; line-height: 2.3; unicode-bidi: plaintext; }}

.strip {{ display:flex; flex-wrap: wrap; border: 1px solid {LINE}; border-radius: 12px;
          background: white; margin: .6rem 0 1.1rem 0; overflow: hidden; }}
.strip > div {{ flex: 1 1 150px; padding: .8rem 1.1rem; border-right: 1px solid #E8EDF3; }}
.strip > div:last-child {{ border-right: none; }}
.strip .k {{ color: {MUTED}; font-size: .8rem; }}
.strip .v {{ color: {INK}; font-size: 1.25rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.strip .s {{ color: {MUTED}; font-size: .78rem; }}

.empty {{ border: 1px dashed #C8D2DF; border-radius: 12px; padding: 1.4rem; color: {MUTED};
          text-align: center; background: white; }}
.fine {{ color: {MUTED}; font-size: .8rem; margin: .3rem 0 1rem 0; }}
:focus-visible {{ outline: 2px solid {TURQUOISE} !important; outline-offset: 2px; }}
@media (max-width: 640px) {{
  .seg {{ grid-template-columns: 1fr; gap: .15rem; }}
  .hero h1 {{ font-size: 1.75rem; }}
  .facts {{ grid-template-columns: 1fr 1fr; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, lede: str) -> None:
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(lede)}</p></div>',
                unsafe_allow_html=True)


def empty_state(text: str) -> None:
    st.markdown(f'<div class="empty">{html.escape(text)}</div>', unsafe_allow_html=True)


def fine_print(text: str) -> None:
    st.markdown(f'<div class="fine">{html.escape(text)}</div>', unsafe_allow_html=True)


def emotion_card(labels: list[str], probs: list[float]) -> str:
    order = sorted(zip(labels, probs), key=lambda x: -x[1])
    top, p = order[0]
    c = EMOTION_COLORS.get(top, COBALT)
    bars = "".join(
        f'<span>{html.escape(lab.capitalize())}</span>'
        f'<div class="track"><div class="fill" style="width:{q:.0%};background:{EMOTION_COLORS.get(lab, COBALT)}">'
        f'</div></div><span class="pct">{q:.0%}</span>' for lab, q in order)
    return (f'<div class="emo" style="--c:{c}"><div class="face">{EMOTION_EMOJI.get(top, "🎙️")}</div>'
            f'<div><div class="k">Emotion in the voice</div>'
            f'<div class="v">{html.escape(EMOTION_PHRASE.get(top, top.capitalize()))}</div>'
            f'<div class="conf">{p:.0%} model probability</div>'
            f'<div class="bars">{bars}</div></div></div>')


def facts(items: list[tuple[str, str, str]]) -> str:
    cells = "".join(f'<div class="fact"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div>'
                    f'<div class="s">{html.escape(s)}</div></div>' for k, v, s in items)
    return f'<div class="facts">{cells}</div>'


def strip(items: list[tuple[str, str, str]]) -> None:
    """A single summary row: (label, value, sub-caption)."""
    cells = "".join(
        f'<div><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div>'
        f'<div class="s">{html.escape(s)}</div></div>' for k, v, s in items)
    st.markdown(f'<div class="strip">{cells}</div>', unsafe_allow_html=True)


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):d}:{int(s):02d}"


def segment_html(seg: dict, speaker_colors: dict[str, str] | None = None) -> str:
    spk = seg.get("speaker")
    badge = ""
    if spk and spk != "—":
        color = (speaker_colors or {}).get(spk, COBALT)
        badge = f'<span class="spk" style="background:{color}">{html.escape(spk)}</span><br>'
    cls = "txt ur" if has_arabic(seg["text"]) else "txt"
    return (f'<div class="seg"><div class="meta">{badge}{fmt_time(seg["start"])} – {fmt_time(seg["end"])}</div>'
            f'<div class="{cls}">{html.escape(seg["text"])}</div></div>')


def has_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


PLOTLY_LAYOUT = dict(
    font=dict(family="Instrument Sans, system-ui, sans-serif", color=INK, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=30, b=10),
)
