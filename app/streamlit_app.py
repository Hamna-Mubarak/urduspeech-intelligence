"""UrduSpeech Intelligence - Streamlit web application.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import ui  # noqa: E402
from urduspeech.config import ASR_MODEL_APP, MODELS_DIR, REPORTS_DIR, ROOT as PROJ_ROOT  # noqa: E402
from urduspeech.inference import pipeline as P  # noqa: E402

RESULTS = REPORTS_DIR / "results"
SAMPLES = PROJ_ROOT / "data" / "samples"
MAX_UPLOAD_MB = 25

st.set_page_config(page_title="UrduSpeech Intelligence", page_icon="🎙️", layout="wide")
ui.inject_css()


# ------------------------------------------------------------------ helpers
def read_csv(name: str) -> pd.DataFrame | None:
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def read_json(name: str):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def waveform_fig(y: np.ndarray, sr: int = 16000, turns: list[dict] | None = None) -> go.Figure:
    n = 1600
    hop = max(1, len(y) // n)
    yy = y[: hop * (len(y) // hop)].reshape(-1, hop)
    t = np.arange(len(yy)) * hop / sr
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[yy.max(1), yy.min(1)[::-1]], fill="toself",
                             line=dict(width=0.6, color=ui.COBALT), fillcolor="rgba(42,75,155,.55)",
                             hoverinfo="skip", showlegend=False))
    colors = {}
    for tr in turns or []:
        c = colors.setdefault(tr["speaker"], ui.SPEAKER_COLORS[len(colors) % len(ui.SPEAKER_COLORS)])
        fig.add_vrect(x0=tr["start"], x1=tr["end"], fillcolor=c, opacity=0.16, line_width=0)
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=120, yaxis=dict(visible=False),
                      xaxis=dict(showgrid=False, ticksuffix=" s"))
    fig.update_layout(margin=dict(l=10, r=10, t=6, b=6))
    return fig


def to_srt(segments: list[dict]) -> str:
    def ts(x):
        h, r = divmod(x, 3600)
        m, s = divmod(r, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"
    return "\n".join(f"{i}\n{ts(s['start'])} --> {ts(s['end'])}\n"
                     f"{(s.get('speaker') + ': ') if s.get('speaker') not in (None, '—') else ''}{s['text']}\n"
                     for i, s in enumerate(segments, 1))


def report_markdown(name: str, r: dict) -> str:
    e, a = r["emotion"], r["analytics"]
    lines = [f"# UrduSpeech Intelligence report: {name}", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')}. All values are model estimates and may be wrong.", "",
             "## Audio", f"- Duration: {a['duration_s']:.1f} s (speech {a['speech_s']:.1f} s)",
             f"- Median pitch: {a['f0_median_hz']:.0f} Hz" if a.get("f0_median_hz") else "- Pitch: not measurable",
             f"- Speaking rate: {a['words_per_min']:.0f} words/min" if a.get("words_per_min") else "", "",
             "## Emotion (acoustic model)", f"- Most likely: **{e['prediction']}**",
             *[f"- {lab}: {p:.1%}" for lab, p in zip(e["labels"], e["probs"])], ""]
    if r.get("diarization"):
        lines += ["## Speakers (estimated)", f"- Estimated speakers: {r['diarization']['n_speakers']}", ""]
    lines += ["## Transcript", f"_{r['transcript'].get('model_label', r['transcript']['model'])}_", "",
              *[f"[{ui.fmt_time(s['start'])}] {s.get('speaker', '') or ''} {s['text']}" for s in r["segments"]]]
    return "\n".join(lines)


def analyse(y: np.ndarray) -> dict:
    out = {}
    with st.status("Listening to the recording…", expanded=True) as status:
        t0 = time.time()
        st.write("Writing down what is said")
        tr = P.transcribe(y, language="urdu", model_name=ASR_MODEL_APP)
        tr["note"] = transcript_note()
        out["transcript"] = tr
        st.write("Reading the emotion in the voice")
        out["emotion"] = P.predict_emotion(y)
        st.write("Measuring pitch, pauses and pace")
        out["analytics"] = P.speech_analytics(y, tr)
        st.write("Telling the speakers apart")
        out["diarization"] = P.diarize(y)
        out["segments"] = P.assign_speakers(tr["segments"], out["diarization"]["turns"])
        out["elapsed_s"] = time.time() - t0
        status.update(label=f"Done in {out['elapsed_s']:.0f} seconds", state="complete", expanded=False)
    return out


def transcript_note() -> str:
    """Accuracy statement read from the benchmark results (never hard-coded)."""
    asr = read_csv("asr_results.csv")
    base = "Transcribed by Whisper large-v3-turbo (int8). "
    if asr is not None:
        t = asr[(asr.model == "whisper-large-v3-turbo") & (asr.language == "urdu")].set_index("subset").wer
        if {"US-Std", "US-CS"} <= set(t.index):
            return base + (f"On the UrduSpeech benchmark it gets about {1 - t['US-Std']:.0%} of words right in "
                           f"standard Urdu and {1 - t['US-CS']:.0%} in Urdu–English mixed speech; casual or noisy "
                           "recordings are harder.")
    return base + "Expect mistakes on casual, noisy or mixed-language speech."


# ------------------------------------------------------------------ analyse page
def get_audio() -> tuple[bytes, str] | None:
    source = st.segmented_control("Audio source", ["Upload a file", "Record your voice", "Try an example"],
                                  default="Upload a file", label_visibility="collapsed")
    if source == "Record your voice":
        rec = st.audio_input("Press the microphone, speak, then press stop", sample_rate=16000)
        return (rec.getvalue(), "recording.wav") if rec else None
    if source == "Try an example":
        meta = SAMPLES / "samples.csv"
        if not meta.exists():
            ui.empty_state("No example clips are bundled with this copy of the app.")
            return None
        sm = pd.read_csv(meta)
        sm["short"] = sm.file.str.replace(".wav", "", regex=False).map(
            lambda f: {"neutral_US-CS_interview": "Interview", "happy_US-CS_comedy": "Comedy (happy)",
                       "angry_US-CS_comedy": "Comedy (angry)", "sad_US-CS_poetry": "Poetry (sad)",
                       "fear_US-CS_drama": "Drama (fear)", "two_speakers_US-CS": "Two speakers"}.get(f, f))
        pick = st.pills("Example clips from the UrduSpeech dataset", sm.short.tolist())
        if not pick:
            st.caption("Each example is a real clip from the dataset, with the emotion it is labelled with.")
            return None
        f = sm.loc[sm.short == pick, "file"].iloc[0]
        return (SAMPLES / f).read_bytes(), f
    up = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "ogg", "flac", "opus"],
                          label_visibility="collapsed",
                          help=f"Up to {MAX_UPLOAD_MB} MB and {P.MAX_DURATION_S // 60} minutes.")
    if up is None:
        return None
    data = up.getvalue()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"This file is {len(data) / 1e6:.1f} MB. Upload a file smaller than {MAX_UPLOAD_MB} MB.")
        return None
    return data, up.name


def page_analyze():
    ui.hero("UrduSpeech Intelligence",
            "Upload or record Urdu, Urdu–English or Pakistani English speech. Find out what was said, "
            "how it sounds and who is speaking.")
    if not (MODELS_DIR / "ser_model.joblib").exists():
        ui.empty_state("The emotion model has not been trained yet. Run the project notebook to create "
                       "models/ser_model.joblib, then reload this page.")
        return

    got = get_audio()
    if got is None:
        return
    data, name = got
    try:
        with tempfile.NamedTemporaryFile(suffix=Path(name).suffix or ".wav", delete=False) as f:
            f.write(data)
        y = P.load_audio(f.name)
    except P.AudioError as e:
        st.error(f"{e} Try a different file.")
        return
    finally:
        os.unlink(f.name)

    st.audio(data)
    key = hashlib.sha1(data).hexdigest()
    res = st.session_state.get("results", {}).get(key)
    if res is None:
        if not st.button("Analyse recording", type="primary", icon="✨"):
            return
        res = analyse(y)
        st.session_state.setdefault("results", {})[key] = res
    render_results(name, y, res)


def render_results(name: str, y: np.ndarray, r: dict):
    e, a, d = r["emotion"], r["analytics"], r.get("diarization") or {"n_speakers": 0, "turns": []}
    st.divider()
    c1, c2 = st.columns([1.15, 1], gap="medium")
    c1.markdown(ui.emotion_card(e["labels"], e["probs"]), unsafe_allow_html=True)
    nsp = d["n_speakers"]
    c2.markdown(ui.facts([
        ("Speakers", str(nsp) if nsp else "—", "voices detected"),
        ("Length", f"{a['duration_s']:.0f} s" if a["duration_s"] >= 10 else f"{a['duration_s']:.1f} s",
         f"{a['speech_ratio']:.0%} of it is speech"),
        ("Pace", f"{a['words_per_min']:.0f}" if a.get("words_per_min") else "—", "words per minute"),
        ("Voice pitch", f"{a['f0_median_hz']:.0f} Hz" if a.get("f0_median_hz") else "—", "median"),
    ]), unsafe_allow_html=True)
    st.plotly_chart(waveform_fig(y, turns=d["turns"]), width="stretch", config={"displayModeBar": False})
    ui.fine_print(f"Estimates from models trained in this project; they can be wrong. The emotion model scores "
                  f"{e.get('test_macro_f1') or float('nan'):.2f} macro-F1 on speakers it never saw "
                  "(1.0 is perfect, 0.2 is guessing).")

    spk_colors = {f"Speaker {i + 1}": c for i, c in enumerate(ui.SPEAKER_COLORS)}
    t_tr, t_em, t_sp, t_vo = st.tabs(["Transcript", "Emotion over time", "Speakers", "Voice"])

    with t_tr:
        segs = r["segments"]
        if not segs:
            ui.empty_state("No speech was recognised in this recording.")
        else:
            with st.container(border=True):
                st.markdown("".join(ui.segment_html(s, spk_colors if nsp > 1 else None) for s in segs),
                            unsafe_allow_html=True)
            st.caption(r["transcript"].get("note", ""))
            b1, b2, b3, _ = st.columns([1, 1, 1.3, 2])
            b1.download_button("Transcript .txt", "\n".join(s["text"] for s in segs),
                               file_name=f"{Path(name).stem}.txt", icon="📄")
            b2.download_button("Subtitles .srt", to_srt(segs), file_name=f"{Path(name).stem}.srt", icon="🎬")
            b3.download_button("Full report .md", report_markdown(name, r),
                               file_name=f"{Path(name).stem}_report.md", icon="📝")

    with t_em:
        tl = pd.DataFrame(e["timeline"])
        if len(tl) > 1:
            long = tl.melt(id_vars=["start", "end"], var_name="emotion", value_name="p")
            long["t"] = (long.start + long.end) / 2
            fig = px.area(long, x="t", y="p", color="emotion", color_discrete_map=ui.EMOTION_COLORS)
            fig.update_layout(**ui.PLOTLY_LAYOUT, height=300, yaxis_tickformat=".0%", xaxis_ticksuffix=" s",
                              xaxis_title=None, yaxis_title=None, legend_title=None,
                              legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")
            st.caption("The recording is scored in 6-second windows, so you can see the emotion change.")
        else:
            ui.empty_state("This recording is short, so it is scored as a whole. Longer recordings (over 11 "
                           "seconds) show how the emotion changes over time.")

    with t_sp:
        if not d["turns"]:
            ui.empty_state("No speech regions long enough for speaker analysis were found.")
        else:
            tdf = pd.DataFrame(d["turns"])
            tdf["duration"] = tdf.end - tdf.start
            fig = px.timeline(tdf.assign(s=pd.to_datetime(tdf.start, unit="s"), e=pd.to_datetime(tdf.end, unit="s")),
                              x_start="s", x_end="e", y="speaker", color="speaker", color_discrete_map=spk_colors)
            fig.update_layout(**ui.PLOTLY_LAYOUT, height=90 + 42 * nsp, showlegend=False,
                              xaxis_tickformat="%M:%S", yaxis_title=None)
            st.plotly_chart(fig, width="stretch")
            stats = tdf.groupby("speaker").agg(turns=("duration", "size"), talk=("duration", "sum")).reset_index()
            stats["share"] = stats.talk / stats.talk.sum()
            cols = st.columns(min(len(stats), 4))
            for col, row in zip(cols, stats.itertuples()):
                col.metric(row.speaker, f"{row.share:.0%} of talk", f"{row.talk:.0f} s in {row.turns} turns",
                           delta_color="off")
            dzs = read_json("diarization_summary.json")
            if dzs:
                st.caption(f"Speakers are told apart by their voices, not identified. On test conversations it found "
                           f"the right number of speakers {dzs['count_accuracy']:.0%} of the time.")

    with t_vo:
        pt = pd.DataFrame({"t": a["pitch_times"], "f0": a["pitch_hz"]})
        fig = px.line(pt, x="t", y="f0")
        fig.update_traces(line_color=ui.TURQUOISE, connectgaps=False)
        fig.update_layout(**ui.PLOTLY_LAYOUT, height=240, xaxis_ticksuffix=" s", xaxis_title=None,
                          yaxis_title="pitch (Hz)", title="Pitch over time")
        st.plotly_chart(fig, width="stretch")
        ui.strip([
            ("Pitch range", f"{a['f0_p5_hz']:.0f}–{a['f0_p95_hz']:.0f} Hz" if a.get("f0_p5_hz") else "—",
             f"{a['f0_range_semitones']:.1f} semitones" if a.get("f0_range_semitones") else ""),
            ("Pauses", str(a["n_pauses"]), f"average {a['mean_pause_s']:.2f} s"),
            ("Speech", f"{a['speech_s']:.1f} s", f"of {a['duration_s']:.1f} s"),
        ])


# ------------------------------------------------------------------ project results page
def section_models():
    comp = read_csv("model_comparison.csv")
    if comp is None:
        ui.empty_state("No results yet. Run notebooks/UrduSpeech_Intelligence.ipynb to generate them.")
        return
    best = comp.sort_values("f1_macro").iloc[-1]
    best_cl = comp[comp.family == "Traditional ML"].sort_values("f1_macro").iloc[-1]
    ui.strip([("Best model", best.model, f"macro-F1 {best.f1_macro:.3f}"),
              ("Best traditional ML", best_cl.model, f"macro-F1 {best_cl.f1_macro:.3f}"),
              ("Emotion classes", "5", "neutral, happy, angry, sad, fear"),
              ("Chance level", "0.20", "macro-F1 of random guessing")])
    comp = comp.sort_values("f1_macro")
    fig = px.bar(comp, x="f1_macro", y="model", color="family", orientation="h",
                 color_discrete_map={"Traditional ML": ui.TURQUOISE, "Pretrained transformer": ui.COBALT},
                 hover_data=["accuracy", "f1_weighted", "features"])
    fig.add_vline(x=0.2, line_dash="dot", line_color=ui.MUTED, annotation_text="chance")
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=60 + 30 * len(comp), xaxis_title="macro-F1 on unseen speakers",
                      yaxis_title=None, legend_title=None, legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    full = read_json("metrics_full.json") or {}
    if full:
        st.subheader("Where the best model goes wrong")
        m = full.get(best.model) or next(iter(full.values()))
        cmx = np.array(m["confusion_matrix"])
        norm = cmx / cmx.sum(1, keepdims=True).clip(1)
        fig = px.imshow(norm, x=m["labels"], y=m["labels"], text_auto=".0%", color_continuous_scale="Blues",
                        labels=dict(x="predicted", y="true", color="row %"))
        fig.update_layout(**ui.PLOTLY_LAYOUT, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
    with st.expander("All models and metrics"):
        st.dataframe(comp.sort_values("f1_macro", ascending=False)[
            ["model", "family", "features", "accuracy", "precision_macro", "recall_macro", "f1_macro"]]
            .style.format({c: "{:.3f}" for c in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]}),
            hide_index=True, width="stretch")
        sc = read_csv("split_comparison.csv")
        if sc is not None:
            st.markdown("**Speaker-independent vs random split**")
            st.dataframe(sc.style.format({c: "{:.3f}" for c in sc.columns if sc[c].dtype.kind == "f"}),
                         hide_index=True, width="stretch")


def section_asr():
    asr = read_csv("asr_results.csv")
    if asr is None:
        ui.empty_state("Transcription has not been evaluated yet.")
        return
    st.markdown('<div class="lede">Word error rate (WER) on the manually corrected UrduSpeech benchmark: the share '
                'of words the model gets wrong. Lower is better.</div>', unsafe_allow_html=True)
    asr = asr[asr.subset != "all"].assign(setting=lambda d: d.model.str.replace("openai/", "") + " · " + d.language)
    fig = px.bar(asr, x="subset", y="wer", color="setting", barmode="group",
                 color_discrete_sequence=[ui.COBALT, ui.TURQUOISE, ui.TURMERIC, "#7A5BA6", "#C2473A", "#8A94A6"],
                 hover_data=["cer", "n"])
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=360, yaxis_tickformat=".0%", yaxis_title="WER",
                      xaxis_title=None, legend_title=None)
    st.plotly_chart(fig, width="stretch")
    with st.expander("Table"):
        st.dataframe(asr.drop(columns="setting").style.format({"wer": "{:.3f}", "cer": "{:.3f}"}),
                     hide_index=True, width="stretch")


def section_dataset():
    ds = read_json("dataset_stats.json")
    if ds is None:
        ui.empty_state("Dataset statistics have not been generated yet. Run the project notebook.")
        return
    st.markdown('<div class="lede">ASLP-lab/UrduSpeech: 156 hours of Pakistani speech from YouTube and PTV, with '
                'transcripts and AI-written descriptions of each clip (CC BY 4.0).</div>', unsafe_allow_html=True)
    ui.strip([("Clips", f"{ds['n_corpus']:,}", "with annotations"),
              ("Hours", f"{ds['hours_corpus']:.0f}", "of audio"),
              ("Mapped to 5 emotions", f"{ds['n_mapped']:,}", f"{ds['n_mapped'] / ds['n_corpus']:.0%} of clips"),
              ("Speaker groups", f"{ds['n_speaker_groups']:,}", "used for the split")])
    c1, c2 = st.columns(2)
    sc = pd.DataFrame(ds["subset_category"])
    fig = px.bar(sc, x="category", y="hours", color="subset",
                 color_discrete_map={"US-Std": ui.COBALT, "US-CS": ui.TURQUOISE, "US-EngPk": ui.TURMERIC})
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=340, title="Hours by category", legend_title=None, xaxis_title=None)
    c1.plotly_chart(fig, width="stretch")
    em = pd.DataFrame(ds["emotion_mapping"])
    fig = px.bar(em, x="count", y="label", color="subset", orientation="h",
                 color_discrete_map={"US-Std": ui.COBALT, "US-CS": ui.TURQUOISE, "US-EngPk": ui.TURMERIC})
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=340, title="Clips per emotion", legend_title=None,
                      yaxis_title=None)
    c2.plotly_chart(fig, width="stretch")


def section_about():
    st.markdown("""
UrduSpeech Intelligence is a semester project for **Machine Learning Fundamentals (AIC354)**. It compares
traditional machine-learning classifiers on hand-crafted acoustic features with pretrained speech transformers
for recognising emotion in Pakistani speech, and puts the best model into this app.

| Feature | How it works |
|---|---|
| Transcript | OpenAI Whisper large-v3-turbo, int8 on CPU via faster-whisper (accuracy in the Transcription tab) |
| Emotion | Whisper-base audio embeddings + logistic regression, trained in this project |
| Speakers | Speech detection, ECAPA-TDNN voice embeddings (SpeechBrain), clustering |
| Voice | Pitch tracking (pYIN), pauses and speaking rate |

**Limitations.** An emotion prediction is not evidence of what someone feels. The training labels come from
AI-written descriptions mapped to five classes and contain errors. Speech recognition makes mistakes, especially
with casual speech, code-switching, accents and noise. Speaker detection fails when people talk over each other.
The data is TV and YouTube speech, so phone recordings are harder.

**Responsible use.** Do not use this system to make decisions about people, and do not use it to identify who is
speaking.

**References.** Haq et al. (2026), *UrduSpeech*, arXiv:2605.17846 · Radford et al. (2023), *Whisper*, ICML ·
Desplanques et al. (2020), *ECAPA-TDNN*, Interspeech · Ravanelli et al. (2021), *SpeechBrain*.
""")


def page_results():
    ui.hero("Project results", "Every number here comes from the project notebook, measured on speakers the "
                               "models never saw during training.")
    t1, t2, t3, t4 = st.tabs(["Emotion models", "Transcription", "Dataset", "About"])
    with t1:
        section_models()
    with t2:
        section_asr()
    with t3:
        section_dataset()
    with t4:
        section_about()


nav = st.navigation([
    st.Page(page_analyze, title="Analyse", icon="🎙️", default=True),
    st.Page(page_results, title="Project results", icon="📊", url_path="results"),
], position="top")
nav.run()
