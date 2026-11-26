"""UrduSpeech Intelligence - Streamlit web application.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import hashlib
import io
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
from urduspeech.config import ASR_MODEL, ASR_MODEL_FAST, MODELS_DIR, REPORTS_DIR, ROOT as PROJ_ROOT  # noqa: E402
from urduspeech.inference import pipeline as P  # noqa: E402

RESULTS = REPORTS_DIR / "results"
SAMPLES = PROJ_ROOT / "data" / "samples"
MAX_UPLOAD_MB = 25


def memory_limit_gb() -> float | None:
    """Container memory limit (cgroup v2 / v1), or None when unlimited or unknown."""
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(f).read_text().strip()
        except OSError:
            continue
        if v.isdigit() and int(v) < 1 << 50:
            return int(v) / 1e9
    return None


# Small hosted machines (e.g. Streamlit Community Cloud, ~2.7 GB) default to the lighter Whisper model.
_mem = memory_limit_gb()
LOW_MEMORY = _mem is not None and _mem < 4.0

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
        fig.add_vrect(x0=tr["start"], x1=tr["end"], fillcolor=c, opacity=0.13, line_width=0)
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=150, xaxis_title="time (s)",
                      yaxis=dict(visible=False), xaxis=dict(showgrid=False))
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
    e, a, cm = r["emotion"], r["analytics"], r["code_mixing"]
    lines = [f"# UrduSpeech Intelligence report: {name}", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')}. All values are model estimates and may be wrong.", "",
             "## Audio", f"- Duration: {a['duration_s']:.1f} s (speech {a['speech_s']:.1f} s)",
             f"- Median pitch: {a['f0_median_hz']:.0f} Hz" if a.get("f0_median_hz") else "- Pitch: not measurable",
             f"- Speaking rate: {a['words_per_min']:.0f} words/min" if a.get("words_per_min") else "", "",
             "## Emotion (acoustic model)", f"- Most likely: **{e['prediction']}**",
             *[f"- {lab}: {p:.1%}" for lab, p in zip(e["labels"], e["probs"])], "",
             "## Language mix (from transcript script)",
             f"- Urdu-script tokens: {cm['urdu_tokens']}, Latin-script tokens: {cm['english_tokens']}",
             f"- Code-Mixing Index: {cm['cmi']:.1f}", ""]
    if r.get("diarization"):
        lines += ["## Speakers (estimated)", f"- Estimated speakers: {r['diarization']['n_speakers']}", ""]
    lines += ["## Keywords", ", ".join(k["word"] for k in r["summary"]["keywords"]) or "—", "",
              "## Transcript", *[f"[{ui.fmt_time(s['start'])}] {s.get('speaker', '') or ''} {s['text']}"
                                 for s in r["segments"]]]
    return "\n".join(l for l in lines if l is not None)


def analyse(y: np.ndarray, asr_model: str, language: str | None, do_diar: bool) -> dict:
    out = {}
    with st.status("Analysing audio…", expanded=True) as status:
        st.write("1. Transcribing speech with Whisper")
        t0 = time.time()
        tr = P.transcribe(y, language=language, model_name=asr_model)
        out["transcript"] = tr
        st.write("2. Identifying spoken language per segment")
        # language ID with the small, fast Whisper-base head (one encoder pass per segment)
        out["lid"] = P.language_probs(y, tr["segments"][:25], model_name=ASR_MODEL_FAST)
        st.write("3. Estimating emotion across the recording")
        out["emotion"] = P.predict_emotion(y)
        st.write("4. Measuring pitch, pauses and speaking rate")
        out["analytics"] = P.speech_analytics(y, tr)
        segs = tr["segments"]
        if do_diar:
            st.write("5. Detecting speaker turns")
            out["diarization"] = P.diarize(y)
            segs = P.assign_speakers(segs, out["diarization"]["turns"])
        out["segments"] = segs
        out["code_mixing"] = P.code_mixing(tr["text"])
        out["summary"] = P.summarize(segs)
        out["elapsed_s"] = time.time() - t0
        status.update(label=f"Analysis finished in {out['elapsed_s']:.0f} s", state="complete", expanded=False)
    return out


# ------------------------------------------------------------------ pages
def page_analyze():
    ui.brand_header("Upload a recording of Urdu, Urdu–English or Pakistani-accented English speech. "
                    "You get a transcript, an emotion estimate over time, speaker turns, language mix and "
                    "speech statistics.")
    if not (MODELS_DIR / "ser_model.joblib").exists():
        ui.empty_state("The emotion model has not been trained yet. Run the project notebook to create "
                       "models/ser_model.joblib, then reload this page.")
        return

    with st.sidebar:
        st.subheader("Settings")
        asr_choice = st.radio("Transcription model", [ASR_MODEL, ASR_MODEL_FAST],
                              format_func=lambda m: {"openai/whisper-small": "Whisper small (more accurate)",
                                                     "openai/whisper-base": "Whisper base (faster)"}.get(m, m),
                              index=1 if LOW_MEMORY else 0,
                              help="This server has limited memory, so Whisper base is selected by default."
                              if LOW_MEMORY else None)
        lang_choice = st.radio("Transcription language", ["urdu", "auto"],
                               format_func=lambda x: {"urdu": "Urdu and Urdu–English mix",
                                                      "auto": "Detect automatically (for English)"}[x],
                               help="Measured on the UrduSpeech benchmark: forcing Urdu gives the lowest error on "
                                    "Urdu and code-switched speech, but writes English speech in Urdu script. "
                                    "Use automatic detection for mostly-English audio.")
        do_diar = st.toggle("Detect speaker turns", value=True)
        st.caption(f"Files up to {MAX_UPLOAD_MB} MB and {P.MAX_DURATION_S // 60} minutes. "
                   "WAV, MP3, M4A, OGG and FLAC are accepted.")

    col_up, col_sample = st.columns([3, 2])
    with col_up:
        up = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "ogg", "flac"],
                              label_visibility="collapsed")
    sample_path = None
    with col_sample:
        meta = SAMPLES / "samples.csv"
        if meta.exists():
            sm = pd.read_csv(meta)
            choice = st.selectbox("Or try a clip from the UrduSpeech dataset", ["—"] + sm.label.tolist())
            if choice != "—":
                sample_path = SAMPLES / sm.loc[sm.label == choice, "file"].iloc[0]

    if up is None and sample_path is None:
        ui.empty_state("Choose an audio file or a dataset sample to begin.")
        return

    if up is not None:
        data = up.getvalue()
        name = up.name
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"This file is {len(data) / 1e6:.1f} MB. Upload a file smaller than {MAX_UPLOAD_MB} MB.")
            return
    else:
        data = sample_path.read_bytes()
        name = sample_path.name

    key = hashlib.sha1(data).hexdigest()
    try:
        with tempfile.NamedTemporaryFile(suffix=Path(name).suffix, delete=False) as f:
            f.write(data)
        y = P.load_audio(f.name)
    except P.AudioError as e:
        st.error(f"{e} Try a different file.")
        return
    finally:
        os.unlink(f.name)

    st.audio(data)
    lang = None if lang_choice == "auto" else "urdu"
    cache_key = (key, asr_choice, lang, do_diar)
    res = st.session_state.get("results", {}).get(cache_key)
    if res is None:
        st.plotly_chart(waveform_fig(y), width="stretch", config={"displayModeBar": False})
        if not st.button("Analyse recording", type="primary"):
            return
        res = analyse(y, asr_choice, lang, do_diar)
        st.session_state.setdefault("results", {})[cache_key] = res

    render_results(name, y, res)


def render_results(name: str, y: np.ndarray, r: dict):
    e, a, cm = r["emotion"], r["analytics"], r["code_mixing"]
    top_p = max(e["probs"])
    ui.strip([
        ("Duration", f"{a['duration_s']:.1f} s", f"{a['speech_ratio']:.0%} speech"),
        ("Most likely emotion", e["prediction"].capitalize(), f"{top_p:.0%} model probability"),
        ("Speakers", str(r["diarization"]["n_speakers"]) if r.get("diarization") else "—",
         "estimated" if r.get("diarization") else "turn detection off"),
        ("English share", f"{cm['english_ratio']:.0%}", f"CMI {cm['cmi']:.0f}"),
        ("Speaking rate", f"{a['words_per_min']:.0f} wpm" if a.get("words_per_min") else "—", "words per minute of speech"),
    ])
    ui.notice("These are machine-learning estimates, not facts about the speaker. Emotion predictions in "
              f"particular are unreliable: the model's macro-F1 on held-out speakers is "
              f"{e.get('test_macro_f1') or float('nan'):.2f} (1.0 = perfect, 0.2 = chance for five classes).")
    turns = r["diarization"]["turns"] if r.get("diarization") else None
    st.plotly_chart(waveform_fig(y, turns=turns), width="stretch", config={"displayModeBar": False})

    tabs = st.tabs(["Transcript", "Emotion", "Speech & language", "Speakers", "Summary & report"])
    spk_colors = {f"Speaker {i + 1}": c for i, c in enumerate(ui.SPEAKER_COLORS)}

    with tabs[0]:
        segs = r["segments"]
        if not segs:
            ui.empty_state("No speech was recognised in this recording.")
        else:
            st.markdown("".join(ui.segment_html(s, spk_colors) for s in segs), unsafe_allow_html=True)
            c1, c2, _ = st.columns([1, 1, 3])
            c1.download_button("Download .txt", r["transcript"]["text"], file_name=f"{Path(name).stem}.txt")
            c2.download_button("Download .srt", to_srt(segs), file_name=f"{Path(name).stem}.srt")
            st.caption(f"Model: {r['transcript']['model']}. Whisper does not provide calibrated word-level "
                       "confidence, so none is shown. Expect errors on code-switched and noisy speech.")

    with tabs[1]:
        c1, c2 = st.columns([2, 3])
        dist = pd.DataFrame({"emotion": e["labels"], "probability": e["probs"]})
        fig = px.bar(dist, x="probability", y="emotion", orientation="h", color="emotion",
                     color_discrete_map=ui.EMOTION_COLORS, range_x=[0, 1])
        fig.update_layout(**ui.PLOTLY_LAYOUT, height=260, showlegend=False, xaxis_tickformat=".0%",
                          yaxis_title=None, title="Whole-recording distribution")
        c1.plotly_chart(fig, width="stretch")
        tl = pd.DataFrame(e["timeline"])
        if len(tl) > 1:
            long = tl.melt(id_vars=["start", "end"], var_name="emotion", value_name="p")
            long["t"] = (long.start + long.end) / 2
            fig2 = px.area(long, x="t", y="p", color="emotion", color_discrete_map=ui.EMOTION_COLORS)
            fig2.update_layout(**ui.PLOTLY_LAYOUT, height=260, yaxis_tickformat=".0%", xaxis_title="time (s)",
                               yaxis_title=None, title="Over time (6-s windows, 3-s hop; clips ≤11 s are scored whole)", legend_title=None)
            c2.plotly_chart(fig2, width="stretch")
        else:
            c2.info("The recording is shorter than one analysis window, so there is no timeline.")
        st.caption(f"Model: {e['model']}. Trained on short UrduSpeech clips whose emotion labels were derived "
                   "from LLM-written descriptions; see the Model results page.")

    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Pitch contour**")
            pt = pd.DataFrame({"t": a["pitch_times"], "f0": a["pitch_hz"]})
            fig = px.line(pt, x="t", y="f0")
            fig.update_traces(line_color=ui.TURQUOISE, connectgaps=False)
            fig.update_layout(**ui.PLOTLY_LAYOUT, height=240, xaxis_title="time (s)", yaxis_title="F0 (Hz)")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(pd.DataFrame({
                "measure": ["Median pitch", "Pitch range (5–95%)", "Pitch range", "Pauses", "Mean pause",
                            "Onset rate"],
                "value": [f"{a['f0_median_hz']:.0f} Hz" if a.get("f0_median_hz") else "—",
                          f"{a['f0_p5_hz']:.0f}–{a['f0_p95_hz']:.0f} Hz" if a.get("f0_p5_hz") else "—",
                          f"{a['f0_range_semitones']:.1f} semitones" if a.get("f0_range_semitones") else "—",
                          str(a["n_pauses"]), f"{a['mean_pause_s']:.2f} s",
                          f"{a['onset_rate_per_s']:.1f} /s"]}), hide_index=True, width="stretch")
        with c2:
            st.markdown("**Spoken language per segment (Whisper language ID)**")
            if r["lid"]:
                lid = pd.DataFrame(r["lid"])
                long = lid.melt(id_vars=["start", "end"], var_name="language", value_name="p")
                fig = px.bar(long, x="start", y="p", color="language",
                             color_discrete_map={"Urdu": ui.COBALT, "English": ui.TURMERIC,
                                                 "Hindi": "#9AA5B8", "Punjabi": ui.TURQUOISE})
                fig.update_layout(**ui.PLOTLY_LAYOUT, height=240, barmode="stack", yaxis_tickformat=".0%",
                                  xaxis_title="segment start (s)", yaxis_title=None, legend_title=None)
                st.plotly_chart(fig, width="stretch")
                st.caption("Spoken Urdu and Hindi sound nearly identical, so Hindi probability usually "
                           "reflects Urdu speech rather than a different language.")
            st.markdown("**Written code-mixing in the transcript**")
            st.write(f"{cm['urdu_tokens']} Urdu-script and {cm['english_tokens']} Latin-script tokens, "
                     f"{cm['switch_points']} switch points, Code-Mixing Index {cm['cmi']:.1f} (0 = one language).")
            if cm["english_words"]:
                st.markdown(" ".join(f'<span class="kw">{w}</span>' for w in dict.fromkeys(cm["english_words"]))
                            , unsafe_allow_html=True)
            st.caption("Whisper often writes English loanwords in Urdu script, so this undercounts English.")

    with tabs[3]:
        d = r.get("diarization")
        if not d:
            ui.empty_state("Speaker turn detection is off. Turn it on in the sidebar and analyse again.")
        elif not d["turns"]:
            ui.empty_state("No speech regions long enough for speaker analysis were found.")
        else:
            tdf = pd.DataFrame(d["turns"])
            tdf["duration"] = tdf.end - tdf.start
            fig = px.timeline(tdf.assign(s=pd.to_datetime(tdf.start, unit="s"), e=pd.to_datetime(tdf.end, unit="s")),
                              x_start="s", x_end="e", y="speaker", color="speaker",
                              color_discrete_map=spk_colors)
            fig.update_layout(**ui.PLOTLY_LAYOUT, height=80 + 40 * d["n_speakers"], showlegend=False,
                              xaxis_tickformat="%M:%S", yaxis_title=None)
            st.plotly_chart(fig, width="stretch")
            stats = tdf.groupby("speaker").agg(turns=("duration", "size"), talk_time_s=("duration", "sum"),
                                               mean_turn_s=("duration", "mean")).reset_index()
            stats["share"] = stats.talk_time_s / stats.talk_time_s.sum()
            st.dataframe(stats.style.format({"talk_time_s": "{:.1f}", "mean_turn_s": "{:.1f}", "share": "{:.0%}"}),
                         hide_index=True, width="stretch")
            dzs = read_json("diarization_summary.json")
            measured = (f" On test conversations built from UrduSpeech clips it found the right number of "
                        f"speakers {dzs['count_accuracy']:.0%} of the time, with "
                        f"{dzs['mean_speaker_error_rate']:.0%} of speech assigned to the wrong speaker.") if dzs else ""
            st.caption("Speakers are anonymous clusters of WavLM voice embeddings, not identities. "
                       "Overlapping speech and short interjections are often merged or split wrongly." + measured)

    with tabs[4]:
        s = r["summary"]
        st.markdown("**Most frequent content words**")
        if s["keywords"]:
            st.markdown(" ".join(
                f'<span class="kw"><span class="urdu-inline">{k["word"]}</span> · {k["count"]}</span>'
                for k in s["keywords"]), unsafe_allow_html=True)
        else:
            st.write("—")
        st.markdown("**Key statements** (segments densest in those words)")
        if s["key_statements"]:
            st.markdown("".join(ui.segment_html(x, spk_colors) for x in s["key_statements"]),
                        unsafe_allow_html=True)
        else:
            st.write("—")
        st.caption("Extractive analysis by word frequency; no generative model is used, so nothing is invented.")
        report = {"file": name, **{k: v for k, v in r.items() if k != "analytics"},
                  "analytics": {k: v for k, v in r["analytics"].items() if not k.startswith("pitch_")}}
        c1, c2, _ = st.columns([1, 1, 3])
        c1.download_button("Download report (.md)", report_markdown(name, r), file_name=f"{Path(name).stem}_report.md")
        c2.download_button("Download data (.json)", json.dumps(report, ensure_ascii=False, indent=2, default=float),
                           file_name=f"{Path(name).stem}_analysis.json")


def page_results():
    st.title("Model results")
    st.markdown('<div class="lede">Every number here was produced by the project notebook on a held-out '
                'test set of speakers the models never saw during training.</div>', unsafe_allow_html=True)
    comp = read_csv("model_comparison.csv")
    if comp is None:
        ui.empty_state("No results yet. Run notebooks/UrduSpeech_Intelligence.ipynb to generate them.")
        return
    st.subheader("Speech emotion recognition: all models")
    comp = comp.sort_values("f1_macro")
    fig = px.bar(comp, x="f1_macro", y="model", color="family", orientation="h",
                 color_discrete_map={"Traditional ML": ui.TURQUOISE, "Pretrained transformer": ui.COBALT},
                 hover_data=["accuracy", "f1_weighted", "features"])
    fig.add_vline(x=0.2, line_dash="dot", line_color=ui.MUTED, annotation_text="chance")
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=60 + 32 * len(comp), xaxis_title="macro-F1 (test)",
                      yaxis_title=None, legend_title=None)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(comp.sort_values("f1_macro", ascending=False)[
        ["model", "family", "features", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]]
        .style.format({c: "{:.3f}" for c in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]}),
        hide_index=True, width="stretch")

    full = read_json("metrics_full.json") or {}
    if full:
        st.subheader("Confusion matrix and per-class scores")
        pick = st.selectbox("Model", list(full), index=list(full).index(comp.iloc[-1].model) if comp.iloc[-1].model in full else 0)
        m = full[pick]
        c1, c2 = st.columns(2)
        cmx = np.array(m["confusion_matrix"])
        norm = cmx / cmx.sum(1, keepdims=True).clip(1)
        fig = px.imshow(norm, x=m["labels"], y=m["labels"], text_auto=".0%", color_continuous_scale="Blues",
                        labels=dict(x="predicted", y="true", color="row %"))
        fig.update_layout(**ui.PLOTLY_LAYOUT, height=380, coloraxis_showscale=False)
        c1.plotly_chart(fig, width="stretch")
        pc = pd.DataFrame([{"class": c, **{k: m["per_class"][c][k] for k in ["precision", "recall", "f1-score"]}}
                           for c in m["labels"]]).melt(id_vars="class", var_name="metric")
        fig = px.bar(pc, x="class", y="value", color="metric", barmode="group",
                     color_discrete_sequence=[ui.COBALT, ui.TURQUOISE, ui.TURMERIC])
        fig.update_layout(**ui.PLOTLY_LAYOUT, height=380, yaxis_range=[0, 1], legend_title=None, yaxis_title=None)
        c2.plotly_chart(fig, width="stretch")

    sub = read_csv("exp4_per_subset.csv")
    if sub is not None:
        st.subheader("Performance by speech subset")
        fig = px.bar(sub, x="model", y="f1_macro", color="subset", barmode="group",
                     color_discrete_map={"US-Std": ui.COBALT, "US-CS": ui.TURQUOISE, "US-EngPk": ui.TURMERIC},
                     hover_data=["n_test", "accuracy"])
        fig.update_layout(**ui.PLOTLY_LAYOUT, height=360, yaxis_title="macro-F1", xaxis_title=None, legend_title=None)
        st.plotly_chart(fig, width="stretch")

    sc = read_csv("split_comparison.csv")
    if sc is not None:
        st.subheader("Speaker-independent vs random split")
        st.dataframe(sc.style.format({c: "{:.3f}" for c in sc.columns if sc[c].dtype.kind == "f"}),
                     hide_index=True, width="stretch")

    asr = read_csv("asr_results.csv")
    if asr is not None:
        st.subheader("Transcription accuracy on the manually corrected benchmark")
        fig = px.bar(asr[asr.subset != "all"], x="subset", y="wer", color="model", barmode="group",
                     facet_col="language", color_discrete_sequence=[ui.TURQUOISE, ui.COBALT],
                     hover_data=["cer", "n"])
        fig.update_layout(**ui.PLOTLY_LAYOUT, height=340, yaxis_title="WER (lower is better)", legend_title=None)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(asr.style.format({"wer": "{:.3f}", "cer": "{:.3f}"}), hide_index=True, width="stretch")


def page_dataset():
    st.title("The UrduSpeech dataset")
    st.markdown('<div class="lede">ASLP-lab/UrduSpeech: 156 hours of Pakistani speech from YouTube and PTV, '
                'with transcripts and twelve LLM-written paralinguistic descriptions per clip (CC BY 4.0). '
                'Statistics below are computed from the full metadata of all clips.</div>', unsafe_allow_html=True)
    ds = read_json("dataset_stats.json")
    if ds is None:
        ui.empty_state("Dataset statistics have not been generated yet. Run the project notebook.")
        return
    ui.strip([("Corpus clips", f"{ds['n_corpus']:,}", "with annotations"),
              ("Hours", f"{ds['hours_corpus']:.0f}", "of annotated corpus audio"),
              ("Distinct emotion descriptions", f"{ds['n_unique_emotion_strings']:,}", "free-text"),
              ("Mapped to 5 classes", f"{ds['n_mapped']:,}", f"{ds['n_mapped'] / ds['n_corpus']:.0%} of clips"),
              ("Speaker groups", f"{ds['n_speaker_groups']:,}", "subset × category × ID")])
    c1, c2 = st.columns(2)
    sc = pd.DataFrame(ds["subset_category"])
    fig = px.bar(sc, x="category", y="hours", color="subset",
                 color_discrete_map={"US-Std": ui.COBALT, "US-CS": ui.TURQUOISE, "US-EngPk": ui.TURMERIC})
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=360, title="Hours by category", legend_title=None, xaxis_title=None)
    c1.plotly_chart(fig, width="stretch")
    em = pd.DataFrame(ds["emotion_mapping"])
    fig = px.bar(em, x="count", y="label", color="subset", orientation="h",
                 color_discrete_map={"US-Std": ui.COBALT, "US-CS": ui.TURQUOISE, "US-EngPk": ui.TURMERIC})
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=360, title="Emotion description → class", legend_title=None,
                      yaxis_title=None)
    c2.plotly_chart(fig, width="stretch")
    st.subheader("Most common emotion descriptions")
    st.dataframe(pd.DataFrame(ds["top_emotion_strings"]), hide_index=True, width="stretch")
    st.subheader("Experimental subset")
    st.dataframe(pd.DataFrame(ds["subset_counts"]), hide_index=True, width="stretch")


def page_about():
    st.title("About and limitations")
    st.markdown("""
UrduSpeech Intelligence is a semester project for **Machine Learning Fundamentals (AIC354)**. It compares
traditional machine-learning classifiers on hand-crafted acoustic features with pretrained speech transformers
for recognising emotion in Pakistani speech, and wraps the resulting models in this application.

### How each feature works
| Feature | Method |
|---|---|
| Transcription | OpenAI Whisper (small or base), evaluated by WER/CER on the UrduSpeech manual benchmark |
| Emotion | Classifier trained in this project on UrduSpeech (see Model results) |
| Language ID | Whisper's language-identification head per transcript segment |
| Code-mixing | Script-based token tagging and the Code-Mixing Index (Das & Gambäck, 2014) |
| Pitch | Probabilistic YIN (pYIN) F0 tracking |
| Speaker turns | Energy VAD, ECAPA-TDNN speaker embeddings (SpeechBrain), agglomerative clustering |
| Summary | Extractive keyword frequency; no generative model |

### Limitations
- An emotion prediction is not evidence of what someone feels. It is an estimate of how a model trained on
  media speech would label the voice.
- The training labels were produced by mapping free-text descriptions written by Gemini 2.5 Pro to five
  classes. They contain errors, and the model learns those errors too.
- Speech recognition makes mistakes, especially with Urdu–English code-switching, regional accents and noise.
- Spoken Urdu and Hindi are acoustically very close; language ID often confuses them.
- Speaker turn detection fails when people interrupt each other or talk at the same time.
- The data comes from TV and YouTube, so performance on phone calls or casual conversation is unknown.
- Accent and gender-related outputs can be biased toward the most frequent groups in the data.

### Responsible use
Do not use this system to make decisions about people (hiring, grading, security, health, legal matters).
It does not and must not be used to identify who is speaking.

### Data and models
- Dataset: Haq, A. N. ul, Zhu, Z., Hu, J., He, C., & Xie, L. (2026). *UrduSpeech: A 156-Hour Urdu Speech
  Corpus with 12-Dimension Paralinguistic Annotations.* arXiv:2605.17846. CC BY 4.0.
- Whisper: Radford et al. (2023), *Robust Speech Recognition via Large-Scale Weak Supervision*, ICML.
- WavLM: Chen et al. (2022), IEEE JSTSP. XLS-R: Babu et al. (2022), Interspeech.
""")


nav = st.navigation([
    st.Page(page_analyze, title="Analyse audio", icon="🎙️", default=True),
    st.Page(page_results, title="Model results", icon="📊", url_path="results"),
    st.Page(page_dataset, title="Dataset", icon="🗂️", url_path="dataset"),
    st.Page(page_about, title="About & limitations", icon="ℹ️", url_path="about"),
])
nav.run()
