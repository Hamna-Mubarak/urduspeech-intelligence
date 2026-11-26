"""Reusable inference pipeline used by the web app.

Every function here runs a real model or a real signal-processing algorithm;
nothing is hard-coded. Components:

  load_audio            decode any ffmpeg-readable file -> 16 kHz mono float32
  transcribe            Whisper ASR with segment timestamps
  language_probs        Whisper language-ID probabilities (ur / en / hi / pa) per segment
  code_mixing           script-based Code-Mixing Index of a transcript
  predict_emotion       trained SER model (whole clip + sliding-window timeline)
  speech_analytics      duration, speech ratio, pitch, speaking rate, pauses
  diarize               VAD + WavLM x-vectors + agglomerative clustering
  summarize             extractive keywords / key statements
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import joblib
import librosa
import numpy as np

from urduspeech.config import ASR_MODEL, MODELS_DIR, SAMPLE_RATE

MAX_DURATION_S = 600  # 10 minutes


# ------------------------------------------------------------------ audio
class AudioError(ValueError):
    pass


def load_audio(path: str, max_duration: float = MAX_DURATION_S) -> np.ndarray:
    """Decode with ffmpeg (WAV/MP3/M4A/OGG/FLAC...) to 16 kHz mono."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-t", str(max_duration + 1),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True)
    if proc.returncode != 0:
        raise AudioError(f"Could not decode audio: {proc.stderr.decode(errors='ignore')[:200]}")
    y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if len(y) < SAMPLE_RATE * 0.5:
        raise AudioError("Audio is shorter than 0.5 s or contains no decodable samples.")
    if len(y) > SAMPLE_RATE * max_duration:
        raise AudioError(f"Audio is longer than the {max_duration // 60:.0f}-minute limit.")
    if np.abs(y).max() < 1e-4:
        raise AudioError("Audio appears to be silent.")
    return y


def speech_intervals(y: np.ndarray, top_db: float = 35, min_gap: float = 0.3) -> np.ndarray:
    """Energy-based voice activity: (start, end) sample intervals, merging
    gaps shorter than `min_gap` seconds."""
    iv = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)
    if len(iv) == 0:
        return iv
    merged = [list(iv[0])]
    for s, e in iv[1:]:
        if s - merged[-1][1] < min_gap * SAMPLE_RATE:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return np.array(merged)


# ------------------------------------------------------------------ ASR
@lru_cache(maxsize=2)
def _whisper(model_name: str = ASR_MODEL):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    torch.set_num_threads(max(1, torch.get_num_threads()))
    proc = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name).eval()
    return proc, model


def is_ct2(model_name: str) -> bool:
    """CTranslate2 (faster-whisper) checkpoints, run with int8 weights on CPU."""
    return "ct2" in model_name.lower() or "faster-whisper" in model_name.lower()


@lru_cache(maxsize=1)
def _fw(model_name: str):
    import os
    from faster_whisper import WhisperModel
    threads = int(os.environ.get("URDUSPEECH_ASR_THREADS", min(8, os.cpu_count() or 2)))
    return WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)


def _transcribe_ct2(y: np.ndarray, language: str | None, model_name: str) -> dict:
    lang = {"urdu": "ur", "english": "en"}.get(language, language) if language else None
    segs, _ = _fw(model_name).transcribe(y, language=lang, task="transcribe", beam_size=5,
                                         condition_on_previous_text=False, vad_filter=True,
                                         vad_parameters={"min_silence_duration_ms": 300})
    segments = []
    for s in segs:
        text = collapse_repeats(s.text.strip())
        if not text:
            continue
        if segments and text == segments[-1]["text"]:   # Whisper hallucination: same segment emitted twice
            segments[-1]["end"] = min(float(s.end), len(y) / SAMPLE_RATE)
            continue
        segments.append({"start": float(s.start), "end": min(float(s.end), len(y) / SAMPLE_RATE), "text": text})
    return {"text": " ".join(s["text"] for s in segments), "segments": segments, "model": model_name,
            "language_forced": language}


def transcribe(y: np.ndarray, language: str | None = "urdu", model_name: str = ASR_MODEL) -> dict:
    """Whisper transcription. Long audio is processed in 30-s windows aligned
    to speech pauses; each window is decoded with timestamps. CTranslate2
    checkpoints are decoded with faster-whisper (beam 5, Silero VAD)."""
    if is_ct2(model_name):
        return _transcribe_ct2(y, language, model_name)
    import torch
    proc, model = _whisper(model_name)
    windows = _asr_windows(y)
    segments = []
    for ws, we in windows:
        chunk = y[ws:we]
        feats = proc(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        # Token budget proportional to duration (~12 text tokens/s observed for Urdu, plus timestamp
        # tokens): stops Whisper's repetition loops ("جب جب جب ...") from running to the 448 limit.
        budget = int(min(440, 30 + 25 * (we - ws) / SAMPLE_RATE))
        kw = {"task": "transcribe", "return_timestamps": True, "max_new_tokens": budget}
        if language:
            kw["language"] = language
        with torch.inference_mode():
            out = model.generate(feats, return_segments=True, **kw)
        segs = out.get("segments", [[]])[0] if isinstance(out, dict) else []
        if segs:
            for s in segs:
                text = collapse_repeats(proc.decode(s["tokens"], skip_special_tokens=True).strip())
                if text:
                    segments.append({"start": ws / SAMPLE_RATE + float(s["start"]),
                                     "end": ws / SAMPLE_RATE + float(s["end"]), "text": text})
        else:
            seq = out["sequences"] if isinstance(out, dict) else out
            text = collapse_repeats(proc.batch_decode(seq, skip_special_tokens=True)[0].strip())
            if text:
                segments.append({"start": ws / SAMPLE_RATE, "end": we / SAMPLE_RATE, "text": text})
    for s in segments:
        s["end"] = min(s["end"], len(y) / SAMPLE_RATE)
    return {"text": " ".join(s["text"] for s in segments), "segments": segments, "model": model_name,
            "language_forced": language}


def collapse_repeats(text: str, max_rep: int = 2, max_n: int = 4) -> str:
    """Remove Whisper hallucination loops: a word n-gram (n = 1..max_n) repeated more than
    `max_rep` times in a row is cut back to `max_rep` occurrences."""
    w = text.split()
    for n in range(1, max_n + 1):
        out, i = [], 0
        while i < len(w):
            gram, j = w[i:i + n], i + n
            while len(gram) == n and w[j:j + n] == gram:
                j += n
            reps = (j - i) // n
            if reps > max_rep:
                out += gram * max_rep
                i = j
            else:
                out.append(w[i])
                i += 1
        w = out
    return " ".join(w)


def _asr_windows(y: np.ndarray, max_len_s: float = 28.0) -> list[tuple[int, int]]:
    """Cut audio into <=28 s windows at silences so words are not split."""
    iv = speech_intervals(y, top_db=35, min_gap=0.15)
    if len(iv) == 0:
        return [(0, len(y))]
    out, cur_s, cur_e = [], iv[0][0], iv[0][1]
    max_len = int(max_len_s * SAMPLE_RATE)
    for s, e in iv[1:]:
        if e - cur_s <= max_len:
            cur_e = e
        else:
            out.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    out.append((cur_s, cur_e))
    final = []
    for s, e in out:  # a single interval longer than max_len: hard split
        while e - s > max_len:
            final.append((s, s + max_len))
            s += max_len
        final.append((max(0, s - 1600), min(len(y), e + 1600)))
    return final


LID_LANGS = {"ur": "Urdu", "en": "English", "hi": "Hindi", "pa": "Punjabi"}


def language_probs(y: np.ndarray, segments: list[dict], model_name: str = ASR_MODEL) -> list[dict]:
    """Whisper language-identification distribution per segment, restricted
    and renormalised over {ur, en, hi, pa}. Note: Whisper's Urdu/Hindi
    confusion is well known because spoken Urdu and Hindi are acoustically
    very close."""
    import torch
    proc, model = _whisper(model_name)
    tok = proc.tokenizer
    lang_ids = [tok.convert_tokens_to_ids(f"<|{c}|>") for c in LID_LANGS]
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    out = []
    for seg in segments:
        a = y[int(seg["start"] * SAMPLE_RATE): int(seg["end"] * SAMPLE_RATE)]
        if len(a) < SAMPLE_RATE * 0.5:
            continue
        feats = proc(a, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        with torch.inference_mode():
            enc = model.model.encoder(feats)
            logits = model(encoder_outputs=enc, decoder_input_ids=torch.tensor([[sot]])).logits[0, -1]
        p = torch.softmax(logits[lang_ids], -1).numpy()
        out.append({"start": seg["start"], "end": seg["end"],
                    **{LID_LANGS[c]: float(v) for c, v in zip(LID_LANGS, p)}})
    return out


# ------------------------------------------------------------------ code-mixing
_LATIN = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")
_ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def code_mixing(text: str) -> dict:
    """Script-based token language tagging (Latin -> English, Perso-Arabic ->
    Urdu) and the Code-Mixing Index of Das & Gambäck (2014):
        CMI = 100 * (1 - max_lang_tokens / (N - U))
    where U = tokens with no language (numbers, symbols). Also counts switch
    points between consecutive tagged tokens. Only measures *written* mixing:
    English words transcribed in Urdu script are counted as Urdu."""
    toks = re.findall(r"[\w'\-]+", text or "")
    tags = []
    for t in toks:
        if _LATIN.match(t):
            tags.append("en")
        elif _ARABIC.search(t):
            tags.append("ur")
        else:
            tags.append(None)
    lang = [t for t in tags if t]
    n, u = len(toks), len(toks) - len(lang)
    c = Counter(lang)
    cmi = 0.0 if not lang else 100 * (1 - max(c.values()) / (n - u))
    switches = sum(1 for a, b in zip(lang, lang[1:]) if a != b)
    return {"n_tokens": n, "urdu_tokens": c.get("ur", 0), "english_tokens": c.get("en", 0),
            "english_ratio": (c.get("en", 0) / len(lang)) if lang else 0.0, "cmi": cmi,
            "switch_points": switches, "english_words": [t for t, g in zip(toks, tags) if g == "en"]}


# ------------------------------------------------------------------ emotion
@dataclass
class SERModel:
    estimator: object
    kind: str            # "acoustic" | "embedding"
    labels: list[str]
    encoder_key: str | None = None
    layer: int | str | None = None
    feature_columns: list[str] | None = None
    info: dict | None = None


@lru_cache(maxsize=1)
def load_ser_model() -> SERModel:
    meta = json.loads((MODELS_DIR / "ser_model.json").read_text())
    est = joblib.load(MODELS_DIR / "ser_model.joblib")
    return SERModel(estimator=est, kind=meta["kind"], labels=meta["labels"], encoder_key=meta.get("encoder_key"),
                    layer=meta.get("layer"), feature_columns=meta.get("feature_columns"), info=meta)


@lru_cache(maxsize=1)
def _encoder(key: str):
    from urduspeech.features.embeddings import Encoder
    return Encoder(key)


def _ser_features(m: SERModel, chunks: list[np.ndarray]) -> np.ndarray:
    if m.kind == "acoustic":
        import pandas as pd
        from urduspeech.features.acoustic import extract
        df = pd.DataFrame([extract(c, SAMPLE_RATE) for c in chunks])
        return df.reindex(columns=m.feature_columns).astype(float).values
    enc = _encoder(m.encoder_key)
    E = np.stack([enc.embed(c) for c in chunks])
    return E.mean(1) if m.layer == "mean" else E[:, int(m.layer)]


def predict_emotion(y: np.ndarray, window_s: float = 6.0, hop_s: float = 3.0,
                    single_max_s: float = 11.0) -> dict:
    """The model was trained on whole clips of <=10 s. Audio up to `single_max_s`
    is therefore scored as ONE input, exactly like training. Longer audio is scored
    in windows and the clip-level distribution is their duration-weighted mean."""
    m = load_ser_model()
    win, hop = int(window_s * SAMPLE_RATE), int(hop_s * SAMPLE_RATE)
    if len(y) <= single_max_s * SAMPLE_RATE:
        win = len(y)
    starts = list(range(0, max(1, len(y) - win + 1), hop)) if len(y) > win else [0]
    chunks, times = [], []
    for s in starts:
        c = y[s:s + win]
        if np.sqrt(np.mean(c ** 2)) < 1e-3:   # skip silent windows
            continue
        chunks.append(c)
        times.append((s / SAMPLE_RATE, min(len(y), s + win) / SAMPLE_RATE))
    if not chunks:
        chunks, times = [y], [(0.0, len(y) / SAMPLE_RATE)]
    P = m.estimator.predict_proba(_ser_features(m, chunks))
    classes = list(m.estimator.classes_)
    order = [classes.index(c) for c in m.labels]
    P = P[:, order]
    w = np.array([e - s for s, e in times])
    clip = (P * w[:, None]).sum(0) / w.sum()
    timeline = [{"start": s, "end": e, **{lab: float(p) for lab, p in zip(m.labels, row)}}
                for (s, e), row in zip(times, P)]
    return {"labels": m.labels, "probs": clip.tolist(), "prediction": m.labels[int(clip.argmax())],
            "timeline": timeline, "model": m.info.get("display_name"),
            "test_macro_f1": m.info.get("test_macro_f1")}


# ------------------------------------------------------------------ analytics
def speech_analytics(y: np.ndarray, transcript: dict | None = None) -> dict:
    dur = len(y) / SAMPLE_RATE
    iv = speech_intervals(y)
    speech_s = float(sum(e - s for s, e in iv) / SAMPLE_RATE) if len(iv) else 0.0
    pauses = [(iv[i + 1][0] - iv[i][1]) / SAMPLE_RATE for i in range(len(iv) - 1)]
    # pitch on (at most) the first 120 s of speech to bound compute
    yy = y[: SAMPLE_RATE * 120]
    f0, voiced, _ = librosa.pyin(yy, fmin=65, fmax=500, sr=SAMPLE_RATE, frame_length=1024, hop_length=320)
    vf0 = f0[~np.isnan(f0)]
    out = {"duration_s": dur, "speech_s": speech_s, "speech_ratio": speech_s / dur if dur else 0,
           "n_pauses": len(pauses), "mean_pause_s": float(np.mean(pauses)) if pauses else 0.0,
           "f0_median_hz": float(np.median(vf0)) if len(vf0) else None,
           "f0_p5_hz": float(np.percentile(vf0, 5)) if len(vf0) else None,
           "f0_p95_hz": float(np.percentile(vf0, 95)) if len(vf0) else None,
           "f0_range_semitones": float(12 * np.log2(np.percentile(vf0, 95) / np.percentile(vf0, 5))) if len(vf0) > 10 else None,
           "pitch_times": (np.arange(len(f0)) * 320 / SAMPLE_RATE).tolist(),
           "pitch_hz": [None if np.isnan(v) else float(v) for v in f0]}
    onset_env = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=160)
    out["onset_rate_per_s"] = float(len(librosa.onset.onset_detect(onset_envelope=onset_env, sr=SAMPLE_RATE,
                                                                      hop_length=160)) / max(speech_s, 1e-3))
    if transcript:
        words = len(transcript["text"].split())
        out["words"] = words
        out["words_per_min"] = 60 * words / speech_s if speech_s > 0 else None
    return out


# ------------------------------------------------------------------ diarization
SPEAKER_ENCODER = "speechbrain/spkrec-ecapa-voxceleb"   # fallback: microsoft/wavlm-base-plus-sv


@lru_cache(maxsize=1)
def _xvector():
    from transformers import AutoFeatureExtractor, WavLMForXVector
    name = "microsoft/wavlm-base-plus-sv"
    return AutoFeatureExtractor.from_pretrained(name), WavLMForXVector.from_pretrained(name).eval()


@lru_cache(maxsize=1)
def _ecapa():
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=SPEAKER_ENCODER, run_opts={"device": "cpu"},
                                          savedir=str(Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb"))


def speaker_backend() -> str:
    try:
        import speechbrain  # noqa: F401
        return "ecapa"
    except ImportError:
        return "wavlm_sv"


def embed_speaker(chunks: list[np.ndarray], batch: int = 16) -> np.ndarray:
    """L2-normalised speaker embedding per audio chunk: ECAPA-TDNN trained on
    VoxCeleb (SpeechBrain) when installed, else WavLM-Base+-SV x-vectors."""
    import torch
    out = []
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        if speaker_backend() == "ecapa":
            L = max(len(c) for c in part)
            wav = torch.zeros(len(part), L)
            for j, c in enumerate(part):
                wav[j, :len(c)] = torch.from_numpy(np.asarray(c, np.float32))
            lens = torch.tensor([len(c) / L for c in part])
            with torch.inference_mode():
                e = _ecapa().encode_batch(wav, lens).squeeze(1)
        else:
            fe, model = _xvector()
            inp = fe(part, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            with torch.inference_mode():
                e = model(**inp).embeddings
        out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.concatenate(out)


def diarization_params() -> dict:
    """Clustering parameters tuned on synthetic conversations built from
    UrduSpeech TRAINING clips by scripts/eval_diarization.py."""
    p = MODELS_DIR / "diarization.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    return {"threshold": float(d.get("threshold", 0.3)), "min_cluster": int(d.get("min_cluster", 2))}


def diarization_embeddings(y: np.ndarray, win_s: float = 2.0) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Energy VAD -> speech regions cut into ~2 s windows -> L2-normalised
    speaker embedding per window (see `embed_speaker`)."""
    iv = speech_intervals(y, top_db=30, min_gap=0.25)
    win = int(win_s * SAMPLE_RATE)
    wins = []
    for s, e in iv:
        if e - s < 0.5 * SAMPLE_RATE:
            continue
        n = max(1, int(round((e - s) / win)))
        edges = np.linspace(s, e, n + 1).astype(int)
        wins += list(zip(edges[:-1], edges[1:]))
    if not wins:
        return [], np.zeros((0, 192), np.float32)
    return wins, embed_speaker([y[s:e] for s, e in wins])


def cluster_turns(wins, E: np.ndarray, threshold: float, min_cluster: int = 2, max_speakers: int = 6) -> dict:
    """Agglomerative clustering (cosine, average linkage) with a distance
    threshold; clusters with fewer than `min_cluster` windows are merged into
    the nearest larger cluster (suppresses spurious one-window 'speakers');
    consecutive same-speaker windows are merged into turns."""
    from sklearn.cluster import AgglomerativeClustering
    if len(E) == 0:
        return {"n_speakers": 0, "turns": []}
    if len(E) == 1:
        labels = np.array([0])
    else:
        labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                         distance_threshold=threshold).fit_predict(E)
        if labels.max() + 1 > max_speakers:
            labels = AgglomerativeClustering(n_clusters=max_speakers, metric="cosine",
                                             linkage="average").fit_predict(E)
        counts = np.bincount(labels)
        big = [c for c in range(len(counts)) if counts[c] >= min_cluster]
        if big and len(big) < len(counts):
            cent = np.stack([E[labels == c].mean(0) for c in big])
            for i in np.where(~np.isin(labels, big))[0]:
                labels[i] = big[int(np.argmax(cent @ E[i]))]
    order = {old: new for new, old in enumerate(dict.fromkeys(labels))}
    labels = np.array([order[l] for l in labels])
    turns = []
    for (s, e), lab in zip(wins, labels):
        if turns and turns[-1]["speaker"] == f"Speaker {lab + 1}" and s / SAMPLE_RATE - turns[-1]["end"] < 1.0:
            turns[-1]["end"] = e / SAMPLE_RATE
        else:
            turns.append({"speaker": f"Speaker {lab + 1}", "start": s / SAMPLE_RATE, "end": e / SAMPLE_RATE})
    return {"n_speakers": int(labels.max() + 1), "turns": turns}


def diarize(y: np.ndarray, max_speakers: int = 6, threshold: float | None = None,
            min_cluster: int | None = None) -> dict:
    """Unsupervised speaker-turn detection: VAD windows -> WavLM x-vectors ->
    agglomerative clustering. The number of speakers is *estimated*;
    overlapping speech is not modelled."""
    p = diarization_params()
    wins, E = diarization_embeddings(y)
    return cluster_turns(wins, E, p["threshold"] if threshold is None else threshold,
                         p["min_cluster"] if min_cluster is None else min_cluster, max_speakers)


def assign_speakers(segments: list[dict], turns: list[dict]) -> list[dict]:
    """Attach the speaker with maximal time-overlap to each ASR segment."""
    out = []
    for seg in segments:
        best, best_ov = None, 0.0
        for t in turns:
            ov = min(seg["end"], t["end"]) - max(seg["start"], t["start"])
            if ov > best_ov:
                best, best_ov = t["speaker"], ov
        out.append({**seg, "speaker": best or "—"})
    return out


# ------------------------------------------------------------------ summary
URDU_STOP = set("""کے کی کا کو میں سے نے ہے ہیں تھا تھی تھے ہو اور یہ وہ بھی تو کہ پر ایک جو اس ان کر کیا
نہیں ہی گیا گئی رہا رہی رہے کچھ اب جب تک کیونکہ لیکن یا ہم آپ تم مجھے میرا میری ہمارے ہماری اپنے اپنی
جی ہاں نا بہت کوئی کسی کیوں کیسے کہاں سب ہوں ہوتا ہوتی ہوتے کرتے کرتا کرتی دیا دی دے لیے لئے والے والی
ساتھ بات اگر پھر جا جاتا جاتی جاتے سکتا سکتی سکتے تھیں چاہیے یہاں وہاں ابھی گا گی گے رہ""".split())
EN_STOP = set("""the a an and or but is are was were be been to of in on at for with this that it you i we
they he she so do does did not no yes just like very have has had will would can could my your our""".split())


def summarize(segments: list[dict], top_k: int = 12) -> dict:
    """Extractive analysis - no LLM. Keywords = most frequent content tokens
    (stop-words removed, length > 2). Key statements = segments with the
    highest density of those keywords."""
    toks_per_seg = [[t for t in re.findall(r"[\w']+", s["text"].lower())
                     if len(t) > 2 and t not in URDU_STOP and t not in EN_STOP and not t.isdigit()]
                    for s in segments]
    freq = Counter(t for toks in toks_per_seg for t in toks)
    keywords = [w for w, _ in freq.most_common(top_k)]
    kw = set(keywords[:top_k])
    scores = [sum(t in kw for t in toks) / (len(toks) + 3) for toks in toks_per_seg]
    top = sorted(np.argsort(scores)[::-1][:min(5, len(segments))])
    return {"keywords": [{"word": w, "count": freq[w]} for w in keywords],
            "key_statements": [segments[i] for i in top if scores[i] > 0],
            "n_segments": len(segments)}
