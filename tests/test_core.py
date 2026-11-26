"""Unit tests for deterministic components.  Run:  pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urduspeech.evaluation.metrics import asr_metrics, classification_metrics, normalize_urdu  # noqa: E402
from urduspeech.features.acoustic import extract, group_of  # noqa: E402
from urduspeech.inference.pipeline import AudioError, code_mixing, load_audio, summarize  # noqa: E402
from urduspeech.taxonomy import map_emotion, map_emotion_verbose  # noqa: E402


@pytest.mark.parametrize("text,expected", [
    ("neutral", "neutral"),
    ("Amused and cheerful", "happy"),
    ("agitated and confrontational", "angry"),
    ("somber and melancholic", "sad"),
    ("anxious and worried", "fear"),
    ("inquisitive", None),                                 # speech act, no emotion class
    ("calm but frustrated", None),                         # two classes -> ambiguous
    ("initially calm, shifting to anger", None),           # emotional shift
    ("", None),
    (None, None),
])
def test_map_emotion(text, expected):
    assert map_emotion(text) == expected


def test_map_emotion_reasons():
    assert map_emotion_verbose("inquisitive") == "excluded:no_match"
    assert map_emotion_verbose("calm but frustrated") == "excluded:ambiguous"
    assert map_emotion_verbose("begins calm") == "excluded:shift"
    assert map_emotion_verbose(None) == "missing"


def test_word_boundary():
    # "sadness" matches sad, but "crusade" must not
    assert map_emotion("sadness") == "sad"
    assert map_emotion("crusade") is None


def test_normalize_urdu():
    assert normalize_urdu("ہے۔  Aunty!") == "ہے aunty"
    assert normalize_urdu("كيا") == normalize_urdu("کیا")      # Arabic vs Urdu letter variants
    assert normalize_urdu("مَیں") == "میں"                     # diacritics removed


def test_asr_metrics_perfect_and_wrong():
    assert asr_metrics(["یہ ایک ٹیسٹ ہے"], ["یہ ایک ٹیسٹ ہے"])["wer"] == 0
    assert asr_metrics(["یہ ایک ٹیسٹ ہے"], ["وہ ایک ٹیسٹ ہے"])["wer"] == pytest.approx(0.25)


def test_classification_metrics():
    m = classification_metrics(["a", "b", "a"], ["a", "b", "b"], ["a", "b"])
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["confusion_matrix"] == [[1, 1], [0, 1]]


def test_code_mixing():
    cm = code_mixing("of course fruits ہونا چاہیے")
    assert cm["english_tokens"] == 3 and cm["urdu_tokens"] == 2
    assert cm["cmi"] == pytest.approx(40.0)
    assert cm["switch_points"] == 1
    assert code_mixing("یہ اردو ہے")["cmi"] == 0


def _tone(sr=16000, dur=2.0, f=180.0):
    t = np.arange(int(sr * dur)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_acoustic_features_shape_and_pitch():
    feats = extract(_tone())
    assert all(np.isfinite(v) for v in feats.values())
    assert abs(feats["f0_mean"] - 180) < 10
    assert {group_of(k) for k in feats} == {"mfcc", "mel", "spectral", "prosody", "chroma"}


def test_load_audio_validation(tmp_path):
    p = tmp_path / "ok.wav"
    sf.write(p, _tone(44100, 1.0), 44100)
    y = load_audio(str(p))
    assert abs(len(y) - 16000) < 50                     # resampled to 16 kHz
    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(AudioError):
        load_audio(str(silent))
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(AudioError):
        load_audio(str(bad))


def test_load_mp3(tmp_path):
    wav, mp3 = tmp_path / "a.wav", tmp_path / "a.mp3"
    sf.write(wav, _tone(), 16000)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), str(mp3)], check=True)
    assert len(load_audio(str(mp3))) > 15000


def test_summarize():
    segs = [{"start": 0, "end": 1, "text": "پاکستان کرکٹ ٹیم"}, {"start": 1, "end": 2, "text": "کرکٹ میچ جیت گئی"},
            {"start": 2, "end": 3, "text": "اور یہ ہے"}]
    s = summarize(segs)
    assert s["keywords"][0]["word"] == "کرکٹ"
    assert all("یہ" != k["word"] for k in s["keywords"])     # stop-word removed


def test_collapse_repeats():
    from urduspeech.inference.pipeline import collapse_repeats
    assert collapse_repeats("جب " * 50) == "جب جب"
    assert collapse_repeats("a b c d e") == "a b c d e"
    assert collapse_repeats("x jaisi bhi jaisi bhi jaisi bhi jaisi bhi y") == "x jaisi bhi jaisi bhi y"
    assert collapse_repeats("no no") == "no no"


def test_xgb_estimator_is_sklearn_compatible():
    import numpy as np
    from sklearn.base import clone
    from urduspeech.models.experiments import XGBClassifierBalanced
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4)); y = np.array(["happy", "sad", "neutral"] * 20)
    m = clone(XGBClassifierBalanced()).fit(X, y)
    assert set(m.predict(X)) <= set(y) and m.predict_proba(X).shape == (60, 3)
