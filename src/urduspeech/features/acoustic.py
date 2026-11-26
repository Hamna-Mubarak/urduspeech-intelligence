"""Hand-crafted acoustic features for traditional ML.

Feature groups (each summarised over time by mean and std, plus a few extra
statistics where meaningful). Groups are kept separate so Experiment 2 can
compare feature sets:

  mfcc      : 40 MFCCs + deltas                -> prosody-independent timbre / phonetic envelope
  mel       : 64-band log-mel energies         -> coarse spectral energy distribution
  spectral  : centroid, bandwidth, rolloff, flatness, contrast(7), ZCR
  prosody   : RMS energy, pitch (pYIN F0) stats, voiced ratio, speaking-rate proxy
  chroma    : 12 chroma bins (included for completeness; expected to be weak for speech)

Chroma is a music-oriented pitch-class feature; it is computed so that the
feature-set comparison can show empirically whether it helps.
"""
from __future__ import annotations

import numpy as np
import librosa

SR = 16_000
N_FFT = 512        # 32 ms
HOP = 160          # 10 ms
FEATURE_GROUPS = ["mfcc", "mel", "spectral", "prosody", "chroma"]


def _stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    """mean/std over time for a (n_features, T) matrix."""
    x = np.atleast_2d(x)
    out = {}
    for i, (m, s) in enumerate(zip(x.mean(axis=1), x.std(axis=1))):
        out[f"{prefix}{i}_mean"] = float(m)
        out[f"{prefix}{i}_std"] = float(s)
    return out


def pitch_track(y: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """pYIN F0 in Hz (NaN where unvoiced) and voiced flags. Range 65-500 Hz
    covers adult male, female and child speech."""
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr, frame_length=1024, hop_length=HOP * 2)
    return f0, voiced


def extract(y: np.ndarray, sr: int = SR, groups: list[str] | None = None) -> dict[str, float]:
    groups = groups or FEATURE_GROUPS
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y = y.astype(np.float32)
    if np.abs(y).max() > 0:
        y = y / np.abs(y).max()
    feats: dict[str, float] = {}
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2

    if "mfcc" in groups:
        mel_for_mfcc = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=64)
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel_for_mfcc), n_mfcc=40)
        feats |= _stats(mfcc, "mfcc")
        feats |= _stats(librosa.feature.delta(mfcc), "dmfcc")

    if "mel" in groups:
        mel = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=64))
        feats |= _stats(mel, "mel")

    if "spectral" in groups:
        mag = np.sqrt(S)
        feats |= _stats(librosa.feature.spectral_centroid(S=mag, sr=SR), "centroid")
        feats |= _stats(librosa.feature.spectral_bandwidth(S=mag, sr=SR), "bandwidth")
        feats |= _stats(librosa.feature.spectral_rolloff(S=mag, sr=SR), "rolloff")
        feats |= _stats(librosa.feature.spectral_flatness(S=mag), "flatness")
        feats |= _stats(librosa.feature.spectral_contrast(S=mag, sr=SR, n_bands=6, fmin=100), "contrast")
        feats |= _stats(librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP), "zcr")

    if "prosody" in groups:
        rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
        feats |= _stats(rms[None], "rms")
        feats["rms_max"] = float(rms.max())
        feats["rms_range_db"] = float(20 * np.log10((rms.max() + 1e-8) / (np.percentile(rms, 10) + 1e-8)))
        f0, voiced = pitch_track(y)
        vf0 = f0[~np.isnan(f0)]
        feats["voiced_ratio"] = float(np.mean(voiced))
        if len(vf0) > 2:
            semis = 12 * np.log2(vf0 / 100.0)
            feats |= {"f0_mean": float(vf0.mean()), "f0_std": float(vf0.std()),
                      "f0_min": float(np.percentile(vf0, 5)), "f0_max": float(np.percentile(vf0, 95)),
                      "f0_range_semitones": float(np.percentile(semis, 95) - np.percentile(semis, 5)),
                      "f0_slope": float(np.polyfit(np.arange(len(vf0)), vf0, 1)[0])}
        else:
            feats |= {k: 0.0 for k in ["f0_mean", "f0_std", "f0_min", "f0_max", "f0_range_semitones", "f0_slope"]}
        # syllable-rate proxy: onset peaks per second of the energy envelope
        onset_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=SR, hop_length=HOP)
        dur = len(y) / SR
        feats["onset_rate"] = float(len(onsets) / max(dur, 1e-3))
        feats["audio_duration_s"] = float(dur)

    if "chroma" in groups:
        feats |= _stats(librosa.feature.chroma_stft(S=S, sr=SR, n_fft=N_FFT), "chroma")
    return feats


def group_of(feature_name: str) -> str:
    """Map a feature column name back to its group (for Experiment 2)."""
    if feature_name.startswith(("mfcc", "dmfcc")):
        return "mfcc"
    if feature_name.startswith("mel"):
        return "mel"
    if feature_name.startswith(("centroid", "bandwidth", "rolloff", "flatness", "contrast", "zcr")):
        return "spectral"
    if feature_name.startswith("chroma"):
        return "chroma"
    return "prosody"
