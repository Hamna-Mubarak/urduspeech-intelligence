"""Experiment 6b: robustness to additive white noise.

For every TEST clip of the speaker-independent split, add Gaussian white noise
at SNR in {20, 10, 0} dB (fixed seed) and re-extract (a) acoustic features and
(b) embeddings of the chosen encoder. Models are NOT retrained - we measure
how clean-trained models degrade.

  python scripts/noise_features.py <encoder_key>
Outputs: data/processed/noise_acoustic_snr{S}.parquet, noise_emb_{key}_snr{S}.npy
"""
from __future__ import annotations

import sys
import zlib

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from joblib import Parallel, delayed

from urduspeech.config import AUDIO_DIR, PROCESSED_DIR, SEED
from urduspeech.features.acoustic import extract
from urduspeech.features.embeddings import Encoder
from urduspeech.models.experiments import add_noise

SNRS = [20, 10, 0]


def noisy(fname: str, snr: float) -> np.ndarray:
    y, _ = sf.read(AUDIO_DIR / fname, dtype="float32")
    rng = np.random.default_rng(zlib.crc32(f"{fname}|{snr}|{SEED}".encode()))
    return add_noise(y, snr, rng)


def _ac(fname, snr):
    return {"local_file": fname, **extract(noisy(fname, snr))}


def main(key: str) -> None:
    s = pd.read_csv(PROCESSED_DIR / "splits.csv")
    test = s[s.split_speaker == "test"].local_file.tolist()
    torch.set_num_threads(6)
    enc = Encoder(key)
    for snr in SNRS:
        pa = PROCESSED_DIR / f"noise_acoustic_snr{snr}.parquet"
        if not pa.exists():                     # resumable: skip finished outputs
            df = pd.DataFrame(Parallel(n_jobs=4)(delayed(_ac)(f, snr) for f in test))
            df.to_parquet(pa, index=False)
        if (PROCESSED_DIR / f"noise_emb_{key}_snr{snr}.npy").exists():
            continue
        E = np.stack([enc.embed(noisy(f, snr)).astype(np.float16) for f in test])
        np.save(PROCESSED_DIR / f"noise_emb_{key}_snr{snr}.npy", E)
        pd.DataFrame({"local_file": test}).to_csv(PROCESSED_DIR / f"noise_emb_{key}_snr{snr}_index.csv", index=False)
        print(f"SNR {snr} dB done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
