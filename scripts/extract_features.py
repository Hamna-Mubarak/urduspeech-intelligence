"""Extract acoustic features and/or transformer embeddings for the SER subset.

  python scripts/extract_features.py acoustic            -> data/processed/acoustic_features.parquet
  python scripts/extract_features.py embed wavlm_base_plus -> data/processed/emb_wavlm_base_plus.npy
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from urduspeech.config import AUDIO_DIR, PROCESSED_DIR


def load_manifest() -> pd.DataFrame:
    m = pd.read_csv(PROCESSED_DIR / "subset_manifest.csv")
    m = m[(m.purpose == "ser") & (m.download_ok == 1)].reset_index(drop=True)
    return m


def _acoustic(fname: str) -> dict:
    from urduspeech.features.acoustic import extract
    try:
        y, sr = sf.read(AUDIO_DIR / fname, dtype="float32")
        if len(y) < 1600:  # < 0.1 s: invalid
            return {"local_file": fname, "_error": "too_short"}
        return {"local_file": fname, **extract(y, sr)}
    except Exception as e:  # corrupted file
        return {"local_file": fname, "_error": str(e)[:100]}


def run_acoustic(n_jobs: int = 8) -> None:
    m = load_manifest()
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_acoustic)(f) for f in m.local_file)
    df = pd.DataFrame(rows)
    df.to_parquet(PROCESSED_DIR / "acoustic_features.parquet", index=False)
    print(f"acoustic features: {df.shape}, errors: {df.get('_error', pd.Series()).notna().sum()}, "
          f"{time.time() - t0:.0f}s")


def run_embed(key: str) -> None:
    import torch
    from urduspeech.features.embeddings import Encoder
    torch.set_num_threads(10)
    m = load_manifest()
    enc = Encoder(key)
    embs, t0 = [], time.time()
    for i, f in enumerate(m.local_file):
        y, sr = sf.read(AUDIO_DIR / f, dtype="float32")
        embs.append(enc.embed(y, sr).astype(np.float16))
        if i % 250 == 0:
            print(f"{key} {i}/{len(m)} {time.time() - t0:.0f}s", flush=True)
    arr = np.stack(embs)
    np.save(PROCESSED_DIR / f"emb_{key}.npy", arr)
    m[["local_file"]].to_csv(PROCESSED_DIR / f"emb_{key}_index.csv", index=False)
    print(f"{key}: {arr.shape} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "acoustic":
        run_acoustic()
    else:
        run_embed(sys.argv[2])
