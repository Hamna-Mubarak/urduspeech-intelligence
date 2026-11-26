"""Calibrate and evaluate the speaker-turn detector.

UrduSpeech clips are single-speaker, so there is no multi-speaker ground truth.
We therefore:

A. VERIFICATION (training split only): embed 2-s windows of 300 training clips
   with the speaker encoder (ECAPA-TDNN, or WavLM-Base+-SV fallback). Same-speaker pairs = windows of the same clip;
   different-speaker pairs = windows from different speaker groups. Reports the
   equal-error rate (EER) and its cosine-distance threshold.

B. TUNE (training split only): grid-search the clustering distance threshold
   (0.20-0.95) and the minimum cluster size on 40 synthetic conversations built from
   TRAINING clips, minimising the mean speaker error rate.

C. EVALUATE (test split only): build 60 synthetic conversations by joining
   2-3 clips from different test speaker groups in turn order A B (A) / A B C,
   separated by 0.5 s silence, then run `diarize`. Metrics:
     - speaker-count accuracy and mean absolute count error
     - speaker error rate: share of reference speech frames (10 ms) assigned to
       the wrong speaker after the optimal (Hungarian) speaker mapping;
       frames left unassigned count as errors.

Outputs: models/diarization.json (threshold), reports/results/diarization_*.csv/json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_curve

from urduspeech.config import AUDIO_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, SEED
from urduspeech.inference.pipeline import cluster_turns, diarization_embeddings, embed_speaker, speaker_backend

SR = 16000
OUT = REPORTS_DIR / "results"


def load(f):
    return sf.read(AUDIO_DIR / f, dtype="float32")[0]


def window_embeddings(clips: pd.DataFrame, per_clip: int = 3) -> tuple[np.ndarray, np.ndarray]:
    embs, groups = [], []
    for r in clips.itertuples():
        y = load(r.local_file)
        n = min(per_clip, len(y) // (2 * SR))
        if n < 2:
            continue
        embs.append(embed_speaker([y[i * 2 * SR:(i + 1) * 2 * SR] for i in range(n)]))
        groups += [r.speaker_group] * n
    return np.concatenate(embs), np.array(groups, dtype=object)


def calibrate(meta: pd.DataFrame) -> dict:
    clips = meta[(meta.split_speaker == "train") & (meta.duration_s >= 4)].sample(300, random_state=SEED)
    E, g = window_embeddings(clips)
    D = 1 - E @ E.T
    iu = np.triu_indices(len(E), 1)
    same = (g[:, None] == g[None, :])[iu]
    dist = D[iu]
    fpr, tpr, thr = roc_curve(same.astype(int), -dist)   # higher score = more similar
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return {"threshold": float(-thr[i]), "eer": float((fpr[i] + fnr[i]) / 2),
            "n_windows": int(len(E)), "n_same_pairs": int(same.sum()), "n_diff_pairs": int((~same).sum()),
            "mean_dist_same": float(dist[same].mean()), "mean_dist_diff": float(dist[~same].mean())}


def speaker_error(ref: list[tuple[float, float, int]], hyp: list[dict], total: float) -> float:
    n = int(total * 100)
    r = np.full(n, -1)
    for s, e, k in ref:
        r[int(s * 100):int(e * 100)] = k
    labels = sorted({t["speaker"] for t in hyp})
    h = np.full(n, -1)
    for t in hyp:
        h[int(t["start"] * 100):int(t["end"] * 100)] = labels.index(t["speaker"])
    speech = r >= 0
    nr, nh = r.max() + 1, max(1, len(labels))
    C = np.zeros((nr, nh))
    for i in range(nr):
        for j in range(nh):
            C[i, j] = np.sum((r == i) & (h == j))
    ri, ci = linear_sum_assignment(-C)
    correct = C[ri, ci].sum()
    return float(1 - correct / speech.sum())


def build_conversations(meta: pd.DataFrame, split: str, n_conv: int, seed: int):
    rng = np.random.default_rng(seed)
    pool = meta[(meta.split_speaker == split) & (meta.duration_s >= 3)].reset_index(drop=True)
    convs = []
    for c in range(n_conv):
        k = 2 if c % 2 == 0 else 3
        groups = rng.choice(pool.speaker_group.unique(), size=k, replace=False)
        clips = [pool[pool.speaker_group == gname].sample(1, random_state=int(rng.integers(1e9))).iloc[0] for gname in groups]
        order = [0, 1, 0] if k == 2 else [0, 1, 2]
        audio, ref, t = [], [], 0.0
        for j, idx in enumerate(order):
            y = load(clips[idx].local_file)
            if j == 2 and k == 2:               # second turn of speaker A: second half of the clip
                y = y[len(y) // 2:]
            audio += [y, np.zeros(SR // 2, np.float32)]
            ref.append((t, t + len(y) / SR, idx))
            t += len(y) / SR + 0.5
        y = np.concatenate(audio)
        wins, E = diarization_embeddings(y)
        convs.append({"k": k, "ref": ref, "dur": len(y) / SR, "wins": wins, "E": E,
                      "subsets": "+".join(cl.subset for cl in clips)})
    return convs


def score(convs, threshold: float, min_cluster: int) -> pd.DataFrame:
    rows = []
    for c, cv in enumerate(convs):
        d = cluster_turns(cv["wins"], cv["E"], threshold, min_cluster)
        rows.append({"conversation": c, "true_speakers": cv["k"], "pred_speakers": d["n_speakers"],
                     "duration_s": cv["dur"], "speaker_error_rate": speaker_error(cv["ref"], d["turns"], cv["dur"]),
                     "subsets": cv["subsets"]})
    return pd.DataFrame(rows)


def main() -> None:
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(PROCESSED_DIR / "subset_manifest.csv").merge(pd.read_csv(PROCESSED_DIR / "splits.csv"), on="local_file")
    cal = calibrate(meta)
    print("verification:", cal, flush=True)
    train_convs = build_conversations(meta, "train", 40, SEED)
    grid = []
    for th in np.round(np.arange(0.20, 0.951, 0.025), 3):
        for mc in [1, 2, 3]:
            r = score(train_convs, th, mc)
            grid.append({"threshold": th, "min_cluster": mc, "train_ser": r.speaker_error_rate.mean(),
                         "train_count_acc": (r.true_speakers == r.pred_speakers).mean()})
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / "diarization_tuning.csv", index=False)
    best = grid.sort_values(["train_ser", "train_count_acc"], ascending=[True, False]).iloc[0]
    params = {**cal, "speaker_encoder": speaker_backend(), "eer_threshold": cal["threshold"], "threshold": float(best.threshold),
              "min_cluster": int(best.min_cluster), "train_ser": float(best.train_ser)}
    (MODELS_DIR / "diarization.json").write_text(json.dumps(params, indent=2))
    print("tuned on train:", best.to_dict(), flush=True)
    ev = score(build_conversations(meta, "test", 60, SEED + 1), params["threshold"], params["min_cluster"])
    ev.to_csv(OUT / "diarization_eval.csv", index=False)
    summary = {**params, "n_conversations": len(ev),
               "count_accuracy": float((ev.true_speakers == ev.pred_speakers).mean()),
               "count_mae": float((ev.true_speakers - ev.pred_speakers).abs().mean()),
               "mean_speaker_error_rate": float(ev.speaker_error_rate.mean()),
               "by_true_speakers": ev.groupby("true_speakers")[["speaker_error_rate"]].mean()
               .join(ev.assign(ok=ev.true_speakers == ev.pred_speakers).groupby("true_speakers").ok.mean())
               .reset_index().to_dict("records")}
    (OUT / "diarization_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
