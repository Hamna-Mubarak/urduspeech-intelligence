"""Select a stratified experimental subset and download only those clips.

Sampling strategy (documented in the report):
  * SER subset (corpus): SHORT clips (<=10 s) only, because a single clip-level
    emotion label is more plausible for a short utterance. Clips must have a
    mapped emotion class and their audio present in the repo.
    Stratified by subset x emotion class with a cap of CAP_PER_CELL clips per
    cell (all clips if fewer exist). Within a cell, at most MAX_PER_SPEAKER
    clips from one speaker group to maximise speaker diversity.
  * ASR subset (benchmark): ASR_PER_SUBSET short clips per subset from the
    manually corrected US-benchmark, for WER/CER evaluation.

Each WAV (44.1 kHz stereo) is converted with ffmpeg to 16 kHz mono PCM on
download, which is what every model in the project consumes.

Run:  python -m urduspeech.data.select_and_download [--cap 300] [--workers 16]
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import subprocess
import tempfile
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from urduspeech.config import AUDIO_DIR, HF_RESOLVE, PROCESSED_DIR, SAMPLE_RATE, SEED
from urduspeech.taxonomy import EMOTION_CLASSES

MAX_PER_SPEAKER = 15


def local_name(row: dict) -> str:
    return row["hf_path"].replace("/", "__").rsplit(".", 1)[0] + ".wav"


def select(cap: int, asr_per_subset: int) -> list[dict]:
    rng = random.Random(SEED)
    with open(f"{PROCESSED_DIR}/corpus_metadata.csv", encoding="utf-8") as f:
        corpus = [r for r in csv.DictReader(f)
                  if r["format"] == "short" and r["audio_in_repo"] == "1"
                  and r["emotion_label"] in EMOTION_CLASSES]
    cells: dict[tuple, list] = defaultdict(list)
    for r in corpus:
        cells[(r["subset"], r["emotion_label"])].append(r)
    chosen = []
    for key in sorted(cells):
        pool = cells[key][:]
        rng.shuffle(pool)
        per_spk: dict[str, int] = defaultdict(int)
        picked = []
        for r in pool:
            if per_spk[r["speaker_group"]] >= MAX_PER_SPEAKER:
                continue
            per_spk[r["speaker_group"]] += 1
            picked.append(r)
            if len(picked) >= cap:
                break
        chosen.extend(picked)
        print(f"SER {key}: {len(picked)} / {len(cells[key])} available")
    for r in chosen:
        r["purpose"] = "ser"

    with open(f"{PROCESSED_DIR}/benchmark_metadata.csv", encoding="utf-8") as f:
        bench = [r for r in csv.DictReader(f)
                 if r["format"] == "short" and r["audio_in_repo"] == "1" and r["ground_truth"]]
    by_sub = defaultdict(list)
    for r in bench:
        by_sub[r["subset"]].append(r)
    for sub in sorted(by_sub):
        pool = by_sub[sub][:]
        rng.shuffle(pool)
        picked = pool[:asr_per_subset]
        for r in picked:
            r["purpose"] = "asr"
        chosen.extend(picked)
        print(f"ASR {sub}: {len(picked)} / {len(by_sub[sub])} available")
    for r in chosen:
        r["local_file"] = local_name(r)
    return chosen


def download_one(row: dict, retries: int = 3) -> tuple[str, bool, str]:
    dest = AUDIO_DIR / row["local_file"]
    if dest.exists() and dest.stat().st_size > 1000:
        return row["local_file"], True, "cached"
    url = f"{HF_RESOLVE}/{urllib.parse.quote(row['hf_path'])}"
    err = ""
    for _ in range(retries):
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    tmp.write(resp.read())
                tmp_path = tmp.name
            proc = subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", tmp_path,
                 "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dest)],
                capture_output=True, text=True)
            os.unlink(tmp_path)
            if proc.returncode == 0:
                return row["local_file"], True, "ok"
            err = proc.stderr.strip()[:200]  # corrupted audio -> recorded, skipped
        except Exception as e:  # network errors: retry
            err = str(e)[:200]
    return row["local_file"], False, err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--asr-per-subset", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    rows = select(args.cap, args.asr_per_subset)
    print(f"total selected: {len(rows)}")
    status = {}
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(download_one, r) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            name, ok, msg = fut.result()
            status[name] = (ok, msg)
            if i % 200 == 0 or not ok:
                print(f"[{i}/{len(rows)}] {name} {'OK' if ok else 'FAIL ' + msg}", flush=True)
    for r in rows:
        r["download_ok"], r["download_msg"] = int(status[r["local_file"]][0]), status[r["local_file"]][1]
    out = f"{PROCESSED_DIR}/subset_manifest.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"downloaded ok: {sum(r['download_ok'] for r in rows)}/{len(rows)} -> {out}")


if __name__ == "__main__":
    main()
