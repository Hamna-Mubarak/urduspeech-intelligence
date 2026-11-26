"""Build flat metadata tables from the UrduSpeech JSONL annotation files.

Input : data/metadata/{corpus,benchmark}/... *.jsonl  (downloaded from HF)
        data/metadata/repo_files.txt                 (HF repo file listing)
Output: data/processed/corpus_metadata.csv
        data/processed/benchmark_metadata.csv

Standard library only. Run:  python -m urduspeech.data.build_metadata
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import Counter

from urduspeech.config import METADATA_DIR, PROCESSED_DIR
from urduspeech.taxonomy import map_emotion_verbose, map_gender

PARA_FIELDS = ["gender", "age", "pitch", "speed", "emotion", "accent", "tone",
               "rhythm", "texture", "pronunciation", "paralinguistic", "contextual"]


def _read_jsonl(path: str, stats: Counter) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                stats["corrupt_json_lines"] += 1
    return out


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _build(split: str, repo_files: set[str], stats: Counter) -> list[dict]:
    rows: dict[tuple, dict] = {}
    if split == "corpus":
        para_glob = f"{METADATA_DIR}/corpus/*/*/*/*_paralinguistic.jsonl"
    else:
        para_glob = f"{METADATA_DIR}/benchmark/*/*/*/paralinguistic.jsonl"
    for pf in sorted(glob.glob(para_glob)):
        rel = os.path.relpath(os.path.dirname(pf), METADATA_DIR)  # corpus/US-CS/short/drama
        _, subset, fmt, cat_dir = rel.split(os.sep)
        tf = (pf.replace("_paralinguistic.jsonl", "_final_transcription.jsonl")
              if split == "corpus" else pf.replace("paralinguistic.jsonl", "clean_transcription.jsonl"))
        trans = {r.get("Audio_Clip"): r for r in _read_jsonl(tf, stats)} if os.path.exists(tf) else {}
        for r in _read_jsonl(pf, stats):
            clip = r.get("Audio_Clip")
            if not clip:
                stats["missing_clip_name"] += 1
                continue
            subset_norm = subset.replace("US-benchmark-", "US-")
            key = (subset_norm, fmt, cat_dir.lower(), clip)
            if key in rows:
                stats[f"{split}_duplicate_rows"] += 1
                continue
            p = r.get("model_paralinguistic") if isinstance(r.get("model_paralinguistic"), dict) else {}
            t = trans.get(clip, {})
            audio_path = f"{rel}/audio/{clip}"
            exists = audio_path in repo_files
            if not exists:
                stats[f"{split}_audio_missing_in_repo"] += 1
            emo_raw = p.get("emotion")
            row = {
                "split": split,
                "subset": subset_norm,
                "format": fmt,
                "category": (r.get("Audio_category") or cat_dir).upper().replace(" ", "_"),
                "speaker_id": r.get("Speaker_id"),
                # Speaker IDs are local to a (subset, category) collection, so a
                # globally unique speaker group needs all three.
                "speaker_group": f"{subset_norm}|{cat_dir.lower()}|{r.get('Speaker_id')}",
                "clip": clip,
                "hf_path": audio_path,
                "audio_in_repo": int(exists),
                "duration_s": _num(t.get("Duration_seconds")),
                "word_count": _num(t.get("Word_count")),
                "char_count": _num(t.get("Character_count")),
                "transcription": t.get("Transcription"),
                "ground_truth": t.get("ground_truth"),
                "confidence_score": _num(t.get("Confidence_score")),
                "emotion_label": map_emotion_verbose(emo_raw),
                "gender_label": map_gender(p.get("gender")),
            }
            for k in PARA_FIELDS:
                row[f"para_{k}"] = p.get(k)
            rows[key] = row
    return list(rows.values())


def main() -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    with open(f"{METADATA_DIR}/repo_files.txt", encoding="utf-8") as f:
        repo_files = set(f.read().split("\n"))
    stats: Counter = Counter()
    for split in ("corpus", "benchmark"):
        rows = _build(split, repo_files, stats)
        out = f"{PROCESSED_DIR}/{split}_metadata.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        stats[f"{split}_rows"] = len(rows)
        print(f"wrote {len(rows)} rows -> {out}")
    with open(f"{PROCESSED_DIR}/metadata_build_stats.json", "w") as f:
        json.dump(dict(stats), f, indent=2)
    print(dict(stats))


if __name__ == "__main__":
    main()
