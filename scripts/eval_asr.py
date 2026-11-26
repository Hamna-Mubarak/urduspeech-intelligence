"""ASR evaluation on the manually corrected US-benchmark subset.

1. Annotation reliability: WER/CER of the corpus' own automatic (Gemini)
   transcriptions vs the manual `ground_truth`, on ALL benchmark rows
   (metadata only, no audio needed).
2. Whisper base/small and large-v3-turbo (int8, faster-whisper), decoding with language forced to Urdu vs. automatic
   language detection, on the downloaded benchmark sample
   (fixed random 50 clips per subset = 150; ~4 s/clip on CPU). Uses the same `transcribe` function as the web app.
3. Whisper language-ID distribution per subset (whisper-small).

Outputs: reports/results/asr_*.csv
"""
from __future__ import annotations

import time

import pandas as pd
import soundfile as sf
import torch

from urduspeech.config import ASR_MODEL_APP, AUDIO_DIR, PROCESSED_DIR, REPORTS_DIR, SEED
from urduspeech.evaluation.metrics import asr_metrics, per_utterance_wer
from urduspeech.inference.pipeline import is_ct2, language_probs, transcribe

OUT = REPORTS_DIR / "results"
PER_SUBSET = 50
CONFIGS = [("openai/whisper-base", "urdu"), ("openai/whisper-base", None),
           ("openai/whisper-small", "urdu"), ("openai/whisper-small", None),
           (ASR_MODEL_APP, "urdu")]   # turbo: Urdu-forced only (the app setting); ~12 s/clip on 4 CPU threads


def short(model: str) -> str:
    return "whisper-large-v3-turbo" if is_ct2(model) else model.split("/")[-1]


def annotation_reliability() -> pd.DataFrame:
    b = pd.read_csv(PROCESSED_DIR / "benchmark_metadata.csv")
    b = b[b.ground_truth.notna() & b.transcription.notna()]
    rows = []
    for sub, g in list(b.groupby("subset")) + [("all", b)]:
        m = asr_metrics(g.ground_truth.tolist(), g.transcription.tolist())
        changed = (g.ground_truth.str.strip() != g.transcription.str.strip()).mean()
        rows.append({"subset": sub, "n": m["n"], "wer": m["wer"], "cer": m["cer"], "frac_corrected": changed})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    if not (OUT / "asr_annotation_reliability.csv").exists():
        rel = annotation_reliability()
        rel.to_csv(OUT / "asr_annotation_reliability.csv", index=False)
        print(rel)

    m = pd.read_csv(PROCESSED_DIR / "subset_manifest.csv")
    m = m[(m.purpose == "asr") & (m.download_ok == 1)]
    # CPU budget: a fixed random sample of PER_SUBSET clips per subset, identical for every configuration
    m = m.groupby("subset").sample(n=PER_SUBSET, random_state=SEED)
    m = m.reset_index(drop=True)
    pp = OUT / "asr_predictions.csv"
    preds = pd.read_csv(pp).to_dict("records") if pp.exists() else []   # resumable
    done = {(p["model"], p["language"]) for p in preds}
    for model, lang in CONFIGS:
        if (short(model), lang or "auto") in done:
            continue
        t0 = time.time()
        for _, r in m.iterrows():
            y, _ = sf.read(AUDIO_DIR / r.local_file, dtype="float32")
            hyp = transcribe(y, language=lang, model_name=model)["text"]
            preds.append({"local_file": r.local_file, "subset": r.subset, "category": r.category,
                          "duration_s": r.duration_s, "model": short(model),
                          "language": lang or "auto", "reference": r.ground_truth,
                          "dataset_auto": r.transcription, "hypothesis": hyp,
                          "wer": per_utterance_wer(r.ground_truth, hyp)})
        el = time.time() - t0
        print(f"{model} lang={lang}: {len(m)} clips in {el:.0f}s ({el / len(m):.2f}s/clip)", flush=True)
        pd.DataFrame(preds).to_csv(OUT / "asr_predictions.csv", index=False)
    P = pd.DataFrame(preds)
    rows = []
    for (model, lang), g in P.groupby(["model", "language"]):
        for sub, gg in list(g.groupby("subset")) + [("all", g)]:
            met = asr_metrics(gg.reference.tolist(), gg.hypothesis.tolist())
            rows.append({"model": model, "language": lang, "subset": sub, **met})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "asr_results.csv", index=False)
    print(res)

    if (OUT / "asr_language_id.csv").exists():
        print("done")
        return
    lid = []
    for _, r in m.iterrows():
        y, _ = sf.read(AUDIO_DIR / r.local_file, dtype="float32")
        p = language_probs(y, [{"start": 0, "end": len(y) / 16000}], "openai/whisper-small")
        if p:
            lid.append({"local_file": r.local_file, "subset": r.subset, **{k: v for k, v in p[0].items()
                                                                          if k not in ("start", "end")}})
    pd.DataFrame(lid).to_csv(OUT / "asr_language_id.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
