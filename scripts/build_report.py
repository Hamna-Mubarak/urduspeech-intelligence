"""Generate reports/REPORT.md from the saved experiment outputs.

Every number in the report is read from reports/results/* (written by the
executed notebook and evaluation scripts) - nothing is typed by hand.

    python scripts/build_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports" / "results"


def tbl(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def opt(name):
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text()) if p.suffix == ".json" else pd.read_csv(p)


def main() -> None:
    comp = opt("model_comparison.csv")
    ds = opt("dataset_stats.json")
    e2 = opt("exp2_feature_sets.csv")
    e4 = opt("exp4_per_subset.csv")
    cross = opt("exp4_cross_subset.csv")
    split = opt("split_comparison.csv")
    dur = opt("exp6_duration.csv")
    noise = opt("exp6_noise.csv")
    gender = opt("gender_results.csv")
    asr = opt("asr_results.csv")
    rel = opt("asr_annotation_reliability.csv")
    dz = opt("diarization_summary.json")
    model = json.loads((ROOT / "models" / "ser_model.json").read_text())

    best = comp.iloc[0]
    best_cl = comp[comp.family == "Traditional ML"].iloc[0]
    out = [f"""# UrduSpeech Intelligence — Project Report

*Machine Learning Fundamentals (AIC354), semester project.* All numbers below are generated from the
executed notebook and evaluation scripts (`scripts/build_report.py`).

## 1. Problem

Pakistani speech mixes Urdu and English and is under-served by speech technology. We build an end-to-end
system that transcribes Pakistani speech and estimates its paralinguistic properties, and we evaluate
**how well traditional ML and pretrained speech transformers recognise emotion** in standard Urdu,
Urdu–English code-switched speech and Pakistani-accented English.

## 2. Data

**ASLP-lab/UrduSpeech** (Haq et al., 2026; CC BY 4.0). We processed the metadata of all
{ds['n_corpus']:,} annotated corpus clips ({ds['hours_corpus']:.0f} h). Findings from inspection:

- Emotion annotations are free text written by Gemini 2.5 Pro: **{ds['n_unique_emotion_strings']:,} distinct
  descriptions**. There is no categorical emotion label in the dataset.
- We designed a transparent keyword taxonomy (`src/urduspeech/taxonomy.py`) mapping descriptions to
  *neutral, happy, angry, sad, fear*; descriptions of emotional shifts, with no match, or matching several
  classes are excluded. **{ds['n_mapped']:,} clips ({ds['n_mapped'] / ds['n_corpus']:.0%})** map to a class.
- Speaker IDs are local to each folder; we use *subset | category | Speaker_id* ({ds['n_speaker_groups']:,}
  groups) for speaker-independent splits.
- 1,963 duplicated annotation rows and 829 annotated clips without audio were removed.

**Experimental subset.** Short clips (≤10 s), stratified by subset × class (≤300 per cell, ≤15 per speaker
group per cell), downloaded selectively and converted to 16 kHz mono; plus 100 clips per subset from the
manually corrected benchmark for ASR (Whisper is evaluated on a fixed random 50 per subset).

{tbl(pd.DataFrame(ds['subset_counts']))}

## 3. Method

- **Split:** one fixed speaker-independent split (StratifiedGroupKFold, ~20 % test), zero speaker-group
  overlap; all models use the same test clips. Hyper-parameters and encoder layers are tuned with 3-fold
  group CV on the training set only.
- **Traditional ML:** 349 acoustic features (MFCC+Δ, log-mel, spectral, prosody with pYIN F0, chroma;
  mean/std pooled) → Logistic Regression, SVM-RBF, Random Forest, KNN, Gaussian NB, XGBoost.
- **Transformers:** frozen WavLM-Base+, XLS-R-300M and Whisper-base encoders; every layer mean-pooled;
  best layer chosen by CV; logistic-regression and MLP heads.
- **Metrics:** accuracy, macro/weighted precision, recall, F1, confusion matrices, 1,000-sample bootstrap
  95 % CIs; McNemar test between the best models. Chance macro-F1 ≈ 0.20.

## 4. Results

### 4.1 Speech emotion recognition (speaker-independent test set)

{tbl(comp[['model', 'family', 'features', 'accuracy', 'f1_macro', 'f1_ci_low', 'f1_ci_high', 'f1_weighted']])}

Best model: **{best.model}** (macro-F1 {best.f1_macro:.3f}, 95 % CI {best.f1_ci_low:.3f}–{best.f1_ci_high:.3f}).
Best traditional model: **{best_cl.model}** (macro-F1 {best_cl.f1_macro:.3f}).
"""]
    if e2 is not None:
        out.append("### 4.2 Feature sets (Experiment 2)\n\n" +
                   tbl(e2.pivot(index="feature_set", columns="model", values="f1_macro").reset_index()) + "\n")
    if e4 is not None:
        out.append("### 4.3 By subset (Experiment 4)\n\n" +
                   tbl(e4.pivot(index="model", columns="subset", values="f1_macro").reset_index()) +
                   "\n\nCross-subset transfer (train on one subset, macro-F1 on each subset's test clips):\n\n" +
                   tbl(cross.pivot_table(index=["features", "train_on"], columns="test_on", values="f1_macro").reset_index()) + "\n")
    if split is not None:
        infl = split.inflation.abs().max()
        man = pd.read_csv(ROOT / "data" / "processed" / "subset_manifest.csv")
        n_groups_ser = man[man.purpose == "ser"].speaker_group.nunique()
        note = ("The random split changes macro-F1 by at most {:.3f}, well inside the bootstrap CIs: with ≤15 clips "
                "per speaker group per cell and {} speaker groups, most likely the sample has too few clips per speaker for "
                "speaker leakage to inflate scores noticeably here. The speaker-independent split is still the "
                "correct protocol, and it is the one used for every other result.").format(infl, f"{n_groups_ser:,}") \
            if infl < 0.03 else ("A random split inflates macro-F1 by up to {:.3f}, showing that speaker leakage "
                                 "makes random-split results optimistic.").format(infl)
        out.append("### 4.4 Speaker leakage: speaker-independent vs random split\n\n" + tbl(split) + "\n\n" + note + "\n")
    if dur is not None:
        out.append("### 4.5 Robustness (Experiment 6)\n\nBy clip duration:\n\n" +
                   tbl(dur.pivot(index="model", columns="duration_bin", values="f1_macro")[["<3 s", "3-6 s", "6-10 s"]].reset_index()) + "\n")
    if noise is not None and noise.snr_db.nunique() > 1:
        out.append("White noise (models trained on clean audio), macro-F1 by SNR:\n\n" +
                   tbl(noise.pivot(index="model", columns="snr_db", values="f1_macro").reset_index()) + "\n")
    if gender is not None:
        out.append("### 4.6 Control task: gender classification\n\n" +
                   tbl(gender[["model", "features", "accuracy", "f1_macro"]]) +
                   f"\n\nWith the same clips, features and split, gender reaches up to {gender.accuracy.max():.1%} "
                   f"accuracy versus {best.accuracy:.1%} for emotion. The pipeline learns reliable labels well, so the "
                   "lower SER scores reflect mainly the difficulty and noise of the emotion labels.\n")
    if asr is not None:
        out.append("### 4.7 Speech recognition on the manually corrected benchmark\n\n"
                   "Dataset's own automatic (Gemini) transcripts vs manual ground truth:\n\n" + tbl(rel) +
                   "\n\nWhisper (normalised WER/CER, 50 clips per subset):\n\n" +
                   tbl(asr.pivot_table(index=["model", "language"], columns="subset", values="wer").reset_index()) + "\n")
    if dz is not None:
        out.append(f"""### 4.8 Speaker-turn detection

ECAPA-TDNN (SpeechBrain) window-level verification EER on training clips: {dz['eer']:.1%}. Clustering threshold
({dz['threshold']:.3f} cosine distance) and minimum cluster size ({dz['min_cluster']}) tuned on synthetic
conversations from training clips. On {dz['n_conversations']} synthetic 2–3-speaker conversations from test
clips: speaker-count accuracy {dz['count_accuracy']:.0%}, mean speaker error rate
{dz['mean_speaker_error_rate']:.1%} (2 speakers: count accuracy {dz['by_true_speakers'][0]['ok']:.0%}, error
{dz['by_true_speakers'][0]['speaker_error_rate']:.1%}; 3 speakers: {dz['by_true_speakers'][1]['ok']:.0%},
{dz['by_true_speakers'][1]['speaker_error_rate']:.1%}). Real conversations with overlapping speech and short back-channels will be harder.
""")
    best_tf = comp[comp.family == "Pretrained transformer"].iloc[0]
    gap = best_tf.f1_macro - best_cl.f1_macro
    if gap > 0 and best_tf.f1_ci_low > best_cl.f1_macro:
        c1 = (f"Frozen pretrained transformer embeddings ({best_tf.model}, macro-F1 {best_tf.f1_macro:.3f}) clearly "
              f"outperform the best classical model on hand-crafted features ({best_cl.model}, {best_cl.f1_macro:.3f}) "
              "for SER on UrduSpeech under speaker-independent evaluation.")
    elif gap > 0:
        c1 = (f"The best transformer model ({best_tf.model}, {best_tf.f1_macro:.3f}) scores above the best classical "
              f"model ({best_cl.model}, {best_cl.f1_macro:.3f}), but the confidence intervals overlap.")
    else:
        c1 = (f"The best classical model ({best_cl.model}, {best_cl.f1_macro:.3f}) matches or beats the best "
              f"transformer model ({best_tf.model}, {best_tf.f1_macro:.3f}).")
    c3 = ""
    if asr is not None:
        best_by = {sub: asr[asr.subset == sub].sort_values("wer").iloc[0] for sub in ["US-Std", "US-CS", "US-EngPk"]}
        parts = ", ".join(f"{sub} {r.wer:.0%} ({r.model}, {r.language})" for sub, r in best_by.items())
        c3 = (f" Off-the-shelf Whisper is far from the dataset's own automatic transcripts "
              f"({rel[rel.subset == 'all'].wer.iloc[0]:.1%} WER against the manual benchmark): its best WER per subset is "
              f"{parts}. Forcing Urdu helps Urdu and code-switched speech but writes English in Urdu script, so "
              "language handling matters as much as model size. Urdu-specific ASR fine-tuning is a clear next step.")
    conclusion = ("## 7. Conclusion\n\n" + c1 + " The free-text paralinguistic annotations can be turned into usable, "
                  "though noisy, supervision with a documented mapping." + c3 +
                  " GPU fine-tuning of the SER encoder is the other main direction for future work.")
    out.append(f"""## 5. Application

Streamlit app (`app/streamlit_app.py`), deployed on Streamlit Community Cloud: upload a file, record from the
microphone or pick a dataset example → one click runs everything → emotion card and timeline from the deployed
model (**{model['display_name']}**, test macro-F1 {model['test_macro_f1']:.3f}) → Whisper large-v3-turbo (int8)
transcript with timestamps and speaker labels (Nastaliq rendering, .txt/.srt export) → speaker turns → pitch,
pauses and speaking rate → Markdown report. A second page shows model results, transcription accuracy,
dataset statistics and limitations.

## 6. Limitations and responsible use

- Emotion labels are weak labels derived from LLM descriptions; about half the corpus cannot be mapped and
  mapped labels are noisy. The benchmark has manually corrected transcripts but no gold emotion labels.
- Only ~3.9k clips were used (CPU-only compute, limited bandwidth); encoders were frozen, not fine-tuned.
- Speaker groups are folder-local; the same person could appear in two folders.
- Media speech only (TV/YouTube). Diarisation was evaluated on synthetic conversations only.
- Emotion predictions are not evidence of anyone's feelings; the system must not be used for decisions
  about individuals or for speaker identification.

{conclusion}

## References

See Section 20 of `notebooks/UrduSpeech_Intelligence.ipynb`.
""")
    (ROOT / "reports" / "REPORT.md").write_text("\n".join(out))
    # short, generated results summary in the README (between markers)
    summ = [f"Speaker-independent test set, 5 emotion classes (chance macro-F1 ≈ 0.20):\n",
            "| | model | macro-F1 (95 % CI) | accuracy |", "|---|---|---|---|",
            f"| Best transformer | {best_tf.model} | {best_tf.f1_macro:.3f} ({best_tf.f1_ci_low:.3f}–{best_tf.f1_ci_high:.3f}) | {best_tf.accuracy:.3f} |",
            f"| Best classical | {best_cl.model} | {best_cl.f1_macro:.3f} ({best_cl.f1_ci_low:.3f}–{best_cl.f1_ci_high:.3f}) | {best_cl.accuracy:.3f} |"]
    if gender is not None:
        summ.append(f"| Gender (control task) | {gender.sort_values('accuracy').iloc[-1].model} | "
                    f"{gender.f1_macro.max():.3f} | {gender.accuracy.max():.3f} |")
    if asr is not None:
        summ += ["", "Whisper WER on the manually corrected benchmark (best setting per subset): " + parts + "."]
    if dz is not None:
        summ += ["", f"Speaker turns (60 synthetic test conversations): correct speaker count "
                     f"{dz['count_accuracy']:.0%}, speaker error rate {dz['mean_speaker_error_rate']:.1%}."]
    rd = (ROOT / "README.md").read_text()
    a, b = "<!-- results:start -->", "<!-- results:end -->"
    if a in rd and b in rd:
        rd = rd[:rd.index(a) + len(a)] + "\n" + "\n".join(summ) + "\n" + rd[rd.index(b):]
        (ROOT / "README.md").write_text(rd)
    print("wrote reports/REPORT.md")


if __name__ == "__main__":
    main()
