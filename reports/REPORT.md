# UrduSpeech Intelligence — Project Report

*Machine Learning Fundamentals (AIC354), semester project.* All numbers below are generated from the
executed notebook and evaluation scripts (`scripts/build_report.py`).

## 1. Problem

Pakistani speech mixes Urdu and English and is under-served by speech technology. We build an end-to-end
system that transcribes Pakistani speech and estimates its paralinguistic properties, and we evaluate
**how well traditional ML and pretrained speech transformers recognise emotion** in standard Urdu,
Urdu–English code-switched speech and Pakistani-accented English.

## 2. Data

**ASLP-lab/UrduSpeech** (Haq et al., 2026; CC BY 4.0). We processed the metadata of all
64,690 annotated corpus clips (147 h). Findings from inspection:

- Emotion annotations are free text written by Gemini 2.5 Pro: **26,410 distinct
  descriptions**. There is no categorical emotion label in the dataset.
- We designed a transparent keyword taxonomy (`src/urduspeech/taxonomy.py`) mapping descriptions to
  *neutral, happy, angry, sad, fear*; descriptions of emotional shifts, with no match, or matching several
  classes are excluded. **33,099 clips (51%)** map to a class.
- Speaker IDs are local to each folder; we use *subset | category | Speaker_id* (6,835
  groups) for speaker-independent splits.
- 1,963 duplicated annotation rows and 829 annotated clips without audio were removed.

**Experimental subset.** Short clips (≤10 s), stratified by subset × class (≤300 per cell, ≤15 per speaker
group per cell), downloaded selectively and converted to 16 kHz mono; plus 100 clips per subset from the
manually corrected benchmark for ASR (Whisper is evaluated on a fixed random 50 per subset).

| subset | angry | fear | happy | neutral | sad |
|---|---|---|---|---|---|
| US-CS | 300 | 227 | 300 | 300 | 289 |
| US-EngPk | 99 | 49 | 300 | 300 | 231 |
| US-Std | 300 | 300 | 300 | 300 | 300 |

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

| model | family | features | accuracy | f1_macro | f1_ci_low | f1_ci_high | f1_weighted |
|---|---|---|---|---|---|---|---|
| whisper_base + logreg | Pretrained transformer | whisper_base layer mean | 0.610 | 0.604 | 0.568 | 0.638 | 0.612 |
| xlsr_300m + logreg | Pretrained transformer | xlsr_300m layer 13 | 0.597 | 0.585 | 0.551 | 0.619 | 0.596 |
| wavlm_base_plus + logreg | Pretrained transformer | wavlm_base_plus layer mean | 0.582 | 0.571 | 0.534 | 0.605 | 0.581 |
| whisper_base + mlp | Pretrained transformer | whisper_base layer mean | 0.576 | 0.566 | 0.534 | 0.600 | 0.576 |
| xlsr_300m + mlp | Pretrained transformer | xlsr_300m layer 13 | 0.574 | 0.566 | 0.530 | 0.598 | 0.574 |
| wavlm_base_plus + mlp | Pretrained transformer | wavlm_base_plus layer mean | 0.567 | 0.556 | 0.517 | 0.589 | 0.566 |
| XGBoost | Traditional ML | acoustic (all) | 0.493 | 0.478 | 0.440 | 0.514 | 0.490 |
| Logistic Regression | Traditional ML | acoustic (all) | 0.466 | 0.453 | 0.421 | 0.487 | 0.466 |
| Random Forest | Traditional ML | acoustic (all) | 0.471 | 0.449 | 0.413 | 0.482 | 0.463 |
| SVM (RBF) | Traditional ML | acoustic (all) | 0.462 | 0.448 | 0.414 | 0.481 | 0.460 |
| K-Nearest Neighbors | Traditional ML | acoustic (all) | 0.417 | 0.403 | 0.366 | 0.435 | 0.412 |
| Gaussian Naive Bayes | Traditional ML | acoustic (all) | 0.393 | 0.364 | 0.332 | 0.398 | 0.377 |

Best model: **whisper_base + logreg** (macro-F1 0.604, 95 % CI 0.568–0.638).
Best traditional model: **XGBoost** (macro-F1 0.478).

### 4.2 Feature sets (Experiment 2)

| feature_set | Logistic Regression | SVM (RBF) |
|---|---|---|
| all | 0.453 | 0.448 |
| all - chroma | 0.444 | 0.443 |
| chroma | 0.314 | 0.347 |
| mel | 0.363 | 0.421 |
| mfcc | 0.411 | 0.413 |
| mfcc+prosody | 0.409 | 0.424 |
| prosody | 0.326 | 0.347 |
| spectral | 0.372 | 0.400 |

### 4.3 By subset (Experiment 4)

| model | US-CS | US-EngPk | US-Std |
|---|---|---|---|
| XGBoost | 0.517 | 0.552 | 0.369 |
| wavlm_base_plus + logreg | 0.549 | 0.558 | 0.538 |
| whisper_base + logreg | 0.597 | 0.629 | 0.553 |
| xlsr_300m + logreg | 0.528 | 0.550 | 0.603 |

Cross-subset transfer (train on one subset, macro-F1 on each subset's test clips):

| features | train_on | US-CS | US-EngPk | US-Std |
|---|---|---|---|---|
| XGBoost | US-CS | 0.402 | 0.301 | 0.339 |
| XGBoost | US-Std | 0.384 | 0.434 | 0.382 |
| XGBoost | all | 0.517 | 0.552 | 0.369 |
| whisper_base + logreg | US-CS | 0.554 | 0.483 | 0.500 |
| whisper_base + logreg | US-Std | 0.501 | 0.547 | 0.593 |
| whisper_base + logreg | all | 0.597 | 0.629 | 0.553 |

### 4.4 Speaker leakage: speaker-independent vs random split

| model | random | speaker-independent | inflation |
|---|---|---|---|
| XGBoost | 0.492 | 0.478 | 0.015 |
| whisper_base + logreg | 0.590 | 0.604 | -0.014 |

The random split changes macro-F1 by at most 0.015, well inside the bootstrap CIs: with ≤15 clips per speaker group per cell and 2,133 speaker groups, most likely the sample has too few clips per speaker for speaker leakage to inflate scores noticeably here. The speaker-independent split is still the correct protocol, and it is the one used for every other result.

### 4.5 Robustness (Experiment 6)

By clip duration:

| model | <3 s | 3-6 s | 6-10 s |
|---|---|---|---|
| XGBoost | 0.475 | 0.462 | 0.487 |
| whisper_base + logreg | 0.578 | 0.616 | 0.635 |

White noise (models trained on clean audio), macro-F1 by SNR:

| model | 0 | 10 | 20 | clean |
|---|---|---|---|---|
| XGBoost | 0.238 | 0.315 | 0.384 | 0.478 |
| whisper_base + logreg | 0.426 | 0.507 | 0.526 | 0.604 |

### 4.6 Control task: gender classification

| model | features | accuracy | f1_macro |
|---|---|---|---|
| Logistic Regression | acoustic (all) | 0.897 | 0.897 |
| SVM (RBF) | acoustic (all) | 0.916 | 0.916 |
| whisper_base + logreg | whisper_base layer 3 | 0.938 | 0.938 |
| whisper_base + mlp | whisper_base layer 3 | 0.933 | 0.933 |

With the same clips, features and split, gender reaches up to 93.8% accuracy versus 61.0% for emotion. The pipeline learns reliable labels well, so the lower SER scores reflect mainly the difficulty and noise of the emotion labels.

### 4.7 Speech recognition on the manually corrected benchmark

Dataset's own automatic (Gemini) transcripts vs manual ground truth:

| subset | n | wer | cer | frac_corrected |
|---|---|---|---|---|
| US-CS | 1849 | 0.024 | 0.021 | 0.103 |
| US-EngPk | 143 | 0.004 | 0.004 | 0.021 |
| US-Std | 2159 | 0.016 | 0.014 | 0.084 |
| all | 4151 | 0.021 | 0.018 | 0.091 |

Whisper (normalised WER/CER, 50 clips per subset):

| model | language | US-CS | US-EngPk | US-Std | all |
|---|---|---|---|---|---|
| whisper-base | auto | 0.673 | 0.234 | 0.595 | 0.526 |
| whisper-base | urdu | 0.647 | 0.936 | 0.489 | 0.676 |
| whisper-large-v3-turbo | urdu | 0.436 | 0.938 | 0.194 | 0.496 |
| whisper-small | auto | 0.791 | 0.263 | 0.715 | 0.621 |
| whisper-small | urdu | 0.572 | 1.176 | 0.320 | 0.657 |

### 4.8 Speaker-turn detection

ECAPA-TDNN (SpeechBrain) window-level verification EER on training clips: 8.1%. Clustering threshold
(0.825 cosine distance) and minimum cluster size (1) tuned on synthetic
conversations from training clips. On 60 synthetic 2–3-speaker conversations from test
clips: speaker-count accuracy 62%, mean speaker error rate
14.5% (2 speakers: count accuracy 70%, error
10.9%; 3 speakers: 53%,
18.1%). Real conversations with overlapping speech and short back-channels will be harder.

## 5. Application

Streamlit app (`app/streamlit_app.py`), deployed on Streamlit Community Cloud: upload a file, record from the
microphone or pick a dataset example → one click runs everything → emotion card and timeline from the deployed
model (**whisper_base + logreg**, test macro-F1 0.604) → Whisper large-v3-turbo (int8)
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

## 7. Conclusion

Frozen pretrained transformer embeddings (whisper_base + logreg, macro-F1 0.604) clearly outperform the best classical model on hand-crafted features (XGBoost, 0.478) for SER on UrduSpeech under speaker-independent evaluation. The free-text paralinguistic annotations can be turned into usable, though noisy, supervision with a documented mapping. Off-the-shelf Whisper is far from the dataset's own automatic transcripts (2.1% WER against the manual benchmark): its best WER per subset is US-Std 19% (whisper-large-v3-turbo, urdu), US-CS 44% (whisper-large-v3-turbo, urdu), US-EngPk 23% (whisper-base, auto). Forcing Urdu helps Urdu and code-switched speech but writes English in Urdu script, so language handling matters as much as model size. Urdu-specific ASR fine-tuning is a clear next step. GPU fine-tuning of the SER encoder is the other main direction for future work.

## References

See Section 20 of `notebooks/UrduSpeech_Intelligence.ipynb`.
