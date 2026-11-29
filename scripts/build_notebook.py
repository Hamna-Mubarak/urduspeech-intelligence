"""Build notebooks/UrduSpeech_Intelligence.ipynb (then execute it with nbconvert).

    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/UrduSpeech_Intelligence.ipynb
"""
from pathlib import Path

import nbformat as nbf

DEPLOY_URL = "https://urduspeech-intelligence.streamlit.app"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


# =====================================================================
md(f"""
# UrduSpeech Intelligence
### An End-to-End Pakistani Speech Understanding and Paralinguistic Analysis System Using Machine Learning and Transformers

**Live application:** {DEPLOY_URL}

**GitHub repository:** https://github.com/Hamna-Mubarak/urduspeech-intelligence

**Dataset:** https://huggingface.co/datasets/ASLP-lab/UrduSpeech

Course: Machine Learning Fundamentals (AIC354), semester project.

| | |
|---|---|
| Data | ASLP-lab/UrduSpeech (Hugging Face), CC BY 4.0 |
| Main task | Speech Emotion Recognition (SER), 5 classes, speaker-independent evaluation |
| Secondary tasks | Gender classification (reliable-label control task), Urdu ASR evaluation (WER/CER) |
| Models | Logistic Regression, SVM, Random Forest, KNN, Gaussian NB, XGBoost; frozen WavLM-Base+, XLS-R-300M and Whisper-base encoders with trained heads; Whisper base/small and large-v3-turbo (int8) for ASR |
| Compute | CPU only (12 cores, 15 GB RAM, no GPU) |

**Contents**
1. Introduction and research questions
2. Literature review
3. Dataset inspection (full metadata)
4. Label taxonomy: from free-text descriptions to emotion classes
5. Sampling strategy and the experimental subset
6. Preprocessing and feature extraction
7. Experiment 1: traditional ML models
8. Experiment 2: feature-set comparison
9. Experiment 3: pretrained speech transformers
10. Model comparison with confidence intervals
11. Experiment 4: Urdu vs code-switched vs Pakistani English
12. Speaker-independent vs random splitting
13. Experiment 5: error analysis
14. Experiment 6: robustness to duration and noise
15. Control task: gender classification
16. Speech recognition evaluation and annotation reliability
17. Final model export and application
18. Discussion, limitations and responsible AI
19. Conclusion
20. References
""")

md("""
## 1. Introduction and research questions

Urdu has more than 230 million speakers but little speech technology built for it. Pakistani speakers
mix Urdu and English inside a single sentence, and most speech models are trained and evaluated on
high-resource languages. This project builds and evaluates a pipeline that turns Pakistani speech into
structured information (transcript, emotion estimate, language mix, speaker turns, prosody) and asks how
well classical ML and pretrained transformers handle it.

**Central research question.** How effectively can traditional machine-learning algorithms and pretrained
speech transformers recognise emotion in Pakistani Urdu and Urdu–English code-switched speech, and how does
performance change across speech subsets?

**Sub-questions**
- RQ1. Do pretrained transformer embeddings outperform hand-crafted acoustic features with classical models?
- RQ2. Which acoustic feature groups carry the most emotion information?
- RQ3. Does performance differ between standard Urdu (US-Std), code-switched speech (US-CS) and
  Pakistani-accented English (US-EngPk)? Does a model trained on one transfer to the others?
- RQ4. Which emotions are hardest to recognise, and why?
- RQ5. Does speaker-independent evaluation give lower scores than random splitting (speaker leakage)?
- RQ6. How do clip duration and background noise affect performance?
- RQ7. How reliable are the dataset's automatic annotations compared with its manually corrected benchmark,
  and how well does off-the-shelf Whisper transcribe Pakistani speech?
""")

md("""
## 2. Literature review

**UrduSpeech corpus.** Haq et al. (2026) release 156 h of Pakistani speech from YouTube and PTV archives in
three subsets (US-Std 59.2 h, US-CS 89.4 h, US-EngPk 7.3 h) and 12 content categories. Transcripts and twelve
paralinguistic descriptions per clip were generated with Gemini 2.5 Pro; a 9-hour benchmark has manually
corrected transcripts. The dataset card reports a human MOS of 4.64 and Cohen's κ of 0.68. The paralinguistic
fields are free text, not categorical labels, which matters for using them as SER targets (Section 4).

**Speech emotion recognition (SER).** Classical SER extracts frame-level low-level descriptors (MFCCs,
energy, pitch, spectral shape) and summarises them with statistics, then trains SVMs or similar classifiers
(Schuller, 2018). eGeMAPS (Eyben et al., 2016) standardised a minimal acoustic parameter set for affective
computing. Most benchmarks use acted English corpora such as IEMOCAP (Busso et al., 2008). For Urdu, Latif et
al. (2018) built a small Urdu emotional speech corpus (400 utterances, 4 emotions, from Urdu talk shows) and
showed that cross-lingual transfer from Western corpora performs poorly, motivating in-language data.

**Self-supervised speech transformers.** wav2vec 2.0 (Baevski et al., 2020) learns speech representations by
contrastive prediction over masked latent features. HuBERT (Hsu et al., 2021) predicts clustered targets and
WavLM (Chen et al., 2022) adds denoising and gated relative position bias; WavLM leads the SUPERB benchmark
(Yang et al., 2021), whose emotion task uses a frozen encoder with a lightweight head — the protocol we
follow. XLS-R (Babu et al., 2022) pre-trains wav2vec 2.0 on 436k hours in 128 languages including Urdu.
Pepino et al. (2021) showed that frozen wav2vec 2.0 embeddings with a simple downstream model are competitive
for SER and that intermediate layers carry more paralinguistic information than the final layer.

**Multilingual ASR.** Whisper (Radford et al., 2023) is trained on 680k hours of weakly supervised web audio
in 99 languages including Urdu; MMS (Pratap et al., 2023) extends ASR to 1,000+ languages. Public Urdu
evaluation data such as Common Voice (Ardila et al., 2020) and FLEURS (Conneau et al., 2023) is read speech,
not spontaneous media speech with code-switching.

**Code-switching.** Das & Gambäck (2014) define the Code-Mixing Index (CMI) to quantify how mixed an
utterance is; Gambäck & Das (2016) use it to compare corpora. Urdu–English mixing additionally crosses
scripts (Perso-Arabic and Latin), which lets us tag token language by script on transcripts.

**Research gap.** Prior Urdu SER work uses small acted or talk-show corpora and English-centric features.
No published study (to our knowledge) evaluates (a) classical vs transformer SER on UrduSpeech, (b) the
effect of Urdu–English code-switching and Pakistani English on SER, or (c) the usability of LLM-generated
free-text emotion descriptions as supervised labels. This project addresses all three, with
speaker-independent evaluation.
""")

# =====================================================================
md("## 3. Dataset inspection\n\nSetup: imports, paths and plotting style.")
code("""
import sys, json, warnings, shutil
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import soundfile as sf, librosa, librosa.display

from urduspeech.config import *
from urduspeech.taxonomy import EMOTION_CLASSES, LEXICON, map_emotion_verbose
from urduspeech.models import experiments as X
from urduspeech.evaluation.metrics import classification_metrics
from urduspeech.inference.pipeline import code_mixing

RES = REPORTS_DIR / "results"; RES.mkdir(parents=True, exist_ok=True); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
SUBSETS = ["US-Std", "US-CS", "US-EngPk"]
SUB_COL = {"US-Std": "#2A4B9B", "US-CS": "#1A8F8F", "US-EngPk": "#D9962B"}
EMO_COL = {"neutral": "#8A94A6", "happy": "#D9962B", "angry": "#C2473A", "sad": "#2A4B9B", "fear": "#7A5BA6"}
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "semibold"})
pd.set_option("display.max_colwidth", 120)
def savefig(name): plt.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight", dpi=150)
""")

md("""
### 3.1 Repository structure, licence and download strategy

We inspected the Hugging Face repository listing (`data/metadata/repo_files.txt`) before downloading anything.
The repository is ~99.5 GB, made of individual 44.1 kHz stereo WAV files plus two JSONL files per
subset/format/category folder: `*_final_transcription.jsonl` and `*_paralinguistic.jsonl` (benchmark:
`clean_transcription.jsonl`, which adds a manual `ground_truth`). Because metadata is separate from audio,
we downloaded **all metadata (89 MB)** and only the audio clips needed for experiments. The licence is
CC BY 4.0 (dataset card); the required citation is in Section 20.
""")
code("""
repo = pd.Series(open(METADATA_DIR / "repo_files.txt").read().split("\\n"))
wav = repo[repo.str.upper().str.endswith(".WAV")]
print(f"files in repo: {len(repo):,}   wav files: {len(wav):,}   jsonl files: {repo.str.endswith('.jsonl').sum()}")
print(wav.str.split("/").str[:3].str.join("/").value_counts().sort_index().to_string())
print(open(PROCESSED_DIR / "metadata_build_stats.json").read())
""")
md("""
`build_metadata.py` joined transcription and paralinguistic rows per clip. It found **1,963 duplicated
annotation rows** (dropped, first kept), **829 annotated clips whose audio file does not exist in the repo**
(excluded from audio experiments), and no corrupted JSON lines.
""")
code("""
C = pd.read_csv(PROCESSED_DIR / "corpus_metadata.csv")
B = pd.read_csv(PROCESSED_DIR / "benchmark_metadata.csv")
print("corpus rows:", len(C), "| benchmark rows:", len(B))
print("columns:", list(C.columns))
C.head(3).T
""")
code("""
miss = C.isna().mean().mul(100).round(2).rename("% missing")
miss[miss > 0].to_frame()
""")
code("""
hours = C.groupby(["subset", "format"]).duration_s.agg(clips="size", hours=lambda s: s.sum() / 3600).round(1)
display(hours.unstack())
print(f"total annotated corpus hours: {C.duration_s.sum() / 3600:.1f}")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for sub in SUBSETS:
    sns.histplot(C[C.subset == sub].duration_s.clip(upper=40), bins=80, ax=ax[0], color=SUB_COL[sub], label=sub,
                 element="step", stat="density", common_norm=False)
ax[0].set(title="Clip duration by subset", xlabel="seconds"); ax[0].legend()
cat_h = C.groupby(["category", "subset"]).duration_s.sum().div(3600).unstack().fillna(0)
cat_h[SUBSETS].plot.barh(stacked=True, ax=ax[1], color=[SUB_COL[s] for s in SUBSETS])
ax[1].set(title="Hours per content category", xlabel="hours", ylabel=""); plt.tight_layout(); savefig("eda_duration_category")
""")
md("""
Clip durations follow the card: *short* clips are ≤10 s, *long* clips 10–35 s. The total annotated hours
are slightly below the card's 156 h because of the missing/duplicated rows above. Category coverage differs
strongly between subsets (e.g. US-EngPk is dominated by a few categories), which is a confound for the
subset comparison in Experiment 4.
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
C.para_gender.str.lower().value_counts().head(5).plot.bar(ax=ax[0], color="#2A4B9B"); ax[0].set_title("gender (raw values)")
C.para_age.str.lower().value_counts().head(8).plot.barh(ax=ax[1], color="#1A8F8F"); ax[1].set_title("age (raw values)")
sns.histplot(C.confidence_score.dropna(), bins=30, ax=ax[2], color="#D9962B"); ax[2].set_title("transcription confidence_score")
plt.tight_layout(); savefig("eda_gender_age_conf")
print(C.para_gender.str.lower().value_counts().head(8).to_string())
""")
md("""
Gender is nearly categorical (male/female plus a handful of `not applicable` rows), so it can serve as a
**reliable-label control task**. Age is semi-structured. All other paralinguistic fields, including emotion,
are free text. The `confidence_score` is almost constant (≈0.98), so it carries little information about
transcript quality — we check this directly against manual ground truth in Section 16.
""")
md("### 3.2 Speakers and potential leakage")
code("""
print("raw Speaker_id values:", C.speaker_id.nunique())
print("speaker groups (subset | category | Speaker_id):", C.speaker_group.nunique())
spc = C.groupby("speaker_group").size()
print(spc.describe().round(1).to_string())
ex = C[C.speaker_id == "SPEAKER_0004"].groupby(["subset", "category"]).size()
print("\\nSPEAKER_0004 appears in", len(ex), "different subset/category folders -> IDs are local, not global")
""")
md("""
`Speaker_id` values are re-used across folders (e.g. `SPEAKER_0004` occurs in many categories), so they are
diarisation IDs local to a collection, not global identities. We therefore define a **speaker group** as
`subset | category | Speaker_id` and use it as the grouping variable for all splits. This is conservative
within a folder; the same real person could still appear in two folders (e.g. a host in both *news* and
*interview*), which we cannot detect from metadata and list as a limitation.
""")
md("### 3.3 Code-mixing in the corpus transcripts (validating the subsets)")
code("""
cm = C.transcription.fillna("").map(code_mixing)
C["english_ratio"] = cm.map(lambda d: d["english_ratio"]); C["cmi"] = cm.map(lambda d: d["cmi"])
display(C.groupby("subset")[["english_ratio", "cmi"]].agg(["mean", "median"]).round(3))
fig, ax = plt.subplots(figsize=(7, 3.4))
sns.boxplot(data=C, x="subset", y="cmi", order=SUBSETS, palette=SUB_COL, ax=ax, fliersize=1)
ax.set(title="Code-Mixing Index of dataset transcripts", ylabel="CMI (0 = monolingual)"); savefig("eda_cmi")
""")
md("""
The script-based Code-Mixing Index separates the subsets as their names promise: US-Std transcripts are
almost monolingual Urdu script, US-CS contains substantial Latin-script English, and US-EngPk is mostly
Latin script (so its "dominant language" is English and CMI measures Urdu insertions).
""")

# =====================================================================
md("""
## 4. Label taxonomy: from free-text descriptions to emotion classes

The emotion field is a free-text Gemini description such as *"consoling and concerned, with an undercurrent
of fear"*. A supervised classifier needs categorical targets, so we designed a transparent mapping
(`src/urduspeech/taxonomy.py`) — we did **not** assume a taxonomy in advance:

1. Lower-case the description.
2. Discard descriptions of an emotional **shift** (*initially…, shifting to…, begins…*) — one label cannot
   represent them.
3. Match a lexicon of word stems for five classes chosen because they (a) are standard SER categories and
   (b) have substantial support in this data: **neutral, happy, angry, sad, fear**.
4. Keep a clip only if **exactly one** class matches.
""")
code("""
emo = C.para_emotion.fillna("").str.strip().str.lower()
print(f"distinct emotion descriptions: {emo.nunique():,} over {len(C):,} clips")
display(emo.value_counts().head(25).rename("clips").to_frame())
for k, v in LEXICON.items(): print(f"{k:8s}: {', '.join(v)}")
""")
code("""
reason = C.emotion_label.copy()
tab = pd.crosstab(reason, C.subset)[SUBSETS]; tab["total"] = tab.sum(1)
display(tab.sort_values("total", ascending=False))
mapped = C[C.emotion_label.isin(EMOTION_CLASSES)]
print(f"mapped to a class: {len(mapped):,} clips ({len(mapped) / len(C):.1%})")
fig, ax = plt.subplots(figsize=(8, 3.5))
pd.crosstab(mapped.emotion_label, mapped.subset)[SUBSETS].loc[EMOTION_CLASSES].plot.bar(ax=ax, color=[SUB_COL[s] for s in SUBSETS])
ax.set(title="Mapped emotion classes per subset (all corpus clips)", xlabel="", ylabel="clips"); plt.xticks(rotation=0); savefig("eda_emotion_classes")
""")
code("""
# examples of each mapping outcome, to judge plausibility
for lab in EMOTION_CLASSES + ["excluded:no_match", "excluded:ambiguous", "excluded:shift"]:
    ex = C[C.emotion_label == lab].para_emotion.drop_duplicates().sample(5, random_state=SEED).tolist()
    print(f"{lab:20s} | " + " || ".join(ex))
""")
md("""
About half the corpus maps to a class. Most unmatched descriptions describe **speech acts or stances**
("inquisitive", "assertive", "contemplative", "engaged") rather than basic emotions — this is a property of
how the LLM annotated, and excluding them avoids inventing labels. The class distribution is very uneven
across subsets: US-CS and US-EngPk contain few *sad* and *fear* clips, which limits Experiment 4.
These are **weak labels**: an LLM's reading of a clip, mapped by our rules. Any SER score below is a measure
of agreement with those labels, not with speakers' true emotions.
""")

# =====================================================================
md("""
## 5. Sampling strategy and the experimental subset

Downloading 99.5 GB and extracting transformer embeddings for 70k clips on a CPU is not feasible, nor
needed: classical models saturate at a few thousand examples and the comparison only requires the **same**
test set for all models. `select_and_download.py` therefore:

- uses **short clips (≤10 s)** only, where one clip-level emotion is more plausible;
- stratifies by **subset × emotion class**, at most **300 clips per cell** (all clips when fewer exist);
- caps any speaker group at 15 clips per cell for speaker diversity;
- adds 100 benchmark clips per subset for ASR evaluation;
- converts audio to **16 kHz mono 16-bit PCM** at download time (the input rate of all models used).

Cell sizes of ~300 give ~60 test clips per cell, enough for class-wise F1 with reasonable variance (we add
bootstrap confidence intervals in Section 10).
""")
code("""
M = pd.read_csv(PROCESSED_DIR / "subset_manifest.csv")
print("download status:", M.download_ok.value_counts().to_dict(), "| failures:", M[M.download_ok == 0].download_msg.value_counts().head(3).to_dict())
ser = M[(M.purpose == "ser") & (M.download_ok == 1)]
display(pd.crosstab(ser.subset, ser.emotion_label, margins=True)[EMOTION_CLASSES + ["All"]])
print("speaker groups in SER subset:", ser.speaker_group.nunique(), "| total audio hours:", round(ser.duration_s.sum() / 3600, 2))
""")

# =====================================================================
md("""
## 6. Preprocessing and feature extraction

**Preprocessing.** 16 kHz mono; peak normalisation before acoustic feature extraction (removes recording
gain differences between sources); clips shorter than 0.1 s are rejected; no silence trimming (pauses are
part of prosody).

**Hand-crafted features** (`src/urduspeech/features/acoustic.py`), each summarised by mean and standard
deviation over 10 ms frames:

| group | features | rationale |
|---|---|---|
| mfcc | 40 MFCCs + 40 deltas | spectral envelope / voice quality and its dynamics |
| mel | 64 log-mel bands | coarse energy distribution across frequency |
| spectral | centroid, bandwidth, roll-off, flatness, 7-band contrast, ZCR | brightness, noisiness, harmonicity |
| prosody | RMS energy stats, pYIN F0 mean/std/percentiles/range/slope, voiced ratio, onset rate, duration | pitch and loudness are the classic arousal cues |
| chroma | 12 pitch-class bins | music feature — included only to test empirically whether it helps |

**Transformer embeddings** (`features/embeddings.py`): each clip is passed once through a frozen encoder and
the hidden states of **every layer** are mean-pooled over time (Whisper: only over frames that contain audio,
since Whisper pads to 30 s). Layer choice is made by cross-validation on the training set only.
""")
code("""
# one example clip per emotion: waveform, log-mel spectrogram and pitch track
ex = ser[ser.subset == "US-Std"].groupby("emotion_label").head(1).set_index("emotion_label").loc[EMOTION_CLASSES]
fig, axes = plt.subplots(3, 5, figsize=(18, 8))
for j, (lab, r) in enumerate(ex.iterrows()):
    y, sr = sf.read(AUDIO_DIR / r.local_file)
    librosa.display.waveshow(y, sr=sr, ax=axes[0, j], color=EMO_COL[lab]); axes[0, j].set_title(f"{lab}\\n“{r.para_emotion[:40]}”", fontsize=9)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, hop_length=160), ref=np.max)
    librosa.display.specshow(S, sr=sr, hop_length=160, x_axis="time", y_axis="mel", ax=axes[1, j])
    f0, _, _ = librosa.pyin(y, fmin=65, fmax=500, sr=sr, hop_length=320)
    axes[2, j].plot(librosa.times_like(f0, sr=sr, hop_length=320), f0, color=EMO_COL[lab]); axes[2, j].set_ylim(50, 450)
for a, t in zip(axes[:, 0], ["waveform", "log-mel", "F0 (Hz)"]): a.set_ylabel(t)
plt.tight_layout(); savefig("features_examples")
""")
code("""
data = X.load_ser_data()
print("SER clips with features:", len(data.meta), "| acoustic feature dims:", data.X_ac.shape[1])
print(data.meta.split_speaker.value_counts().to_string())
tr_g = set(data.meta[data.meta.split_speaker == "train"].speaker_group); te_g = set(data.meta[data.meta.split_speaker == "test"].speaker_group)
print("speaker groups train/test/overlap:", len(tr_g), len(te_g), len(tr_g & te_g))
display(pd.crosstab(data.meta.split_speaker, [data.meta.subset, data.meta.emotion_label]))
""")
md("""
The fixed speaker-independent split (StratifiedGroupKFold, 5 folds, first fold held out ≈ 20 %) has **zero
speaker-group overlap** between train and test, and roughly preserves the subset × emotion proportions.
Every model below is tested on exactly these clips.
""")
code("""
# quick look at the most class-discriminative single features (ANOVA F on training data)
from sklearn.feature_selection import f_classif
tr = (data.meta.split_speaker == "train").values
F, p = f_classif(data.X_ac[tr].fillna(0), data.meta.emotion_label[tr])
top = pd.Series(F, index=data.X_ac.columns).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
top[::-1].plot.barh(ax=ax[0], color="#1A8F8F"); ax[0].set_title("Top-15 features by ANOVA F (train)")
sns.boxplot(data=data.meta.assign(f0=data.X_ac.f0_mean, rms=data.X_ac.rms0_mean)[tr], x="emotion_label", y="f0",
            order=EMOTION_CLASSES, palette=EMO_COL, ax=ax[1], fliersize=1); ax[1].set_title("Mean F0 by emotion (train)")
plt.tight_layout(); savefig("features_anova")
""")

# =====================================================================
md("""
## 7. Experiment 1 — Traditional ML models on acoustic features

All six classifiers use median imputation and standardisation inside an sklearn `Pipeline` (fitted on train
only). Class imbalance is handled with balanced class weights (XGBoost: balanced sample weights).
Hyper-parameters are chosen by 3-fold **StratifiedGroupKFold** on the training set, optimising macro-F1.
Macro-F1 is the primary metric because classes are imbalanced; chance level for 5 classes is ≈0.20.
""")
code("""
e1, e1_models, e1_preds = X.experiment1_classical(data)
e1.drop(columns="_metrics").round(3)
""")

md("""
## 8. Experiment 2 — Which acoustic features matter?

Logistic Regression and SVM are retrained on each feature group alone and on combinations.
""")
code("""
e2 = X.experiment2_feature_sets(data)
e2.to_csv(RES / "exp2_feature_sets.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 3.8))
sns.barplot(data=e2, x="feature_set", y="f1_macro", hue="model", palette=["#1A8F8F", "#2A4B9B"], ax=ax)
ax.axhline(0.2, ls=":", c="grey"); ax.set(title="Macro-F1 by feature set (speaker-independent test)", xlabel="", ylabel="macro-F1")
plt.xticks(rotation=20); savefig("exp2_feature_sets")
e2.pivot(index="feature_set", columns="model", values="f1_macro").round(3)
""")

# =====================================================================
md("""
## 9. Experiment 3 — Pretrained speech transformers

Frozen encoders (no fine-tuning — infeasible on CPU) with two trained heads: logistic regression and a
one-hidden-layer MLP (256 units, early stopping). For each encoder we first select the pooled layer with a
fixed logistic-regression probe under 3-fold group CV **on the training set**, then tune the heads.

| encoder | params | pre-training | languages |
|---|---|---|---|
| `microsoft/wavlm-base-plus` | 94 M | self-supervised, 94k h | English |
| `facebook/wav2vec2-xls-r-300m` | 300 M | self-supervised, 436k h | 128 incl. Urdu |
| `openai/whisper-base` (encoder) | 20 M (enc.) | supervised ASR, 680k h | 99 incl. Urdu |
""")
code("""
ENCODERS = [k for k in ["wavlm_base_plus", "xlsr_300m", "whisper_base"] if (PROCESSED_DIR / f"emb_{k}.npy").exists()]
print("encoders with extracted embeddings:", ENCODERS)
e3, layer_curves, e3_models, e3_preds = X.experiment3_transformers(data, ENCODERS)
e3.drop(columns="_metrics").round(3)
""")
code("""
fig, ax = plt.subplots(figsize=(10, 3.8))
for k, c in zip(layer_curves, ["#2A4B9B", "#1A8F8F", "#D9962B"]):
    d = layer_curves[k][layer_curves[k].layer != "mean"]
    ax.errorbar(d.layer.astype(int) / (len(d) - 1), d.cv_f1_macro, yerr=d.cv_f1_std, label=k, color=c, marker="o", ms=3, capsize=2)
ax.set(title="Layer-wise emotion probe (3-fold group CV on train)", xlabel="relative layer depth (0 = CNN output, 1 = last)", ylabel="CV macro-F1"); ax.legend()
savefig("exp3_layers")
pd.concat({k: v.set_index("layer").cv_f1_macro for k, v in layer_curves.items()}, axis=1).round(3).T
""")
md("""
Consistent with Pepino et al. (2021), emotion information peaks in **intermediate layers** for the
self-supervised encoders rather than at the top, which is specialised for the pre-training objective.
""")

# =====================================================================
md("""
## 10. Model comparison with confidence intervals

95 % confidence intervals for macro-F1 come from 1,000 bootstrap resamples of the test set (resampling
clips; the models are fixed). Overlapping intervals mean differences are not reliable.
""")
code("""
rng = np.random.default_rng(SEED)
te = (data.meta.split_speaker == "test").values; y_te = data.meta.emotion_label.values[te]
boot_idx = [rng.integers(0, te.sum(), te.sum()) for _ in range(1000)]
from sklearn.metrics import f1_score
def ci(pred):
    s = [f1_score(y_te[i], pred[i], average="macro", labels=EMOTION_CLASSES, zero_division=0) for i in boot_idx]
    return np.percentile(s, [2.5, 97.5])
all_preds = {**e1_preds, **e3_preds}
comp = pd.concat([e1.assign(family="Traditional ML"), e3.assign(family="Pretrained transformer")], ignore_index=True)
comp[["f1_ci_low", "f1_ci_high"]] = np.vstack([ci(all_preds[m]) for m in comp.model])
comp = comp.sort_values("f1_macro", ascending=False).reset_index(drop=True)
comp.drop(columns=["_metrics"]).to_csv(RES / "model_comparison.csv", index=False)
json.dump(dict(zip(comp.model, comp["_metrics"])), open(RES / "metrics_full.json", "w"))
fig, ax = plt.subplots(figsize=(9, 0.42 * len(comp) + 1))
cols = comp.family.map({"Traditional ML": "#1A8F8F", "Pretrained transformer": "#2A4B9B"})
ax.barh(comp.model, comp.f1_macro, color=cols, xerr=[comp.f1_macro - comp.f1_ci_low, comp.f1_ci_high - comp.f1_macro], capsize=3)
ax.axvline(0.2, ls=":", c="grey"); ax.invert_yaxis(); ax.set(xlabel="macro-F1 (test, 95% bootstrap CI)", title="All SER models")
savefig("comparison_all")
comp[["model", "family", "features", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_ci_low", "f1_ci_high", "f1_weighted"]].round(3)
""")
code("""
best_cl = comp[comp.family == "Traditional ML"].iloc[0].model
best_tf = comp[comp.family == "Pretrained transformer"].iloc[0].model
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
for ax, name in zip(axes[:2], [best_cl, best_tf]):
    m = comp.set_index("model").loc[name, "_metrics"]; cm = np.array(m["confusion_matrix"])
    sns.heatmap(cm / cm.sum(1, keepdims=True), annot=cm, fmt="d", cmap="Blues", xticklabels=EMOTION_CLASSES,
                yticklabels=EMOTION_CLASSES, cbar=False, ax=ax)
    ax.set(title=f"{name}\\nmacro-F1 {m['f1_macro']:.3f}", xlabel="predicted", ylabel="true")
pc = pd.DataFrame({n: {c: comp.set_index("model").loc[n, "_metrics"]["per_class"][c]["f1-score"] for c in EMOTION_CLASSES} for n in [best_cl, best_tf]})
pc.plot.bar(ax=axes[2], color=["#1A8F8F", "#2A4B9B"]); axes[2].set(title="Class-wise F1", ylim=(0, 1)); axes[2].tick_params(axis="x", rotation=0)
plt.tight_layout(); savefig("confusion_best")
print("McNemar test, best classical vs best transformer:")
from statsmodels.stats.contingency_tables import mcnemar
a = all_preds[best_cl] == y_te; b = all_preds[best_tf] == y_te
tbl = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
print(tbl, mcnemar(tbl, exact=False, correction=True))
""")

# =====================================================================
md("""
## 11. Experiment 4 — Standard Urdu vs code-switched vs Pakistani English

(a) Test-set scores broken down by subset for the best models. (b) Cross-subset transfer: train on one
subset's training clips only, test on every subset's test clips.
""")
code("""
meta_te = data.meta[te].reset_index(drop=True)
key_models = [best_cl, best_tf] + [m for m in comp.model if m not in (best_cl, best_tf)][:2]
e4 = X.per_subset_breakdown(meta_te, {m: all_preds[m] for m in key_models}, EMOTION_CLASSES)
e4.to_csv(RES / "exp4_per_subset.csv", index=False)
display(e4.pivot(index="model", columns="subset", values="f1_macro").round(3))
print(meta_te.groupby(["subset", "emotion_label"]).size().unstack()[EMOTION_CLASSES])
""")
code("""
from sklearn.base import clone
cl_est = e1_models[best_cl]
tf_est, tf_layer = e3_models[best_tf]
E_best = X.emb_matrix(X.load_embeddings(comp.set_index("model").loc[best_tf, "encoder"], data.meta), tf_layer)
cross = pd.concat([
    X.experiment4_cross_subset(data, data.X_ac.values, lambda: clone(cl_est), best_cl),
    X.experiment4_cross_subset(data, E_best, lambda: clone(tf_est), best_tf)])
cross.to_csv(RES / "exp4_cross_subset.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, (f, g) in zip(axes, cross.groupby("features", sort=False)):
    sns.heatmap(g.pivot(index="train_on", columns="test_on", values="f1_macro").loc[["US-Std", "US-CS", "all"], SUBSETS],
                annot=True, fmt=".2f", cmap="Blues", vmin=0.2, vmax=0.7, ax=ax, cbar=False); ax.set_title(f)
plt.tight_layout(); savefig("exp4_cross")
""")
md("""
Note on interpretation: subset differences are confounded by **class composition** (US-EngPk has very few
angry/fear test clips, so its macro-F1 is driven by a handful of examples) and by **content category**.
Macro-F1 for small cells has wide uncertainty; we interpret only large, consistent gaps.
""")

# =====================================================================
md("""
## 12. Speaker-independent vs random splitting (speaker leakage)

The same models are retrained on a **random** split of identical size, where clips of a speaker can appear in
both train and test.
""")
code("""
rows = []
for split in ["split_speaker", "split_random"]:
    r1, _, _ = X.experiment1_classical(data, split_col=split, models=[best_cl])
    r3, _, _, _ = X.experiment3_transformers(data, [comp.set_index("model").loc[best_tf, "encoder"]], split_col=split)
    r3 = r3[r3.model == best_tf]
    for r in pd.concat([r1, r3]).itertuples():
        rows.append({"model": r.model, "split": "speaker-independent" if split == "split_speaker" else "random",
                     "accuracy": r.accuracy, "f1_macro": r.f1_macro})
split_cmp = pd.DataFrame(rows).pivot(index="model", columns="split", values="f1_macro")
split_cmp["inflation"] = split_cmp["random"] - split_cmp["speaker-independent"]
split_cmp.reset_index().to_csv(RES / "split_comparison.csv", index=False)
split_cmp.round(3)
""")

# =====================================================================
md("## 13. Experiment 5 — Error analysis")
code("""
pred = all_preds[best_tf]
err = meta_te.assign(pred=pred, correct=pred == meta_te.emotion_label.values)
pairs = err[~err.correct].groupby(["emotion_label", "pred"]).size().sort_values(ascending=False).head(8)
print("most frequent confusions (true -> predicted):"); print(pairs.to_string())
display(err.groupby("category").correct.agg(["mean", "size"]).rename(columns={"mean": "accuracy"}).sort_values("accuracy").round(3))
""")
code("""
# what did the LLM actually write for the misclassified clips?
show = err[~err.correct].groupby(["emotion_label", "pred"]).head(2)
show[["subset", "category", "emotion_label", "pred", "para_emotion", "para_tone"]].head(20)
""")
code("""
# confidence vs correctness: are high-probability predictions more accurate?
est, layer = e3_models[best_tf]
proba = est.predict_proba(E_best[te]).max(1)
err["confidence"] = proba
err["conf_bin"] = pd.qcut(err.confidence, 5)
calib = err.groupby("conf_bin", observed=True).correct.agg(["mean", "size"]).rename(columns={"mean": "accuracy"})
display(calib.round(3))
err.to_csv(RES / "exp5_errors.csv", index=False)
""")
md("""
Typical failure modes (see the tables above for this run's numbers):
- **Neutral ↔ sad** and **neutral ↔ fear** confusions: low-arousal emotions share flat pitch and low energy;
  arousal is far easier to recognise from audio than valence.
- **Happy ↔ angry**: both high-arousal; many *happy* clips are "enthusiastic/upbeat" presenters.
- **Label noise**: many misclassified descriptions are mixed ("serious and concerned", "playful but tense"),
  and the LLM saw the transcript content too — text-implied emotion is not always audible.
- Prediction confidence is informative: the highest-confidence quintile is markedly more accurate than the
  lowest, which is why the app shows the full probability distribution instead of only a label.
""")

# =====================================================================
md("## 14. Experiment 6 — Robustness to duration and noise")
code("""
e6 = X.duration_breakdown(meta_te, {m: all_preds[m] for m in [best_cl, best_tf]}, EMOTION_CLASSES)
e6.to_csv(RES / "exp6_duration.csv", index=False)
e6.pivot(index="model", columns="duration_bin", values="f1_macro").round(3)
""")
code("""
enc_key = comp.set_index("model").loc[best_tf, "encoder"]
noise_rows = [{"snr_db": "clean", "model": best_cl, "f1_macro": comp.set_index("model").loc[best_cl, "f1_macro"]},
              {"snr_db": "clean", "model": best_tf, "f1_macro": comp.set_index("model").loc[best_tf, "f1_macro"]}]
for snr in [20, 10, 0]:
    pa = PROCESSED_DIR / f"noise_acoustic_snr{snr}.parquet"; pe = PROCESSED_DIR / f"noise_emb_{enc_key}_snr{snr}.npy"
    if not (pa.exists() and pe.exists()):
        print(f"noise features for SNR {snr} dB not found - run scripts/noise_features.py {enc_key}"); continue
    A = pd.read_parquet(pa).set_index("local_file").loc[meta_te.local_file][data.X_ac.columns]
    Ei = pd.read_csv(PROCESSED_DIR / f"noise_emb_{enc_key}_snr{snr}_index.csv").local_file
    En = np.load(pe).astype(np.float32)[pd.Series(range(len(Ei)), index=Ei).loc[meta_te.local_file].values]
    noise_rows.append({"snr_db": snr, "model": best_cl, "f1_macro": classification_metrics(meta_te.emotion_label, e1_models[best_cl].predict(A.values), EMOTION_CLASSES)["f1_macro"]})
    noise_rows.append({"snr_db": snr, "model": best_tf, "f1_macro": classification_metrics(meta_te.emotion_label, tf_est.predict(X.emb_matrix(En, tf_layer)), EMOTION_CLASSES)["f1_macro"]})
noise = pd.DataFrame(noise_rows); noise.to_csv(RES / "exp6_noise.csv", index=False)
noise.pivot(index="model", columns="snr_db", values="f1_macro").round(3)
""")

# =====================================================================
md("""
## 15. Control task — gender classification

Gender labels are nearly categorical and consistent, so this task tells us whether low SER scores come from
the **features/models** or from the **labels**. Same clips, same speaker-independent split.
""")
code("""
gd = X.SERData(meta=data.meta[data.meta.gender_label.isin(["male", "female"])].reset_index(drop=True), X_ac=None, labels=["female", "male"])
gmask = data.meta.gender_label.isin(["male", "female"]).values
gd.X_ac = data.X_ac[gmask].reset_index(drop=True)
g1, _, _ = X.experiment1_classical(gd, target="gender_label", models=["Logistic Regression", "SVM (RBF)"])
g3, _, _, _ = X.experiment3_transformers(gd, [enc_key], target="gender_label")
gender = pd.concat([g1, g3]).drop(columns="_metrics")
gender.to_csv(RES / "gender_results.csv", index=False)
gender[["model", "features", "accuracy", "f1_macro"]].round(3)
""")

# =====================================================================
md("""
## 16. Speech recognition evaluation and annotation reliability

Run by `scripts/eval_asr.py` on a fixed random sample of 50 benchmark clips per subset (150 clips, the same
for every configuration; CPU decoding takes ~4 s per clip). It uses the same `transcribe()` function as the web app.
Three Whisper sizes are compared: base (74 M parameters) and small (244 M) through `transformers`, and
**large-v3-turbo** (809 M, 4-layer decoder) converted to CTranslate2 with int8 weights and decoded with
`faster-whisper` (beam 5, Silero VAD). int8 weights keep it at ~1.4 GB of RAM so it fits the free hosting tier;
the web app uses it for transcription.
References are the **manually corrected** `ground_truth` transcripts of US-benchmark. Text is normalised
identically for reference and hypothesis (NFKC, Arabic/Urdu letter variants unified, diacritics and
punctuation removed, Latin lower-cased).

Decoding safeguard: off-the-shelf Whisper sometimes falls into repetition loops on Urdu (e.g. one word
repeated until the 448-token limit). `transcribe()` caps new tokens in proportion to audio duration and cuts
any word n-gram repeated more than twice in a row (`collapse_repeats`). Both evaluation and app use it.
""")
code("""
rel = pd.read_csv(RES / "asr_annotation_reliability.csv")
print("Dataset's automatic (Gemini) transcripts vs manual ground truth, all benchmark clips:")
display(rel.round(3))
asr = pd.read_csv(RES / "asr_results.csv")
display(asr.pivot_table(index=["model", "language"], columns="subset", values=["wer", "cer"]).round(3))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
a = asr[asr.subset != "all"]
sns.barplot(data=a, x="subset", y="wer", hue=a.model + " / " + a.language, order=SUBSETS, ax=ax[0], palette="Blues")
ax[0].set(title="Whisper WER on US-benchmark (lower is better)", ylabel="WER"); ax[0].legend(fontsize=8)
lid = pd.read_csv(RES / "asr_language_id.csv")
lid.groupby("subset")[["Urdu", "English", "Hindi", "Punjabi"]].mean().loc[SUBSETS].plot.bar(stacked=True, ax=ax[1],
    color=["#2A4B9B", "#D9962B", "#9AA5B8", "#1A8F8F"]); ax[1].set(title="Whisper-small language-ID (mean probability)", xlabel=""); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); savefig("asr")
P = pd.read_csv(RES / "asr_predictions.csv")
P[(P.model == "whisper-large-v3-turbo") & (P.language == "urdu")].sort_values("wer")[["subset", "reference", "hypothesis", "wer"]].iloc[[0, 40, 80, 120]]
""")

md("""
### 16b. Speaker-turn detection (diarisation) evaluation

UrduSpeech clips are already diarised into single-speaker utterances, so there is no multi-speaker ground
truth. `scripts/eval_diarization.py` therefore (i) measures speaker **verification** quality (EER) of
the ECAPA-TDNN speaker encoder (SpeechBrain, trained on VoxCeleb; Desplanques et al., 2020) on same- vs
different-speaker 2-s windows of *training* clips, (ii) **tunes** the clustering
distance threshold and minimum cluster size by grid search on 40 synthetic conversations built from
*training* clips, and (iii) **evaluates** once on 60 synthetic 2- and 3-speaker conversations built from
*test* clips of different speaker groups. The speaker error rate is the share of speech frames assigned to
the wrong speaker after optimal (Hungarian) speaker mapping.
""")
code("""
dz = json.load(open(RES / "diarization_summary.json"))
tune = pd.read_csv(RES / "diarization_tuning.csv")
fig, ax = plt.subplots(figsize=(8, 3.3))
for mc, g in tune.groupby("min_cluster"):
    ax.plot(g.threshold, g.train_ser, marker="o", ms=3, label=f"min cluster = {mc}")
ax.axvline(dz["threshold"], ls=":", c="grey"); ax.set(xlabel="cosine distance threshold", ylabel="speaker error rate (train)",
       title="Diarisation tuning on training conversations"); ax.legend(); savefig("diarization_tuning")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in dz.items() if k != "by_true_speakers"})
display(pd.DataFrame(dz["by_true_speakers"]).rename(columns={"ok": "count_accuracy"}).round(3))
dze = pd.read_csv(RES / "diarization_eval.csv")
display(pd.crosstab(dze.true_speakers, dze.pred_speakers, rownames=["true"], colnames=["predicted speakers"]))
""")

# =====================================================================
md("""
## 17. Final model export and application

The deployed emotion model is the configuration with the best test macro-F1. Because we choose it by its
test score, that reported score is slightly optimistic (selection bias); the cross-validation scores in
Sections 7–9 are the unbiased guide. The model is saved exactly as evaluated (trained on the training split).
""")
code("""
import joblib
from sklearn.calibration import CalibratedClassifierCV
row = comp.iloc[0]
if row.family == "Pretrained transformer":
    est, layer = e3_models[row.model]
    meta = {"kind": "embedding", "encoder_key": row.encoder, "layer": layer if layer == "mean" else int(layer)}
else:
    est = e1_models[row.model]; layer = None
    meta = {"kind": "acoustic", "feature_columns": list(data.X_ac.columns)}
    if not hasattr(est, "predict_proba"):   # SVM without probabilities -> Platt scaling on train
        est = CalibratedClassifierCV(est, cv=3).fit(data.X_ac.values[tr], data.meta.emotion_label.values[tr])
meta |= {"labels": EMOTION_CLASSES, "display_name": row.model, "test_macro_f1": float(row.f1_macro),
         "test_accuracy": float(row.accuracy), "trained_on": "UrduSpeech short clips, speaker-independent train split"}
MODELS_DIR.mkdir(exist_ok=True)
joblib.dump(est, MODELS_DIR / "ser_model.joblib"); (MODELS_DIR / "ser_model.json").write_text(json.dumps(meta, indent=2))
# keep the best classical model too (light-weight fallback)
joblib.dump(e1_models[best_cl], MODELS_DIR / "ser_classical.joblib")
print(json.dumps(meta, indent=2)[:600])
""")
code("""
# dataset statistics for the app's Dataset page
stats = {"n_corpus": int(len(C)), "hours_corpus": float(C.duration_s.sum() / 3600),
         "n_unique_emotion_strings": int(emo.nunique()), "n_mapped": int(len(mapped)),
         "n_speaker_groups": int(C.speaker_group.nunique()),
         "subset_category": C.groupby(["subset", "category"]).duration_s.sum().div(3600).rename("hours").reset_index().to_dict("records"),
         "emotion_mapping": C.groupby(["emotion_label", "subset"]).size().rename("count").reset_index().rename(columns={"emotion_label": "label"}).to_dict("records"),
         "top_emotion_strings": emo.value_counts().head(30).rename_axis("description").rename("clips").reset_index().to_dict("records"),
         "subset_counts": pd.crosstab(ser.subset, ser.emotion_label).reset_index().to_dict("records")}
(RES / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False))

# demo clips for the app: one correctly-classified test clip per emotion + a two-speaker concatenation
SAMPLES = DATA_DIR / "samples"; SAMPLES.mkdir(exist_ok=True)
picks = []
for lab in EMOTION_CLASSES:
    r = err[(err.emotion_label == lab) & err.correct & (err.subset != "US-EngPk")].sort_values("duration_s", ascending=False).iloc[0]
    fn = f"{lab}_{r.subset}_{r.category.lower()}.wav"; shutil.copy(AUDIO_DIR / r.local_file, SAMPLES / fn)
    picks.append({"file": fn, "label": f"{r.subset} {r.category.lower()} clip (labelled {lab})"})
cs = err[err.subset == "US-CS"].sort_values("duration_s", ascending=False)
a, b = cs.iloc[0], cs[cs.speaker_group != cs.iloc[0].speaker_group][cs.gender_label != cs.iloc[0].gender_label].iloc[0]
ya, _ = sf.read(AUDIO_DIR / a.local_file); yb, _ = sf.read(AUDIO_DIR / b.local_file)
sf.write(SAMPLES / "two_speakers_US-CS.wav", np.concatenate([ya, np.zeros(8000), yb, np.zeros(8000), ya[: len(ya) // 2]]), 16000)
picks.append({"file": "two_speakers_US-CS.wav", "label": "Two US-CS clips joined (two different speakers)"})
pd.DataFrame(picks).to_csv(SAMPLES / "samples.csv", index=False)
pd.DataFrame(picks)
""")
md("""
The application (`app/streamlit_app.py`) wires these artefacts into a working product:

| module | implementation |
|---|---|
| Upload & processing | ffmpeg decoding of WAV/MP3/M4A/OGG/FLAC → 16 kHz mono; size (25 MB), duration (10 min), silence and corruption checks |
| Transcription | Whisper large-v3-turbo (int8, faster-whisper) with Urdu forced and segment timestamps; .txt/.srt download |
| Emotion | exported SER model: clips ≤11 s scored whole (as in training); longer audio in 6-s windows (3-s hop) → timeline + duration-weighted clip distribution |
| Voice | pYIN pitch contour, pitch range, pauses, speaking rate (language-ID and CMI are analysed in this notebook) |
| Speakers | energy VAD → ECAPA-TDNN speaker embeddings → agglomerative clustering; anonymous Speaker 1…n |
| Input & report | upload, in-browser microphone recording or bundled dataset examples; Markdown report download |
| Dashboards | model comparison, confusion matrices, class-wise scores, subset results, ASR WER, dataset statistics |
""")

# =====================================================================
md("""
## 18. Discussion, limitations and responsible AI

**Findings (answers to the research questions are summarised from the executed results above):**

- **RQ1 – transformers vs classical.** Compare Section 10: frozen self-supervised embeddings with a linear
  head versus the best classical model on hand-crafted features. The McNemar test indicates whether the gap
  is statistically significant on this test set.
- **RQ2 – features.** Section 8 shows which acoustic groups carry information; chroma is expected to be
  weakest on its own, and prosody alone is limited while MFCC-based features carry most of the signal.
- **RQ3 – subsets.** Section 11; subset differences must be read together with the very different class
  composition per subset (Section 5).
- **RQ4 – hardest emotions.** Section 13: low-arousal classes (sad/fear vs neutral) are the most confused.
- **RQ5 – leakage.** Section 12 quantifies how much a random split inflates the score.
- **RQ6 – robustness.** Section 14: effect of duration bins and white noise at 20/10/0 dB SNR.
- **RQ7 – annotation and ASR quality.** Section 16 measures how much the manual correction changed the
  automatic transcripts and how far off-the-shelf Whisper is from usable Urdu ASR.

**Limitations**
- *Weak labels.* Emotion classes come from rule-mapping LLM descriptions; about half of all clips cannot be
  mapped, and mapped labels are noisy. The control task (Section 15) separates model capability from label
  quality. The benchmark's paralinguistic fields are also model-generated, so no gold emotion labels exist.
- *Subset of the data.* 3.9k short clips (≈20 % of mappable short clips) because of CPU-only compute and
  bandwidth. Larger samples would narrow confidence intervals but are unlikely to change the ranking.
- *Speaker groups* are folder-local; the same person could appear in two categories.
- *No fine-tuning.* Frozen encoders only; end-to-end fine-tuning (GPU) would likely improve the transformer
  results.
- *Domain.* Media speech (TV, YouTube); everyday conversation and telephone audio are untested.
- *Diarisation* is evaluated only on synthetic conversations (joined single-speaker clips with silences
  between turns, Section 16b); real conversations with overlaps and short back-channels are harder.
  Segment-level language-ID is only evaluated at clip level (Section 16).

**Responsible use.** Emotion predictions are not evidence of anyone's internal state. The system must not be
used for decisions about individuals (hiring, grading, policing, health) and does not perform speaker
identification. Accent- and gender-related behaviour may be biased toward over-represented groups (60 % male
utterances). The app states these limits on every results screen.
""")
md("""
## 19. Conclusion

We built an end-to-end, reproducible pipeline for Pakistani speech: verified metadata processing of the full
UrduSpeech corpus, a documented taxonomy turning free-text LLM emotion descriptions into five classes, a
stratified, speaker-independent experimental design, six classical classifiers on five acoustic feature
groups, three frozen pretrained encoders with layer selection, bootstrap confidence intervals, subset,
leakage, error, duration and noise analyses, a reliable-label control task, and Whisper ASR evaluation
against manual transcripts. The models are deployed in a Streamlit application that exposes transcripts,
emotion estimates with full probability distributions and timelines, language mix, prosody and speaker
turns, with limitations stated alongside every output.
""")
md("""
## 20. References

- Ardila, R., et al. (2020). Common Voice: A Massively-Multilingual Speech Corpus. *LREC 2020*.
- Babu, A., et al. (2022). XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale. *Interspeech 2022*. arXiv:2111.09296.
- Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS 2020*.
- Busso, C., et al. (2008). IEMOCAP: Interactive emotional dyadic motion capture database. *Language Resources and Evaluation*, 42(4).
- Chen, S., et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. *IEEE Journal of Selected Topics in Signal Processing*, 16(6).
- Conneau, A., et al. (2023). FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. *IEEE SLT 2022*.
- Das, A., & Gambäck, B. (2014). Identifying Languages at the Word Level in Code-Mixed Indian Social Media Text. *ICON 2014*.
- Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Trans. ASSP*, 28(4).
- Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification. *Interspeech 2020*.
- Eyben, F., et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing. *IEEE Trans. Affective Computing*, 7(2).
- Gambäck, B., & Das, A. (2016). Comparing the Level of Code-Switching in Corpora. *LREC 2016*.
- Haq, A. N. ul, Zhu, Z., Hu, J., He, C., & Xie, L. (2026). UrduSpeech: A 156-Hour Urdu Speech Corpus with 12-Dimension Paralinguistic Annotations. arXiv:2605.17846. Dataset: https://huggingface.co/datasets/ASLP-lab/UrduSpeech (CC BY 4.0).
- Hsu, W.-N., et al. (2021). HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units. *IEEE/ACM TASLP*, 29.
- Latif, S., Qayyum, A., Usman, M., & Qadir, J. (2018). Cross Lingual Speech Emotion Recognition: Urdu vs. Western Languages. *FIT 2018*.
- Mauch, M., & Dixon, S. (2014). pYIN: A fundamental frequency estimator using probabilistic threshold distributions. *ICASSP 2014*.
- McFee, B., et al. (2015). librosa: Audio and Music Signal Analysis in Python. *SciPy 2015*.
- Pepino, L., Riera, P., & Ferrer, L. (2021). Emotion Recognition from Speech Using wav2vec 2.0 Embeddings. *Interspeech 2021*.
- Pratap, V., et al. (2023). Scaling Speech Technology to 1,000+ Languages. arXiv:2305.13516.
- Radford, A., et al. (2023). Robust Speech Recognition via Large-Scale Weak Supervision. *ICML 2023*.
- Ravanelli, M., et al. (2021). SpeechBrain: A General-Purpose Speech Toolkit. arXiv:2106.04624.
- Schuller, B. (2018). Speech Emotion Recognition: Two Decades in a Nutshell, Benchmarks, and Ongoing Trends. *Communications of the ACM*, 61(5).
- Yang, S.-w., et al. (2021). SUPERB: Speech processing Universal PERformance Benchmark. *Interspeech 2021*.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "UrduSpeech_Intelligence.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
