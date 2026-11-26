# UrduSpeech Intelligence

End-to-end Pakistani speech understanding: transcription, speech emotion recognition, language-mix and
prosody analysis, and speaker turns for **Urdu, Urdu–English code-switched speech and Pakistani-accented
English**. Semester project for *Machine Learning Fundamentals (AIC354)*.

**Live app:** <https://urduspeech-intelligence.streamlit.app> · **Notebook:**
[`notebooks/UrduSpeech_Intelligence.ipynb`](notebooks/UrduSpeech_Intelligence.ipynb) · **Report:**
[`reports/REPORT.md`](reports/REPORT.md)

## What is in the project

| Part | Where |
|---|---|
| Metadata processing of the full corpus (64,690 clips) | `src/urduspeech/data/build_metadata.py` |
| Emotion taxonomy (free-text LLM description → 5 classes) | `src/urduspeech/taxonomy.py` |
| Stratified subset selection + selective audio download | `src/urduspeech/data/select_and_download.py` |
| Acoustic features (MFCC, mel, spectral, prosody/pYIN, chroma) | `src/urduspeech/features/acoustic.py` |
| Frozen transformer embeddings (WavLM, XLS-R, Whisper encoder) | `src/urduspeech/features/embeddings.py` |
| Experiments 1–6, splits, CV, layer selection | `src/urduspeech/models/experiments.py` |
| Metrics (classification, WER/CER with Urdu normalisation) | `src/urduspeech/evaluation/metrics.py` |
| Inference pipeline used by the app | `src/urduspeech/inference/pipeline.py` |
| Streamlit app | `app/streamlit_app.py`, `app/ui.py` |
| Final notebook (executed) | `notebooks/UrduSpeech_Intelligence.ipynb` (built by `scripts/build_notebook.py`) |
| Results tables & figures | `reports/results/`, `reports/figures/` |
| Trained models | `models/ser_model.joblib` + `models/ser_model.json` |
| Deployment (Streamlit Community Cloud; Docker image for HF Spaces) | `app/requirements.txt`, `packages.txt`, `deployment/` |
| Tests | `tests/test_core.py` |

## Setup

Requirements: Python 3.12, `ffmpeg` on the PATH, ~3 GB disk for audio + model caches. No GPU needed.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export PYTHONPATH=src
```

## Reproducing the experiments

```bash
# 1. metadata only (89 MB): README + all JSONL annotation files
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("ASLP-lab/UrduSpeech", repo_type="dataset", local_dir="data/metadata",
                  allow_patterns=["README.md", "*.jsonl"])
EOF
python -c "from huggingface_hub import list_repo_files as l; open('data/metadata/repo_files.txt','w').write('\n'.join(l('ASLP-lab/UrduSpeech', repo_type='dataset')))"
python -m urduspeech.data.build_metadata

# 2. stratified subset (~4.2k clips, converted to 16 kHz mono, ~0.7 GB). Resumable.
python -m urduspeech.data.select_and_download --cap 300

# 3. features and embeddings (CPU: acoustic ~10 min, WavLM ~15 min, XLS-R ~45 min, Whisper-base ~10 min)
python scripts/extract_features.py acoustic
python scripts/extract_features.py embed wavlm_base_plus
python scripts/extract_features.py embed xlsr_300m
python scripts/extract_features.py embed whisper_base

# 4. ASR evaluation on the manual benchmark (150 clips, 4 settings, ~1.5 h on CPU)
python scripts/eval_asr.py

# 5. notebook: all SER experiments, figures, model export (writes splits.csv on first run)
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/UrduSpeech_Intelligence.ipynb

# 6. noise robustness features (needs splits.csv from step 5), then re-run step 5
python scripts/noise_features.py <best-encoder-key>

# 7. speaker-turn detection: tune on training conversations, evaluate on test conversations
python scripts/eval_diarization.py

# 8. report and README results summary, generated from reports/results/
python scripts/build_report.py
```

All randomness is seeded (`SEED = 42` in `src/urduspeech/config.py`); the train/test split is cached in
`data/processed/splits.csv`.

## Running the app

```bash
streamlit run app/streamlit_app.py
```

The first analysis downloads Whisper large-v3-turbo (int8, ~0.8 GB), the ECAPA-TDNN speaker encoder and the SER encoder into the Hugging
Face cache.

## Deployment

The live app runs on **Streamlit Community Cloud** (free), straight from this GitHub repository:

1. Sign in at <https://share.streamlit.io> with GitHub and click **Create app → Deploy a public app from GitHub**.
2. Repository `Hamna-Mubarak/urduspeech-intelligence`, branch `main`, main file `app/streamlit_app.py`.
3. App URL: `urduspeech-intelligence`. Under **Advanced settings** pick Python 3.12.
4. Click **Deploy**. Streamlit Cloud installs `app/requirements.txt` (CPU PyTorch) and `packages.txt` (ffmpeg).

Transcription uses Whisper large-v3-turbo with int8 weights (faster-whisper), which needs about 1.4 GB of
memory and fits the free machine (about 2.7 GB). The first analysis after a restart downloads the models and takes a few
minutes.

A Docker image is also provided (`deployment/Dockerfile`, `deployment/deploy_space.py`) for Hugging Face Spaces;
hosting Docker Spaces now needs a Hugging Face PRO account.

## Results

<!-- results:start -->
Speaker-independent test set, 5 emotion classes (chance macro-F1 ≈ 0.20):

| | model | macro-F1 (95 % CI) | accuracy |
|---|---|---|---|
| Best transformer | whisper_base + logreg | 0.604 (0.568–0.638) | 0.610 |
| Best classical | XGBoost | 0.478 (0.440–0.514) | 0.493 |
| Gender (control task) | whisper_base + logreg | 0.938 | 0.938 |

Whisper WER on the manually corrected benchmark (best setting per subset): US-Std 19% (whisper-large-v3-turbo, urdu), US-CS 44% (whisper-large-v3-turbo, urdu), US-EngPk 23% (whisper-base, auto).

Speaker turns (60 synthetic test conversations): correct speaker count 62%, speaker error rate 14.5%.
<!-- results:end -->

See [`reports/REPORT.md`](reports/REPORT.md) for the full results and discussion.

## Data, licence and citation

Audio and annotations: **ASLP-lab/UrduSpeech**, CC BY 4.0.

```bibtex
@misc{haq2026urduspeech156hoururduspeech,
  title={UrduSpeech: A 156-Hour Urdu Speech Corpus with 12-Dimension Paralinguistic Annotations},
  author={Attia Nafees ul Haq and Zeyu Zhu and Jingbin Hu and ChunJiang He and Lei Xie},
  year={2026}, eprint={2605.17846}, archivePrefix={arXiv}, primaryClass={eess.AS},
  url={https://arxiv.org/abs/2605.17846}
}
```

Pretrained models: `openai/whisper-small`, `openai/whisper-base`, `Zoont/faster-whisper-large-v3-turbo-int8-ct2` (int8 conversion of `openai/whisper-large-v3-turbo`), `microsoft/wavlm-base-plus`,
`speechbrain/spkrec-ecapa-voxceleb`, `facebook/wav2vec2-xls-r-300m` (licences on each model card).

## Responsible use

Emotion outputs are estimates of how a model trained on media speech labels a voice, not facts about a
person. Do not use the system for decisions about individuals, and do not use it to identify speakers.
