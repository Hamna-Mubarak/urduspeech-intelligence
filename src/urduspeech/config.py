"""Central paths and constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("URDUSPEECH_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
METADATA_DIR = DATA_DIR / "metadata"
PROCESSED_DIR = DATA_DIR / "processed"
AUDIO_DIR = DATA_DIR / "audio"          # 16 kHz mono copies of the selected subset
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HF_DATASET = "ASLP-lab/UrduSpeech"
HF_RESOLVE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"

SAMPLE_RATE = 16_000
SEED = 42

# Pretrained checkpoints (all verified to exist on the Hugging Face Hub).
SSL_ENCODER = "facebook/wav2vec2-base"           # used for frozen embeddings
SSL_ENCODER_ALT = "microsoft/wavlm-base-plus"     # second SSL encoder for comparison
ASR_MODEL = "openai/whisper-small"                # multilingual, supports Urdu ("ur")
ASR_MODEL_FAST = "openai/whisper-base"
# Whisper large-v3-turbo converted to CTranslate2 with int8 weights (~0.8 GB): used by the web app
ASR_MODEL_APP = "Zoont/faster-whisper-large-v3-turbo-int8-ct2"
