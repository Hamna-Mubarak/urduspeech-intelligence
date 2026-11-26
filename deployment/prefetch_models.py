"""Download every checkpoint the app needs (used at Docker build time, so the first request is fast)."""
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from urduspeech.config import ASR_MODEL_APP  # noqa: E402

repos = {"openai/whisper-base", ASR_MODEL_APP}
meta = json.loads((root / "models" / "ser_model.json").read_text())
if meta.get("kind") == "embedding":
    from urduspeech.features.embeddings import ENCODERS
    repos.add(ENCODERS[meta["encoder_key"]])
for r in sorted(repos):
    print("fetching", r)
    snapshot_download(r, allow_patterns=None if "ct2" in r else
                      ["*.json", "*.txt", "*.safetensors", "*.model", "merges.txt", "vocab*"])

# speaker encoder (SpeechBrain ECAPA-TDNN): loading it once downloads it into its savedir
from urduspeech.inference.pipeline import _ecapa, speaker_backend  # noqa: E402

if speaker_backend() == "ecapa":
    print("fetching speechbrain/spkrec-ecapa-voxceleb")
    _ecapa()
