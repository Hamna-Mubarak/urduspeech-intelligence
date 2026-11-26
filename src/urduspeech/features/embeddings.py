"""Frozen pretrained speech-encoder embeddings.

For each clip we run the encoder once and mean-pool the hidden states of
EVERY layer over time, storing an array of shape (n_layers, hidden). The best
layer is chosen later by cross-validation on the training set only.

Supported encoders (all public on the Hugging Face Hub):
  microsoft/wavlm-base-plus        WavLM Base+ (94M), English SSL pre-training
  facebook/wav2vec2-xls-r-300m     XLS-R (300M), multilingual SSL, 128 languages incl. Urdu
  openai/whisper-base              Whisper encoder (multilingual supervised ASR, incl. Urdu)
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel, WhisperFeatureExtractor, WhisperModel

ENCODERS = {
    "wavlm_base_plus": "microsoft/wavlm-base-plus",
    "xlsr_300m": "facebook/wav2vec2-xls-r-300m",
    "whisper_base": "openai/whisper-base",
}


class Encoder:
    def __init__(self, key: str, device: str = "cpu"):
        self.key = key
        self.name = ENCODERS[key]
        self.device = device
        self.is_whisper = "whisper" in self.name
        if self.is_whisper:
            self.fe = WhisperFeatureExtractor.from_pretrained(self.name)
            self.model = WhisperModel.from_pretrained(self.name).encoder
        else:
            self.fe = AutoFeatureExtractor.from_pretrained(self.name)
            self.model = AutoModel.from_pretrained(self.name)
        self.model.eval().to(device)

    @torch.inference_mode()
    def embed(self, y: np.ndarray, sr: int = 16_000) -> np.ndarray:
        """Return (n_layers, hidden) mean-pooled embeddings for one waveform."""
        if self.is_whisper:
            # Whisper always pads to 30 s; pool only over frames that hold audio
            # (encoder frame rate = 50 Hz).
            inp = self.fe(y, sampling_rate=sr, return_tensors="pt")
            out = self.model(inp.input_features.to(self.device), output_hidden_states=True)
            n = max(1, min(1500, int(np.ceil(len(y) / sr * 50))))
            hs = [h[0, :n] for h in out.hidden_states]
        else:
            inp = self.fe(y, sampling_rate=sr, return_tensors="pt")
            out = self.model(inp.input_values.to(self.device), output_hidden_states=True)
            hs = [h[0] for h in out.hidden_states]
        return torch.stack([h.mean(0) for h in hs]).float().cpu().numpy()
