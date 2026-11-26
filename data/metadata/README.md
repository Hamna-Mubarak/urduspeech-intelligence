# Dataset Summary
UrduSpeech is a large-scale, high-fidelity Urdu speech corpus comprising 156 hours of audio with comprehensive 12-dimensional paralinguistic metadata. The corpus addresses the critical under-resourcing of Urdu in speech technology by providing:
- 71,792 diarized utterances across diverse content categories
- Three specialized subsets: Standard Pakistani Urdu (US-Std, 59.2h), Urdu-English Code-Switched (US-CS, 89.4h), and Pakistani-Accented English (US-EngPk, 7.3h)
- 12 content categories: Comedy Show, Drama, Film, Food, Interview, News, Podcast, Poetry, Proses, Roadside Interview, Vlogs, YouTube Review
- Rich paralinguistic annotations: gender, age, pitch, speed, emotion, accent, tone, rhythm, texture, pronunciation, paralinguistic features, and contextual information
- High-quality validation: Mean Opinion Score (MOS) of 4.64 (σ = 0.7) with 0.68 Cohen's Kappa inter-rater reliability
- Gender balance: 60/40 distribution across utterances
- Transcription confidence: 97.6% confidence score with model-generated and manually-validated transcriptions
The corpus was curated using a rigorous LLM-driven pipeline with Gemini 2.5 Pro, addressing Urdu's unique challenges including Right-to-Left (RTL) script constraints, Urdu-English code-switching, and acoustic proximity to Hindi. A separately released 9-hour manually-corrected benchmark set (US-benchmark) serves as the gold standard for evaluation.

# Dataset Structure
```
UrduSpeech/
├── UrduSpeech-Std/          # Standard Pakistani Urdu (59.2 hours)
│   ├── short/               # Audio clips ≤10 seconds (55,407 segments)
│   │   ├── comedy_show/
│   │   ├── drama/
│   │   ├── film/
│   │   ├── food/
│   │   ├── interview/
│   │   ├── news/
│   │   ├── podcast/
│   │   ├── poetry/
│   │   ├── proses/
│   │   ├── roadside_interview/
│   │   ├── vlogs/
│   │   └── youtube_review/
│   │       ├── audio/                              # .wav files
│   │       ├── [category]_final_transcription.jsonl
│   │       └── [category]_paralinguistic.jsonl
│   └── long/                # Audio clips >10 seconds (16,243 segments)
│       └── [same 12 categories]
│
├── UrduSpeech-CS/           # Urdu-English Code-Switched (89.4 hours)
│   ├── short/
│   │   └── [12 categories with same structure]
│   └── long/
│       └── [12 categories with same structure]
│
└── UrduSpeech-EngPk/        # Pakistani-Accented English (7.3 hours)
    ├── short/
    │   └── [12 categories with same structure]
    └── long/
        └── [12 categories with same structure]
```

# Data Instances
## Transcription JSONL Format
```json
{
  "Speaker_id": "SPEAKER_0001",
  "Audio_category": "POETRY",
  "Audio_Clip": "SPEAKER_0001_POETRY_000002.wav",
  "audio_id": "POETRY_000002",
  "Duration_seconds": 8.33,
  "Word_count": 17,
  "Character_count": 66,
  "Transcription": "ٹھیک ہے خود کو ہم بدلتے ہیں خود کو ہم بدلتے ہیں شکریہ مشورت کا چلتے ہیں",
  "Confidence_score": 0.98,
  "Audio_format": "short",
  "Accuracy_level": "Highly Accurate"
}
```
## Paralinguistic JSONL Format
```json
{
  "Speaker_id": "SPEAKER_0001",
  "Audio_category": "POETRY",
  "Audio_Clip": "SPEAKER_0001_POETRY_000002.wav",
  "audio_id": "POETRY_000002",
  "model_paralinguistic": {
    "gender": "male",
    "age": "middle-aged to elderly",
    "pitch": "low and resonant male pitch with melodic intonation",
    "speed": "deliberate and measured, following a poetic meter",
    "emotion": "contemplative and reflective",
    "accent": "standard pakistani urdu",
    "tone": "formal and artistic",
    "rhythm": "flowing and metrical",
    "texture": "deep and warm",
    "pronunciation": "clear and articulate",
    "paralinguistic": "Audience vocal affirmations ('aha') in the background, indicating an appreciative listening environment.",
    "contextual": "Poetic recitation in a formal setting, likely a 'Mushaira', where a poet is performing for an engaged audience."
  }
}
```
# Dataset Statistics
![total_duration](fig/total_duration.png "total duration")

## Audio Format Distribution
- Short (≤10 seconds): 55,407 segments
- Long (>10-35 seconds): 16,243 segments

## Demographic Distribution
| Metric | Value |
| :--- | :--- |
| Female speakers | 28,802 utterances (40%) |
| Male speakers | 42,990 utterances (60%) |
| Young adult | 34,126 utterances |
| Middle age | 33,495 utterances |
| Children | 1,804 utterances |
| Elderly | 2,367 utterances |
| Unique speakers (estimated) | 1,000+ |

# Quality Assessment
## Human Evaluation Results
![global_results](fig/global_results.png "global_results")

## Evaluation Dimensions
1. Audio quality
2. Transcription accuracy
3. Demographics (age, gender, accent)
4. Prosody
5. Affect/Emotion
6. Articulation
7. Contextual accuracy

## Evaluation Dimensions
1. Audio quality
2. Transcription accuracy
3. Demographics (age, gender, accent)
4. Prosody
5. Affect/Emotion
6. Articulation
7. Contextual accuracy


# Uses
## Intended Uses
- Automatic Speech Recognition (ASR): Building and evaluating Urdu ASR systems
- Code-Switching Research: Studying Urdu-English linguistic code-switching
- Speech Emotion Recognition: Emotion classification from speech
- Speaker Profiling: Age, gender, and accent classification
- Paralinguistic Analysis: Studying voice texture, pitch, rhythm, and other acoustic features
- Text-to-Speech (TTS): Training high-quality Urdu TTS systems
- Speech Enhancement: Noise reduction and source separation research
- Multilingual Models: Training multilingual speech models with Urdu coverage
## Out-of-Scope Uses
- Identifying or tracking individuals without consent
- Generating synthetic speech to impersonate specific individuals
- Content that violates privacy or cultural norms

# Data Collection
- Sources: YouTube and Pakistan Television (PTV) archival content spanning 1980s to present
- Diversity: Media-trained and non-professional speakers, vlogs, street interviews, overseas Pakistanis
- Geographic Coverage: Pakistan and Pakistani diaspora
- Temporal Span: 40+ years of archival content

# Licensing
This dataset is released under the Creative Commons Attribution 4.0 International (CC-BY-4.0) license.
When using this dataset, please cite:
```
@misc{haq2026urduspeech156hoururduspeech,
      title={UrduSpeech: A 156-Hour Urdu Speech Corpus with 12-Dimension Paralinguistic Annotations},
      author={Attia Nafees ul Haq and Zeyu Zhu and Jingbin Hu and ChunJiang He and Lei Xie},
      year={2026},
      eprint={2605.17846},
      archivePrefix={arXiv},
      primaryClass={eess.AS},
      url={https://arxiv.org/abs/2605.17846}, 
}
```

# Ethical Considerations
## Data Collection Ethics
- All data sourced from public repositories
- No personal identifiers retained in the released corpus
- Content is non-political and non-religious
- Adheres to local Pakistani cultural norms

# Benchmarking
A separate 9-hour US-benchmark set is available with:
- Manual validation of all transcriptions by native annotators
- Correction of code-switching ambiguities
- Script validation (Urdu script fidelity)
- 12-dimensional paralinguistic metadata
- Splits across US-Std, US-CS, and US-EngPk subsets
- 12 content categories
- Short and long format organization

# Additional Resources
- Demo: Available at https://interspeech-urdu-demo.github.io/corpus-demo/
- Paper: https://arxiv.org/abs/2605.17846