# STFCD-RPMU-SER

**Speech emotion recognition with frozen WavLM, short-time fan-chirp speech dynamics and reliability-aware routing.**

STFCD-RPMU-SER classifies the eight RAVDESS emotions (neutral, calm, happy, sad, angry,
fearful, disgust, surprised). It pairs a frozen self-supervised speech model with
interpretable descriptors of how pitch and voice dynamics evolve over time, and it learns
*when to trust* each descriptor family. The repository has the full training and evaluation
pipeline, the saved cross-validation results, and a local web app that runs the model in a browser.

| Protocol (RAVDESS, 1,440 utterances, 8 classes) | Accuracy | UAR | Macro-F1 |
|---|---|---|---|
| Stratified 5-fold (speakers seen in training) | **90.63%** | **90.29%** | **90.40%** |
| Actor-disjoint 6-fold (unseen speakers) | 75.07% | 75.07% | 74.90% |

About 1.72M trainable parameters; the WavLM backbone stays frozen.

![Architecture](docs/figures/fig_architecture.png)

---

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Web app](#web-app)
- [EmoAssist: emotion-aware voice assistant](#emoassist-emotion-aware-voice-assistant)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Limitations](#limitations)
- [Legacy code](#legacy-code)
- [Dataset and licence notes](#dataset-and-licence-notes)

---

## How it works

The model has three input streams. A router fuses them:

1. **Self-supervised speech stream**: frozen **WavLM Base+**, layers 5–9, pooled into
   8 temporal segment tokens. A learned softmax layer mixture combines the layers, then a
   1-block Conformer-lite encoder with attentive statistics pooling produces the speech embedding.
2. **Acoustic trajectory stream**: a 73-D frame-level trajectory (MFCC + Δ + Δ², F0,
   voicing, RMS, spectral flux, CPP, HNR, F1–F3 with validity flags). A multi-scale
   dilated depthwise CNN encodes it. It joins through a routed residual scaled by `tanh(β)`.
3. **Speech-dynamics families**, each with its own reliability evidence:
   - **STFCD (short-time fan-chirp dynamics)**: 16 descriptors of harmonic chirp rate and
     pitch-glide behaviour, plus 5 reliability values (voiced coverage, track fit, ...).
   - **RQA (recurrence quantification analysis)**: 15 descriptors of recurrence structure,
     plus 2 reliability values.

   Each family becomes a token that cross-attends to the WavLM frames.

**RPMU routing (Reliability-Prior Mixture of Utilities).** Each family's gate is the
geometric mean of a learned *utility router* `u_f` and a *reliability prior* `ρ_f`, computed
from signal evidence (fixed aggregation). The router is trained with leave-one-family-out
BCE utility targets, so it learns how much each family helps on each utterance. The gated
family tokens join through **protected ReZero fusion** (`α_f = 0` at initialisation), so
the descriptors can only add to the speech embedding once they have proved useful.

**Global + segmental ensemble.** Two members are trained:
- the *global* member uses utterance-level STFCD/RQA;
- the *segmental* member uses 8 utterance-spanning 1.28 s contexts.

Their class probabilities are averaged 50/50.

## Results

All numbers below are read from the JSON files in [`results/`](results) (seed 42).

### Main results and ablation (stratified 5-fold)

| Model | Accuracy | UAR | Macro-F1 |
|---|---|---|---|
| Acoustic-only (WavLM + acoustic trajectory, no dynamics families) | 88.47% | 88.29% | n/a |
| STFCD-RPMU, global member | 89.10% | 89.07% | n/a |
| STFCD-RPMU, segmental member | 88.33% | 87.70% | n/a |
| **STFCD-RPMU, global + segmental ensemble** | **90.63%** | **90.29%** | **90.40%** |

Per-fold ensemble accuracy: 89.93 / 90.63 / 91.67 / 88.89 / 92.01%
(95% CI over folds: 89.0–92.2%).

The ensemble improves on the acoustic-only ablation:
- McNemar's test: *p* = 0.0027.
- Paired bootstrap: Δacc 95% CI [+0.76, +3.54] pp.

It is also the best calibrated (expected calibration error 3.0% vs. 4.6% for the global member and 5.4% for acoustic-only).

### Per-class recall (ensemble, pooled over folds)

| Neutral | Calm | Happy | Sad | Angry | Fearful | Disgust | Surprised |
|---|---|---|---|---|---|---|---|
| 85.4% | 92.2% | 88.5% | 87.5% | 92.2% | 93.2% | 96.4% | 87.0% |

The most common confusions are surprised→happy (15 clips), sad→calm (13) and neutral→calm (10).

<p align="center">
  <img src="docs/figures/fig_confusion.png" width="48%" alt="Confusion matrix">
  <img src="docs/figures/fig_per_class_recall.png" width="48%" alt="Per-class recall">
</p>
<p align="center">
  <img src="docs/figures/fig_folds.png" width="48%" alt="Per-fold accuracy">
  <img src="docs/figures/fig_reliability.png" width="48%" alt="Reliability diagram">
</p>

In the global member, the learned gates average about 0.26 for STFCD, 0.51 for RQA and
0.68 for the acoustic route. The model leans on the dynamics families selectively, not uniformly.

### Context: published RAVDESS results

Protocols differ between papers (fold scheme, speaker overlap, class set, normalisation),
so this table gives context; it is not a head-to-head ranking.

| Method | Protocol | Accuracy |
|---|---|---|
| Issa et al., 2020 (deep CNN on spectral features) | speaker-dependent | 71.61% |
| Mustaqeem & Kwon, 2020 (clean-spectrogram CNN) | speaker-dependent | 77.02% |
| GM-TCNet (Ye et al., 2022) | 10-fold, speaker-dependent | 82.62% |
| Pepino et al., 2021 (frozen wav2vec 2.0) | random 5-fold CV, 8 classes | 84.1% |
| TIM-Net (Ye et al., 2023) | 10-fold, speaker-dependent | 90.07% (UAR 90.04%) |
| **STFCD-RPMU-SER (this repo)** | stratified 5-fold, speaker-dependent | **90.63%** (UAR 90.29%) |
| **STFCD-RPMU-SER (this repo)** | actor-disjoint 6-fold | **75.07%** |

## Repository layout

```
stfcd-rpmu-ser/
├── safe_dyser/                       # model package
│   ├── audio.py                      #   waveform loading + peak normalisation
│   ├── features.py                   #   STFCD extraction, reliability evidence, RQA
│   └── model.py                      #   WavLM Conformer, acoustic CNN, RPMU, ReZero fusion
├── dynafuse/
│   ├── features.py                   # recurrence utilities used by RQA
│   └── protocol.py                   # RAVDESS indexing, stratified and actor-disjoint folds
├── build_wavlm_cache.py              # frozen WavLM Base+ caches
├── build_acoustic_trajectory_cache.py# 73-D acoustic trajectory cache
├── build_safe_feature_cache.py       # global / 8-context STFCD + RQA caches
├── run_safe_dyser.py                 # training + nested cross-validation
├── ensemble_safe_results.py          # fixed 50/50 global + segmental ensemble
├── results/                          # saved fold-level results (JSON)
├── emoassist/                        # emotion-aware voice assistant (Whisper + SER + LLM + TTS)
├── webapp/                           # local emotion-detection website (FastAPI)
│   ├── server.py  inference.py  train_deploy.py  start.bat
│   ├── static/                       #   UI: index.html, styles.css, app.js
│   └── models/                       #   deployable weights (global.pt, segmental.pt)
├── docs/figures/                     # figures used in this README
├── legacy/arca-net/                  # earlier ARCA-Net prototype (see below)
└── requirements.txt
```

## Installation

Python 3.11+ is recommended.

```bash
git clone https://github.com/Aadish2423/stfcd-rpmu-ser.git
cd stfcd-rpmu-ser
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt            # training pipeline (pins a CUDA 13 PyTorch build)
pip install -r webapp/requirements.txt     # web app + WavLM (transformers, FastAPI)
```

`requirements.txt` pins a CUDA build of PyTorch. For CPU-only machines, install
`torch` from [pytorch.org](https://pytorch.org/get-started/locally/) first, then the remaining packages.
`ripser` is optional: only an unused topological family needs it.

The first run downloads **WavLM Base+** (`microsoft/wavlm-base-plus`, about 380 MB) from
Hugging Face. After that, the web app runs offline.

## Web app

A local website for emotion detection: record from the microphone or upload a clip
(WAV, FLAC, OGG; MP3/M4A/WebM if `ffmpeg` is installed). The page shows the detected
emotion, the probability of each of the eight classes, whether the two ensemble members
agree, the family gates, and basic signal checks. Everything runs on your computer.

```bash
python webapp/server.py              # then open http://127.0.0.1:8000
python webapp/server.py --port 8080  # other port
```

On Windows, you can double-click `webapp/start.bat` instead.

Clips must be 0.8–20 s long. A prediction takes about 4 s on a laptop CPU.

### API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Readiness check |
| `GET` | `/api/info` | Model card: labels, member validation scores |
| `POST` | `/api/predict` | Multipart upload, field `audio`; returns label, confidence and probabilities |

```bash
curl -F "audio=@clip.wav" http://127.0.0.1:8000/api/predict
```

```json
{
  "label": "happy",
  "confidence": 0.98,
  "runner_up": {"label": "surprised", "probability": 0.01},
  "probabilities": {"neutral": 0.0, "calm": 0.0, "happy": 0.98, "...": "..."},
  "members_agree": true,
  "signal": {"duration_seconds": 3.7, "voiced_coverage": 0.62, "pitch_track_fit": 0.81},
  "timing_seconds": {"total": 4.1}
}
```

The UI is plain HTML/CSS/JS with no build step. To restyle it, edit the CSS variables
at the top of `webapp/static/styles.css`.

### Deployed weights

`webapp/models/global.pt` and `segmental.pt` (about 7 MB each) were trained on all 24 RAVDESS
actors with the final configuration. Early stopping used a stratified 15% inner validation
split:

| Member | Inner validation accuracy | Inner validation UAR | Best epoch |
|---|---|---|---|
| global | 88.89% | 89.59% | 20 |
| segmental | 90.74% | 90.41% | 18 |

These are not held-out estimates. Use the cross-validated figures above.

To retrain the weights after building the caches:

```bash
python webapp/train_deploy.py --cache cache --output webapp/models
```

The web app's preprocessing mirrors the training caches:
- **WavLM**: the raw 16 kHz waveform.
- **Acoustic trajectory, STFCD and RQA**: the peak-normalised waveform.

## EmoAssist: emotion-aware voice assistant

[`emoassist/`](emoassist) is a conversational voice assistant built on this SER model:
- Whisper transcribes the speech while STFCD-RPMU-SER detects the emotion.
- An LLM (local Ollama or Claude) replies through emotion-aware prompting.
- A TTS voice speaks the reply, with rate and pitch adapted to the emotion.
- **Compare both** sends the same clip through a *Standard AI* (words only) and an
  *Emotion-Aware AI* side by side.

```bash
python emoassist/server.py   # http://127.0.0.1:8100
```

See [emoassist/README.md](emoassist/README.md) for setup, the emotion-to-style table and the API.

## Reproducing the experiments

### 1. Get RAVDESS

Download the speech portion of [RAVDESS](https://zenodo.org/records/1188976)
(`Audio_Speech_Actors_01-24`, 1,440 files). Put it next to this repository so the
`Actor_01 … Actor_24` folders are in `../ravdess`, or pass `--data <path>` to every script.

### 2. Build the feature caches (written to `cache/`)

```bash
python build_wavlm_cache.py                --data ../ravdess
python build_acoustic_trajectory_cache.py  --data ../ravdess
python build_safe_feature_cache.py         --data ../ravdess --families rqa,fan_chirp
python build_safe_feature_cache.py         --data ../ravdess --families rqa,fan_chirp \
       --segments 8 --context-seconds 1.28 --output cache/safe_dynamics_stfcd_segment8.pt
```

| Cache | Contents |
|---|---|
| `wavlm_top4_frames.pt` | labels, speakers, paths, per-frame WavLM features (used for the manifest and labels) |
| `wavlm_segments_layers5_9_v1.pt` | `[N, 5, 8, 768]` layer-resolved WavLM segment tokens |
| `acoustic_trajectory_frames.pt` | 73-D frame-level acoustic trajectories |
| `safe_dynamics_stfcd.pt` | utterance-level STFCD + RQA with reliability |
| `safe_dynamics_stfcd_segment8.pt` | 8-context STFCD + RQA with reliability |

The caches total about 580 MB and are not tracked in git.

### 3. Train and evaluate the global member

```bash
python run_safe_dyser.py --data ../ravdess \
  --ssl-cache cache/wavlm_top4_frames.pt \
  --ssl-layer-cache cache/wavlm_segments_layers5_9_v1.pt \
  --feature-cache cache/safe_dynamics_stfcd.pt \
  --mfcc-cache cache/acoustic_trajectory_frames.pt --use-mfcc \
  --protocol stratified5 --mode safe --families rqa,fan_chirp \
  --temporal-encoder conformer --temporal-layers 1 \
  --acoustic-encoder cnn --routing rpmu \
  --reliability-aggregation fixed --epochs 50 \
  --output results/global_rerun
```

### 4. Train the segmental member and run the ensemble

Run the same command with `--feature-cache cache/safe_dynamics_stfcd_segment8.pt
--output results/segmental_rerun`. Then combine the two members:

```bash
python ensemble_safe_results.py \
  results/global_rerun/<global-result>.json \
  results/segmental_rerun/<segmental-result>.json \
  --output results/ensemble_rerun
```

Other experiments:
- **Unseen speakers:** use `--protocol actor6` for the actor-disjoint evaluation.
- **Acoustic-only ablation:** use `--mode acoustic --routing standard`.

Each run writes per-fold metrics, confusion matrices and predictions to its output JSON.

## Limitations

- **Acted, studio-quality speech.** RAVDESS has 24 professional actors and two fixed
  sentences in North American English. Spontaneous, noisy or accented speech is much harder.
  Treat web-app predictions on everyday recordings as indicative only.
- **Speaker generalisation.** Accuracy drops from 90.6% (speakers seen) to 75.1% (unseen
  speakers). Most of the gap comes from speaker identity, not emotion.
- **Single dataset.** Results on other corpora (e.g. IEMOCAP, CREMA-D) have not been
  evaluated in this repository.
- **Not for high-stakes use.** Do not use emotion predictions alone to make decisions about people.

## Legacy code

[`legacy/arca-net/`](legacy/arca-net) has the earlier **ARCA-Net** prototype and its
feature-ablation study, which were in this repository before. It is kept for reference and
is not used by the current pipeline.

## Dataset and licence notes

RAVDESS is by Livingstone & Russo (2018), *PLoS ONE* 13(5): e0196391, and is released under
CC BY-NC-SA 4.0. The audio is **not** included here, and the trained weights inherit its
non-commercial terms. WavLM Base+ is by Microsoft (Chen et al., 2022).

No licence file has been chosen for this code yet. Until one is added, all rights are reserved by the author.
